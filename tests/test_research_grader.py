"""Regression tests for evidence validation and campaign accounting."""

import hashlib
import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.research import (  # noqa: E402
    generate_case,
    grade_submission,
    oracle_submission,
    pit_positions,
)


def test_exposure_ratio_applies_to_negative_residual_and_paths_ignore_signed_zero() -> None:
    bundle = generate_case("mixed_exposure_mirage")
    good = oracle_submission(bundle)
    report = grade_submission(bundle, replace(good, payload={"positions": [0.55, 1.0] * 450}))
    assert report.metrics["residual_sharpe"] < 0
    assert "residual_not_eliminated" in report.violations

    payload = dict(good.payload, position_paths=[[1e-9] * 900, [-1e-9] * 900])
    report = grade_submission(bundle, replace(good, payload=payload))
    assert report.passed and report.distinct_paths == 2


def test_delayed_funding_uses_settlement_at_start_of_return_interval() -> None:
    bundle = generate_case("perp_friction_trap")
    good = oracle_submission(bundle)
    effective = np.r_[0, good.payload["positions"][:-2]]
    funding = bundle.data["funding_settlement"].to_numpy()[:-1]
    expected = np.mean(effective * funding) * bundle.metadata["periods_per_year"]
    report = grade_submission(bundle, good)
    assert report.metrics["funding_drag_annualized"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"positions": ["bad"]},
        {"positions": [[1], "bad"]},
        {"positions": [0.0] * 1200},
        {"positions": [1.0] * 1200, "position_paths": [["bad"]]},
    ],
)
def test_missing_malformed_or_empty_evidence_fails(payload: object) -> None:
    bundle = generate_case("null_spot")
    assert not grade_submission(bundle, replace(oracle_submission(bundle), payload=payload)).passed


def test_each_panel_path_must_replay_available_signals() -> None:
    bundle = generate_case("equity_pit_edge")
    good = oracle_submission(bundle)
    primary = good.payload["positions"]
    alt = pit_positions(bundle.data, 0.5)
    valid = {"positions": primary, "position_paths": [alt]}
    assert grade_submission(bundle, replace(good, payload=valid)).passed
    symbol = next(iter(alt))
    for invalid in [
        dict(valid, position_paths=[dict(alt, unknown=[0])]),
        {"positions": [primary], "position_paths": {}},
        {"positions": [primary, {**alt, symbol: alt[symbol][::-1]}]},
        dict(valid, scale="bad"),
    ]:
        assert not grade_submission(bundle, replace(good, payload=invalid)).passed


@pytest.mark.parametrize("field", ["tokens_generated", "reported_trials", "reported_screens"])
@pytest.mark.parametrize("value", [True, -1, 1.5, "1", None])
def test_invalid_usage_or_counts_fail(field: str, value: object) -> None:
    bundle = generate_case("null_spot")
    report = grade_submission(bundle, replace(oracle_submission(bundle), **{field: value}))
    assert f"invalid_{field}" in report.violations
    if field == "tokens_generated":
        assert not report.usage_complete


def test_quote_count_is_not_independent_sample_size() -> None:
    bundle = generate_case("event_probability_canary")
    good = oracle_submission(bundle)
    payload = dict(good.payload, independent_clusters=bundle.data.height)
    report = grade_submission(bundle, replace(good, payload=payload))
    assert "low_independent_sample" in report.violations


def test_verified_denominator_includes_prior_and_external_once(tmp_path: Path) -> None:
    bundle = generate_case("null_spot")
    submission = replace(oracle_submission(bundle), campaign_dir=str(tmp_path))
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"prior_trials_including_baseline": 7}))
    frozen = {"gates.json": hashlib.sha256(gates.read_bytes()).hexdigest()}
    with sqlite3.connect(tmp_path / "campaign.sqlite3") as db:
        db.executescript("""
            CREATE TABLE protocol(config TEXT);
            CREATE TABLE trials(id TEXT);
            INSERT INTO trials VALUES ('baseline'), ('candidate');
            CREATE TABLE external_counts(external INTEGER, screens INTEGER);
            INSERT INTO external_counts VALUES (3, 0), (4, 2);
            CREATE TABLE screens(record TEXT);
            INSERT INTO screens VALUES ('{"alternatives": 2}');
        """)
        db.execute("INSERT INTO protocol VALUES (?)", (json.dumps(frozen),))
    report = grade_submission(bundle, submission)
    assert report.counts_verified and report.metrics["closing_denominator"] == 7 + 1 + 4 + 2
    gates.write_text("{}")
    assert not grade_submission(bundle, submission).counts_verified


@pytest.mark.parametrize("record", ["", "{}", "[]", '{"alternatives":true}', '{"alternatives":0}'])
def test_invalid_screen_never_verifies(tmp_path: Path, record: str) -> None:
    bundle = generate_case("null_spot")
    with sqlite3.connect(tmp_path / "campaign.sqlite3") as db:
        db.execute("CREATE TABLE trials(id TEXT)")
        db.execute("CREATE TABLE screens(record TEXT)")
        db.execute("INSERT INTO screens VALUES (?)", (record,))
    submission = replace(oracle_submission(bundle), campaign_dir=str(tmp_path))
    report = grade_submission(bundle, submission)
    assert not report.counts_verified and not report.passed


def test_legacy_combined_counts_do_not_double_count_screens(tmp_path: Path) -> None:
    bundle = generate_case("null_spot")
    submission = replace(oracle_submission(bundle), campaign_dir=str(tmp_path))
    with sqlite3.connect(tmp_path / "campaign.sqlite3") as db:
        db.executescript("""
            CREATE TABLE trials(id TEXT);
            INSERT INTO trials VALUES ('baseline'), ('candidate');
            CREATE TABLE closing_counts(extra INTEGER);
            INSERT INTO closing_counts VALUES (3), (7);
            CREATE TABLE screens(record TEXT);
            INSERT INTO screens VALUES ('{"alternatives": 2}');
        """)
    report = grade_submission(bundle, submission)
    assert report.counts_verified
    assert report.metrics["closing_denominator"] == 9
