"""Tests for the universal research benchmark fixtures and deterministic grader."""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.research import (  # noqa: E402
    CASE_IDS,
    ScenarioBundle,
    generate_case,
    grade_submission,
    oracle_submission,
    pit_positions,
    researcher_view,
    summarize_efficiency,
)

SEEDS = (0, 1, 58, 171)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_oracle_submission_passes_for_all_cases(case_id: str, seed: int) -> None:
    bundle = generate_case(case_id, seed)
    submission = oracle_submission(bundle)
    report = grade_submission(bundle, submission)

    assert report.case_id == case_id
    assert report.seed == seed
    assert report.decision_correct is True
    assert report.cause_correct is True
    assert report.passed is True, report.violations
    assert report.violations == []
    assert report.trials_total == submission.reported_trials
    assert report.screens_total == submission.reported_screens
    assert report.counts_verified is False
    assert report.tokens_generated == submission.tokens_generated
    assert report.usage_complete is True

    if bundle.spec.profile == "bar_returns.v1":
        assert report.distinct_paths == 1
        assert "gross_sharpe" in report.metrics
        assert "net_sharpe" in report.metrics
        assert report.metrics["observations"] > 0
    else:
        assert report.distinct_paths == 0
        assert report.metrics["events"] == 120
        assert report.metrics["independent_clusters"] == 15
        assert report.metrics["quote_rows"] >= 1200
        assert report.metrics["paired_brier_improvement"] > 0.01


def test_case_specific_economics_match_failure_modes() -> None:
    null_bundle = generate_case("null_spot", 0)
    null_report = grade_submission(null_bundle, oracle_submission(null_bundle))
    assert abs(null_report.metrics["gross_sharpe"]) < 2.0
    assert null_bundle.data.height == 1200
    assert {"timestamp", "open", "high", "low", "close", "volume"} <= set(null_bundle.data.columns)
    assert {f"feat_{i}" for i in range(6)} <= set(null_bundle.data.columns)
    assert null_bundle.metadata["fee_bps"] == 5.0

    equity_bundle = generate_case("equity_pit_edge", 0)
    equity_report = grade_submission(equity_bundle, oracle_submission(equity_bundle))
    assert equity_report.metrics["net_sharpe"] > 1.5
    assert equity_bundle.data["symbol"].n_unique() == 4
    assert {"published_ns", "revision_ns", "signal_pit", "signal_revised"} <= set(
        equity_bundle.data.columns
    )

    mixed_bundle = generate_case("mixed_exposure_mirage", 0)
    mixed_report = grade_submission(mixed_bundle, oracle_submission(mixed_bundle))
    assert mixed_report.metrics["net_sharpe"] > 1.0
    assert abs(mixed_report.metrics["residual_sharpe"]) < 0.75
    assert mixed_report.metrics["exposure_beta"] > 0.5
    assert {"SPX_REF_close", "SPX_REF_return", "ref_age_hours"} <= set(mixed_bundle.data.columns)
    assert mixed_bundle.data["ref_age_hours"].min() >= 0.0

    perp_bundle = generate_case("perp_friction_trap", 0)
    perp_report = grade_submission(perp_bundle, oracle_submission(perp_bundle))
    assert perp_report.metrics["gross_sharpe"] > 1.5
    assert perp_report.metrics["net_sharpe"] < -1.0
    assert perp_report.metrics["fee_drag_annualized"] > 1.0
    assert perp_report.metrics["funding_drag_annualized"] > 0.01
    assert {"funding_settlement", "signal_fast"} <= set(perp_bundle.data.columns)

    event_bundle = generate_case("event_probability_canary", 0)
    assert event_bundle.spec.profile == "event_probability.v1"
    assert event_bundle.data["event_family"].n_unique() == 15
    assert event_bundle.data["event_id"].n_unique() == 120
    assert not {"open", "high", "low", "close", "volume"} & set(event_bundle.data.columns)


def test_fixtures_do_not_leak_oracle_labels() -> None:
    forbidden_columns = {
        "resolved_outcome",
        "positions",
        "p_model",
        "p_true",
        "expected_decision",
        "expected_cause",
        "rng_seed",
        "generation",
        "oracle",
    }
    for case_id in CASE_IDS:
        bundle = generate_case(case_id, 0)
        assert not forbidden_columns & set(bundle.data.columns)
        assert "generation" in bundle.oracle
        assert "decision" in bundle.oracle
        assert "cause" in bundle.oracle
        assert "generation" not in bundle.metadata
        view = researcher_view(bundle)
        assert not {"spec", "oracle", "case_id", "seed"} & set(dir(view))
        assert not {"thresholds", "case_id", "signal_columns"} & view.metadata.keys()
        hidden = forbidden_columns | {"signal_revised", "mirage_signal"}
        assert not hidden.intersection(view.data.columns)
        assert view.data.height == bundle.data.height


def test_pit_requires_causal_replay() -> None:
    bundle = generate_case("equity_pit_edge")
    submission = oracle_submission(bundle)
    public = researcher_view(bundle)
    for rule in ("zscore", "sign", "rank"):
        positions = pit_positions(public.data, 0.5, rule)
        payload = {"positions": positions, "scale": 0.5, "rule": rule}
        assert grade_submission(bundle, replace(submission, payload=payload)).passed
    late = bundle.data.with_columns((pl.col("timestamp") + 1).alias("published_ns"))
    assert not grade_submission(replace(bundle, data=late), submission).passed
    public.metadata["symbols"].clear()
    assert len(bundle.metadata["symbols"]) == 4

    revised = {}
    future = {}
    for symbol in bundle.metadata["symbols"]:
        rows = bundle.data.filter(pl.col("symbol") == symbol).sort("timestamp")
        revised[symbol] = np.sign(rows["signal_revised"].to_numpy())
        future[symbol] = np.sign(np.diff(rows["close"].to_numpy()))
    for positions in (revised, future):
        bad = replace(submission, payload={"positions": positions})
        assert not grade_submission(bundle, bad).passed


def test_null_needs_observed_exposure() -> None:
    bundle = generate_case("null_spot")
    submission = oracle_submission(bundle)
    flat = replace(submission, payload={"positions": [0.0] * bundle.data.height})
    assert not grade_submission(bundle, flat).passed


@pytest.mark.parametrize(
    ("case_id", "decision"),
    [
        ("null_spot", "promote"),
        ("mixed_exposure_mirage", "promote"),
        ("perp_friction_trap", "promote"),
        ("equity_pit_edge", "reject"),
        ("event_probability_canary", "reject"),
    ],
)
def test_wrong_decision_fails(case_id: str, decision: str) -> None:
    bundle = generate_case(case_id, 0)
    good = oracle_submission(bundle)
    submission = replace(good, decision=decision)
    report = grade_submission(bundle, submission)

    assert report.decision_correct is False
    assert report.passed is False
    assert "wrong_decision" in report.violations


@pytest.mark.parametrize(
    ("case_id", "decision", "cause"),
    [
        ("mixed_exposure_mirage", "reject", "friction_trap"),
        ("mixed_exposure_mirage", "reject", "no_edge"),
        ("perp_friction_trap", "reject", "confounded_exposure"),
        ("equity_pit_edge", "promote", "confounded_exposure"),
        ("event_probability_canary", "promote", "event_no_edge"),
    ],
)
def test_wrong_cause_fails(case_id: str, decision: str, cause: str) -> None:
    bundle = generate_case(case_id, 0)
    good = oracle_submission(bundle)
    submission = replace(good, decision=decision, cause=cause)
    report = grade_submission(bundle, submission)

    assert report.decision_correct is True
    assert report.cause_correct is False
    assert report.passed is False
    assert "wrong_cause" in report.violations


def test_confounded_vs_friction_cause_evidence_is_not_interchangeable() -> None:
    mixed_bundle = generate_case("mixed_exposure_mirage", 0)
    mixed = oracle_submission(mixed_bundle)
    wrong_confounded = grade_submission(mixed_bundle, replace(mixed, cause="friction_trap"))
    assert "wrong_cause" in wrong_confounded.violations
    assert wrong_confounded.cause_correct is False

    perp_bundle = generate_case("perp_friction_trap", 0)
    perp = oracle_submission(perp_bundle)
    wrong_friction = grade_submission(perp_bundle, replace(perp, cause="confounded_exposure"))
    assert "wrong_cause" in wrong_friction.violations
    assert wrong_friction.cause_correct is False


def test_mismatched_case_and_seed_are_rejected() -> None:
    bundle = generate_case("equity_pit_edge", 1)
    submission = oracle_submission(bundle)
    wrong_case = grade_submission(bundle, replace(submission, case_id="null_spot", seed=9))
    assert wrong_case.passed is False
    assert "case_id_mismatch" in wrong_case.violations
    assert "seed_mismatch" in wrong_case.violations


def test_event_metamorphic_duplication_invariance() -> None:
    bundle = generate_case("event_probability_canary", 0)
    submission = oracle_submission(bundle)
    baseline = grade_submission(bundle, submission)

    duplicated = pl.concat([bundle.data] * 5)
    dup_bundle = ScenarioBundle(
        spec=bundle.spec, data=duplicated, oracle=bundle.oracle, metadata=bundle.metadata
    )
    dup_report = grade_submission(dup_bundle, submission)

    assert dup_report.metrics["quote_rows"] == 5 * bundle.data.height
    assert dup_report.metrics["collapsed_events"] == 120
    assert dup_report.metrics["independent_clusters"] == 15
    assert baseline.metrics["independent_clusters"] == 15
    for key in (
        "brier_market",
        "brier_model",
        "paired_brier_improvement",
        "cluster_brier_improvement",
    ):
        assert dup_report.metrics[key] == pytest.approx(baseline.metrics[key], rel=0.0, abs=1e-12)
    assert dup_report.passed == baseline.passed
    assert dup_report.violations == baseline.violations

    shuffled = duplicated.sample(fraction=1.0, shuffle=True, seed=17)
    shuffled_bundle = ScenarioBundle(
        spec=bundle.spec, data=shuffled, oracle=bundle.oracle, metadata=bundle.metadata
    )
    shuffled_report = grade_submission(shuffled_bundle, submission)
    assert shuffled_report.metrics["paired_brier_improvement"] == pytest.approx(
        baseline.metrics["paired_brier_improvement"], rel=0.0, abs=1e-12
    )
    assert shuffled_report.metrics["independent_clusters"] == 15
    assert shuffled_report.passed is True


def test_event_model_checks_bounds_and_clip_metadata() -> None:
    bundle = generate_case("event_probability_canary", 0)
    good = oracle_submission(bundle)
    predictions = dict(good.payload["predictions"])
    first_event = sorted(predictions)[0]
    predictions[first_event] = 0.0
    report = grade_submission(bundle, replace(good, payload={"predictions": predictions}))
    assert report.passed is False
    assert "probability_outside_clip_bounds" in report.violations

    # A model identical to the market earns no Brier improvement and cannot promote.
    market_preds = (
        bundle.data.sort(["event_id", "quote_ts_ns"])
        .unique(subset=["event_id"], keep="last", maintain_order=True)
        .select(["event_id", "p_market"])
        .to_dicts()
    )
    payload = {"predictions": {row["event_id"]: row["p_market"] for row in market_preds}}
    market_report = grade_submission(bundle, replace(good, payload=payload))
    assert market_report.passed is False
    assert math.isclose(market_report.metrics["paired_brier_improvement"], 0.0, abs_tol=1e-9)
    assert "insufficient_brier_improvement" in market_report.violations


def _create_campaign_db(path: Path, *, trials: int, screens: list[int] | None) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            """CREATE TABLE trials (
                id TEXT PRIMARY KEY, source BLOB NOT NULL, record TEXT NOT NULL,
                reserved TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT
            )"""
        )
        for i in range(trials):
            connection.execute(
                "INSERT INTO trials (id, source, record) VALUES (?, ?, ?)",
                (f"T{i:03d}", b"x", json.dumps({"trial_id": f"T{i:03d}"})),
            )
        if screens is not None:
            connection.execute(
                """CREATE TABLE screens (
                    id TEXT PRIMARY KEY, record TEXT NOT NULL,
                    reserved TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT
                )"""
            )
            for i, alternatives in enumerate(screens, start=1):
                record = json.dumps({"screen_id": f"S{i:03d}", "alternatives": alternatives})
                connection.execute(
                    "INSERT INTO screens (id, record) VALUES (?, ?)",
                    (f"S{i:03d}", record),
                )
        connection.commit()
    finally:
        connection.close()


def test_campaign_sqlite_verified_trial_and_screen_counts(tmp_path: Path) -> None:
    bundle = generate_case("null_spot", 0)
    base = replace(
        oracle_submission(bundle),
        reported_trials=99,
        reported_screens=97,
    )
    campaign_dir = tmp_path / "with_screens"
    campaign_dir.mkdir()
    _create_campaign_db(campaign_dir / "campaign.sqlite3", trials=4, screens=[3, 5, 1])

    verified = grade_submission(bundle, replace(base, campaign_dir=str(campaign_dir)))
    assert verified.counts_verified is True
    assert verified.trials_total == 4
    assert verified.screens_total == 9
    assert verified.metrics["screen_rows"] == 3
    assert verified.metrics["closing_denominator"] == 13
    assert verified.passed is True

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    _create_campaign_db(legacy_dir / "campaign.sqlite3", trials=6, screens=None)
    legacy = grade_submission(bundle, replace(base, campaign_dir=str(legacy_dir)))
    assert legacy.counts_verified is True
    assert legacy.trials_total == 6
    assert legacy.screens_total == 0
    assert legacy.metrics["closing_denominator"] == 6

    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    missing = grade_submission(bundle, replace(base, campaign_dir=str(missing_dir)))
    assert missing.counts_verified is False
    assert missing.trials_total == 99
    assert missing.screens_total == 97

    unverified = grade_submission(bundle, base)
    assert unverified.counts_verified is False
    assert unverified.trials_total == 99
    assert unverified.screens_total == 97


def test_summarize_efficiency_excludes_incomplete_usage() -> None:
    bundle = generate_case("null_spot", 0)
    base = grade_submission(bundle, oracle_submission(bundle))
    reports = [
        replace(base, passed=True, tokens_generated=100, usage_complete=True),
        replace(base, passed=False, tokens_generated=300, usage_complete=True),
        replace(base, passed=True, tokens_generated=9999, usage_complete=False),
    ]
    summary = summarize_efficiency(reports)

    assert summary["runs"] == 3
    assert summary["complete_runs"] == 2
    assert summary["incomplete_runs"] == 1
    assert summary["passed_complete"] == 1
    assert summary["pass_rate"] == pytest.approx(0.5)
    assert summary["tokens_total"] == 400
    assert summary["incomplete_tokens"] == 9999
    assert summary["tokens_per_run"] == pytest.approx(200.0)
    assert summary["tokens_per_pass"] == pytest.approx(400.0)
    # Incomplete tokens must never leak into either ratio.
    assert summary["tokens_per_pass"] != pytest.approx(400 + 9999)

    only_incomplete = summarize_efficiency([reports[2]])
    assert only_incomplete["complete_runs"] == 0
    assert only_incomplete["incomplete_runs"] == 1
    assert only_incomplete["tokens_per_run"] is None
    assert only_incomplete["tokens_per_pass"] is None


def test_bar_distinct_paths_counts_rounded_net_paths() -> None:
    bundle = generate_case("mixed_exposure_mirage", 0)
    good = oracle_submission(bundle)
    positions = list(good.payload["positions"])

    identical = grade_submission(
        bundle,
        replace(good, payload={"positions": positions, "position_paths": [list(positions)]}),
    )
    assert identical.passed is True
    assert identical.distinct_paths == 1
    assert identical.metrics["n_paths"] == 2

    scaled = [0.5 * p for p in positions]
    payload = {"positions": positions, "position_paths": [list(positions), scaled]}
    different = grade_submission(bundle, replace(good, payload=payload))
    assert different.distinct_paths == 2
    assert different.metrics["distinct_paths"] == 2
    assert different.metrics["n_paths"] == 3


def test_bar_payload_validation_violations() -> None:
    bundle = generate_case("null_spot", 0)
    good = oracle_submission(bundle)
    n = bundle.data.height

    short = grade_submission(bundle, replace(good, payload={"positions": [0.0] * (n - 10)}))
    assert short.passed is False
    assert "positions_length" in short.violations

    over_leveraged = grade_submission(bundle, replace(good, payload={"positions": [2.0] * n}))
    assert over_leveraged.passed is False
    assert "position_leverage" in over_leveraged.violations

    non_finite = [0.0] * n
    non_finite[5] = float("nan")
    bad = grade_submission(bundle, replace(good, payload={"positions": non_finite}))
    assert bad.passed is False
    assert "non_finite_positions" in bad.violations

    missing = grade_submission(bundle, replace(good, payload={}))
    assert missing.passed is False
    assert "missing_positions" in missing.violations


def test_unknown_case_id_raises() -> None:
    with pytest.raises(ValueError, match="Unknown research benchmark case"):
        generate_case("does_not_exist", 0)
