"""Exercise the universal v2 research protocol: contract, controls, screens, brief, fixture."""

from __future__ import annotations

import hashlib
import json
import runpy
import shutil
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/naughty"
TEMPLATE = SKILL / "assets/research"
REGISTRY_SCRIPT = SKILL / "scripts/research_registry.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_campaign_dir(
    tmp_path: Path,
    *,
    name: str = "camp",
    budget: int = 5,
    screen_budget: int = 6,
    research: dict | None = None,
    drop_research: bool = False,
    venue: str | None = "BINANCE_SPOT",
    mechanism: str | None = None,
) -> Path:
    camp = tmp_path / name
    shutil.copytree(TEMPLATE, camp)
    snapshot = camp / "development.parquet"
    runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]().write_parquet(
        snapshot
    )
    manifest_path = camp / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"] = _sha256(snapshot)
    manifest["settle_funding"] = False
    if venue is None:
        manifest.pop("venue", None)
    else:
        manifest["venue"] = venue
    if mechanism is not None:
        manifest["mechanism"] = mechanism
    if drop_research:
        manifest.pop("research", None)
    elif research is not None:
        manifest["research"] = research
    else:
        manifest["research"]["screen_budget"] = screen_budget
    manifest_path.write_text(json.dumps(manifest))

    gates_path = camp / "gates.json"
    gates = json.loads(gates_path.read_text())
    gates["budget"] = budget
    gates_path.write_text(json.dumps(gates))
    return camp


def _cli(camp: Path, *args: str, failure: str = "") -> dict | str:
    proc = subprocess.run(
        [sys.executable, "campaign.py", *args],
        cwd=camp,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if failure:
        assert proc.returncode != 0, f"Expected failure {failure!r}, got stdout={proc.stdout!r}"
        assert failure in proc.stderr, f"Expected {failure!r} in stderr={proc.stderr!r}"
        return proc.stderr
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    out = proc.stdout.strip()
    if out.startswith(("{", "[")):
        return json.loads(out)
    return out


def _write_strategy(path: Path, threshold: float = 0.0, short: bool = False) -> Path:
    if short:
        body = (
            "import naughty as nt\n"
            f"strategy = nt.Strategy('s').short(enter=nt.close > {threshold}).size(qty=1)\n"
        )
    else:
        body = (
            "import naughty as nt\n"
            f"strategy = nt.Strategy('s').long(enter=nt.close > {threshold}).size(qty=1)\n"
        )
    path.write_text(body)
    return path


def test_research_contract_validation_and_legacy_defaults(tmp_path: Path) -> None:
    profile_mod = runpy.run_path(str(TEMPLATE / "research_profile.py"))
    resolve = profile_mod["resolve_research_contract"]

    legacy = resolve({"venue": "BINANCE_SPOT"})
    assert legacy["version"] == 1
    assert legacy["profile"] == "bar_returns.v1"

    # Legacy manifest without "research" block initializes cleanly.
    legacy_camp = _make_campaign_dir(tmp_path, name="legacy", drop_research=True)
    _write_strategy(legacy_camp / "base.py")
    status = _cli(legacy_camp, "init", "base.py")
    assert isinstance(status, dict) and status["decision"] == "baseline"

    # v2 manifest with unsupported profile fails init.
    bad_profile_camp = _make_campaign_dir(
        tmp_path,
        name="bad_profile",
        research={
            "version": 2,
            "profile": "unknown_profile.v9",
            "claim": "net_performance",
            "observation_unit": "event",
            "independence_unit": "event_family",
            "benchmark": "T000",
            "screen_budget": 10,
        },
    )
    _write_strategy(bad_profile_camp / "base.py")
    _cli(bad_profile_camp, "init", "base.py", failure="Unsupported research profile")

    # v2 bar_returns.v1 manifest with missing venue fails init.
    no_venue_camp = _make_campaign_dir(tmp_path, name="no_venue", venue=None)
    _write_strategy(no_venue_camp / "base.py")
    _cli(no_venue_camp, "init", "base.py", failure="explicit non-empty venue")

    # Valid v2 manifest freezes research_profile.py.
    v2_camp = _make_campaign_dir(tmp_path, name="v2_valid")
    _write_strategy(v2_camp / "base.py")
    _cli(v2_camp, "init", "base.py")
    with sqlite3.connect(v2_camp / "campaign.sqlite3") as db:
        frozen = json.loads(db.execute("SELECT config FROM protocol").fetchone()[0])
    assert "research_profile.py" in frozen
    assert frozen["research_profile.py"] == _sha256(v2_camp / "research_profile.py")


def test_trial_metadata_separate_control_and_per_trial_audit(tmp_path: Path) -> None:
    camp = _make_campaign_dir(tmp_path, name="controls")
    base = _write_strategy(camp / "base.py", threshold=0.0)
    cand1 = _write_strategy(camp / "cand1.py", threshold=0.0, short=True)
    cand2 = _write_strategy(camp / "cand2.py", threshold=1.0)

    _cli(camp, "init", base.name)
    _cli(
        camp,
        "run",
        cand1.name,
        "short baseline test",
        "--parent",
        "T000",
        "--mechanism",
        "mech_alpha",
        "--kind",
        "discovery",
        "--control-ref",
        "T000",
        "--control-rival",
        "passive_long_exposure",
        "--control-metric",
        "cagr",
        "--control-direction",
        "maximize",
    )
    # T002 has parent T001, but explicit control_ref T000 and an unattainable min effect.
    _cli(
        camp,
        "run",
        cand2.name,
        "refined threshold test",
        "--parent",
        "T001",
        "--mechanism",
        "mech_beta",
        "--kind",
        "refinement",
        "--control-ref",
        "T000",
        "--control-rival",
        "zero_threshold_rule",
        "--control-metric",
        "cagr",
        "--control-direction",
        "maximize",
        "--control-min-effect",
        "5.0",
    )

    with sqlite3.connect(camp / "campaign.sqlite3") as db:
        records = [json.loads(r[0]) for r in db.execute("SELECT record FROM trials ORDER BY rowid")]

    t001, t002 = records[1], records[2]
    assert t001["mechanism_id"] == "mech_alpha"
    assert t001["kind"] == "discovery"
    assert t001["control"]["rival"] == "passive_long_exposure"
    assert t001["evidence_summary"]["profile"] == "bar_returns.v1"
    assert any(c["id"] == "control" for c in t001["evidence_summary"]["checks"])

    assert t002["parent_id"] == "T001"
    assert t002["control"]["ref"] == "T000"
    assert t002["control"]["minimum_effect"] == 5.0
    falsification = json.loads(t002["gates"])["falsification"]
    assert falsification["control"] == "T000"
    assert falsification["minimum_effect"] == 5.0
    assert falsification["outcome"] == "falsified"

    # integrity.audit uses per-trial mechanism_id without campaign-level manifest.mechanism.
    template_str = str(TEMPLATE)
    sys.path.insert(0, template_str)
    try:
        integrity_mod = runpy.run_path(str(TEMPLATE / "integrity.py"))
        compare_mod = runpy.run_path(str(TEMPLATE / "compare.py"))
        manifest = json.loads((camp / "manifest.json").read_text())
        policy = json.loads((camp / "gates.json").read_text())
        assert "mechanism" not in manifest
        fake_holdout = [{**t002, "trial_id": "T002"}]
        audit = integrity_mod["audit"](
            records,
            fake_holdout,
            manifest,
            policy,
            lambda p: compare_mod["load_trial"](camp / p),
            compare_mod["meets_limits"],
            None,
            [],
        )
    finally:
        sys.path.remove(template_str)
    assert audit["questions"]["rationale"]["mechanism"] == "mech_beta"
    assert audit["questions"]["control"]["control_spec"]["ref"] == "T000"


def test_screens_immutability_budget_and_closing_denominator(tmp_path: Path) -> None:
    camp = _make_campaign_dir(tmp_path, name="screens_camp", screen_budget=6)
    base = _write_strategy(camp / "base.py", threshold=0.0)
    cand = _write_strategy(camp / "cand.py", threshold=0.0, short=True)
    _cli(camp, "init", base.name)
    _cli(camp, "run", cand.name, "candidate 1", "--mechanism", "m1", "--kind", "discovery")

    spec = camp / "screen_spec.json"
    spec.write_text(json.dumps({"horizons": [1, 4, 8, 24]}))
    reserved = _cli(
        camp,
        "screen",
        "reserve",
        "m1",
        "forecast",
        spec.name,
        "--alternatives",
        "4",
        "--hypothesis",
        "multi-horizon forecast screen",
    )
    assert isinstance(reserved, dict)
    assert reserved["screen_id"] == "S001"
    assert reserved["alternatives"] == 4
    assert reserved["status"] == "pending"

    # Exceeding screen_budget (4 + 3 > 6) must fail.
    _cli(
        camp,
        "screen",
        "reserve",
        "m1",
        "forecast",
        spec.name,
        "--alternatives",
        "3",
        failure="Screen budget exceeded",
    )

    summary_file = camp / "screen_summary.json"
    summary_file.write_text(json.dumps({"best_ic": 0.01}))
    finished = _cli(
        camp,
        "screen",
        "finish",
        "S001",
        "--status",
        "rejected",
        "--summary",
        summary_file.name,
        "--note",
        "below friction hurdle",
    )
    assert isinstance(finished, dict)
    assert finished["status"] == "rejected"
    assert finished["artifacts"]["summary"] == _sha256(summary_file)

    screens_info = _cli(camp, "screens")
    assert isinstance(screens_info, dict)
    assert screens_info["used_alternatives"] == 4
    assert screens_info["remaining_alternatives"] == 2
    assert screens_info["pending"] == []

    # SQLite triggers must forbid DELETE and post-finish UPDATE.
    with sqlite3.connect(camp / "campaign.sqlite3") as db:
        with pytest.raises(sqlite3.IntegrityError, match="Immutable campaign history"):
            db.execute("DELETE FROM screens WHERE id='S001'")
        with pytest.raises(sqlite3.IntegrityError, match="Immutable campaign history"):
            db.execute("UPDATE screens SET record='{}' WHERE id='S001'")

    # Recheck folds journaled screen alternatives (4) + external extra-trials (2) = 6.
    recheck = _cli(camp, "recheck", "T001", "--extra-trials", "2")
    assert isinstance(recheck, dict)
    with sqlite3.connect(camp / "campaign.sqlite3") as db:
        closing = [row[0] for row in db.execute("SELECT extra FROM closing_counts")]
    assert closing == [6]

    # Decreasing external count (4 + 1 = 5 < 6) must be rejected.
    _cli(camp, "recheck", "T001", "--extra-trials", "1", failure="cannot decrease")


def test_brief_blind_discovery_routing_and_collision(tmp_path: Path) -> None:
    camp = _make_campaign_dir(tmp_path, name="briefs_camp", mechanism="secret_campaign_mech")
    base = _write_strategy(camp / "base.py", threshold=0.0)
    cand1 = _write_strategy(camp / "cand1.py", threshold=0.0)  # duplicate of T000
    cand2 = _write_strategy(camp / "cand2.py", threshold=0.5)  # parameter-only AST change vs T001
    _cli(camp, "init", base.name)
    _cli(
        camp,
        "run",
        cand1.name,
        "unique_secret_hypothesis_token_xyz",
        "--parent",
        "T000",
        "--mechanism",
        "funding_carry_secret",
        "--kind",
        "discovery",
    )
    _cli(
        camp,
        "run",
        cand2.name,
        "adjust threshold parameter",
        "--parent",
        "T001",
        "--mechanism",
        "funding_carry_secret",
        "--kind",
        "refinement",
    )

    # Blind discovery brief must NOT leak prior hypotheses, mechanisms, or verdicts.
    disc_json = _cli(camp, "brief", "--role", "discovery", "--format", "json")
    disc_md = _cli(camp, "brief", "--role", "discovery", "--format", "md")
    assert isinstance(disc_json, dict)
    assert isinstance(disc_md, str)
    raw_json = json.dumps(disc_json)
    assert "unique_secret_hypothesis_token_xyz" not in raw_json
    assert "funding_carry_secret" not in raw_json
    assert "secret_campaign_mech" not in raw_json
    assert "unique_secret_hypothesis_token_xyz" not in disc_md
    assert disc_json["snapshot"]["trial_count"] == 3
    assert len(disc_json["snapshot"]["state_sha256"]) == 64

    ref_brief = _cli(camp, "brief", "--role", "refinement", "--trial", "T002")
    assert isinstance(ref_brief, dict)
    assert [node["trial_id"] for node in ref_brief["lineage"]] == ["T000", "T001", "T002"]
    assert ref_brief["evidence_summary"]["profile"] == "bar_returns.v1"

    fals_brief = _cli(camp, "brief", "--role", "falsification", "--trial", "T002")
    assert isinstance(fals_brief, dict)
    assert fals_brief["mechanism_id"] == "funding_carry_secret"

    rev_brief = _cli(camp, "brief", "--role", "review")
    assert isinstance(rev_brief, dict)
    flag_names = {item["flag"] for item in rev_brief["routing_flags"]}
    assert "possible_duplicate" in flag_names
    assert "parameter_only" in flag_names
    assert "funding_carry_secret" in rev_brief["mechanisms"]

    # Collision check: unrelated mechanism -> no collision; matched -> targeted feedback.
    no_hit = _cli(
        camp,
        "collision",
        "--mechanism",
        "completely_unrelated_mechanism",
        "--hypothesis",
        "unrelated quarterly rebalance",
    )
    assert isinstance(no_hit, dict) and no_hit["collision"] is False

    hit = _cli(camp, "collision", "--mechanism", "funding_carry_secret")
    assert isinstance(hit, dict) and hit["collision"] is True
    assert "funding_carry_secret" in hit["targeted_feedback"]
    assert any(m["trial_id"] == "T001" for m in hit["matches"])


def test_fixture_staging_zero_leakage_pit_clocks_and_tamper_check(tmp_path: Path) -> None:
    camp = _make_campaign_dir(tmp_path, name="fixture_camp", mechanism="hidden_mech")
    base = _write_strategy(camp / "base.py")
    _cli(camp, "init", base.name)

    stage_dir = camp / "worker_stage"
    result = _cli(camp, "fixture", stage_dir.name, "--role", "discovery", "--rows", "32")
    assert isinstance(result, dict)

    staged_files = {p.name for p in stage_dir.iterdir()}
    expected_files = {
        "brief.json",
        "brief.md",
        "gates.json",
        "program.md",
        "fixture.parquet",
        "manifest.fixture.json",
        "fixture_manifest.json",
    }
    assert staged_files == expected_files
    assert "campaign.sqlite3" not in staged_files
    assert "development.parquet" not in staged_files

    manifest_fixture = json.loads((stage_dir / "manifest.fixture.json").read_text())
    real_manifest = json.loads((camp / "manifest.json").read_text())
    assert manifest_fixture["development"] == "fixture.parquet"
    assert manifest_fixture["sha256"] != real_manifest["sha256"]
    assert "mechanism" not in manifest_fixture

    fixture_manifest = json.loads((stage_dir / "fixture_manifest.json").read_text())
    for name, expected_sha in fixture_manifest["files"].items():
        assert _sha256(stage_dir / name) == expected_sha

    real_df = pl.read_parquet(camp / "development.parquet")
    fix_df = pl.read_parquet(stage_dir / "fixture.parquet")
    assert fix_df.schema == real_df.schema
    assert len(fix_df) == 32
    assert not np.allclose(fix_df["close"].to_numpy(), real_df["close"].to_numpy()[:32])

    # Multi-symbol PIT + sparse funding fixture synthesis preserves causal clock ordering.
    profile_mod = runpy.run_path(str(TEMPLATE / "research_profile.py"))
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        {
            "timestamp": start + timedelta(hours=i),
            "ts_init": start + timedelta(hours=i),
            "symbol": sym,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.5 + i,
            "volume": 500.0,
            "published_ns": int((start + timedelta(hours=i)).timestamp() * 1_000_000_000)
            - 60_000_000_000,
            "revision_ns": int((start + timedelta(hours=i)).timestamp() * 1_000_000_000),
            "funding_settlement": 0.0001 if i % 8 == 0 else None,
        }
        for i in range(40)
        for sym in ("AAA", "BBB")
    ]
    pit_dev = tmp_path / "pit_dev.parquet"
    pit_fix = tmp_path / "pit_fix.parquet"
    pl.DataFrame(rows).write_parquet(pit_dev)
    profile_mod["synthesize_fixture"](pit_dev, pit_fix, {"price_precision": 4}, rows=24, seed=7)
    pit_df = pl.read_parquet(pit_fix)
    assert pit_df.schema == pl.read_parquet(pit_dev).schema
    assert len(pit_df) == 48
    ts_ns_arr = pit_df["timestamp"].dt.cast_time_unit("ns").cast(pl.Int64).to_numpy()
    ts_init_arr = pit_df["ts_init"].dt.cast_time_unit("ns").cast(pl.Int64).to_numpy()
    pub_arr = pit_df["published_ns"].to_numpy()
    rev_arr = pit_df["revision_ns"].to_numpy()
    assert np.array_equal(ts_init_arr, ts_ns_arr)
    assert np.all(pub_arr <= rev_arr)
    assert np.all(rev_arr <= ts_ns_arr)
    # Sparse funding_settlement uses null on non-settlement bars.
    assert pit_df["funding_settlement"].null_count() > 0
    assert pit_df["funding_settlement"].drop_nulls().len() == 6  # 3 settlement bars * 2 symbols

    # Tampering with a frozen campaign file must make `fixture` fail integrity verification.
    (camp / "program.md").write_text("# tampered\n")
    _cli(
        camp,
        "fixture",
        "stage_after_tamper",
        "--role",
        "discovery",
        failure="Frozen campaign files changed",
    )


def test_research_registry_v2_screens_non_bar_and_context_upgrade(tmp_path: Path) -> None:
    research_root = tmp_path / "research"
    research_root.mkdir()
    camp = _make_campaign_dir(research_root, name="c1", screen_budget=10)
    base = _write_strategy(camp / "base.py", threshold=0.0)
    cand = _write_strategy(camp / "cand.py", threshold=0.0, short=True)
    _cli(camp, "init", base.name)
    _cli(camp, "run", cand.name, "short test", "--mechanism", "m_carry", "--kind", "discovery")

    spec = camp / "spec.json"
    spec.write_text(json.dumps({"grid": [1, 2, 3]}))
    _cli(camp, "screen", "reserve", "m_carry", "forecast", spec.name, "--alternatives", "3")
    _cli(camp, "screen", "finish", "S001", "--status", "rejected")
    # Recheck records closing_counts = 3 (journaled) + 2 (external) = 5.
    _cli(camp, "recheck", "T001", "--extra-trials", "2")

    # Add a synthetic non-bar campaign (event_probability.v1) with no returns.parquet.
    ev_dir = research_root / "event_c2"
    ev_dir.mkdir()
    ev_dev = ev_dir / "development.parquet"
    ev_dev.write_bytes(b"event-dataset")
    ev_manifest = {
        "development": "development.parquet",
        "sha256": _sha256(ev_dev),
        "score_start": "2026-01-01T00:00:00Z",
        "holdout_start": "2026-02-01T00:00:00Z",
        "mechanism": "election_calibration",
        "research": {
            "version": 2,
            "profile": "event_probability.v1",
            "claim": "forecast_calibration",
            "observation_unit": "event",
            "independence_unit": "event_family",
            "benchmark": "T000",
            "screen_budget": 10,
        },
    }
    ev_gates = {"prior_trials_including_baseline": 1, "budget": 5}
    (ev_dir / "manifest.json").write_text(json.dumps(ev_manifest))
    (ev_dir / "gates.json").write_text(json.dumps(ev_gates))
    ev_protocol = {
        "engine": "test",
        "manifest.json": _sha256(ev_dir / "manifest.json"),
        "gates.json": _sha256(ev_dir / "gates.json"),
    }
    with sqlite3.connect(ev_dir / "campaign.sqlite3") as db:
        db.execute("CREATE TABLE protocol (config TEXT NOT NULL)")
        db.execute("INSERT INTO protocol VALUES (?)", (json.dumps(ev_protocol),))
        db.execute(
            "CREATE TABLE trials (id TEXT PRIMARY KEY, source BLOB NOT NULL, record TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE holdout (trial_id TEXT PRIMARY KEY, holdout_sha256 TEXT NOT NULL, "
            "record TEXT NOT NULL)"
        )
        db.execute("CREATE TABLE closing_counts (extra INTEGER NOT NULL)")
        db.execute(
            "CREATE TABLE screens (id TEXT PRIMARY KEY, record TEXT NOT NULL, "
            "reserved TEXT, finished TEXT)"
        )
        t0 = {
            "trial_id": "T000",
            "parent_id": "",
            "hypothesis": "market probability baseline",
            "revision": "rev0",
            "decision": "baseline",
            "mechanism_id": "election_calibration",
            "kind": "baseline",
            "artifacts": {},
        }
        db.execute("INSERT INTO trials VALUES ('T000', ?, ?)", (b"", json.dumps(t0)))
        s1 = {
            "screen_id": "S001",
            "mechanism_id": "election_calibration",
            "alternatives": 2,
            "status": "completed",
        }
        db.execute(
            "INSERT INTO screens VALUES ('S001', ?, '2026-01-01', '2026-01-01')",
            (json.dumps(s1),),
        )

    # Pre-seed an older legacy registry.sqlite3 to verify in-place upgrade preserves rows.
    reg_db = research_root / "registry.sqlite3"
    with sqlite3.connect(reg_db) as db:
        db.executescript("""
            CREATE TABLE exhausted(mechanism TEXT PRIMARY KEY);
            INSERT INTO exhausted VALUES ('legacy_exhausted');
        """)

    reg_mod = runpy.run_path(str(REGISTRY_SCRIPT))
    refresh = reg_mod["refresh"]

    # Default context refresh keeps backward-compatible exhausted format and avoids double-counting.
    summary_default = refresh(research_root)
    assert summary_default["exhausted"] == [{"mechanism": "legacy_exhausted"}]
    # c1: max(extra=5, screens=3)=5; event_c2: max(extra=0, screens=2)=2 -> total 7 (not 10).
    assert summary_default["declared_extra_trials"] == 7
    assert summary_default["journaled_screen_alternatives"] == 5
    profiles = {c["name"]: c["profile"] for c in summary_default["campaigns"]}
    assert profiles == {"c1": "bar_returns.v1", "event_c2": "event_probability.v1"}

    # Non-default context works via both Python API and CLI without TypeError.
    summary_ctx = refresh(research_root, exhausted=["m_carry"], context="equities_us")
    assert summary_ctx["exhausted"] == [{"mechanism": "m_carry", "context": "equities_us"}]
    assert {"mechanism": "legacy_exhausted", "context": "default"} in summary_ctx[
        "exhausted_by_context"
    ]
    assert {"mechanism": "m_carry", "context": "equities_us"} in summary_ctx["exhausted_by_context"]

    proc = subprocess.run(
        [
            sys.executable,
            str(REGISTRY_SCRIPT),
            str(research_root),
            "--exhausted",
            "event_stale",
            "--context",
            "prediction_markets",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_report = json.loads(proc.stdout)
    assert cli_report["exhausted"] == [
        {"mechanism": "event_stale", "context": "prediction_markets"}
    ]
