"""Exercise the copied campaign scripts in fresh interpreters."""

import csv
import hashlib
import inspect
import json
import runpy
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import naughty as nt

SKILL = Path(__file__).resolve().parents[1] / ".agents/skills/naughty"
TEMPLATE = SKILL / "assets/research"


def test_journal_recovery(tmp_path: Path) -> None:
    shutil.copytree(TEMPLATE, tmp_path, dirs_exist_ok=True)
    snapshot = tmp_path / "development.parquet"
    runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]().write_parquet(
        snapshot
    )
    path = tmp_path / "manifest.json"
    config = json.loads(path.read_text())
    config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    config["settle_funding"] = False
    path.write_text(json.dumps(config))
    policy = tmp_path / "gates.json"
    policy.write_text(json.dumps(dict(json.loads(policy.read_text()), budget=5)))
    candidate = tmp_path / "strategy.py"
    candidate.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('hold').long(enter=nt.close>0).size(qty=1)\n"
    )

    def cli(*args: str, failure: str = "", crash: str = "", drift: bool = False) -> dict:
        command = [sys.executable, "campaign.py"]
        if drift:
            hook = "import campaign; campaign.nt.__version__='changed'; campaign.main()"
            command = [sys.executable, "-c", hook]
        if crash:
            # Kill the interpreter at a deterministic boundary without running cleanup.
            hook = "import os,campaign; "
            if crash == "mismatch":
                hook += "ev=campaign.evaluate; "
                hook += "campaign.evaluate=lambda *a:(setattr(campaign.nt,'__version__','x'),"
                hook += "ev(*a),os._exit(42)); "
            elif crash == "after":
                hook += "ev=campaign.evaluate; "
                hook += "campaign.evaluate=lambda *args:(ev(*args),os._exit(42)); "
            else:
                hook += "campaign.evaluate=lambda *args:os._exit(42); "
            command = [sys.executable, "-c", hook + "campaign.main()"]
        proc = subprocess.run(
            [*command, *args], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
        )
        if crash:
            assert proc.returncode == 42, proc.stderr
        elif failure:
            assert proc.returncode and failure in proc.stderr, proc.stderr
        else:
            assert proc.returncode == 0, proc.stderr
            return json.loads(proc.stdout)
        return {}

    for name in ("evidence/T000", "revisions/T000.py"):
        conflict = tmp_path / name
        conflict.parent.mkdir()
        if conflict.suffix:
            conflict.write_text("existing revision")
        else:
            conflict.mkdir()
        cli("init", "strategy.py", failure="Trial path already exists")
        assert not (tmp_path / "campaign.sqlite3").exists()
        conflict.rename(conflict.with_suffix(".backup"))

    assert cli("init", "strategy.py")["remaining"] == 5
    run = ("run", "strategy.py", "replay baseline")
    cli(*run, drift=True, failure="before reserving a trial")
    assert cli("status")["used"] == 0
    cli(*run, crash="after")
    marker = tmp_path / "evidence/T001/result.json"
    (tmp_path / "results.tsv").write_text("partial")
    assert cli("status")["decision"] == "pending"
    cli(*run, failure="pending trial")
    cli("error", "T001", "stop", failure="Recover completed")
    metadata = marker.read_bytes()
    altered = json.loads(metadata)
    altered["diagnostics"]["max_drawdown"] = 0.99
    marker.write_text(json.dumps(altered))
    cli("finish", "T001", failure="Invalid result metadata")
    marker.write_bytes(metadata)
    saved = marker.stat().st_mtime_ns
    report = cli("finish", "T001")
    assert marker.stat().st_mtime_ns == saved
    assert report["comparison"]["decision"] == "reject"
    assert report["duplicate_of"] == {"signals_sha256": "T000", "returns_sha256": "T000"}
    cli("finish", "T001", failure="pending trial ID")
    cli(*run, crash="before")
    assert cli("error", "T002", "interrupted")["remaining"] == 3
    cli(*run, crash="mismatch")
    cli("finish", "T003", failure="does not match reservation")
    invalid = cli("error", "T003", "different runtime")
    assert invalid["decision"] == "invalid" and invalid["remaining"] == 2
    assert (tmp_path / "evidence/T003/result.json").is_file()
    cli(*run, crash="after")
    damaged = tmp_path / "evidence/T004/equity.parquet"
    damaged.write_bytes(b"empty")
    cli("finish", "T004", failure="Invalid evidence files")
    invalid = cli("error", "T004", "corrupt equity")
    assert invalid["decision"] == "invalid" and invalid["remaining"] == 1
    assert damaged.read_bytes() == b"empty"
    assert (damaged.parent / "result.json").is_file()
    cli(*run, "--parent", "T004", failure="failed parent")
    candidate.write_text("raise ValueError('bad strategy')")
    cli(*run, failure="bad strategy")
    assert cli("status")["remaining"] == 0
    cli(*run, failure="Budget exhausted")
    with (tmp_path / "results.tsv").open() as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    assert [r["decision"] for r in records] == [
        "baseline",
        "reject",
        "error",
        "invalid",
        "invalid",
        "error",
    ]
    assert json.loads(records[0]["signal_check"])["status"] == "matched"
    assert records[0]["command"].startswith("uv run python evaluate.py ")
    assert "bad strategy" in records[-1]["error"]
    frozen_manifest = path.read_bytes()
    path.write_text(json.dumps(dict(config, development="never-read.parquet")))
    cli("status", failure="Frozen campaign files changed")
    path.write_bytes(frozen_manifest)
    original = policy.read_bytes()
    policy.write_bytes(original + b" ")
    cli("status", failure="Frozen campaign files changed")
    policy.write_bytes(original)
    marker.write_text("{}")
    cli("status", failure="Evidence changed")


def test_paired_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TEMPLATE))
    module = runpy.run_path(str(TEMPLATE / "compare.py"))
    compare = module["compare"]
    policy: dict = dict(json.loads((TEMPLATE / "gates.json").read_text()), block_bars=[7])
    n = 65
    old = np.random.default_rng(1).normal(0, 0.01, n)
    new = old * 0.6 + 0.01

    def trial(returns: np.ndarray) -> tuple[dict, pl.DataFrame]:
        meta = {
            "manifest": {},
            "evaluator_sha256": "x",
            "naughty": "x",
            "diagnostics": {"max_drawdown": 0.2},
        }
        return meta, pl.DataFrame(
            {"net_return": returns, "ts_event": np.arange(n), "periods_per_year": 8766}
        )

    a, b = trial(old), trial(new)
    report = compare(a, b, policy)
    assert report["decision"] == "review"
    assert report["wins"] == 4
    mismatch = dict(b[0], signal_check={"status": "failed"})
    assert compare(a, (mismatch, b[1]), policy)["decision"] == "inconclusive"
    # Independent direct resampling, including a partial final block.
    starts = np.random.default_rng(42).integers(n, size=(policy["draws"], 10))
    indices = ((starts[:, :, None] + np.arange(7)) % n).reshape(len(starts), -1)[:, :n]

    def score(values: np.ndarray) -> np.ndarray:
        sample = values[indices]
        return sample.mean(axis=1) / sample.std(axis=1, ddof=1) * np.sqrt(8766)

    assert report["lower"]["7"] == pytest.approx(np.quantile(score(new) - score(old), 0.05 / 11))
    # Binary scale extremes must not change point estimates or bootstrap decisions.
    for scale in (1e-200, 1e200):
        scaled = compare(trial(old * scale), trial(new * scale), policy)
        assert scaled["sharpe"] == pytest.approx(report["sharpe"])
        assert scaled["lower"] == pytest.approx(report["lower"])
        assert scaled["cand_lower"] == pytest.approx(report["cand_lower"])
    # Omitting an isolated jump leaves variable returns even if prefix sums cancel.
    jumps = new * 1e-9
    jumps[0] = 1.0
    jump_report = compare(a, trial(jumps), policy)
    assert jump_report["cand_lower"]["7"] == pytest.approx(np.quantile(score(jumps), 0.05 / 11))
    assert jump_report["lower"]["7"] == pytest.approx(
        np.quantile(score(jumps) - score(old), 0.05 / 11)
    )
    assert compare(a, trial(np.zeros(n)), policy)["decision"] == "inconclusive"
    with pytest.raises(ValueError, match="fold starts"):
        compare(a, b, dict(policy, fold_starts=["2024-01-01T00:00:00Z"], min_fold_wins=1))
    with pytest.raises(ValueError, match="Block length"):
        compare(a, b, dict(policy, block_bars=[n]))
    with pytest.raises(ValueError, match="scoring clocks"):
        compare(a, (b[0], b[1].reverse()), policy)
    with pytest.raises(ValueError, match="manifest"):
        compare(a, (dict(b[0], manifest={"fees": 0}), b[1]), policy)

    # Signal replay mismatch must never be masked as a performance rejection.
    bad_losing = (
        dict(a[0], signal_check={"status": "failed"}),
        a[1],
    )
    mismatch_losing = compare(a, bad_losing, policy)
    assert mismatch_losing["decision"] == "inconclusive"
    assert mismatch_losing["reason"] == "Signal replay mismatch"

    # max_drawdown_increase allows prespecified slack without editing compare.py.
    higher_dd = (dict(b[0], diagnostics={"max_drawdown": 0.21}), b[1])
    assert compare(a, higher_dd, policy)["decision"] == "reject"
    assert compare(a, higher_dd, dict(policy, max_drawdown_increase=0.02))["decision"] == "review"
    with pytest.raises(ValueError, match="drawdown tolerance"):
        compare(a, higher_dd, dict(policy, max_drawdown_increase=-0.01))

    # A single flat fold does not stall the comparison when min_fold_wins folds remain active.
    old_flat = old.copy()
    new_flat = new.copy()
    old_flat[:17] = 0.0
    new_flat[:17] = 0.0
    flat_report = compare(trial(old_flat), trial(new_flat), dict(policy, min_fold_wins=3))
    assert flat_report["wins"] == 3
    assert flat_report["decision"] == "review"
    old_two_flat = old_flat.copy()
    new_two_flat = new_flat.copy()
    old_two_flat[17:34] = 0.0
    new_two_flat[17:34] = 0.0
    few_folds = compare(trial(old_two_flat), trial(new_two_flat), dict(policy, min_fold_wins=3))
    assert few_folds["decision"] == "inconclusive"
    assert few_folds["reason"] == "Insufficient active folds"

    # Mismatched holdout_sha256 (or dev vs holdout) must be rejected.
    with pytest.raises(ValueError, match="holdout"):
        compare(
            (dict(a[0], holdout_sha256="aaa"), a[1]),
            (dict(b[0], holdout_sha256="bbb"), b[1]),
            policy,
        )
    with pytest.raises(ValueError, match="holdout"):
        compare(a, (dict(b[0], holdout_sha256="bbb"), b[1]), policy)

    # Selective strategies with all-zero flat stretches score flat draws as 0.0 Sharpe.
    sparse_old = np.zeros(n)
    sparse_new = np.zeros(n)
    sparse_old[5] = 0.01
    sparse_old[20] = -0.005
    sparse_old[40] = 0.004
    sparse_old[55] = -0.002
    sparse_new[5] = 0.02
    sparse_new[20] = 0.001
    sparse_new[40] = 0.015
    sparse_new[55] = 0.002
    sparse_report = compare(
        trial(sparse_old), trial(sparse_new), dict(policy, block_bars=[12], min_fold_wins=1)
    )
    assert sparse_report.get("reason") != "Zero-variance bootstrap draw"
    assert sparse_report["lower"]["12"] is not None

    # A degenerate constant-nonzero series still returns Zero-variance bootstrap draw.
    const_report = compare(trial(old), trial(np.full(n, 0.01)), policy)
    assert const_report["decision"] == "inconclusive"
    assert const_report["reason"] == "Undefined Sharpe"
    near_const = np.full(n, 0.01)
    near_const[0] = 0.011
    deg_report = compare(
        trial(old), trial(near_const), dict(policy, block_bars=[7], min_fold_wins=1)
    )
    assert deg_report["decision"] == "inconclusive"
    assert deg_report["reason"] == "Zero-variance bootstrap draw"

    # Default min_sharpe=0.0 rejects negative-Sharpe improvements unless min_sharpe is None/lower.
    old_neg = old - 0.015
    new_neg = old_neg * 0.6 + 0.004
    neg_report = compare(trial(old_neg), trial(new_neg), policy)
    assert neg_report["sharpe"][1] < 0 and neg_report["sharpe"][1] > neg_report["sharpe"][0] + 0.1
    assert not neg_report["gates"]["floor"] and neg_report["decision"] == "reject"
    assert compare(trial(old_neg), trial(new_neg), dict(policy, min_sharpe=None))["decision"] == (
        "review"
    )
    with pytest.raises(ValueError, match="minimum Sharpe"):
        compare(a, b, dict(policy, min_sharpe=True))
    with pytest.raises(ValueError, match="minimum Sharpe"):
        compare(a, b, dict(policy, min_sharpe=float("nan")))

    # Standalone candidate bounds > min_sharpe apply whenever min_sharpe is active (no cliff at 0).
    noisy_pos = old - old.mean() + 0.0002
    strawman = compare(trial(old_neg), trial(noisy_pos), policy)
    assert strawman["sharpe"][0] < 0 < strawman["sharpe"][1]
    assert strawman["gates"]["floor"] and strawman["gates"]["paired"]
    assert not strawman["gates"]["standalone"]
    assert strawman["decision"] == "inconclusive"
    assert strawman["reason"] == "Standalone uncertainty overlaps min_sharpe"
    weak_pos = old - old.mean() + 0.00005
    correlated_pos = weak_pos + 0.0002
    near_zero = compare(trial(weak_pos), trial(correlated_pos), policy)
    assert 0 < near_zero["sharpe"][0] < near_zero["sharpe"][1]
    assert near_zero["gates"]["floor"] and near_zero["gates"]["paired"]
    assert not near_zero["gates"]["standalone"]
    assert near_zero["decision"] == "inconclusive"
    assert near_zero["reason"] == "Standalone uncertainty overlaps min_sharpe"
    assert compare(trial(weak_pos), trial(correlated_pos), dict(policy, min_sharpe=None))[
        "decision"
    ] == ("review")
    strong_vs_neg = compare(trial(old_neg), b, policy)
    assert strong_vs_neg["gates"]["standalone"] and strong_vs_neg["decision"] == "review"
    assert compare(trial(old_neg), trial(noisy_pos), dict(policy, min_sharpe=None))["decision"] == (
        "review"
    )

    apply_cli_overrides = module["apply_cli_overrides"]
    expanded = apply_cli_overrides(policy, extra_trials=200)
    assert expanded["prior_trials_including_baseline"] == 201
    assert expanded["draws"] * module["tail"](expanded) >= 10
    assert apply_cli_overrides(policy, extra_trials=5, draws=8000)["draws"] == 8000
    with pytest.raises(ValueError, match="extra_trials"):
        apply_cli_overrides(policy, extra_trials=-1)
    with pytest.raises(ValueError, match="extra_trials"):
        apply_cli_overrides(policy, extra_trials=True)

    # min_trades blocks low-sample candidates without editing frozen compare.py.
    b_trades = (dict(b[0], diagnostics={"max_drawdown": 0.2, "trade_count": 5}), b[1])
    assert compare(a, b_trades, dict(policy, min_trades=10))["decision"] == "reject"
    assert compare(a, b_trades, dict(policy, min_trades=5))["decision"] == "review"
    with pytest.raises(ValueError, match="Undefined trade_count"):
        compare(a, b, dict(policy, min_trades=5))
    with pytest.raises(ValueError, match="minimum trade count"):
        compare(a, b, dict(policy, min_trades=-1))


def test_init_preflight_and_inactive_baseline(tmp_path: Path) -> None:
    shutil.copytree(TEMPLATE, tmp_path, dirs_exist_ok=True)
    snapshot = tmp_path / "development.parquet"
    runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]().write_parquet(
        snapshot
    )
    candidate = tmp_path / "strategy.py"
    candidate.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('flat').long(enter=nt.close<0).size(qty=1)\n"
    )

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "campaign.py", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    # Placeholder sha256 fails before creating an empty SQLite journal.
    bad_sha = run_cli("init", "strategy.py")
    assert bad_sha.returncode != 0 and "snapshot changed" in bad_sha.stderr
    assert not (tmp_path / "campaign.sqlite3").exists()

    manifest = tmp_path / "manifest.json"
    config = json.loads(manifest.read_text())
    config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    config["settle_funding"] = False
    manifest.write_text(json.dumps(config))

    # Attached adapter fails full evaluator preflight before creating campaign.sqlite3.
    adapter_cand = tmp_path / "adapter_strategy.py"
    adapter_cand.write_text(
        "import naughty as nt\n"
        "strategy=nt.Strategy('a').use(nt.Binance()).long(enter=nt.close>0).size(qty=1)\n"
    )
    bad_adapter = run_cli("init", "adapter_strategy.py")
    assert bad_adapter.returncode != 0 and "attached adapters" in bad_adapter.stderr
    assert not (tmp_path / "campaign.sqlite3").exists()

    # Bad fold_starts fails before creating campaign.sqlite3 or running T000.
    gates = tmp_path / "gates.json"
    orig_gates = json.loads(gates.read_text())
    gates.write_text(
        json.dumps(dict(orig_gates, fold_starts=["2024-01-01T00:00:00Z"], min_fold_wins=1))
    )
    bad_folds = run_cli("init", "strategy.py")
    assert bad_folds.returncode != 0 and "fold starts" in bad_folds.stderr
    assert not (tmp_path / "campaign.sqlite3").exists()
    gates.write_text(json.dumps(orig_gates))

    # An inactive baseline fails finish and records T000 as invalid (not stuck pending).
    flat = run_cli("init", "strategy.py")
    assert flat.returncode != 0 and "Baseline Sharpe is undefined" in flat.stderr
    status = run_cli("status")
    assert status.returncode == 0, status.stderr
    assert json.loads(status.stdout)["decision"] == "invalid"
    with (tmp_path / "results.tsv").open() as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    assert len(records) == 1 and records[0]["trial_id"] == "T000"
    assert records[0]["decision"] == "invalid"


def test_journal_sealed_holdout(tmp_path: Path) -> None:
    camp = tmp_path / "camp"
    shutil.copytree(TEMPLATE, camp)
    raw = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    trend_px = 50000.0 + 30.0 * np.arange(raw.height) + 40.0 * np.sin(np.arange(raw.height) * 0.5)
    full = raw.with_columns(
        open=trend_px,
        high=trend_px + 10.0,
        low=trend_px - 10.0,
        close=trend_px,
    )
    split_ts = full["timestamp"][240]
    dev_path = camp / "development.parquet"
    ho_path = tmp_path / "sealed_holdout.parquet"
    ho_other = tmp_path / "other_holdout.parquet"
    full.slice(0, 240).write_parquet(dev_path)
    full.write_parquet(ho_path)
    full.with_columns(volume=pl.col("volume") + 1.0).write_parquet(ho_other)

    manifest = camp / "manifest.json"
    config = json.loads(manifest.read_text())
    config["sha256"] = hashlib.sha256(dev_path.read_bytes()).hexdigest()
    config["settle_funding"] = False
    config["holdout_start"] = split_ts.isoformat().replace("+00:00", "Z")
    manifest.write_text(json.dumps(config))

    policy = camp / "gates.json"
    policy.write_text(
        json.dumps(
            dict(
                json.loads(policy.read_text()),
                budget=5,
                min_sharpe_gain=0.0,
                max_drawdown_increase=1.0,
                min_fold_wins=1,
                block_bars=[6],
            )
        )
    )

    base = camp / "base.py"
    base.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('b').short(enter=nt.close>0).size(qty=1)\n"
    )
    win1 = camp / "win1.py"
    win1.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('w1').long(enter=nt.close>0).size(qty=1)\n"
    )
    win2 = camp / "win2.py"
    win2.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('w2').long(enter=nt.close>0).size(qty=2)\n"
    )

    def cli(*args: str, failure: str = "", crash_after: bool = False) -> dict:
        cmd = [sys.executable, "campaign.py"]
        if crash_after:
            hook = (
                "import os,campaign; ev=campaign.evaluate; "
                "campaign.evaluate=lambda *a,**kw:(ev(*a,**kw),os._exit(42)); "
                "campaign.main()"
            )
            cmd = [sys.executable, "-c", hook]
        proc = subprocess.run(
            [*cmd, *args], cwd=camp, capture_output=True, text=True, timeout=60, check=False
        )
        if crash_after:
            assert proc.returncode == 42, proc.stderr
            return {}
        if failure:
            assert proc.returncode != 0 and failure in proc.stderr, proc.stderr
            return {}
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    assert cli("init", "base.py")["holdout"] is None
    assert cli("run", "base.py", "replay")["decision"] == "reject"
    assert cli("run", "win1.py", "flip long")["decision"] == "review"
    assert cli("run", "win2.py", "bigger long")["decision"] == "review"

    # Mid-campaign screens can tighten the close recheck without editing frozen gates.json.
    recheck = subprocess.run(
        [sys.executable, "compare.py", "evidence/T000", "evidence/T002", "--extra-trials", "40"],
        cwd=camp,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    recheck_json = json.loads(recheck.stdout)
    assert recheck_json["tail"] == pytest.approx(0.05 / (1 + 5 + 40))
    assert recheck_json["decision"] == "review"

    # Baseline and rejected trials cannot open the sealed holdout; dev file is rejected too.
    cli("holdout", "T000", str(ho_path), failure="Only a 'review' candidate")
    cli("holdout", "T001", str(ho_path), failure="Only a 'review' candidate")
    cli(
        "holdout",
        "T002",
        str(dev_path),
        "--extra-trials",
        "0",
        failure="matches development snapshot",
    )

    # Exposure survives a failed preflight until a documented decision.
    ho_bad_sym = tmp_path / "bad_sym_holdout.parquet"
    full.with_columns(symbol=pl.lit("ETH")).write_parquet(ho_bad_sym)
    cli(
        "holdout",
        "T002",
        str(ho_bad_sym),
        "--extra-trials",
        "0",
        failure="Unexpected symbol in holdout data",
    )
    assert cli("status")["campaign_state"] == "exposed"
    cli("run", "win1.py", "more research", failure="Campaign exposed")
    cli("holdout", "T002", str(ho_path), "--extra-trials", "0", failure="Campaign exposed")
    notes = camp / "exposure.txt"
    notes.write_text("Fixture schema check only. No returns or results inspected.")
    cli("adjudicate", "1", "resume", str(notes), "--reviewer", "fixture")
    assert cli("status")["campaign_state"] == "development"
    ho_no_warmup = tmp_path / "no_warmup_holdout.parquet"
    full.slice(240).write_parquet(ho_no_warmup)
    cli(
        "holdout",
        "T002",
        str(ho_no_warmup),
        "--extra-trials",
        "0",
        failure="Insufficient warmup before holdout_start",
    )
    assert cli("status")["holdout"] is None

    assert cli("audit")["campaign_state"] == "exposed"
    cli("adjudicate", "2", "resume", str(notes), "--reviewer", "fixture")
    root = camp / "holdout_eval"
    root.touch()
    cli("holdout", "T002", str(ho_path), "--extra-trials", "40", failure="real directory")
    root.unlink()
    root.mkdir()
    (root / "T000").symlink_to("missing")
    cli("holdout", "T002", str(ho_path), "--extra-trials", "40", failure="already exists")
    (root / "T000").unlink()
    assert cli("status")["holdout"] is None

    # Crash after writing holdout evidence preserves evidence and recovers via finish.
    cli("holdout", "T002", str(ho_path), failure="Declare --extra-trials")
    cli("holdout", "T002", str(ho_path), "--extra-trials", "40", crash_after=True)
    cli("error", "T002", "abort", failure="Recover completed")
    recovered = cli("finish", "T002")
    assert recovered["holdout"] is not None and len(recovered["holdout"]) == 1
    assert recovered["holdout"][0]["trial"] == "T002"
    assert recovered["holdout"][0]["decision"] == "evaluated"
    assert recovered["holdout"][0]["final_comparison"] == recheck_json

    # Post-holdout tuning and second-candidate holdout retries are blocked.
    cli("run", "win1.py", "post-holdout", failure="Campaign closed after opening")
    cli("holdout", "T003", str(ho_path), failure="already opened for T002")
    cli("holdout", "T000", str(ho_other), failure="already opened for T002")

    # Baseline T000 may be evaluated once on the exact same holdout file for final reporting.
    with_base = cli("holdout", "T000", str(ho_path))
    assert [h["trial"] for h in with_base["holdout"]] == ["T002", "T000"]
    cli("holdout", "T000", str(ho_path), failure="already opened for T002")

    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    assert check(camp / "holdout_eval/T002", ho_path, "0.01") == (120, 1)
    assert check(camp / "holdout_eval/T000", ho_path, "0.01") == (120, -1)

    # Tampering with recorded holdout evidence is detected by status.
    ho_marker = camp / "holdout_eval/T002/result.json"
    ho_marker.write_text("{}")
    cli("status", failure="Evidence changed")


def test_campaign_and_compare_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # compare.py validation and bootstrap numeric stability.
    monkeypatch.syspath_prepend(str(TEMPLATE))
    cmp_mod = runpy.run_path(str(TEMPLATE / "compare.py"))
    base_policy: dict = dict(json.loads((TEMPLATE / "gates.json").read_text()), block_bars=[7])
    with pytest.raises(ValueError, match="Sharpe margin"):
        cmp_mod["validate"](dict(base_policy, min_sharpe_gain=True))
    with pytest.raises(ValueError, match="fold_starts"):
        cmp_mod["validate"](dict(base_policy, fold_starts="2026-01-01T00:00:00Z"))

    rng = np.random.default_rng(7)
    tiny = rng.normal(1e-156, 1e-155, 65)
    pair_tiny = np.column_stack([tiny, tiny * 0.8 + 5e-156])
    g_lo, c_lo = cmp_mod["bootstrap_bounds"](pair_tiny, 7, 8766.0, base_policy)
    assert g_lo is not None and c_lo is not None
    assert np.isfinite(g_lo) and np.isfinite(c_lo)

    near_const_base = np.full(65, 0.01)
    near_const_base[0] = 0.011
    normal_cand = rng.normal(0.01, 0.005, 65)
    g_deg, c_deg = cmp_mod["bootstrap_bounds"](
        np.column_stack([near_const_base, normal_cand]), 7, 8766.0, base_policy
    )
    assert g_deg is None and c_deg is not None and np.isfinite(c_deg)

    # campaign.py baseline signal_check failure, symlinked cwd, short holdout, pending rev recovery.
    camp = tmp_path / "camp"
    shutil.copytree(TEMPLATE, camp)
    link = tmp_path / "camp_link"
    link.symlink_to(camp)
    raw = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    trend_px = 50000.0 + 30.0 * np.arange(raw.height) + 40.0 * np.sin(np.arange(raw.height) * 0.5)
    full = raw.with_columns(
        open=trend_px, high=trend_px + 10.0, low=trend_px - 10.0, close=trend_px
    )
    dev_path = camp / "development.parquet"
    full.slice(0, 240).write_parquet(dev_path)
    split_iso = full["timestamp"][240].isoformat().replace("+00:00", "Z")
    manifest = camp / "manifest.json"
    cfg = json.loads(manifest.read_text())
    cfg["sha256"] = hashlib.sha256(dev_path.read_bytes()).hexdigest()
    cfg["settle_funding"] = False
    cfg["holdout_start"] = split_iso
    manifest.write_text(json.dumps(cfg))
    gates = camp / "gates.json"
    gates.write_text(
        json.dumps(
            dict(
                json.loads(gates.read_text()),
                budget=3,
                min_sharpe_gain=0.0,
                max_drawdown_increase=1.0,
                min_fold_wins=1,
                block_bars=[6],
            )
        )
    )

    def run_cmd(cwd: Path, *args: str, hook: str = "") -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "campaign.py"]
        if hook:
            cmd = [sys.executable, "-c", hook]
        return subprocess.run(
            [*cmd, *args], cwd=cwd, capture_output=True, text=True, timeout=60, check=False
        )

    # Baseline with failed signal_check is rejected as invalid.
    bad_base = camp / "bad_base.py"
    bad_base.write_text(
        "import naughty as nt\n"
        "strategy = nt.Strategy('bad').long(enter=nt.close > 0)"
        ".size(qty=nt.when(nt.close < 54000, 0.0).otherwise(1.0))\n"
    )
    failed_init = run_cmd(camp, "init", "bad_base.py")
    assert failed_init.returncode != 0 and "Baseline signal replay failed" in failed_init.stderr
    assert json.loads(run_cmd(camp, "status").stdout)["decision"] == "invalid"

    # Fresh camp via symlinked cwd.
    camp2 = tmp_path / "camp2"
    shutil.copytree(TEMPLATE, camp2)
    link2 = tmp_path / "camp2_link"
    link2.symlink_to(camp2)
    dev2 = camp2 / "development.parquet"
    full.slice(0, 240).write_parquet(dev2)
    (camp2 / "manifest.json").write_text(
        json.dumps({**cfg, "sha256": hashlib.sha256(dev2.read_bytes()).hexdigest()})
    )
    (camp2 / "gates.json").write_text(gates.read_text())
    (camp2 / "base.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('b').short(enter=nt.close>0).size(qty=1)\n"
    )
    (camp2 / "win.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('w').long(enter=nt.close>0).size(qty=1)\n"
    )
    init_ok = run_cmd(link2, "init", "base.py")
    assert init_ok.returncode == 0, init_ok.stderr
    # Simulate crash after DB commit with missing revisions/T001.py.
    crash_hook = "import os,campaign; campaign.evaluate=lambda *a,**k:os._exit(42); campaign.main()"
    crashed = run_cmd(link2, "run", "win.py", "flip long", hook=crash_hook)
    assert crashed.returncode == 42, crashed.stderr
    rev = camp2 / "revisions/T001.py"
    rev.unlink()
    status_rec = json.loads(run_cmd(link2, "status").stdout)
    assert status_rec["decision"] == "pending" and rev.is_file()
    assert run_cmd(link2, "error", "T001", "interrupted").returncode == 0
    win_ok = run_cmd(link2, "run", "win.py", "flip long retry")
    assert win_ok.returncode == 0 and json.loads(win_ok.stdout)["decision"] == "review"

    # Holdout with <= max(block_bars) scored bars fails preflight without sealing.
    ho_short = tmp_path / "ho_short.parquet"
    full.slice(0, 246).write_parquet(ho_short)
    short_res = run_cmd(link2, "holdout", "T002", str(ho_short), "--extra-trials", "0")
    assert short_res.returncode != 0 and "more than 6 scored bars" in short_res.stderr
    assert json.loads(run_cmd(link2, "status").stdout)["holdout"] is None


def test_campaign_holdout_tamper_min_bars_and_compare_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ReturnLedger.from_runs annotation must resolve cleanly under inspect.signature().
    sig = inspect.signature(nt.validation.ReturnLedger.from_runs)
    assert "runs" in sig.parameters

    # compare.py MIN_TAIL_SAMPLES=50, valid fold_starts happy path, float trade_count rejection.
    monkeypatch.syspath_prepend(str(TEMPLATE))
    cmp_mod = runpy.run_path(str(TEMPLATE / "compare.py"))
    base_policy: dict = dict(json.loads((TEMPLATE / "gates.json").read_text()), block_bars=[7])
    assert base_policy["draws"] == 20000
    assert cmp_mod["MIN_TAIL_SAMPLES"] == 50
    with pytest.raises(ValueError, match="at least 50 expected samples"):
        cmp_mod["validate"](dict(base_policy, draws=5000))
    expanded = cmp_mod["apply_cli_overrides"](base_policy, extra_trials=200)
    assert expanded["draws"] * cmp_mod["tail"](expanded) >= 50

    n = 65
    rng = np.random.default_rng(3)
    old = rng.normal(0, 0.01, n)
    new = old * 0.6 + 0.01

    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    ts = [int((t0 + timedelta(hours=i)).timestamp() * 1_000_000_000) for i in range(n)]
    a = (
        {
            "manifest": {},
            "evaluator_sha256": "x",
            "naughty": "x",
            "diagnostics": {"max_drawdown": 0.2},
        },
        pl.DataFrame({"net_return": old, "ts_event": ts, "periods_per_year": 8766}),
    )
    b = (
        {
            "manifest": {},
            "evaluator_sha256": "x",
            "naughty": "x",
            "diagnostics": {"max_drawdown": 0.2, "trade_count": 9.9},
        },
        pl.DataFrame({"net_return": new, "ts_event": ts, "periods_per_year": 8766}),
    )
    fold_policy = dict(
        base_policy,
        fold_starts=[(t0 + timedelta(hours=32)).isoformat().replace("+00:00", "Z")],
        min_fold_wins=2,
    )
    assert cmp_mod["compare"](a, b, fold_policy)["wins"] == 2
    with pytest.raises(ValueError, match="Undefined trade_count"):
        cmp_mod["compare"](a, b, dict(base_policy, min_trades=5))

    # Tampered revisions/T001.py during campaign.py holdout MUST be rejected without executing it.
    camp = tmp_path / "camp_tamper"
    shutil.copytree(TEMPLATE, camp)
    raw = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    trend_px = 50000.0 + 30.0 * np.arange(raw.height) + 40.0 * np.sin(np.arange(raw.height) * 0.5)
    full = raw.with_columns(
        open=trend_px, high=trend_px + 10.0, low=trend_px - 10.0, close=trend_px
    )
    dev_path = camp / "development.parquet"
    ho_path = tmp_path / "ho.parquet"
    full.slice(0, 240).write_parquet(dev_path)
    full.write_parquet(ho_path)
    manifest = camp / "manifest.json"
    cfg = {
        **json.loads(manifest.read_text()),
        "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        "settle_funding": False,
        "holdout_start": full["timestamp"][240].isoformat().replace("+00:00", "Z"),
    }
    manifest.write_text(json.dumps(cfg))
    gates = camp / "gates.json"
    gates.write_text(
        json.dumps(
            dict(
                json.loads(gates.read_text()),
                budget=3,
                min_sharpe_gain=0.0,
                max_drawdown_increase=1.0,
                min_fold_wins=1,
                block_bars=[6],
            )
        )
    )
    (camp / "base.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('b').short(enter=nt.close>0).size(qty=1)\n"
    )
    (camp / "win.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('w').long(enter=nt.close>0).size(qty=1)\n"
    )

    def cli(*args: str, hook: str = "") -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-c", hook] if hook else [sys.executable, "campaign.py"]
        return subprocess.run(
            [*cmd, *args], cwd=camp, capture_output=True, text=True, timeout=60, check=False
        )

    assert cli("init", "base.py").returncode == 0
    win = cli("run", "win.py", "flip long")
    assert win.returncode == 0 and json.loads(win.stdout)["decision"] == "review"

    # compare.py CLI --policy / --draws execution.
    cli_cmp = subprocess.run(
        [
            sys.executable,
            "compare.py",
            "evidence/T000",
            "evidence/T001",
            "--policy",
            "gates.json",
            "--draws",
            "25000",
        ],
        cwd=camp,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert cli_cmp.returncode == 0 and json.loads(cli_cmp.stdout)["decision"] == "review"

    # Tamper T001.py with a side-effect marker and confirm holdout refuses without running it.
    marker = tmp_path / "pwned_marker"
    rev = camp / "revisions/T001.py"
    orig_rev = rev.read_bytes()
    rev.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n" + orig_rev.decode()
    )
    tamper_res = cli("holdout", "T001", str(ho_path))
    assert tamper_res.returncode != 0 and "Saved candidate changed" in tamper_res.stderr
    assert not marker.exists()

    # Deleted saved candidate yields ValueError ("Missing saved candidate"), not FileNotFoundError.
    rev.unlink()
    miss_res = cli("status")
    assert miss_res.returncode != 0 and "Missing saved candidate" in miss_res.stderr
    rev.write_bytes(orig_rev)

    # campaign.py error recovery on a pending holdout without result.json.
    crash_hook = "import os,campaign; campaign.evaluate=lambda *a,**k:os._exit(42); campaign.main()"
    crashed = cli("holdout", "T001", str(ho_path), "--extra-trials", "0", hook=crash_hook)
    assert crashed.returncode == 42
    err_ho = cli("error", "T001", "holdout interrupted")
    assert err_ho.returncode == 0
    assert json.loads(err_ho.stdout)["holdout"][0]["decision"] == "error"


def test_compare_and_campaign_audit_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TEMPLATE))
    cmp_mod = runpy.run_path(str(TEMPLATE / "compare.py"))
    compare = cmp_mod["compare"]
    sharpe = cmp_mod["sharpe"]
    apply_cli_overrides = cmp_mod["apply_cli_overrides"]
    policy: dict = dict(json.loads((TEMPLATE / "gates.json").read_text()), block_bars=[7])

    # Empty array returns None instead of raising ValueError.
    assert sharpe(np.array([]), 8766.0) is None

    # Dormant candidate (flat in 3 of 4 active baseline folds) gets reject, not inconclusive.
    rng = np.random.default_rng(1)
    n = 80
    base_ret = rng.normal(-0.01, 0.005, n)
    dormant_ret = np.zeros(n)
    dormant_ret[60:] = rng.normal(0.01, 0.005, 20)

    def trial(rets: np.ndarray, **diag: object) -> tuple[dict, pl.DataFrame]:
        return (
            {
                "manifest": {},
                "evaluator_sha256": "x",
                "naughty": "x",
                "diagnostics": {"max_drawdown": 0.1, **diag},
            },
            pl.DataFrame({"net_return": rets, "ts_event": np.arange(n), "periods_per_year": 8766}),
        )

    dormant = compare(trial(base_ret), trial(dormant_ret), policy)
    assert dormant["wins"] == 1
    assert dormant["decision"] == "reject"

    # signal_check: None does not raise AttributeError.
    a_none = (dict(trial(base_ret)[0], signal_check=None), trial(base_ret)[1])
    b_none = (dict(trial(dormant_ret)[0], signal_check=None), trial(dormant_ret)[1])
    none_res = compare(a_none, b_none, policy)
    assert none_res["signal_checks"] == ["manual", "manual"]

    # Zero-trade candidate with min_trades > 0 is rejected (not inconclusive Undefined Sharpe).
    zero_res = compare(
        trial(base_ret), trial(np.zeros(n), trade_count=0), dict(policy, min_trades=5)
    )
    assert zero_res["decision"] == "reject"
    assert zero_res["reason"] == "Insufficient trades"
    assert zero_res["gates"] == {"trades": False}

    # Output JSON reports total_trials, extra_trials, and draws.
    expanded = apply_cli_overrides(policy, extra_trials=40)
    audit_res = compare(trial(base_ret), trial(dormant_ret), expanded)
    expected_total = policy["prior_trials_including_baseline"] + policy["budget"] + 40
    assert audit_res["total_trials"] == expected_total
    assert audit_res["extra_trials"] == 40
    assert audit_res["draws"] == expanded["draws"]

    # Special chars in campaign path (# and %) work with read-only SQLite URI, and holdout TOCTOU
    # between preflight and reservation rejects without sealing the campaign.
    camp = tmp_path / "camp#1%test"
    shutil.copytree(TEMPLATE, camp)
    raw = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    trend_px = 50000.0 + 30.0 * np.arange(raw.height) + 40.0 * np.sin(np.arange(raw.height) * 0.5)
    full = raw.with_columns(
        open=trend_px, high=trend_px + 10.0, low=trend_px - 10.0, close=trend_px
    )
    dev_path = camp / "development.parquet"
    ho_path = tmp_path / "ho.parquet"
    full.slice(0, 240).write_parquet(dev_path)
    full.write_parquet(ho_path)
    manifest = camp / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                **json.loads(manifest.read_text()),
                "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
                "settle_funding": False,
                "holdout_start": full["timestamp"][240].isoformat().replace("+00:00", "Z"),
            }
        )
    )
    gates = camp / "gates.json"
    gates.write_text(
        json.dumps(
            dict(
                json.loads(gates.read_text()),
                budget=3,
                min_sharpe_gain=0.0,
                max_drawdown_increase=1.0,
                min_fold_wins=1,
                block_bars=[6],
            )
        )
    )
    (camp / "base.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('b').short(enter=nt.close>0).size(qty=1)\n"
    )
    (camp / "win.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('w').long(enter=nt.close>0).size(qty=1)\n"
    )

    def cli(*args: str, hook: str = "") -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-c", hook] if hook else [sys.executable, "campaign.py"]
        return subprocess.run(
            [*cmd, *args], cwd=camp, capture_output=True, text=True, timeout=60, check=False
        )

    assert cli("init", "base.py").returncode == 0
    win = cli("run", "win.py", "flip long")
    assert win.returncode == 0 and json.loads(win.stdout)["decision"] == "review"

    swap_hook = (
        "import campaign, polars as pl\n"
        "orig = campaign.preflight_holdout_action\n"
        "def wrapped(j, a, p):\n"
        "    sha = orig(j, a, p)\n"
        "    df = pl.read_parquet(a.holdout).with_columns(volume=pl.col('volume') + 1.0)\n"
        "    df.write_parquet(a.holdout)\n"
        "    return sha\n"
        "campaign.preflight_holdout_action = wrapped\n"
        "campaign.main()\n"
    )
    swapped = cli("holdout", "T001", str(ho_path), "--extra-trials", "0", hook=swap_hook)
    assert swapped.returncode != 0 and "changed since preflight" in swapped.stderr
    assert json.loads(cli("status").stdout)["holdout"] is None


def test_growth_mandate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TEMPLATE))
    module = runpy.run_path(str(TEMPLATE / "compare.py"))
    compare = module["compare"]
    default = json.loads((TEMPLATE / "gates.json").read_text())
    policy: dict = dict(
        default,
        objective="maximize_cagr",
        min_cagr=0.1,
        min_cagr_gain=0.01,
        constraints={"max_drawdown": 0.2, "max_annualized_volatility": 0.14},
        block_bars=[7],
    )
    del policy["min_sharpe"], policy["min_sharpe_gain"]
    n = 65
    days = np.arange(n) + 2 * (np.arange(n) // 5)
    noise = np.random.default_rng(2).uniform(-0.001, 0.001, n)
    pair = np.column_stack((0.0005 + noise / 10, 0.002 + noise))

    def trial(x):
        meta = {
            "manifest": {"timeframe": "1d"},
            "evaluator_sha256": "x",
            "naughty": "x",
            "diagnostics": {"max_drawdown": 0.2, "volatility": 0.14, "ulcer_index": 0.03},
        }
        return meta, pl.DataFrame(
            {"net_return": x, "ts_event": days * 86400000000000, "periods_per_year": 252}
        )

    a, b = map(trial, pair.T)
    report = compare(a, b, policy)
    assert report["decision"] == "review" and report["wins"] == 4
    assert report["path_metrics"][1]["ulcer_index"] == 0.03
    assert report["sharpe"][1] < report["sharpe"][0]
    assert compare(a, b, default)["decision"] == "reject"
    assert compare(b, a, policy)["decision"] == "reject"
    # Direct compounding includes weekends and truncates the last circular block.
    exponent = 365.25 / (days[-1] + 1)
    assert report["cagr"] == pytest.approx((1 + pair).prod(axis=0) ** exponent - 1)
    starts = np.random.default_rng(policy["seed"]).integers(n, size=(policy["draws"], 10))
    idx = (starts[:, :, None] + np.arange(7)).reshape(len(starts), -1)[:, :n] % n
    draws = (1 + pair[idx]).prod(axis=1) ** exponent - 1
    q = report["tail"]
    assert report["lower"]["7"] == pytest.approx(np.quantile(draws[:, 1] - draws[:, 0], q))
    assert report["cand_lower"]["7"] == pytest.approx(np.quantile(draws[:, 1], q))
    uncertain = (report["cand_lower"]["7"] + report["cagr"][1]) / 2
    assert compare(a, b, dict(policy, min_cagr=uncertain))["decision"] == "inconclusive"
    for key in policy["constraints"]:
        limited = compare(a, b, dict(policy, constraints={key: 0.1}))
        assert limited["decision"] == "reject" and not limited["gates"][key]
    for change in (
        {"objective": "unknown"},
        {"min_sharpe": 0},
        {"min_cagr_gain": True},
        {"constraints": {"max_drawdown": float("nan")}},
        {"constraints": {"max_vol": 0.1}},
    ):
        with pytest.raises(ValueError, match=r"Invalid|Remove"):
            module["validate"](dict(policy, **change))
    with pytest.raises(ValueError, match="positive wealth"):
        compare(a, trial(np.full(n, -1.0)), policy)
