"""Exercise the copied campaign scripts in fresh interpreters."""

import csv
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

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
    assert compare(a, trial(np.zeros(n)), policy)["decision"] == "inconclusive"
    with pytest.raises(ValueError, match="fold starts"):
        compare(a, b, dict(policy, fold_starts=["2024-01-01T00:00:00Z"], min_fold_wins=1))
    with pytest.raises(ValueError, match="Block length"):
        compare(a, b, dict(policy, block_bars=[n]))
    with pytest.raises(ValueError, match="scoring clocks"):
        compare(a, (b[0], b[1].reverse()), policy)
    with pytest.raises(ValueError, match="manifest"):
        compare(a, (dict(b[0], manifest={"fees": 0}), b[1]), policy)
