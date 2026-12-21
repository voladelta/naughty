"""Exercise the calibration runner at small scale, including parallel reproducibility."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def test_synthetic_campaign_replay(tmp_path):
    runner = Path(__file__).with_name("research_nulls.py")
    results = []
    for workers in (1, 2):
        output = tmp_path / f"replay-{workers}.json"
        subprocess.run(
            [
                sys.executable,
                str(runner),
                "--seed",
                "87562",
                "--replicates",
                "1",
                "--budgets",
                "1",
                "--workers",
                str(workers),
                "--output",
                str(output),
            ],
            check=True,
            timeout=120,
        )
        results.append(json.loads(output.read_text()))
    assert results[0] == results[1]
    summary = results[0]["summary"]
    assert len(summary) == 8
    assert summary["lookahead/1"]["leakage_rejected"] == 1
    assert summary["identical/1"]["selected"] == 0
    assert set(summary["ar/1"]["reference_coverage"]) == {"4", "16"}


def test_arch_log_target_and_failed_replicate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    lab = importlib.import_module("research_nulls")
    bars, shocks = lab.market("cluster", 87562, 1)
    assert bars["low"].min() > 0 and shocks.min() < -1
    start = lab.WARM - 1
    np.testing.assert_allclose(
        np.diff(np.log(bars["close"].to_numpy()))[start : start + len(shocks)], shocks, atol=1e-14
    )

    def fail(task):
        raise SystemExit("failed fixture")

    monkeypatch.setattr(lab, "experiment", fail)
    row = lab.attempt(("lookahead", 5, 1, {}))
    assert row["seed"] == 5 and "failed fixture" in row["error"]
    assert lab.summarize([row, {"case": "lookahead", "leakage_rejected": True}]) == {
        "attempted": 2,
        "failures": 1,
        "n": 1,
        "leakage_rejected": 1,
    }


def test_bootstrap_calibration_smoke(tmp_path):
    output = tmp_path / "coverage.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("research_coverage.py")),
            "--replicates",
            "128",
            "--draws",
            "400",
            "--workers",
            "2",
            "--output",
            str(output),
        ],
        check=True,
        timeout=120,
    )
    report = json.loads(output.read_text())
    iid, ar = report["0.0"], report["0.6"]
    assert ar["median_auto"] > iid["median_auto"]
    assert len(output.with_suffix(".rows.jsonl").read_text().splitlines()) == 256
    for summary in (iid, ar):
        assert summary["failures"] == 0 and len(summary["cells"]) == 15
        for method in ("moving", "stationary", "circular"):
            cell = summary["cells"][method + "/auto"]
            assert 0 <= cell["empirical"] <= 1
            assert cell["flag"] == (cell["empirical"] < 0.93 and cell["interval"][1] < 0.95)


def test_delayed_dependence_regression_guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    lab = importlib.import_module("research_dependence")
    row = lab.measure((101000, "weekly", 200))
    assert 5 in row["detected_lags"]
    assert set(row["bounds"]) == {"4", "16", "auto", "plugin", "hac15", "block_t16", "combined"}
    report = {
        "weekly": {
            "attempts": 1000,
            "failures": 0,
            "detected": 1000,
            "median_auto": 30,
            "0.95": {"auto": {"hits": 795}},
            "0.975": {"auto": {"hits": 839}},
        }
    }
    assert not lab.regression(report)
    report["weekly"]["0.95"]["auto"]["hits"] = 733
    assert lab.regression(report)
