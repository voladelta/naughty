"""Exercise the calibration runner at small scale, including parallel reproducibility."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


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
    monthly = lab.measure((101000, "monthly", 200))
    assert monthly["oracle_se"] == pytest.approx(0.00253783134648)
    assert 21 in monthly["detected_lags"]
    # Other harmonics remain present even if the detector drops the injected lag.
    row["detected_lags"].remove(5)
    report = lab.summarize([row] * 1000)
    assert report["weekly"]["detected"] == 1000
    assert report["weekly"]["coverage_given_injected_detection"]["0.95"] is None
    assert "weekly missed injected lag 5" in lab.regression(report)
    iid = lab.measure((101000, "iid", 200))
    iid["detected_lags"] = [4]
    assert "Excess IID false detections" in lab.regression(lab.summarize([iid] * 1000))


def test_research_nulls_structural_breaks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    lab = importlib.import_module("research_nulls")

    def generate(regime):
        bars, _ = lab.market("weak_edge", 42, 1, regime=regime, bps=20)
        shocks = np.diff(bars["close"].to_numpy()) / bars["close"].to_numpy()[:-1]
        return shocks[lab.WARM - 1 :] * bars["feature0"].to_numpy()[lab.WARM - 1 : -1]

    stable = generate("stable")
    for regime, cut, delta in (("disappear", lab.DEV // 2, 0.002), ("reverse", lab.DEV, 0.004)):
        observed = generate(regime)
        np.testing.assert_allclose(observed[:cut], stable[:cut])
        np.testing.assert_allclose(stable[cut:] - observed[cut:], delta)
    np.testing.assert_allclose(generate("volatility")[128:] - 0.002, 3 * (stable[128:] - 0.002))
    np.testing.assert_allclose(
        stable - generate("intermittent"), 0.002 * ((np.arange(len(stable)) // 64) % 2), atol=1e-14
    )


def test_research_nulls_persistence(tmp_path):
    output = tmp_path / "persistence.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("research_persistence.py")),
            "--output",
            str(output),
        ],
        check=True,
        timeout=60,
    )
    markets = json.loads(output.read_text())["markets"]
    for name, oracle_bps in (("iid", 12.5), ("ar80", 60.85), ("monthly", 31.69)):
        row = markets[name]
        assert row["oracle_se"] * 10000 == pytest.approx(oracle_bps, abs=0.01)
        assert row["empirical_sd"] == pytest.approx(row["oracle_se"], rel=0.06)
        assert row["mean_hac_se"] < row["oracle_se"]
        assert row["interval_95"][0] > 0.10
        assert 0.03 < row["calibrated_false_alarm_rate"] < 0.07
    assert markets["monthly"]["false_alarm_rate"] > 0.35


def test_research_nulls_lucky_holdout(tmp_path):
    output = tmp_path / "breaks.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("research_nulls.py")),
            "--stage",
            "breaks",
            "--seed",
            "610002",
            "--replicates",
            "1",
            "--budgets",
            "1",
            "--workers",
            "1",
            "--output",
            str(output),
        ],
        check=True,
        timeout=90,
    )
    rows = [json.loads(line) for line in output.with_suffix(".rows.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["cell"] == "disappear/1")
    assert row["selected"] == "T001" and row["promoted"]
    assert row["recent_minus_historical"] * 1e4 == pytest.approx(-1.39, abs=0.01)
    assert row["holdout_gain"] == pytest.approx(0.1037, abs=0.0001)
    assert json.loads(output.read_text())["summary"]["disappear/1"]["false_promotion_rate"] == 1
