"""Regression cases for the companion campaign, snapshot audit and engine."""

import hashlib
import importlib
import json
import runpy
import shutil
import sqlite3
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from naughty.cs import eval_cs_op
from naughty.ta import close, volume

SKILL = Path(__file__).resolve().parents[1] / ".agents/skills/naughty"


@pytest.fixture
def case(tmp_path, monkeypatch):
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("campaign", "compare", "evaluate"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    campaign = importlib.import_module("campaign")
    evaluate = importlib.import_module("evaluate")

    raw = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    freeze(raw.head(240))
    for n in (10, 50):
        Path(f"ema{n}.py").write_text(
            "import naughty as nt\nfrom naughty.ta import close,ema\n"
            f"strategy=nt.Strategy('test').long(enter=close>ema(close,{n})).size(qty=1)\n"
        )
    yield campaign, evaluate, raw
    for name in ("campaign", "compare", "evaluate"):
        sys.modules.pop(name, None)


def freeze(bars, **updates):
    file = Path("development.parquet")
    bars.write_parquet(file)
    path = Path("manifest.json")
    manifest = json.loads(path.read_text())
    manifest.update(
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(), holdout_start="2026-01-11T00:00:00Z"
    )
    manifest.update(updates)
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(("precision", "entry"), [(8, 1), (2, 0)])
def test_prefix_invariance(case, precision, entry):
    _, ev, raw = case
    strategy = Path("threshold.py")
    strategy.write_text(
        "import naughty as nt\n"
        "strategy=nt.Strategy('x').long(enter=nt.close>200.0005).size(qty=1)\n"
    )
    observed = []
    for last in (200.0, 90.0):
        bars = raw.head(340).with_columns(
            open=200.0,
            high=201.0,
            low=pl.when(pl.int_range(pl.len()) == 339).then(last - 1).otherwise(199.0),
            close=pl.when(pl.int_range(pl.len()) == 100)
            .then(200.001)
            .when(pl.int_range(pl.len()) == 339)
            .then(last)
            .otherwise(200.0),
        )
        freeze(bars, holdout_start="2026-02-01T00:00:00Z", price_precision=precision)
        out = Path(str(last))
        ev.evaluate(strategy, out)
        signals = pl.read_parquet(out / "signals.parquet")
        assert signals["research_long_enter"][100 - 72] == entry
        trades = pl.read_parquet(out / "trades.parquet")
        assert trades.height == entry
        observed.append(signals.head(signals.height - 1))
    assert observed[0].equals(observed[1])


def test_stale_prefix(case):
    _, ev, raw = case
    stale = raw.slice(220, 20).with_columns(pl.col("timestamp") - pl.duration(days=30))
    stale.vstack(raw.slice(240)).write_parquet("hold.parquet")
    with pytest.raises(ValueError, match="warmup prefix"):
        ev.preflight_holdout(Path("ema10.py"), Path("hold.parquet"))


@pytest.mark.parametrize("compare_baseline", [True, False])
def test_baseline_required_before_seal(case, compare_baseline):
    c, ev, raw = case
    freeze(raw.head(240), compare_baseline=compare_baseline)
    raw.slice(220).write_parquet("hold.parquet")
    ho = Path("hold.parquet")
    assert ev.preflight_holdout(Path("ema10.py"), ho)
    with pytest.raises(ValueError, match="warmup"):
        ev.preflight_holdout(Path("ema50.py"), ho)
    # Supply a qualified pair so the test isolates preflight from selection.
    policy = json.loads(Path("gates.json").read_text())
    with sqlite3.connect("test.db") as db:
        c.initialize(db, {**{k: c.digest(Path(k)) for k in c.FROZEN}, "engine": c.nt.__version__})
        for i, n in enumerate((50, 10)):
            path = Path(f"ema{n}.py")
            rec = {
                "trial_id": f"T00{i}",
                "parameters": str(path),
                "revision": c.digest(path),
                "decision": "review" if i else "baseline",
            }
            db.execute(
                "INSERT INTO trials(id,source,record) VALUES(?,?,?)",
                (rec["trial_id"], path.read_bytes(), json.dumps(rec)),
            )
    args = Namespace(trial="T001", holdout=ho)
    if compare_baseline:
        with pytest.raises(ValueError, match="warmup"):
            c.preflight_holdout_action(Path("test.db"), args, policy)
    else:
        assert c.preflight_holdout_action(Path("test.db"), args, policy) == ev.digest(ho)
        with sqlite3.connect("test.db") as db, pytest.raises(ValueError, match="already opened"):
            c._check_holdout_reservation(
                c.rows(db),
                [{"trial_id": "T001", "decision": "evaluated", "holdout_sha256": ev.digest(ho)}],
                "T000",
                ho,
                json.loads(Path("manifest.json").read_text()),
            )


def test_status_interleaving(case, monkeypatch):
    c, _, _ = case
    export = c.export

    def interleave(db, budget):
        state = export(db, budget)
        if state["decision"] == "pending":
            with sqlite3.connect("campaign.sqlite3") as reader:
                c.update(
                    reader, Namespace(action="status"), json.loads(Path("gates.json").read_text())
                )
        return state

    monkeypatch.setattr(c, "export", interleave)
    monkeypatch.setattr(sys, "argv", ["campaign.py", "init", "ema10.py"])
    c.main()
    assert Path("evidence/T000/result.json").is_file()


@pytest.mark.parametrize(
    "bad",
    [
        {"settle_funding": "false"},
        {"capital": -1},
        {"min_holdout_bars": 1},
        {"price_precision": 9},
        {"compare_baseline": "false"},
    ],
)
def test_invalid_frozen_manifest(case, bad):
    c, _, raw = case
    freeze(raw.head(240), **bad)
    with pytest.raises((ValueError, TypeError)):
        c.preflight_init(Path("ema10.py"), json.loads(Path("gates.json").read_text()))


def test_duplicate_header(tmp_path):
    audit = runpy.run_path(str(SKILL / "scripts/audit_data.py"))["audit"]
    f = tmp_path / "bars.csv"
    f.write_text(
        "timestamp,open,high,low,close,volume,symbol,symbol\n2026-01-01T00:00:00Z,1,2,1,1,1,BTC,ETH\n"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        audit(f, "1h", "close")


def test_submicrosecond_csv(tmp_path):
    audit = runpy.run_path(str(SKILL / "scripts/audit_data.py"))["audit"]
    f = tmp_path / "bars.csv"
    f.write_text("timestamp,open,high,low,close,volume\n2026-01-01T00:00:00.000000001Z,1,2,1,1,1\n")
    assert audit(f, "1h", "close")["timestamps_off_grid"] == 1


@pytest.mark.parametrize("change", [{"high": 1.0}, {"close": -1.0}])
def test_holdout_price_validation(case, change):
    _, ev, raw = case
    raw.slice(220, 20).vstack(raw.slice(240).with_columns(**change)).write_parquet("hold.parquet")
    with pytest.raises(ValueError, match="OHLC"):
        ev.preflight_holdout(Path("ema10.py"), Path("hold.parquet"))


def test_funding_settlement_type(case):
    _, ev, raw = case
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    freeze(raw.head(240).with_columns(funding_settlement=0.0001))
    out = Path("numeric")
    ev.evaluate(Path("ema10.py"), out)
    check(out, Path("development.parquet"), "0.01", strict=True)
    meta = json.loads((out / "result.json").read_text())
    assert meta["diagnostics"]["total_funding_pnl"] != 0
    freeze(raw.head(240).with_columns(funding_settlement=pl.lit("0.0001")))
    with pytest.raises(ValueError, match="funding_settlement"):
        ev.evaluate(Path("ema10.py"), Path("text"))
    # Legacy results still need an independent check against the actual file.
    meta["manifest"]["sha256"] = ev.digest(Path("development.parquet"))
    (out / "result.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="funding_settlement"):
        check(out, Path("development.parquet"), "0.01", strict=True)


def test_reversed_trade(case):
    _, ev, _ = case
    candidate = Path("roundtrip.py")
    candidate.write_text(
        "import naughty as nt\n"
        "strategy=nt.Strategy('test').long(enter=nt.close>50000,exit=nt.close<50000).size(qty=1)"
    )
    out = Path("roundtrip")
    ev.evaluate(candidate, out)
    trades = pl.read_parquet(out / "trades.parquet")
    trades.with_columns(ts_opened=pl.col("ts_closed"), ts_closed=pl.col("ts_opened")).write_parquet(
        out / "trades.parquet"
    )
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    with pytest.raises(ValueError, match="chronology"):
        check(out, Path("development.parquet"), "0.01", strict=True)


@pytest.mark.parametrize("x", [23.0, 24.0])
def test_engine_caps(x):
    values = np.array([0.0, 1.0, 0.0, 0.0, 0.0, x, 0.0, 0.0])
    factor = values.copy()
    factor[0] = 2.0
    w = eval_cs_op(close.cs.neutralize(volume, gross=1.0, max_abs=0.5), values, None, factor=factor)
    assert abs(w @ factor) <= 1e-10 * max(1.0, np.linalg.norm(w) * np.linalg.norm(factor))
    assert np.max(np.abs(w)) <= 0.5
    assert np.abs(w).sum() <= 1.0 + 1e-9
