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


@pytest.mark.parametrize("bad", [None, -1.0, float("inf")])
def test_spread_must_cover_scored_bars(case, bad):
    _, ev, raw = case
    full = raw.with_columns(spread=10.0)
    fees = {"include_spread": True, "taker": 0.0005}
    freeze(full.head(240), fees=fees)
    ho, s = Path("hold.parquet"), Path("ema10.py")
    for start in (240, 359):
        full.with_columns(
            spread=pl.when(pl.int_range(pl.len()) >= start).then(bad).otherwise(10.0)
        ).slice(220).write_parquet(ho)
        with pytest.raises(ValueError, match="spread"):
            ev.preflight_holdout(s, ho)
    freeze(raw.head(240), fees=fees)
    with pytest.raises(ValueError, match="spread"):
        ev.evaluate(s, None)
    freeze(raw.head(240).with_columns(spread=0.0), fees=fees)
    ev.evaluate(s, None)


@pytest.mark.parametrize("mark", [None, float("nan"), -1.0, 101.0])
def test_funding_precision(case, mark):
    _, ev, raw = case
    data = raw.with_columns(
        open=100.4,
        high=101.0,
        low=99.0,
        close=100.4,
        volume=100000.0,
        funding_settlement=pl.when(pl.int_range(pl.len()) == 245).then(0.001).otherwise(None),
    )
    if mark is not None:
        data = data.with_columns(mark_px=mark)
    freeze(data.head(240), price_precision=0)
    ho = Path("hold.parquet")
    data.slice(220).write_parquet(ho)
    s = Path("funding.py")
    s.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('test').long(enter=nt.close>0).size(qty=500)\n"
    )
    out = Path("trial")
    ev.evaluate(s, out, holdout=ho)
    d = json.loads((out / "result.json").read_text())["diagnostics"]
    assert d["total_funding_pnl"] == pytest.approx(-50.5 if mark == 101.0 else -50.2)
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    assert check(out, ho, "0.01", strict=True) == (120, 500)


@pytest.mark.parametrize("column", ["open", "volume"])
def test_boolean_bars_and_zero_rounded_prices(case, column):
    c, ev, raw = case
    tiny = raw.with_columns(**{k: pl.col(k) / 1e9 for k in ("open", "high", "low", "close")})
    freeze(tiny.head(240), price_precision=2)
    ho = Path("hold.parquet")
    tiny.slice(220).write_parquet(ho)
    with pytest.raises(ValueError, match=r"rounds to zero.*price_precision=2"):
        ev.preflight_holdout(Path("ema10.py"), ho)
    data = raw.with_columns(**{column: True})
    freeze(data.head(240))
    data.slice(220).write_parquet(ho)
    audit = runpy.run_path(str(SKILL / "scripts/audit_data.py"))["audit"]
    with pytest.raises(c.nt.CompilationError, match="Boolean"):
        audit(ho, "1h", "close")
    with pytest.raises(c.nt.CompilationError, match="Boolean"):
        ev.preflight_holdout(Path("ema10.py"), ho)


def test_saved_validation_matches_engine(case, monkeypatch):
    _c, ev, _ = case
    cmp = importlib.import_module("compare")
    execute = ev.execute_nautilus_backtest
    runs = []

    def capture(*args, **kwargs):
        runs.append(execute(*args, **kwargs))
        return runs[-1]

    monkeypatch.setattr(ev, "execute_nautilus_backtest", capture)
    s = Path("trend.py")
    s.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('test').long("
        "enter=nt.close>nt.close.ema(10),exit=nt.close<nt.close.ema(10)).size(qty=1)\n"
    )
    out = Path("trial")
    ev.evaluate(s, out)
    assert (
        cmp.validate_saved(out, n_trials=31, seed=17)
        == runs[0].validate(n_trials=31, seed=17).to_dict()
    )
    assert len(runs) == 1


def test_final_count_blocks_disqualified_candidate(case, monkeypatch):
    c, _, raw = case
    cmp = importlib.import_module("compare")
    policy = json.loads(Path("gates.json").read_text())
    raw.slice(220).write_parquet("hold.parquet")
    manifest = json.loads(Path("manifest.json").read_text())

    def series(x):
        curve = np.r_[1.0, np.cumprod(1 + x)]
        dd = float((1 - curve / np.maximum.accumulate(curve)).max())
        meta = {
            "manifest": manifest,
            "evaluator_sha256": "same",
            "naughty": "same",
            "signal_check": {"status": "matched"},
            "diagnostics": {"max_drawdown": dd, "trade_count": 5},
        }
        return meta, pl.DataFrame(
            {
                "ts_event": np.arange(len(x)),
                "net_return": x,
                "periods_per_year": np.full(len(x), 8760.0),
            }
        )

    pair = np.random.default_rng(8).normal([0, 0.00015], 0.001, (600, 2))
    base, trial = map(series, pair.T)
    assert cmp.compare(base, trial, policy)["decision"] == "review"
    records = [
        {"trial_id": "T000", "decision": "baseline", "evidence": "base"},
        {
            "trial_id": "T001",
            "decision": "review",
            "evidence": "trial",
            "revision": "test",
            "parameters": "s.py",
        },
    ]
    monkeypatch.setattr(c, "load_trial", lambda path: base if path.name == "base" else trial)
    args = Namespace(trial="T001", holdout=Path("hold.parquet"), extra_trials=30)
    with sqlite3.connect(":memory:") as db:
        with pytest.raises(ValueError, match=r"Full-search comparison blocked.*inconclusive"):
            c.reserve_holdout(db, records, [], args, manifest, policy)
        assert c.holdout_rows(db) == []
    small = np.random.default_rng(6).normal(0, 0.001, (49, 2))
    report = cmp.compare(*map(series, small.T), policy)
    assert report["blocks_per_draw"]["48"] == 2
    assert report["warnings"]
