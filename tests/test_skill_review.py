"""Regression cases for the companion campaign, snapshot audit and engine."""

import csv
import hashlib
import importlib
import json
import runpy
import shutil
import sqlite3
import subprocess
import sys
from argparse import Namespace
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.cli import main as cli_main
from naughty.cs import eval_cs_op
from naughty.live.service import ServiceError, resolve_run_dir, unit_name_for_run
from naughty.runner.venues import resolve_venue_spec
from naughty.ta import close, volume

SKILL = Path(__file__).resolve().parents[1] / ".agents/skills/naughty"


@pytest.fixture
def case(tmp_path, monkeypatch):
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("campaign", "compare", "evaluate", "integrity"):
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
    for name in ("campaign", "compare", "evaluate", "integrity"):
        sys.modules.pop(name, None)


def freeze(bars, **updates):
    file = Path("development.parquet")
    bars.write_parquet(file)
    path = Path("manifest.json")
    manifest = json.loads(path.read_text())
    manifest.update(
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(), holdout_start="2026-01-11T00:00:00Z"
    )
    manifest["settle_funding"] = "funding_settlement" in bars.columns
    manifest.pop("no_funding_events", None)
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


def seed_review_pair(c, journal):
    with sqlite3.connect(journal) as db:
        c.initialize(db, {**{k: c.digest(Path(k)) for k in c.FROZEN}, "engine": c.nt.__version__})
        for i, n in enumerate((50, 10)):
            path = Path(f"ema{n}.py")
            rec = {
                "trial_id": f"T00{i}",
                "parameters": str(path),
                "evidence": f"evidence/T00{i}",
                "revision": c.digest(path),
                "decision": "review" if i else "baseline",
            }
            db.execute(
                "INSERT INTO trials(id,source,record) VALUES(?,?,?)",
                (rec["trial_id"], path.read_bytes(), json.dumps(rec)),
            )


@pytest.mark.parametrize("fail_on", [1, 2])
def test_holdout_calibration_recovery(case, monkeypatch, capsys, fail_on):
    c, _, raw = case
    freeze(raw.head(240), compare_baseline=False)
    raw.slice(220).write_parquet("sealed hold.parquet")
    journal = Path("campaign.sqlite3")
    seed_review_pair(c, journal)
    monkeypatch.setattr(c, "load_trial", lambda path: path)
    calls = 0

    def compare(*args):
        nonlocal calls
        calls += 1
        if calls == fail_on:
            raise c.CalibrationError("cache unavailable")
        return {"decision": "review"}

    monkeypatch.setattr(c, "compare", compare)
    argv = ["campaign.py", "holdout", "T001", "sealed hold.parquet", "--extra-trials", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(c.CalibrationError, match="cache unavailable"):
        c.main()
    message = capsys.readouterr().err
    with sqlite3.connect(journal) as db:
        assert not c.holdout_rows(db)
        inspections = c.integrity.exposure_history(db)
    if fail_on == 1:
        assert not inspections
        assert "campaign.py holdout T001 'sealed hold.parquet' --extra-trials 0" in message
        assert "adjudicate" not in message
    else:
        assert len(inspections) == 1 and inspections[0]["decision"] is None
        assert "campaign.py adjudicate 1" in message
        assert "campaign.py holdout" not in message
        with pytest.raises(ValueError, match="exposed"):
            c.main()


@pytest.mark.parametrize("compare_baseline", [True, False])
def test_baseline_required_before_seal(case, compare_baseline, monkeypatch):
    c, ev, raw = case
    freeze(raw.head(240), compare_baseline=compare_baseline)
    raw.slice(220).write_parquet("hold.parquet")
    ho = Path("hold.parquet")
    assert ev.preflight_holdout(Path("ema10.py"), ho)
    with pytest.raises(ValueError, match="warmup"):
        ev.preflight_holdout(Path("ema50.py"), ho)
    # Supply a qualified pair so the test isolates preflight from selection.
    policy = json.loads(Path("gates.json").read_text())
    seed_review_pair(c, Path("test.db"))
    monkeypatch.setattr(c, "load_trial", lambda path: path)
    monkeypatch.setattr(c, "compare", lambda *args: {"decision": "review"})
    args = Namespace(trial="T001", holdout=ho, extra_trials=0)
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
                policy,
                None,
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


def test_disjoint_event_times(case):
    _, ev, raw = case
    freeze(raw.head(228))
    ho = raw.slice(110, 130).with_columns(ts_init=pl.col("timestamp") + pl.duration(hours=120))
    ho.write_parquet("ho.parquet")
    assert len(set(ho["timestamp"][10:]) & set(raw["timestamp"][:228])) == 108
    with pytest.raises(ValueError, match="event times overlap"):
        ev.preflight_holdout(Path("ema10.py"), Path("ho.parquet"), policy={"block_bars": [48]})


def test_infinite_settlement(case):
    _, ev, raw = case
    freeze(
        raw.head(240).with_columns(
            funding_settlement=pl.when(pl.int_range(pl.len()) < 72)
            .then(0.0001)
            .otherwise(float("inf"))
        )
    )
    with pytest.raises(ValueError, match="Infinite funding_settlement"):
        ev.evaluate(Path("ema10.py"), None)


def test_audit_extreme_interval(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text(
        "timestamp,open,high,low,close,volume\n1700-01-01T00:00:00Z,1,1,1,1,1\n2200-01-01T00:00:00Z,1,1,1,1,1\n"
    )
    audit = runpy.run_path(str(SKILL / "scripts/audit_data.py"))["audit"]
    report = audit(source, "1h", "close")
    assert report["largest_interval_ns"] == 15778454400000000000
    assert report["intervals_longer_than_step"] == 1


@pytest.mark.parametrize("extra", [None, -1, 99])
def test_count_before_holdout_read(case, monkeypatch, extra):
    c, _, raw = case
    ho = Path("sealed.parquet")
    raw.slice(180).write_parquet(ho)
    policy = json.loads(Path("gates.json").read_text())
    journal = Path("test.db")
    seed_review_pair(c, journal)

    def unexpected(*a, **kw):
        pytest.fail("Holdout preflight started before checking mandatory --extra-trials")

    real_digest = c.digest

    def guarded_digest(path):
        if path == ho:
            pytest.fail("Read holdout before confirming eligibility")
        return real_digest(path)

    monkeypatch.setattr(c, "digest", guarded_digest)
    monkeypatch.setattr(c, "load_trial", lambda p: p)
    monkeypatch.setattr(c, "compare", lambda *args: {"decision": "reject"})
    monkeypatch.setattr(c, "preflight_holdout", unexpected)
    with pytest.raises(ValueError, match=r"extra.trials|Full-search comparison blocked"):
        c.preflight_holdout_action(
            journal, Namespace(trial="T001", holdout=ho, extra_trials=extra), policy
        )


def test_skill_stop_timing(case):
    _, _, raw = case

    def simulate(closes, lows, **kwargs):
        bars = raw.head(8).with_columns(
            open=100.0, high=103.0, low=pl.Series(lows), close=pl.Series(closes)
        )
        s = nt.Strategy("s").long(enter=nt.close > 101).size(qty=1).stop_loss(at=97.0, **kwargs)
        s.inspect(symbol="BTC", timeframe="1h")
        return nt.run(s, data=bars, symbol="BTC", timeframe="1h").trades()

    ts = raw["timestamp"].dt.epoch("ns")
    closes = [100, 101, 102, 102, 102, 102, 102, 102]
    lows = [99, 99, 99, 95, 95, 99, 99, 99]
    for arm in (False, True):
        trades = simulate(closes, lows, dynamic=True, arm_on_close=arm)
        assert trades["ts_opened"][0] == ts[2]
        assert trades["ts_closed"][0] == ts[4 if arm else 3]
    lows[4] = 99
    assert simulate(closes, lows).height == 1
    closes[3] = 99
    assert simulate(closes, lows)["ts_opened"].to_list() == [ts[2], ts[4]]


def test_skill_exclusion():
    s = nt.Strategy("s").weights({"BTC": 0.5, "ETH": 0.5})
    bindings = {"BTC": "BTC.BINANCE", "ETH": "ETH.BINANCE"}
    with pytest.raises(nt.InvalidExprError, match="cannot be excluded"):
        s.universe(exclude=("BTC",)).inspect(timeframe="1h", instruments=bindings)
    assert set(
        s.inspect(timeframe="1h", instruments=bindings, reference_only=("BTC",)).traded_symbols
    ) == set(bindings)


def test_skill_inactive_control(tmp_path, capsys):
    assert cli_main(["resume", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["request_written"]
    assert cli_main(["halt", str(tmp_path), "--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["request_written"]
    assert cli_main(["halt", str(tmp_path), "-q"]) == 1
    assert (tmp_path / ".resume_request").is_file()


def test_skill_pool_after_interruption(case, monkeypatch, capsys):
    c, _, _ = case
    monkeypatch.setattr(sys, "argv", ["campaign.py", "init", "ema10.py"])
    c.main()
    original = c.nt.validation.ReturnLedger.save

    def fail_after_save(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("interrupted after save")

    monkeypatch.setattr(c.nt.validation.ReturnLedger, "save", fail_after_save)
    monkeypatch.setattr(sys, "argv", ["campaign.py", "run", "ema50.py", "test longer history"])
    with pytest.raises(OSError, match="interrupted after save"):
        c.main()
    with sqlite3.connect("campaign.sqlite3") as db:
        assert c.rows(db)[1]["decision"] == "error"
    assert not Path("evidence/T001/result.json").exists()
    assert Path("evidence/T001/returns.parquet").exists()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["campaign.py", "ledgers"])
    c.main()
    assert json.loads(capsys.readouterr().out) == {
        "paths": {"T000": "evidence/T000/returns.parquet"},
        "excluded": {"T001": "error"},
    }
    Path("evidence/T000/returns.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Evidence changed"):
        c.main()


def test_skill_names(tmp_path, monkeypatch):
    assert unit_name_for_run("alpha one") == unit_name_for_run("Alpha-One")
    monkeypatch.chdir(tmp_path)
    Path("runs/alpha").mkdir(parents=True)
    Path("alpha").mkdir()
    with pytest.raises(ServiceError, match="Ambiguous run target"):
        resolve_run_dir("alpha", runs_root=tmp_path / "runs")
    assert (
        resolve_run_dir(str(tmp_path / "alpha"), runs_root=tmp_path / "runs") == tmp_path / "alpha"
    )


def test_holdout_delay_and_event_identity(case):
    _, ev, raw = case
    ho = Path("hold.parquet")
    candidate = Path("ema10.py")
    delayed = raw.with_columns(ts_init=pl.col("timestamp") + pl.duration(minutes=10))
    freeze(
        delayed.head(240), score_start="2026-01-04T00:10:00Z", holdout_start="2026-01-11T00:10:00Z"
    )
    delayed.slice(210).write_parquet(ho)
    assert ev.preflight_holdout(candidate, ho) == ev.digest(ho)
    delayed.slice(210).with_columns(
        timestamp=pl.col("timestamp") - pl.duration(minutes=1)
    ).write_parquet(ho)
    with pytest.raises(ValueError, match="warmup prefix event times"):
        ev.preflight_holdout(candidate, ho)


@pytest.mark.parametrize("rate", [None, float("nan"), float("-inf"), float("inf"), 0.0, 0.0001])
def test_scored_settlement_coverage(case, rate):
    c, ev, raw = case
    bars = raw.head(240).with_columns(
        funding=0.0001,
        funding_settlement=pl.when(pl.int_range(pl.len()) < 72).then(0.0001).otherwise(rate),
    )
    freeze(bars)
    out = Path("out")
    strategy = Path("ema10.py")
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    if rate is None or not np.isfinite(rate):
        if rate is None or np.isnan(rate):
            summary = ev.evaluate(strategy, None, quiet=True)
            assert summary["blocked"] and summary["funding_finite_rows"]["funding_settlement"] == 0
        with pytest.raises(ValueError, match="funding_settlement"):
            c.preflight_init(strategy, json.loads(Path("gates.json").read_text()))
        with pytest.raises(ValueError, match="funding_settlement"):
            ev.evaluate(strategy, out)
        assert not out.exists()
        freeze(bars.with_columns(funding_settlement=0.0))
        ev.evaluate(strategy, out)
        freeze(bars)
        marker = out / "result.json"
        meta = json.loads(marker.read_text())
        meta["manifest"]["sha256"] = ev.digest(Path("development.parquet"))
        marker.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="funding_settlement"):
            check(out, Path("development.parquet"), "0.01", strict=True)
    else:
        ev.evaluate(strategy, out)
        assert check(out, Path("development.parquet"), "0.01", strict=True) == (168, 1)
        meta = json.loads((out / "result.json").read_text())
        assert meta["funding_finite_rows"]["funding_settlement"] == 168
        assert meta["diagnostics"]["total_funding_pnl"] == pytest.approx(
            -835.39918715 if rate else 0
        )


def test_empty_holdout_funding_requires_declared_schedule(case):
    _, ev, raw = case
    data = raw.with_columns(
        funding=0.0001, funding_settlement=pl.when(pl.int_range(pl.len()) < 240).then(0.0001)
    )
    ho = Path("ho.parquet")
    data.slice(220).write_parquet(ho)
    strategy = Path("ema10.py")
    freeze(data.head(240))
    with pytest.raises(ValueError, match="funding_settlement"):
        ev.preflight_holdout(strategy, ho)
    freeze(data.head(240), no_funding_events=["holdout"])
    ev.evaluate(strategy, Path("out"), holdout=ho)
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    assert check(Path("out"), ho, "0.01", strict=True)[0] == 120
    data.slice(220).with_columns(pl.col("funding_settlement").fill_null(0.001)).write_parquet(ho)
    with pytest.raises(ValueError, match="Declared no funding"):
        ev.preflight_holdout(strategy, ho)


def test_campaign_temp_files_preserved(case, monkeypatch):
    c, _, _ = case
    Path("revisions").mkdir()
    files = [Path("revisions/T000.py.tmp"), Path("results.tsv.tmp")]
    for path in files:
        path.write_text("unrelated data")
    monkeypatch.setattr(sys, "argv", ["campaign.py", "init", "ema10.py"])
    c.main()
    assert all(path.read_text() == "unrelated data" for path in files)
    assert Path("revisions/T000.py").read_bytes() == Path("ema10.py").read_bytes()


def test_temporal_volume_not_numeric(case):
    _, ev, raw = case
    bars = raw.with_columns(volume=pl.col("timestamp").dt.date())
    freeze(bars.head(240))
    with pytest.raises(nt.CompilationError, match="volume"):
        ev.evaluate(Path("ema10.py"), None)
    bars.slice(220).write_parquet("hold.parquet")
    with pytest.raises(nt.CompilationError, match="volume"):
        ev.preflight_holdout(Path("ema10.py"), Path("hold.parquet"))


@pytest.mark.parametrize("field", ["funding", "funding_settlement"])
def test_infinite_warmup_rate(case, field):
    _, ev, raw = case
    bars = raw.head(240).with_columns(funding_settlement=0.0)
    freeze(
        bars.with_columns(
            pl.when(pl.int_range(pl.len()) < 72).then(float("inf")).otherwise(0.0).alias(field)
        )
    )
    with pytest.raises(ValueError, match=f"Infinite {field}"):
        ev.evaluate(Path("ema10.py"), None)


def test_from_importlib_submodule(case):
    _, ev, _ = case
    candidate = Path("loader.py")
    candidate.write_text(
        "from importlib import util as u\n"
        "u.spec_from_file_location('helper', 'helper.py')\n" + Path("ema10.py").read_text()
    )
    with pytest.raises(ValueError, match=r"disallowed importlib\.util"):
        ev.load_candidate(candidate, Path.cwd())


def test_rounded_zero_volume_fill(case):
    _, ev, raw = case
    out = Path("trial")
    ev.evaluate(Path("ema10.py"), out)
    meta = json.loads((out / "result.json").read_text())
    bars = Path("development.parquet")
    raw.head(240).with_columns(volume=1e-8).write_parquet(bars)
    meta["manifest"]["sha256"] = ev.digest(bars)
    meta.pop("metadata_sha256")
    meta["metadata_sha256"] = ev.metadata_digest(meta)
    (out / "result.json").write_text(json.dumps(meta))
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    with pytest.raises(ValueError, match="Zero-volume fill"):
        check(out, bars, "0.01", strict=True)


@pytest.mark.parametrize("field", ["high", "volume"])
def test_holdout_engine_range_preflight(case, field):
    _, ev, raw = case
    ho = Path("hold.parquet")
    raw.slice(220).with_columns(
        pl.when(pl.int_range(pl.len()) == 30).then(1e30).otherwise(pl.col(field)).alias(field)
    ).write_parquet(ho)
    with pytest.raises(ValueError, match="range"):
        ev.preflight_holdout(Path("ema10.py"), ho)


def test_holdout_checks_development_availability(case):
    _, ev, raw = case
    freeze(raw.head(240).with_columns(ts_init=pl.col("timestamp") + pl.duration(hours=1)))
    ho = Path("hold.parquet")
    raw.slice(220).write_parquet(ho)
    with pytest.raises(ValueError, match="Development snapshot overlaps"):
        ev.preflight_holdout(Path("ema10.py"), ho)


def test_dangling_revision_dir_before_reservation(case):
    c, _, _ = case
    Path("revisions").symlink_to("missing", target_is_directory=True)
    with pytest.raises(ValueError, match="Expected a directory"):
        c.trial_paths("T000")


def test_candidate_modified_while_loading(case):
    _, ev, _ = case
    s = Path("ema10.py")
    s.write_text(s.read_text() + "from pathlib import Path\nPath(__file__).write_text('')\n")
    with pytest.raises(ValueError, match="changed while loading"):
        ev.load_candidate(s, Path.cwd())


def test_event_chronology_across_epoch():
    reconcile = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["reconcile"]
    events = [{"ts_ns": str(ts), "event": "mark", "price": "1", "equity": "100"} for ts in (-10, 0)]
    assert reconcile(events, "100", "0") == (2, 0)
    with pytest.raises(ValueError, match="Invalid event time"):
        reconcile(reversed(events), "100", "0")


def _panel(raw, symbols):
    return pl.concat(
        [
            raw.with_columns(
                *(
                    pl.col(c).shift(i * 4, fill_value=50_000.0) / (i + 1)
                    for c in ("open", "high", "low", "close")
                ),
                symbol=pl.lit(sym),
                spread=0.15,
                funding_settlement=pl.when(pl.int_range(pl.len()) % 8 == 0).then(0.0001),
            )
            for i, sym in enumerate(symbols)
        ]
    )


def _freeze_pool(raw):
    names = ["ETH", "BTC", "SOL", "DOGE"]
    panel = _panel(raw, names)
    freeze(
        panel.filter(pl.col("timestamp") < raw["timestamp"][240]),
        fees={"include_spread": True, "taker": 0.0004, "max_spread_bps": 0.05},
        price_precision=dict(zip(names, [3, 4, 5, 6], strict=True)),
    )
    path = Path("manifest.json")
    cfg = json.loads(path.read_text())
    del cfg["symbol"]
    path.write_text(json.dumps(dict(cfg, symbols=names)))
    return panel


def test_reference_symbol_campaign(case):
    _, ev, raw = case
    panel = _panel(raw, ["ETH", "BTC"])
    panel = panel.with_columns(oi=pl.when(pl.col("symbol") == "BTC").then(pl.col("close")))
    dev = panel.filter(pl.col("timestamp") < raw["timestamp"][240])
    freeze(dev, symbol="ETH", reference_symbols=["BTC"])
    s = Path("leader.py")
    s.write_text(
        "import naughty as nt\nb=nt.stream('oi','BTC')\n"
        "strategy=nt.Strategy('x').long(enter=b>25000,exit=b<25000).size(qty=1)\n"
    )
    out = Path("ref")
    ev.evaluate(s, out)
    meta = json.loads((out / "result.json").read_text())
    assert meta["required_stream_finite_rows"] == {"BTC:oi": 168}
    assert meta["signal_check"]["status"] == "matched"
    trades = pl.read_parquet(out / "trades.parquet")
    assert trades.height and trades["instrument_id"].str.starts_with("ETH").all()
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    assert check(out, Path("development.parquet"), "0.01", strict=True)[0] == 168
    hold = Path("hold.parquet")
    panel.write_parquet(hold)
    ev.preflight_holdout(s, hold)
    panel.with_columns(oi=pl.col("oi") * 2).write_parquet(hold)
    with pytest.raises(ValueError, match="warmup prefix stream"):
        ev.preflight_holdout(s, hold)
    freeze(dev.head(240), symbol="ETH", reference_symbols=["BTC"])
    with pytest.raises(ValueError, match="symbol column"):
        ev.evaluate(s, None)
    freeze(dev, symbol="ETH", reference_symbols=["ETH"])
    with pytest.raises(ValueError, match="distinct"):
        ev.evaluate(s, None)


def test_pit_journal_and_fill_accounting(case, monkeypatch, capsys):
    c, ev, raw = case
    panel = _freeze_pool(raw)
    audit = runpy.run_path(str(SKILL / "scripts/audit_data.py"))["audit"]
    dev = Path("development.parquet")
    report = audit(dev, "1h", "close", panel=True)
    assert report["sha256"] == ev.digest(dev) and len(report["symbols"]) == 4
    monkeypatch.setattr(sys, "argv", ["evaluate_pit.py", "--check-only"])
    runpy.run_path("evaluate_pit.py", run_name="__main__")
    assert json.loads(capsys.readouterr().out)["scored_bars"] == 168
    monkeypatch.setattr(sys, "argv", ["campaign.py", "init", "pit_strategy.py"])
    c.main()
    assert json.loads(capsys.readouterr().out)["decision"] == "baseline"
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    out = Path("evidence/T000")
    meta, returns = c.load_trial(out)
    assert meta["signals_sha256"] and returns.height == 168
    assert meta["fill_count"] > meta["diagnostics"]["trade_count"]
    assert meta["diagnostics"]["total_funding_pnl"] != 0
    count, positions = check(out, dev, "0.01", strict=True)
    assert count == 168 and set(positions) == set(meta["terminal_positions"])
    hold = Path("holdout.parquet")
    panel.write_parquet(hold)
    ev.evaluate(Path("pit_strategy.py"), Path("test_hold"), holdout=hold)
    assert check(Path("test_hold"), hold, "0.01", strict=True)[0] == 120
    fills = out / "fills.parquet"
    pl.read_parquet(fills).with_columns(commission=pl.lit("0")).write_parquet(fills)
    with pytest.raises(ValueError, match="Commission mismatch"):
        check(out, dev, "0.01", strict=True)
    with pytest.raises(ValueError, match="Invalid evidence"):
        c.load_trial(out)


def test_pooled_sensitivity(case):
    c, ev, _ = case
    cmp = importlib.import_module("compare")
    paths = []
    for i, n in enumerate([10, 50, 10]):
        out = Path(f"run{i}")
        ev.evaluate(Path(f"ema{n}.py"), out)
        paths.append(out / "returns.parquet")
    policy = json.loads(Path("gates.json").read_text())
    policy.update(block_bars=[4], draws=4000, budget=3)
    a, b = (c.load_trial(p.parent) for p in paths[:2])
    for key, value in (("dependence_block", "false"), ("bootstrap_method", "unknown")):
        with pytest.raises(ValueError, match=key):
            cmp.validate({**policy, key: value})
    extra = c.compare(a, b, dict(policy, dependence_block=True, bootstrap_method="stationary"))
    assert set(extra["lower"]) == {"4", str(extra["dependence_block_length"])}
    assert extra["blocks_per_draw"]["4"] == 1 + (len(a[1]) - 1) / 4
    assert extra["nominal_confidence"] == 1 - extra["tail"]
    report = cmp.compare_pooled(a, b, policy, paths)
    adjusted = report.pop("effective_trials")
    assert report == c.compare(a, b, policy)
    assert adjusted["sensitivity_only"] and adjusted["pooled"] == 3
    assert adjusted["eligibility"] == report["eligibility"]
    persistence = report["edge_persistence"]
    assert persistence == adjusted["edge_persistence"]
    assert persistence["regimes"]["volume"]["above"]["bars"] >= 0
    assert "decision_score" in b[1].columns
    assert adjusted["adjusted_denominator"] == pytest.approx(
        1
        + nt.validation.ReturnLedger.load(*paths).effective_trials(seed=policy["seed"]).n_effective
    )
    assert adjusted["tail"] > report["tail"]
    pair = np.column_stack([f["net_return"].to_numpy() for _, f in (a, b)])
    expected = cmp.bootstrap_bounds(
        pair, 4, float(a[1]["periods_per_year"][0]), policy, quantile=adjusted["tail"]
    )
    assert (adjusted["lower"]["4"], adjusted["cand_lower"]["4"]) == expected
    with pytest.raises(ValueError, match="both compared"):
        cmp.compare_pooled(a, b, policy, paths[::2])
    with pytest.raises(ValueError, match="once"):
        cmp.compare_pooled(a, b, policy, [*paths, paths[0]])


def test_reference_volume_precision_across_warmup(case):
    _, ev, raw = case
    panel = _panel(raw.head(240), ["ETH", "BTC"]).with_columns(volume=0.6)
    freeze(panel, symbol="ETH", reference_symbols=["BTC"])
    source = Path("previous_volume.py")
    source.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('v').long("
        "enter=nt.volume['BTC'].lag(1)>0.9).size(qty=0.01)\n"
    )
    out = Path("previous")
    ev.evaluate(source, out)
    signal = pl.read_parquet(out / "signals.parquet")["research_long_enter"]
    assert signal.to_list() == [1] * 168


def test_single_weight_portfolio_without_fills(case):
    _, ev, _ = case
    strategy = Path("flat.py")
    strategy.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('flat').weights(nt.close*0.0)\n"
    )
    out = Path("flat")
    ev.evaluate(strategy, out)
    assert pl.read_parquet(out / "fills.parquet").is_empty()
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    assert check(out, Path("development.parquet"), "0.01", strict=True) == (168, {"BTC": 0})


def test_staggered_portfolio_reconciliation(tmp_path):

    replay = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["_portfolio"]
    venue = resolve_venue_spec("BINANCE_PERP", fees=nt.Fees(taker=0, include_spread=False))
    times = [1_800_000_000_000_000_000 + i * 3_600_000_000_000 for i in range(4)]
    marks = pl.DataFrame({"ts_event": times, "equity": [100, 100, 102, 102]})
    bars = pl.DataFrame(
        {
            "symbol": ["OLD", "NEW", "NEW", "LIVE", "LIVE"],
            "timestamp": [times[i] for i in (0, 1, 2, 2, 3)],
            "close": [20, 10, 12, 40, 42],
            "volume": [10] * 5,
        }
    ).reverse()
    pl.DataFrame(
        {
            "symbol": ["NEW"] * 2,
            "ts_event": times[1:3],
            "trade_id": ["a", "b"],
            "side": ["BUY", "SELL"],
            "qty": ["1"] * 2,
            "price": ["10", "12"],
            "commission": ["0"] * 2,
            "currency": [venue.base_currency] * 2,
        }
    ).write_parquet(tmp_path / "fills.parquet")
    names = ["OLD", "NEW", "LIVE"]
    evidence = {
        "manifest": {"symbols": names, "capital": 100, "settle_funding": False},
        "terminal_positions": dict.fromkeys(names, "0"),
        "artifacts": {"fills.parquet": "fixture"},
        "fill_count": 2,
        "price_precisions": dict.fromkeys(names, 2),
    }

    def check(panel):
        return replay(tmp_path, panel, marks, evidence, Decimal(0), venue, times[0])

    assert check(bars) == (dict.fromkeys(names, 0), 0, 0)
    with pytest.raises(ValueError, match=r"Open position.*NEW"):
        check(bars.filter((pl.col("symbol") != "NEW") | (pl.col("timestamp") != times[2])))
    with pytest.raises(ValueError, match=r"Fill without.*NEW"):
        check(
            pl.concat(
                [
                    bars.filter(pl.col("timestamp") != times[1]),
                    bars.filter(pl.col("timestamp") == times[1]).with_columns(symbol=pl.lit("OLD")),
                ]
            )
        )
    with pytest.raises(ValueError, match="clock mismatch"):
        check(pl.concat([bars, bars.head(1)]))
    with pytest.raises(ValueError, match="clock mismatch"):
        check(bars.filter(pl.col("timestamp") != times[3]))
    with pytest.raises(ValueError, match="clock mismatch"):
        check(pl.concat([bars, bars.head(1).with_columns(timestamp=pl.lit(times[3] + 1))]))
    with pytest.raises(ValueError, match="clock mismatch"):
        check(bars.with_columns(ts_init=pl.col("timestamp") + 1))


def test_cagr_matches_saved_engine_results(case):
    c, ev, _ = case
    policy = json.loads(Path("gates.json").read_text())
    del policy["min_sharpe"], policy["min_sharpe_gain"]
    policy.update(objective="maximize_cagr", min_cagr_gain=0.0, block_bars=[4])
    runs = []
    for n in (10, 50):
        out = Path(f"growth{n}")
        ev.evaluate(Path(f"ema{n}.py"), out)
        runs.append(c.load_trial(out))
    report = c.compare(*runs, policy)
    assert report["cagr"] == pytest.approx([m["diagnostics"]["cagr"] for m, _ in runs])
    for metrics in report["path_metrics"]:
        assert metrics["volatility"] is not None and metrics["ulcer_index"] is not None
        assert metrics["worst_3m_return"] is None and metrics["worst_6m_return"] is None


def test_quality_calendar_and_recovery(case):
    _, ev, _ = case
    # A partial first UTC day, a completed recovery and an open drawdown.
    hours = np.r_[0, 1, 24 * np.arange(1, 201)]
    marks = np.r_[110.0, 100.0, 80.0, 90.0, 100.0, np.full(196, 120.0), 90.0]
    frame = pl.DataFrame({"ts_event": hours * 3600_000_000_000, "equity": marks})
    quality = ev.path_quality(frame, 100)
    assert quality["longest_recovery_bars"] == 3
    assert quality["unrecovered_bars"] == 1
    assert quality["best_10_days_profit_share"] is None
    assert quality["worst_3m_return"] == quality["worst_6m_return"] == -0.25
    assert ev.path_quality(frame.head(201), 100)["best_10_days_profit_share"] == 2


def test_objective_tie_tolerance_validation(case):
    c, _, _ = case
    policy = json.loads(Path("gates.json").read_text())
    c.validate(policy)
    policy["objective_tie_tolerance"] = 0.05
    with pytest.raises(ValueError, match="objective_tie_tolerance"):
        c.validate(policy)
    policy.update(selection="constrained")
    del policy["min_sharpe_gain"], policy["max_drawdown_increase"]
    with pytest.raises(ValueError, match="objective_tie_tolerance"):
        c.validate(policy)
    policy["secondary_objectives"] = ["minimize_ulcer_index"]
    c.validate(policy)
    for tol in (-1, float("inf"), float("nan"), True, "0.05", None):
        with pytest.raises(ValueError, match="objective_tie_tolerance"):
            c.validate(dict(policy, objective_tie_tolerance=tol))


def test_rank_trials_top_band(case, monkeypatch):
    c, _, _ = case
    policy = {"selection": "constrained", "secondary_objectives": ["minimize_ulcer_index"]}
    baseline = {"decision": "baseline", "evidence": "T000"}
    scores = {"T001": 1.0, "T002": 0.875, "T003": 0.874, "T004": 0.8, "T005": 0.9}
    ulcers = {"T001": 4, "T002": 2, "T003": 1, "T004": 0, "T005": 4}
    records = [{"trial_id": t, "decision": "review", "evidence": t} for t in scores]

    def load(path):
        return ({"diagnostics": {"ulcer_index": ulcers.get(path.name)}, "id": path.name}, None)

    def compare(base, candidate, corrected):
        return {"decision": "review", "sharpe": [0, scores[candidate[0]["id"]]]}

    monkeypatch.setattr(c, "load_trial", load)
    monkeypatch.setattr(c, "compare", compare)
    strict = c.rank_trials([baseline, *records], policy, 0)
    assert strict["objective_tie_tolerance"] == 0.0
    assert strict["finalist"] == "T001"
    policy["objective_tie_tolerance"] = 0.125
    report = c.rank_trials([baseline, *records], policy, 0)
    assert report == c.rank_trials([baseline, *reversed(records)], policy, 0)
    assert report["objective_tie_tolerance"] == 0.125
    assert report["finalist"] == "T002"
    assert [(r["trial"], r["in_top_band"]) for r in report["ranked"]] == [
        ("T002", True),
        ("T001", True),
        ("T005", True),
        ("T003", False),
        ("T004", False),
    ]
    assert c.rank_trials([baseline], policy, 0)["finalist"] is None


def test_constrained_campaign_and_registry(case, monkeypatch, capsys, tmp_path):
    c, _, raw = case

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    prices = 1000 + np.arange(raw.height) * 0.1
    bars = raw.with_columns(
        open=pl.Series(prices),
        high=pl.Series(prices + 1),
        low=pl.Series(prices - 1),
        close=pl.Series(prices),
    )
    freeze(
        bars.head(240),
        mechanism="inventory",
        parent_campaign="prototype",
        robustness={
            "start_dates": ["2026-01-05T00:00:00Z"],
            "cost_multipliers": [1, 2, 3],
            "zero_cash_yield": True,
        },
    )
    gates = json.loads(Path("gates.json").read_text())
    for k in ("min_sharpe", "min_sharpe_gain", "max_drawdown_increase"):
        del gates[k]
    gates.update(
        selection="constrained",
        objective="maximize_cagr",
        min_cagr=0,
        constraints={"min_cagr": 0.01, "max_annualized_volatility": 0.14, "max_drawdown": 0.2},
        secondary_objectives=["minimize_ulcer_index", "minimize_time_underwater"],
        block_bars=[4],
        min_trades=1,
    )
    Path("gates.json").write_text(json.dumps(gates))
    for i in (0, 1, 2, 3):
        Path(f"s{i}.py").write_text(
            "import naughty as nt\n"
            f"strategy=nt.Strategy('s{i}').long(enter=nt.close>0).size(qty={i + 1})\n"
        )
    cli("init", "s3.py")
    for i in (1, 2, 2):
        out = cli("run", f"s{i}.py", "adjust size")
        assert out["decision"] == "review"
        experiment = out["comparison"]["falsification"]
        assert experiment["prediction"] == "maximize_cagr"
        assert experiment["control"] == "T000" and experiment["outcome"] == "falsified"
        assert out["comparison"]["lower"]["4"] < 0
        assert "paired" not in out["comparison"]["gates"]
    ranked = cli("rank", "--extra-trials", "2")
    assert [r["trial"] for r in ranked["ranked"]] == ["T002", "T003", "T001"]
    meta, _ = c.load_trial(Path("evidence/T001"))
    cells = meta["scenarios"]
    assert len(cells) == 5 and cells[-1]["scored_bars"] == 144
    assert cells[0]["diagnostics"]["cagr"] > cells[1]["diagnostics"]["cagr"]
    assert cells[0]["returns_sha256"] != meta["returns_sha256"]
    baseline = c.load_trial(Path("evidence/T000"))
    trial = c.load_trial(Path("evidence/T001"))
    scenario = trial[0]["scenarios"][0]
    scenario["signal_check"]["status"] = "manual"
    pending = c.compare(baseline, trial, gates)
    assert pending["decision"] == "inconclusive" and pending["stress_status"] == "pending"
    assert not pending["gates"]["robustness"]
    scenario["signal_check"]["status"] = "matched"
    diagnostic = c.compare(baseline, trial, dict(gates, stress_constraints={}))
    assert diagnostic["stress_status"] == "diagnostic_only"
    assert diagnostic["decision"] == "inconclusive"
    scenario["diagnostics"]["max_drawdown"] = 0.21
    assert c.compare(baseline, trial, gates)["decision"] == "reject"
    trial[0]["scenarios"].pop()
    with pytest.raises(ValueError, match="Incomplete robustness"):
        c.compare(baseline, trial, gates)
    with pytest.raises(ValueError, match="cannot decrease"):
        cli("holdout", "T002", "unread.parquet", "--extra-trials", "1")
    with pytest.raises(ValueError, match="top constrained"):
        cli("holdout", "T001", "unread.parquet", "--extra-trials", "2")
    bars.slice(220).write_parquet("hold.parquet")
    cli("holdout", "T002", "hold.parquet", "--extra-trials", "2")
    assert not c.load_trial(Path("holdout_eval/T002"))[0]["scenarios"]
    with pytest.raises(ValueError, match="Selection closed"):
        cli("rank", "--extra-trials", "2")
    refresh = runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"]
    report = refresh(tmp_path, ["inventory"])
    assert report == refresh(tmp_path)
    assert report["engine_attempts"] == 4 and report["declared_extra_trials"] == 2
    assert report["openings"][0]["trial"] == "T002"
    assert report["openings"][0]["last_scored_ns"] > 0
    assert report["duplicate_paths"]
    assert len(report["similarity"]) == 4 and report["exhausted"] == [{"mechanism": "inventory"}]
    assert report["campaigns"][0]["parent"] == "prototype"
    audit = cli("audit", "--registry", "registry.sqlite3")
    assert audit["promotion"] == "blocked"
    assert audit["questions"]["control"]["status"] == "failed"
    assert audit["questions"]["search"]["nominal"] == 6
    assert audit["questions"]["unseen"]["history"]["status"] == "checked"
    assert audit["selection_bias"]["benchmark_T000"]["r_squared"] > 0.9
    assert audit["selection_bias"]["excluded"]["T003"] == "duplicate"
    assert audit["selection_bias"]["pbo"]["metric"] == "total_return"
    assert 0 <= audit["selection_bias"]["dsr"] <= 1
    assert report["inspections"][0]["trial"] == "T002"
    with sqlite3.connect("campaign.sqlite3") as db:
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            db.execute("DELETE FROM holdout")
        db.execute("DROP TRIGGER protect_holdout_DELETE")
        db.execute("DELETE FROM holdout")
    with pytest.raises(ValueError, match="Holdout history changed"):
        refresh(tmp_path)


def test_registry_retains_related_history(case, tmp_path, monkeypatch, capsys):
    c, _, _ = case
    refresh = runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"]
    monkeypatch.setattr(sys, "argv", ["campaign.py", "init", "ema10.py"])
    c.main()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["campaign.py", "run", "ema10.py", "unchanged rule"])
    c.main()
    assert json.loads(capsys.readouterr().out)["decision"] == "reject"
    root = tmp_path / "project"
    for name in ("a", "b"):
        folder = root / name
        folder.mkdir(parents=True)
        for file in ("manifest.json", "gates.json", "campaign.sqlite3"):
            shutil.copyfile(file, folder / file)
        shutil.copytree("evidence", folder / "evidence")
    report = refresh(root)
    assert report["engine_attempts"] == 4
    assert len(report["rejected"]) == 2
    assert all(r["correlation"] == pytest.approx(1) for r in report["similarity"])
    (root / "a").rename(tmp_path / "archive")
    assert refresh(root) == report
    (root / "b/evidence/T001/returns.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed evidence"):
        refresh(root)


@pytest.mark.parametrize(
    "change",
    [
        {"start_dates": ["2026-01-11T00:00:00Z"]},
        {"start_dates": ["2026-01-02T00:00:00Z"]},
        {"cost_multipliers": [True]},
        {"zero_cash_yield": False},
    ],
)
def test_scenario_bounds(case, change):
    _, ev, _ = case
    config = json.loads(Path("manifest.json").read_text())
    with pytest.raises(ValueError, match=r"Stress starts|multiplier|cash yield"):
        ev.scenarios(dict(config, robustness=change))


def test_reserve_portfolio_evidence(case):
    c, ev, _ = case
    source = SKILL / "examples/stateful_portfolio.py"
    frames = runpy.run_path(str(source))["synthetic_panel"]()
    panel = pl.concat(
        [frame.with_columns(symbol=pl.lit(symbol)) for symbol, frame in frames.items()]
    )
    freeze(
        panel,
        timeframe="1d",
        venue="EQUITY",
        score_start="2025-01-21T00:00:00Z",
        holdout_start="2025-05-01T00:00:00Z",
        symbols=list(frames),
        price_precision=4,
        robustness={"cost_multipliers": [2]},
    )
    path = Path("manifest.json")
    config = json.loads(path.read_text())
    del config["symbol"]
    path.write_text(json.dumps(config))
    out = Path("portfolio")
    ev.evaluate(source, out)
    meta, _ = c.load_trial(out)
    assert meta["signal_check"]["status"] == "manual"
    assert meta["fill_count"] > 2 and meta["scenarios"][0]["cost_multiplier"] == 2
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    assert check(out, Path("development.parquet"), "0.01", strict=True)[0] == 100


def test_stress_policy_and_reporting(case):
    c, _, _ = case
    cmp = importlib.import_module("compare")
    policy = json.loads(Path("gates.json").read_text())
    with pytest.raises(ValueError, match="constraint"):
        cmp.validate(dict(policy, constraint={"max_drawdown": 0.2}))
    for change in ({"min_carg": 0.1}, {"max_cagr_degradation": True}):
        with pytest.raises(ValueError, match="Invalid"):
            cmp.validate(dict(policy, stress_constraints=change))
    start = "2026-01-04T00:00:00Z"
    cell = {
        "score_start": start,
        "cost_multiplier": 3,
        "effective_fees": {"maker": 0.0, "taker": 0.003, "stop_slip_offset": 0.0},
        "returns_sha256": "stressed",
        "candidate_sha256": "x",
        "diagnostics": {"cagr": -0.9, "max_drawdown": 0.99, "trade_count": 0},
        "signal_check": {"status": "manual"},
    }
    meta = {
        "candidate_sha256": "x",
        "evaluator_sha256": "e",
        "naughty": "v",
        "manifest": {
            "score_start": start,
            "fees": {"taker": 0.001},
            "robustness": {"cost_multipliers": [3]},
        },
        "returns_sha256": "normal",
        "scenarios": [cell],
        "diagnostics": {"cagr": 0.17, "max_drawdown": 0.1},
    }
    result = cmp.stress_checks(meta, policy)[0]
    assert not result["passed"] and result["status"] == "diagnostic_only"
    assert result["verification"] == "pending"
    policy.update(
        constraints={"min_cagr": 0.1639},
        stress_constraints={"min_cagr": 0.10, "max_drawdown": 0.2, "max_cagr_degradation": 0.30},
    )
    cmp.validate(policy)
    assert cmp.stress_checks(meta, policy)[0]["status"] == "failed"
    cell["diagnostics"].update(cagr=0.13, max_drawdown=0.15, trade_count=5)
    assert cmp.stress_checks(meta, policy)[0]["status"] == "pending"
    cell["signal_check"]["status"] = "matched"
    assert cmp.stress_checks(meta, policy)[0]["passed"]
    cell["diagnostics"]["cagr"] = 0.11
    assert not cmp.stress_checks(meta, policy)[0]["gates"]["max_cagr_degradation"]
    frame = pl.DataFrame(
        {"ts_event": np.arange(100), "net_return": np.zeros(100), "periods_per_year": 252}
    )
    report = c.compare((meta, frame), (meta, frame), policy)
    assert report["constraints"] == policy["constraints"]
    assert report["stress_constraints"] == policy["stress_constraints"]


def test_registry_rollback(case, tmp_path, monkeypatch, capsys):
    c, _, _ = case
    refresh = runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"]
    monkeypatch.setattr(sys, "argv", ["campaign.py", "init", "ema10.py"])
    c.main()
    capsys.readouterr()
    with sqlite3.connect("campaign.sqlite3") as db:
        db.execute("INSERT INTO closing_counts VALUES(7)")
    assert refresh(tmp_path)["declared_extra_trials"] == 7
    with sqlite3.connect("campaign.sqlite3") as db:
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            db.execute("DELETE FROM closing_counts")
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            db.execute("UPDATE trials SET record='{}'")
        # Simulate an older restored journal without local protections.
        db.execute("DROP TRIGGER protect_closing_counts_DELETE")
        db.execute("DROP TRIGGER protect_trials_UPDATE")
        db.execute("DELETE FROM closing_counts")
    with pytest.raises(ValueError, match="cannot decrease"):
        refresh(tmp_path)
    with sqlite3.connect("campaign.sqlite3") as db:
        db.execute("INSERT INTO closing_counts VALUES(7)")
        record = json.loads(db.execute("SELECT record FROM trials").fetchone()[0])
    for change in ({"decision": "pending"}, {"returns_sha256": None}, {"artifacts": {}}):
        with sqlite3.connect("campaign.sqlite3") as db:
            db.execute("UPDATE trials SET record=?", (json.dumps(record | change),))
        with pytest.raises(ValueError, match="Completed trial evidence"):
            refresh(tmp_path)
    with sqlite3.connect("campaign.sqlite3") as db:
        db.execute("UPDATE trials SET record=?", (json.dumps(record),))
    assert refresh(tmp_path)["declared_extra_trials"] == 7


def test_path_ranking(case, monkeypatch):
    c, ev, _ = case
    quality = ev.path_quality(
        pl.DataFrame(
            {"ts_event": np.arange(400) * 86400_000_000_000, "equity": 100 + np.arange(400)}
        ),
        100,
    )
    assert quality["positive_12m_frequency"] == 1 and quality["worst_6m_loss"] == 0
    records = [
        {"trial_id": t, "evidence": t, "decision": "review" if i else "baseline"}
        for i, t in enumerate(["T000", "T001", "T002"])
    ]

    def load(path):
        lucky = path.name == "T001"
        return {
            "diagnostics": {
                "cagr": 0.19 if lucky else 0.17,
                "time_underwater_pct": 0.7 if lucky else 0.3,
            },
            "scenarios": [
                {"cost_multiplier": 1, "diagnostics": {"cagr": 0.07 if lucky else 0.15}},
                {"cost_multiplier": 3, "diagnostics": {"cagr": -0.95}},
            ],
        }, None

    monkeypatch.setattr(c, "load_trial", load)
    monkeypatch.setattr(c, "compare", lambda *args: {"decision": "review"})
    policy = {"selection": "constrained", "ranking_objective": "maximize_start_cagr_p10"}
    report = c.rank_trials(records, policy, 0)
    assert report["finalist"] == "T002"
    assert report["ranked"][0]["score"] == pytest.approx(0.152)
    for key in ("minimize_time_underwater", "minimize_start_cagr_std"):
        policy["ranking_objective"] = key
        assert c.rank_trials(records, policy, 0)["finalist"] == "T002"


def test_execution_stress():
    replay = runpy.run_path(str(SKILL / "scripts/execution_stress.py"))["replay"]
    bars = pl.DataFrame(
        {
            "ts_event": np.arange(3) * 86400_000_000_000,
            "open": [100, 101, 105],
            "high": [101, 102, 106],
            "low": [99, 100, 99],
            "close": [100, 102, 105],
            "qty": [2, -2, 0],
            "limit": [100, None, None],
        }
    )

    def run(**kwargs):
        return replay(bars, capital=1000, fee=0, **kwargs)

    result = run()
    assert result["net_return"] == pytest.approx(0.01)
    returns = np.array([0.004, 1010 / 1004 - 1])
    assert result["sharpe"] == pytest.approx(returns.mean() / returns.std(ddof=1) * np.sqrt(365.25))
    assert result["maker_fills"] == result["market_fills"] == 1
    assert result["wiped_out"] is False
    assert run(fill_fraction=0.5)["qty_fill_rate"] == 0.5
    assert run(miss_probability=1)["sharpe"] is None
    assert run(delay_bars=2)["fill_rate"] is None
    assert run(cash_yield=0.05)["net_return"] > run()["net_return"]
    assert run(penetration=0.01)["fills"] == []
    assert run(miss_probability=1)["fills"] == []
    assert run(fill_fraction=0.5)["net_return"] == pytest.approx(0.005)
    assert run(opening_gap=-0.1)["fills"][0]["price"] == pytest.approx(90.9)
    # The fallback buys before the new market sell, with no short cash inventory.
    recovered = run(penetration=0.01, taker_fallback=True, taker_fee=0.001)
    assert [f["kind"] for f in recovered["fills"]] == ["fallback", "market"]
    assert recovered["terminal_qty"] == 0
    assert recovered["fees"] == pytest.approx(0.42)
    assert run(delay_bars=1)["terminal_qty"] == 2
    assert run(delay_bars=1)["fills"][0]["bar_ns"] == bars["ts_event"][2]
    with pytest.raises(ValueError, match="Invalid execution"):
        run(delay_bars=-1)


@pytest.mark.parametrize("limit", [10, 50])
@pytest.mark.parametrize("side", [-1, 1])
def test_execution_stress_penetration(limit, side):
    replay = runpy.run_path(str(SKILL / "scripts/execution_stress.py"))["replay"]
    bars = pl.DataFrame(
        {
            "ts_event": [0, 1],
            "open": [limit] * 2,
            "close": [limit] * 2,
            "low": [limit * 0.995] * 2,
            "high": [limit * 1.005] * 2,
            "qty": [side, 0],
            "limit": [limit, None],
        }
    )

    def run(rate, **kwargs):
        return replay(
            bars,
            capital=100,
            fee=0,
            mode="perp",
            funding_multiplier=0,
            penetration_rate=rate,
            **kwargs,
        )

    assert run(0.004)["terminal_qty"] == side
    assert run(0.006)["missed_intents"] == 1
    with pytest.raises(ValueError, match="Invalid execution"):
        run(0.004, penetration=0.01)
    for rate in (-0.01, 1, float("nan")):
        with pytest.raises(ValueError, match="Invalid execution"):
            run(rate)


def test_execution_stress_perp():
    replay = runpy.run_path(str(SKILL / "scripts/execution_stress.py"))["replay"]
    bars = pl.DataFrame(
        {
            "ts_event": [0, 1, 2, 3],
            "open": [100, 100, 90, 95],
            "high": [100, 100, 95, 100],
            "low": [100, 90, 90, 95],
            "close": [100, 90, 95, 100],
            "qty": [-2, 3, 0, 0],
            "limit": [None] * 4,
            "funding_settlement": [None, 0.1, 0.01, 0.02],
            "mark_px": [None, None, 80, None],
        }
    )

    def run(data=bars, **kwargs):
        return replay(data, mode="perp", capital=100, fee=0, **kwargs)

    # Short earns 20, flip to long earns 10. Funding precedes each fill.
    result = run()
    assert result["terminal_qty"] == 1
    assert result["funding_pnl"] == pytest.approx(1.6 - 2)
    assert result["terminal_cash"] == pytest.approx(129.6)
    assert run(funding_timing="after_fills")["funding_pnl"] == pytest.approx(18 - 0.8 - 2)
    with pytest.raises(ValueError, match="Invalid execution"):
        run(funding_timing="open")
    # The first close wipes out this leveraged long, even though it recovers.
    for qty in (10, 11):
        wiped = run(bars.with_columns(qty=pl.Series([qty, 0, 0, 0])), funding_multiplier=0)
        assert wiped["wiped_out"] is True
        assert wiped["sharpe"] is None
        assert wiped["max_drawdown"] == pytest.approx(qty / 10)
        assert wiped["terminal_cash"] == 100
    assert run(funding_multiplier=2)["net_return"] == pytest.approx(0.292)
    assert run(bars.with_columns(funding_settlement=-pl.col("funding_settlement")))[
        "funding_pnl"
    ] == pytest.approx(0.4)
    missing = bars.rename({"funding_settlement": "funding"})
    assert run(missing, funding_multiplier=0)["terminal_cash"] == 130
    with pytest.raises(ValueError, match="funding_settlement"):
        run(missing)
    with pytest.raises(ValueError, match="funding_settlement"):
        run(bars.with_columns(funding_settlement=float("inf")))
    for settings in (
        {"cash_yield": 0.1},
        {"taker_fee": -1},
        {"taker_fallback": 1},
        {"taker_slippage": 1},
        {"funding_multiplier": float("nan")},
    ):
        with pytest.raises(ValueError, match="Invalid execution"):
            run(**settings)


@pytest.mark.parametrize("side", [-1, 1])
def test_execution_stress_fallback(side):
    replay = runpy.run_path(str(SKILL / "scripts/execution_stress.py"))["replay"]
    bars = pl.DataFrame(
        {
            "ts_event": [0, 1, 2],
            "open": [100, 100, 110],
            "high": [100, 100, 110],
            "low": [100, 100, 110],
            "close": [100, 100, 110],
            "qty": [2 * side, 0, 0],
            "limit": [100, None, None],
            "funding_settlement": [None, float("nan"), 0.01],
        }
    )

    def run(**kwargs):
        return replay(
            bars,
            mode="perp",
            capital=1000,
            fee=0.001,
            taker_fee=0.002,
            taker_slippage=0.01,
            taker_fallback=True,
            **kwargs,
        )

    result = run(fill_fraction=0.5)
    assert result["maker_fills"] == result["fallback_fills"] == 1
    assert result["attempted_intents"] == 1 and result["missed_intents"] == 0
    assert result["fill_rate"] == result["qty_fill_rate"] == 1
    first, second = result["fills"]
    assert first["kind"] == "limit" and first["qty"] == side
    assert second["kind"] == "fallback" and second["qty"] == side
    assert second["intent_ns"] == 0 and second["bar_ns"] == 2
    price = 110 * (1 + side * 0.01)
    assert second["price"] == pytest.approx(price)
    assert result["fees"] == pytest.approx(0.1 + price * 0.002)
    assert result["funding_pnl"] == pytest.approx(-side * 1.1)
    assert result["terminal_cash"] == pytest.approx(1000 + side * 8.9 - 1.1 - result["fees"])
    assert len(run()["fills"]) == 1
    for settings in ({"miss_probability": 1}, {"penetration": 1}):
        (fallback,) = run(**settings)["fills"]
        assert fallback["kind"] == "fallback" and fallback["qty"] == 2 * side
    delayed = run(delay_bars=1, miss_probability=1)
    assert delayed["fills"] == []
    assert delayed["missed_intents"] == 1
    assert delayed["pending_fallback_qty"] == 2 * side


@pytest.mark.parametrize(("zero_fees", "decline"), [(False, False), (True, False), (False, True)])
def test_verification_to_promotion(case, tmp_path, monkeypatch, capsys, zero_fees, decline):
    c, _, raw = case

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    prices = 1000 + np.arange(raw.height) * 0.1
    bars = raw.with_columns(
        open=pl.Series(prices),
        high=pl.Series(prices + 1),
        low=pl.Series(prices - 1),
        close=pl.Series(prices),
    )
    freeze(
        bars.head(240),
        mechanism="test inventory",
        fees={"maker": 0, "taker": 0 if zero_fees else 0.0005},
        compare_baseline=False,
        holdout_constraints={"max_drawdown": 0.2},
        robustness={"cost_multipliers": [2], "execution_models": ["no_touch", "partial"]},
        parameter_grid={
            "parameter": "quantity",
            "values": {"T000": 1, "T001": 2, "T002": 3},
            "max_drop": 1.0,
        },
    )
    gates = json.loads(Path("gates.json").read_text())
    for k in ("min_sharpe", "min_sharpe_gain", "max_drawdown_increase"):
        del gates[k]
    gates.update(
        selection="constrained",
        objective="maximize_cagr",
        min_cagr=0,
        ranking_objective="minimize_volatility",
        constraints={"max_drawdown": 0.2},
        block_bars=[4],
        known_lags=[5, 10, 15],
    )
    Path("gates.json").write_text(json.dumps(gates))
    for i in range(4):
        Path(f"s{i}.py").write_text(
            "import naughty as nt\n"
            f"strategy=nt.Strategy('s{i}').long(enter=nt.close>0)"
            f".size(qty={i + 1}).max_hold('500b')\n"
        )
    manifest = json.loads(Path("manifest.json").read_text())
    manifest["research"]["screen_budget"] = 1
    Path("manifest.json").write_text(json.dumps(manifest))
    cli("init", "s0.py")
    for i in (1, 2, 3):
        cli("run", f"s{i}.py", "adjust inventory")
    assert cli("rank", "--extra-trials", "0")["finalist"] is None
    assert cli("audit")["promotion"] == "pending"
    Path("notes").write_text("Fixture review of all checks")

    def attest(trial, topic, verdict="accept"):
        return cli("attest", trial, topic, verdict, "notes", "--reviewer", "fixture")

    attest("T000", "signals")
    attest("T001", "signals")
    attest("T002", "signals")
    attest("T003", "signals", "reject")
    with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
        attest("T002", "signals")
    rank = cli("rank", "--extra-trials", "0")
    approved = cli("recheck", "T001", "--extra-trials", "0")
    if zero_fees:
        assert rank["finalist"] is None
        assert approved["stress_status"] == "ineffective"
        assert not approved["scenarios"][0]["passed"]
        assert approved["scenarios"][0]["effect"] == "ineffective"
        assert cli("audit")["promotion"] == "pending"
        return
    assert rank["finalist"] == "T001"
    assert approved["eligibility"] == "review"
    assert approved["signal_verification"] == "attested"
    assert approved["selection_bias"]["nominal"] == 4
    assert cli("recheck", "T003", "--extra-trials", "0")["eligibility"] == "blocked"
    assert c.load_trial(Path("evidence/T001"))[0]["signal_check"]["status"] == "manual"
    bars.slice(180, 61).write_parquet("short.parquet")
    bars.slice(180).write_parquet("hold.parquet")
    with pytest.raises(ValueError, match="Holdout requires"):
        cli("holdout", "T001", "short.parquet", "--extra-trials", "0")
    assert cli("audit")["campaign_state"] == "exposed"
    with pytest.raises(ValueError, match="exposed"):
        cli("run", "s3.py", "attempt after exposure")
    with pytest.raises(ValueError, match="exposed"):
        cli("holdout", "T001", "hold.parquet", "--extra-trials", "0")
    assert len(cli("status")["inspections"]) == 1
    cli("adjudicate", "1", "resume", "notes", "--reviewer", "fixture")
    with pytest.raises(ValueError, match="unresolved"):
        cli("adjudicate", "1", "retire", "notes", "--reviewer", "fixture")
    cli("run", "s3.py", "permitted after adjudication")
    cli("screen", "reserve", "m", "forecast", "notes", "--alternatives", "1")
    cli("screen", "finish", "S001", "--status", "rejected")
    cli("holdout", "T001", "hold.parquet", "--extra-trials", "0")
    for topic in ("rationale", "control", "search", "robustness", "unseen", "holdout_signals"):
        if topic == "robustness":
            Path("notes").write_text(
                json.dumps(
                    {
                        "parameters": "Quantity neighbors T000 and T002",
                        "alternative_samples": "Separate synthetic market fixture",
                        "execution": "Inspected order replay",
                        "point_in_time": "Synthetic universe and clocks",
                        "inference": {
                            **cli("status")["inference_record"],
                            "decision": "insufficient_evidence" if decline else "override",
                            "justification": "No applicable null"
                            if decline
                            else "Fixture accepts uncalibrated dependence risk",
                        },
                    }
                )
            )
            saved = Path("notes").read_text()
            details = json.loads(saved)
            for key, value in (
                ("nominal_confidence", 0.95),
                ("empirical_coverage", 0.999),
                ("decision", "accept"),
                ("justification", " "),
                ("comparison_sha256", "wrong"),
            ):
                invalid = {**details, "inference": {**details["inference"], key: value}}
                Path("notes").write_text(json.dumps(invalid))
                with pytest.raises(ValueError, match=r"[Ii]nference"):
                    attest("T001", topic)
            details["inference"] = "Looks fine."
            Path("notes").write_text(json.dumps(details))
            with pytest.raises(ValueError, match="inference"):
                attest("T001", topic)
            Path("notes").write_text(saved)
        attest("T001", topic)
    if decline:
        assert cli("status")["inference_status"] == "insufficient_evidence"
        assert cli("audit")["promotion"] == "blocked"
        return
    assert cli("audit")["promotion"] == "pending"
    refresh = runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"]
    refresh(tmp_path)
    report = cli("audit", "--registry", "registry.sqlite3")
    robustness = report["questions"]["robustness"]
    assert report["inference_status"] == "undercoverage_risk"
    assert report["calibration_coverage"] is None and report["promotion_requires_review"]
    assert robustness["inference_reviewed"]
    assert report["inference_decision"] == "override"
    assert robustness["cost_shock"]
    assert [r["decision"] for r in report["inspections"]] == ["resume", "sealed"]
    assert [r["effect"] for r in robustness["shocks"]] == [
        "applied",
        "insensitive",
        "insensitive",
    ]
    assert report["promotion"] == "eligible", report["questions"]
    with pytest.raises(ValueError, match="Campaign closed"):
        cli("screen", "finish", "S001", "--status", "error")
    with sqlite3.connect("registry.sqlite3") as db:
        db.execute("DELETE FROM history WHERE event='screen/S001'")
    assert cli("audit", "--registry", "registry.sqlite3")["promotion"] == "pending"
    refresh(tmp_path)
    assert report["questions"]["control"]["review"]["evidence"] == "Fixture review of all checks"
    assert report["questions"]["robustness"]["execution_models"] == ["no_touch", "partial"]
    with sqlite3.connect("registry.sqlite3") as db:
        db.execute(
            "INSERT INTO inspections SELECT 'other',seq,trial,snapshot,recorded FROM inspections"
        )
    assert cli("audit", "--registry", "registry.sqlite3")["promotion"] == "blocked"


def test_information_clocks_and_sample_reuse(case):
    c, ev, raw = case
    timestamps = raw["timestamp"].dt.epoch("ns")
    snapshot = raw.with_columns(published_ns=timestamps, revision_ns=timestamps)
    ev.validate_availability(snapshot, ["published_ns"])
    with pytest.raises(ValueError, match="Missing point-in-time"):
        ev.validate_availability(snapshot, ["membership_known_ns"])
    with pytest.raises(ValueError, match="Future information"):
        ev.validate_availability(snapshot.with_columns(revision_ns=timestamps + 1), [])
    with pytest.raises(ValueError, match="Revision before"):
        ev.validate_availability(snapshot.with_columns(revision_ns=timestamps - 1), [])
    meta = {
        "scored_bars": 100,
        "scenarios": [
            {"scored_bars": 90, "cost_multiplier": 1},
            {"scored_bars": 100, "cost_multiplier": 2},
        ],
    }
    report = c.integrity.diversity(meta)
    assert report["disjoint_windows"] == 1 and report["windows"] == 2
    assert report["reused_bar_fraction"] == pytest.approx(90 / 190)
    meta["scenarios"][0]["scored_bars"] = 100
    with pytest.raises(ValueError, match="Duplicate"):
        c.integrity.diversity(meta)


def test_inspection_retirement(case, monkeypatch, capsys):
    c, _, _ = case

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    cli("init", "ema10.py")
    # A crash after logging exposure, before deciding whether to seal.
    with sqlite3.connect("campaign.sqlite3") as db:
        db.execute("INSERT INTO inspections(trial,snapshot,extra) VALUES('T001','abc',0)")
    assert cli("status")["campaign_state"] == "exposed"
    Path("reason").write_text(" ")
    with pytest.raises(ValueError, match="written exposure"):
        cli("adjudicate", "1", "resume", "reason", "--reviewer", "fixture")
    Path("reason").write_text("Results viewed before registration")
    cli("adjudicate", "1", "retire", "reason", "--reviewer", "fixture")
    assert cli("status")["campaign_state"] == "retired"
    assert cli("audit")["promotion"] == "blocked"
    with pytest.raises(ValueError, match="retired"):
        cli("run", "ema10.py", "should not run")
    with (
        sqlite3.connect("campaign.sqlite3") as db,
        pytest.raises(sqlite3.IntegrityError, match="Immutable"),
    ):
        db.execute("DELETE FROM resolutions")


@pytest.mark.usefixtures("case")
def test_same_start_stress_reference():
    cmp = importlib.import_module("compare")
    manifest = {
        "score_start": "2026-01-04T00:00:00Z",
        "holdout_start": "2026-01-11T00:00:00Z",
        "fees": {"maker": -0.0002, "taker": 0},
        "robustness": {"cost_multipliers": [2], "start_dates": ["2026-01-05T00:00:00Z"]},
    }
    scenarios: list[dict[str, object]] = [
        {
            "score_start": cell.score_start,
            "cost_multiplier": cell.cost_multiplier,
            "candidate_sha256": "x",
            "signal_check": {"status": "matched"},
            "diagnostics": {"trade_count": 1, "max_drawdown": 0.01},
            "effective_fees": {
                "maker": -0.0002 / cell.cost_multiplier,
                "taker": 0,
                "stop_slip_offset": 0,
            },
            "returns_sha256": "later",
        }
        for cell in cmp.scenarios(manifest)
    ]
    meta = {
        "manifest": manifest,
        "candidate_sha256": "x",
        "scenarios": scenarios,
        "returns_sha256": "original",
    }
    policy = {"constraints": {"max_drawdown": 0.2}}
    checks = cmp.stress_checks(meta, policy)
    assert checks[0]["effect"] == "applied"
    assert checks[-1]["effect"] == "insensitive"
    fees = scenarios[-1]["effective_fees"]
    assert isinstance(fees, dict)
    fees["maker"] = -0.0002
    assert cmp.stress_checks(meta, policy)[-1]["status"] == "ineffective"


@pytest.mark.parametrize("method", ["moving", "circular", "stationary"])
def test_paired_bootstrap_matches_raw_resampling(case, method):
    cmp = importlib.import_module("compare")
    n, block, draws = 37, 5, 100
    pair = np.random.default_rng(9).normal(0, 0.01, (n, 2))
    policy = {"bootstrap_method": method, "seed": 13, "draws": draws, "objective": "maximize_cagr"}
    rng = np.random.default_rng(13)
    if method == "stationary":
        restart = rng.random((draws, n)) < 1 / block
        restart[:, 0] = True
        starts = iter(rng.integers(n, size=restart.sum()))
        index = np.empty((draws, n), dtype=int)
        for i, j in np.ndindex(index.shape):
            index[i, j] = next(starts) if restart[i, j] else (index[i, j - 1] + 1) % n
    else:
        stop = n if method == "circular" else n - block + 1
        starts = rng.integers(stop, size=(draws, (n + block - 1) // block))
        index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    raw = pair[index]
    for objective, scores in (
        ("maximize_cagr", (1 + raw).prod(axis=1) - 1),
        ("maximize_sharpe", raw.mean(axis=1) / raw.std(axis=1, ddof=1) * np.sqrt(252)),
    ):
        policy["objective"] = objective
        actual = cmp.bootstrap_bounds(pair, block, 252, policy, quantile=0.05, years=1)
        expected = np.quantile([scores[:, 1] - scores[:, 0], scores[:, 1]], 0.05, axis=1)
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_bootstrap_seasonal_reference_matches_campaign(case, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    lab = importlib.import_module("research_dependence")
    cmp = importlib.import_module("compare")
    seed = 101001
    row = lab.measure((seed, "weekly", 2000))
    x = lab.path(seed, "weekly")
    pair = np.column_stack((np.zeros(len(x)), np.expm1(x)))
    policy = {"objective": "maximize_cagr", "draws": 2000, "seed": seed}
    for key, block in (("4", 4), ("16", 16), ("auto", row["auto"])):
        for j, q in enumerate((0.05, 0.025)):
            bound, _ = cmp.bootstrap_bounds(
                pair, block, 365.25, policy, quantile=q, years=len(x) / 365.25
            )
            assert bound == pytest.approx(np.expm1(365.25 * row["bounds"][key][j]), abs=1e-12)


def test_bootstrap_calibration_veto(case):
    c, _, _ = case
    n = 256
    meta = {
        "manifest": {"timeframe": "1d"},
        "evaluator_sha256": "e",
        "naughty": "v",
        "signal_check": {"status": "matched"},
        "diagnostics": {"max_drawdown": 0.01},
    }

    def trial(gain):
        return meta, pl.DataFrame(
            {
                "ts_event": np.arange(n) * 86400_000_000_000,
                "periods_per_year": 365.25,
                "net_return": np.tile([gain + 0.0001, gain - 0.0001], n // 2),
            }
        )

    policy = dict(
        json.loads(Path("gates.json").read_text()),
        objective="maximize_cagr",
        min_cagr_gain=0,
        budget=1,
        draws=2000,
        block_bars=[42],
        known_lags=[21],
    )
    del policy["min_sharpe"], policy["min_sharpe_gain"]
    runs = trial(0), trial(0.001)
    assert c.compare(*runs, policy)["eligibility"] == "review"
    spec = {"lag": 21, "rho": 0.8, "seed": 91200, "replications": 1000}
    for bad in (
        dict(spec, lag=True),
        dict(spec, rho=1),
        dict(spec, replications=999),
        dict(spec, hits=1000),
    ):
        with pytest.raises(ValueError, match="calibration"):
            c.validate(dict(policy, calibration=bad))
    cmp = importlib.import_module("compare")
    records = []
    for i, (_, frame) in enumerate(runs):
        records.append(
            nt.validation.CandidateRecord(
                run_order=i,
                candidate_id=str(i),
                source_kind="backtest",
                strategy_name="synthetic",
                params={},
                params_json="{}",
                timeframe="1d",
                periods_per_year=365.25,
                initial_capital=1,
                sharpe=0,
                total_return=0,
                fee_drag_pct=0,
                total_commissions=0,
                total_funding_pnl=0,
                data_fingerprint="same",
                code_version="fixture",
                recorded_at_utc="2026-01-01T00:00:00Z",
                ts_event=frame["ts_event"].to_numpy(),
                net_returns=frame["net_return"].to_numpy(),
            )
        )
    meta["candidate_sha256"] = "fixture"
    path = nt.validation.ReturnLedger(tuple(records)).save("pool.parquet")
    report = cmp.compare_pooled(*runs, dict(policy, calibration=spec), [path])
    adjusted = report.pop("effective_trials")
    assert adjusted["sensitivity_only"] and adjusted["tail"] > report["tail"]
    assert adjusted["inference_status"] == "insufficient_evidence"
    assert adjusted["eligibility"] == "blocked"
    assert adjusted["decision"] == "inconclusive"
    assert report == c.compare(*runs, dict(policy, calibration=spec))
    assert report["inference_status"] == "insufficient_evidence"
    assert report["eligibility"] == "blocked"
    assert report["decision"] == "inconclusive"
    assert report["calibration"]["interval_95"][1] < 0.85
    assert report["calibration"]["hits"] / 1000 == report["calibration_coverage"]
    evidence = dict(
        c.integrity.inference_record(report), decision="override", justification="override attempt"
    )
    with pytest.raises(ValueError, match="insufficient_evidence"):
        c.integrity.validate_inference(evidence, report)


@pytest.mark.parametrize(
    ("hits", "expected", "decision"),
    [
        (990, "within_tolerance", "accept"),
        (955, "inconclusive", "override"),
        (900, "insufficient_evidence", "insufficient_evidence"),
    ],
)
def test_bootstrap_calibration_policy(case, monkeypatch, hits, expected, decision):
    c, _, _ = case
    cmp = importlib.import_module("compare")
    monkeypatch.setattr(cmp, "reference_counts", lambda *_: (hits, 950))
    policy = {"calibration": {"lag": 1, "rho": 0, "replications": 1000, "seed": 1}}
    report: dict[str, object] = {
        "policy": policy,
        "bootstrap_method": "circular",
        "nominal_confidence": 0.975,
        "inference_risks": [],
    }
    cmp.calibrate(report, 256, 1, 0.025, {"sha256": "first"})
    calibration = report["calibration"]
    assert isinstance(calibration, dict)
    assert calibration["status"] == expected
    assert calibration["minimum_coverage"] == pytest.approx(0.955)
    evidence = dict(
        c.integrity.inference_record(report), decision=decision, justification="Fixture"
    )
    assert c.integrity.validate_inference(evidence, report) == decision
    cmp.calibrate(report, 256, 1, 0.025, {"sha256": "different"})
    with pytest.raises(ValueError, match="frozen comparison"):
        c.integrity.validate_inference(evidence, report)


@pytest.mark.parametrize(("budget", "minimum"), [(25, 995), (26, 1034), (64, 2494), (100, 3877)])
def test_calibration_preflight(case, budget, minimum):
    c, _, _ = case
    cmp = importlib.import_module("compare")
    policy = json.loads(Path("gates.json").read_text())
    del policy["min_sharpe"], policy["min_sharpe_gain"]
    policy.update(
        objective="maximize_cagr",
        budget=budget,
        draws=200000,
        min_cagr_gain=0,
        calibration={"lag": 21, "rho": 0.8, "seed": 1, "replications": 1000},
    )
    q = cmp.tail(policy)
    plan = cmp.calibration_plan(q)
    assert plan["minimum_feasible_replications"] == minimum
    assert plan["required_replications"] == max(1000, minimum)
    assert (
        (minimum - 1) / (minimum - 1 + 1.96**2)
        < plan["minimum_coverage"]
        <= minimum / (minimum + 1.96**2)
    )
    n = plan["recommended_replications"]
    # Independent enumeration of the Wilson acceptance region and binomial mass.
    mass = (1 - q) ** n
    power = 0.0
    for misses in range(n):
        p = 1 - misses / n
        lower = (p + 1.96**2 / (2 * n) - 1.96 * np.sqrt((p * (1 - p) + 1.96**2 / (4 * n)) / n)) / (
            1 + 1.96**2 / n
        )
        if lower < plan["minimum_coverage"]:
            break
        power += mass
        mass *= (n - misses) / (misses + 1) * q / (1 - q)
    assert power >= 0.80
    assert power == pytest.approx(plan["power_at_recommendation"])
    configured = cmp.calibration_plan(q, n)
    assert power == pytest.approx(configured["power_at_configured_replications"])
    assert configured["power_warning"] is None
    if minimum > 1000:
        with pytest.raises(ValueError, match=f"Infeasible calibration.*{minimum}.*{n}"):
            c.preflight_init(Path("missing.py"), policy)
        policy["calibration"]["replications"] = minimum
    c.validate(policy)
    corrected = c.apply_cli_overrides(policy, extra_trials=50)
    c.validate(corrected)
    assert corrected["calibration"]["replications"] > policy["calibration"]["replications"]


def test_frozen_edge_persistence(case):
    cmp = importlib.import_module("compare")
    n = 64
    signal = np.tile([1.0, -1.0], n // 2)
    close = np.exp(np.r_[0, np.cumsum(signal[:-1] * 0.01)])
    frame = pl.DataFrame(
        {"market_volume": np.arange(n), "market_close": close, "decision_score": signal}
    )
    spread = np.repeat([0.002, 0.0], n // 2) + signal * 0.0001
    pair = np.column_stack([np.zeros(n), spread])
    result = cmp.edge_persistence(pair, frame, 5)
    assert result["diagnostic_only"]
    assert result["peak_cusum_split"] == 32
    assert result["recent_minus_historical"] == pytest.approx(-0.002)
    assert result["rolling"][0]["mean_excess"] == pytest.approx(0.002)
    assert result["rolling"][-1]["mean_excess"] == pytest.approx(0)
    assert all(x["next_bar_ic"] == pytest.approx(1.0) for x in result["rolling"])
    regimes = result["regimes"]["volume"]
    assert regimes["above"]["without_regime"] == regimes["at_or_below"]["mean_excess"]
    # Direct Bartlett covariance matrix for the fixed midpoint contrast.
    weights = signal * 0.0001 / 32 * np.repeat([-1, 1], 32)
    kernel = np.maximum(0, 1 - np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / 5)
    assert result["hac_standard_error"] == pytest.approx(np.sqrt(weights @ kernel @ weights))
    flat = cmp.edge_persistence(np.zeros_like(pair), pl.DataFrame(), 5)
    assert flat["peak_cusum_split"] is None and flat["regimes"] is None
    assert all(x["next_bar_ic"] is None for x in flat["rolling"])


def test_calibration_preflight_before_reservation(case, monkeypatch, capsys):
    c, _, _ = case
    path = Path("gates.json")
    policy = json.loads(path.read_text())
    del policy["min_sharpe"], policy["min_sharpe_gain"]
    policy.update(
        objective="maximize_cagr",
        budget=64,
        draws=65000,
        min_cagr_gain=0,
        calibration={"lag": 21, "rho": 0.8, "seed": 1, "replications": 1000},
    )
    monkeypatch.setattr(sys, "argv", ["campaign.py", "init", "ema10.py"])
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="2494"):
        c.main()
    assert not Path("campaign.sqlite3").exists()
    assert not Path("evidence/T000").exists()
    policy["calibration"]["replications"] = 2494
    path.write_text(json.dumps(policy))
    c.main()
    output = capsys.readouterr()
    plan = json.loads(output.out)["initial_calibration_plan"]
    assert plan["configured_replications"] == 2494
    assert plan["power_at_configured_replications"] == pytest.approx((1 - 0.05 / 65) ** 2494)
    assert plan["power_warning"] and plan["target_power"] == 0.80
    assert plan["estimated_uncached_seconds"] > 0
    assert plan["pilot_replications"] == 3
    assert plan["required_replications"] == 2494
    assert str(plan["recommended_replications"]) in output.err


def test_calibration_cache_process_reuse_and_checksum(case):
    cmp = importlib.import_module("compare")
    # Race two independent interpreters. Exactly one should execute the cold path.
    script = """
import compare, time
from pathlib import Path
def simulate(*args):
    with Path('calls').open('a') as log:
        print('computed', file=log)
    time.sleep(0.3)
    return 970, 710
compare.reference_counts = simulate
print(compare.cached_reference({'calibration': {'replications': 1000}}, 256, 1., .025, {}, 'v'))
"""
    workers = [
        subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    output = [p.communicate(timeout=60)[0] for p in workers]
    assert all(p.returncode == 0 for p in workers)
    assert output[0] == output[1]
    assert Path("calls").read_text().splitlines() == ["computed"]
    with sqlite3.connect(cmp.CACHE) as db:
        assert db.execute("SELECT COUNT(*) FROM calibration").fetchone() == (1,)
        db.execute("UPDATE calibration SET hits=1000")
    with pytest.raises(ValueError, match="checksum mismatch"):
        cmp.cached_reference({"calibration": {"replications": 1000}}, 256, 1.0, 0.025, {}, "v")


def test_calibration_cache_design_and_rollback(case, monkeypatch):
    cmp = importlib.import_module("compare")
    policy = {"seed": 1, "calibration": {"seed": 2, "replications": 1000}}
    calls = []

    def simulate(*args):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        return 940, 700

    monkeypatch.setattr(cmp, "reference_counts", simulate)

    def replay(**kw):
        return cmp.cached_reference(
            **(
                {
                    "policy": policy,
                    "n": 256,
                    "years": 1.0,
                    "quantile": 0.025,
                    "manifest": {},
                    "evaluator": "v",
                }
                | kw
            )
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        replay()
    first = replay()
    assert replay(policy=dict(reversed(list(policy.items())))) == first
    assert len(calls) == 2
    keys = {
        first[0],
        replay(n=257)[0],
        replay(years=1.1)[0],
        replay(quantile=0.02)[0],
        replay(manifest={"sha256": "new"})[0],
        replay(evaluator="new")[0],
        replay(policy=dict(policy, seed=10))[0],
        replay(policy=dict(policy, calibration=dict(policy["calibration"], seed=22)))[0],
    }
    monkeypatch.setattr(cmp, "IMPLEMENTATION", dict(cmp.IMPLEMENTATION, stats="other"))
    keys.add(replay()[0])
    monkeypatch.setattr(cmp.nt, "__version__", "other")
    keys.add(replay()[0])
    assert len(keys) == 10 and len(calls) == 11
    for _ in range(2):
        assert cmp.reference_hits(json.dumps(policy), 256, 1.0, 0.025) == 940
    assert len(calls) == 12


def test_edge_persistence_reliability(case, monkeypatch):
    cmp = importlib.import_module("compare")
    x = np.random.default_rng(5).normal(0, 0.01, 256)
    pair = np.column_stack((np.zeros(256), x))
    diagnostic = cmp.edge_persistence(pair, pl.DataFrame(), 48)
    assert diagnostic["blocks_per_half"] == pytest.approx([128 / 48] * 2)
    assert diagnostic["uncertainty_status"] == "unreliable"
    assert diagnostic["reference_calibration"] is None
    assert not diagnostic["significance_test_supported"]
    assert (
        cmp.edge_persistence(pair, pl.DataFrame(), 4, dependence=True)["uncertainty_status"]
        == "unreliable"
    )
    report = {
        "policy": {"calibration": {"replications": 1000}},
        "bootstrap_method": "circular",
        "nominal_confidence": 0.975,
        "inference_risks": [],
        "edge_persistence": cmp.edge_persistence(pair, pl.DataFrame(), 4),
        "decision": "review",
    }
    monkeypatch.setattr(cmp, "reference_counts", lambda *_: (990, 700))
    cmp.calibrate(report, 256, 1.0, 0.025, {})
    result = report["edge_persistence"]
    assert result["uncertainty_status"] == "unreliable"
    assert result["reference_calibration"]["empirical_coverage"] == 0.7
    assert result["reference_calibration"]["interval_95"][1] < 0.95
    assert (
        report["calibration_coverage"] == 0.99 and report["inference_status"] == "within_tolerance"
    )
    assert report["decision"] == "review"


@pytest.mark.parametrize(
    ("selection", "metric"),
    [("paired", "cagr"), ("constrained", "cagr"), ("constrained", "sharpe")],
)
def test_cash_benchmark(case, monkeypatch, capsys, selection, metric):
    c, _, raw = case
    prices = pl.Series(1000 + np.arange(240) * 0.5)
    freeze(raw.head(240).with_columns(open=prices, high=prices + 1, low=prices - 1, close=prices))
    path = Path("gates.json")
    policy = json.loads(path.read_text())
    del policy["min_sharpe_gain"], policy["min_sharpe"]
    policy.update(selection=selection, objective=f"maximize_{metric}", min_trades=1, block_bars=[4])
    if selection == "paired":
        policy.update(min_cagr_gain=0, max_drawdown_increase=0.01)
    else:
        del policy["max_drawdown_increase"]
    path.write_text(json.dumps(policy))
    Path("cash.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('cash').long(enter=nt.close<0).size(qty=1)\n"
    )

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    baseline = cli("init", "cash.py")
    assert baseline["decision"] == "baseline" and baseline["scores"]["trade_count"] == 0
    assert baseline["scores"]["sharpe"] is None
    assert (
        json.loads((Path(baseline["evidence"]) / "result.json").read_text())["diagnostics"][
            "sharpe"
        ]
        is None
    )
    extra_args = ()
    if selection == "constrained" and metric == "sharpe":
        with pytest.raises(ValueError, match="undefined sharpe"):
            cli("run", "ema10.py", "missing prediction")
        extra_args = ("--prediction", "maximize_cagr")
    report = cli("run", "ema10.py", "test active strategy", *extra_args)["comparison"]
    assert report["sharpe"][0] is None and report["sharpe"][1] is not None
    assert report["gates"]["trades"] and report["decision"] == "review"
    if selection == "constrained" and metric == "sharpe":
        assert report["falsification"]["control_value"] == 0
        assert report["falsification"]["outcome"] == "supported"
    if selection == "constrained":
        assert cli("rank", "--extra-trials", "0")["finalist"] == "T001"
    if metric == "cagr":
        assert report["cagr"][0] == 0
    inactive = cli("run", "cash.py", "test inactive candidate", *extra_args)["comparison"]
    assert inactive["decision"] == "reject" and not inactive["gates"]["trades"]


def test_calibration_failure_finish(case, monkeypatch, capsys):
    c, _, _ = case
    cmp = importlib.import_module("compare")
    path = Path("gates.json")
    policy = json.loads(path.read_text())
    del policy["min_sharpe"], policy["min_sharpe_gain"]
    policy.update(
        objective="maximize_cagr",
        budget=2,
        draws=4000,
        min_cagr_gain=0,
        calibration={"lag": 5, "rho": 0.8, "seed": 1, "replications": 1000},
    )
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(cmp, "reference_counts", lambda *args: (947, 800))

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    cli("init", "ema50.py")
    first = cli("run", "ema10.py", "warm cache")
    with sqlite3.connect(cmp.CACHE) as db:
        db.execute("UPDATE calibration SET hits=999")
    with pytest.raises(cmp.CalibrationError, match="checksum mismatch"):
        cli("run", "ema50.py", "last slot")
    pending = cli("status")
    assert pending["decision"] == "calibration_pending" and pending["remaining"] == 0
    assert "checksum mismatch" in pending["error"]
    evidence = Path(pending["evidence"]) / "result.json"
    original = evidence.read_bytes()
    monkeypatch.setattr(c, "evaluate", lambda *args: pytest.fail("duplicate evaluation"))
    with pytest.raises(ValueError, match="pending trial"):
        cli("run", "ema10.py", "blocked")
    with pytest.raises(ValueError, match="finish"):
        cli("error", "T002", "discard")
    with pytest.raises(cmp.CalibrationError):
        cli("finish", "T002")
    cmp.CACHE.rename("quarantine")
    cmp.CACHE.write_bytes(b"damaged SQLite header" * 100)
    with pytest.raises(cmp.CalibrationError, match="not a database"):
        cli("finish", "T002")
    cmp.CACHE.unlink()
    evidence.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="Evidence changed"):
        cli("finish", "T002")
    evidence.write_bytes(original)
    with monkeypatch.context() as mp:
        mp.setitem(cmp.IMPLEMENTATION, "compare", "changed")
        with pytest.raises(ValueError, match="original calibration design"):
            cli("finish", "T002")
    recovered = cli("finish", "T002")
    assert recovered["trial"] == "T002" and recovered["used"] == 2
    assert recovered["error"] is None and recovered["decision"] in (
        "reject",
        "review",
        "inconclusive",
    )
    assert recovered["comparison"]["calibration"] == first["comparison"]["calibration"]
    with sqlite3.connect(cmp.CACHE) as db:
        db.execute("UPDATE calibration SET hits=999")
    with pytest.raises(cmp.CalibrationError, match="checksum mismatch"):
        cli("recheck", "T002", "--extra-trials", "0")
    message = capsys.readouterr().err
    assert "campaign.py recheck T002 --extra-trials 0" in message
    assert "finish" not in message
    cmp.CACHE.rename("quarantine-recheck")
    assert cli("recheck", "T002", "--extra-trials", "0")["calibration"]["hits"] == 947
    with pytest.raises(ValueError, match="Budget exhausted"):
        cli("run", "ema10.py", "blocked")
    with sqlite3.connect("campaign.sqlite3") as db:
        assert db.execute("SELECT trial FROM calibration_failures").fetchall() == [("T002",)]
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            db.execute("DELETE FROM calibration_failures")


def test_cash_benchmark_control_audit_end_to_end(case, tmp_path, monkeypatch, capsys):
    c, _, raw = case
    prices = pl.Series(1000 + np.arange(raw.height) * 0.5)
    bars = raw.with_columns(open=prices, high=prices + 1, low=prices - 1, close=prices)
    freeze(
        bars.head(240),
        mechanism="trend following vs cash",
        compare_baseline=True,
        holdout_constraints={"max_drawdown": 0.2},
        fees={"maker": 0, "taker": 0.0002},
        robustness={"cost_multipliers": [2]},
    )
    bars.write_parquet("hold.parquet")
    path = Path("gates.json")
    policy = json.loads(path.read_text())
    del policy["min_sharpe_gain"], policy["max_drawdown_increase"]
    policy.update(
        selection="constrained",
        objective="maximize_sharpe",
        min_sharpe=0.0,
        min_trades=1,
        block_bars=[4],
        stress_constraints={"max_drawdown": 0.2},
    )
    path.write_text(json.dumps(policy))
    Path("cash.py").write_text(
        "import naughty as nt\nstrategy=nt.Strategy('cash').long(enter=nt.close<0).size(qty=1)\n"
    )

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    baseline = cli("init", "cash.py")
    assert baseline["scores"]["sharpe"] is None
    assert (
        json.loads((Path(baseline["evidence"]) / "result.json").read_text())["diagnostics"][
            "sharpe"
        ]
        is None
    )
    with pytest.raises(ValueError, match="undefined sharpe"):
        cli("run", "ema10.py", "missing explicit prediction")
    assert not (Path("evidence/T001")).exists()

    run = cli("run", "ema10.py", "active vs cash", "--prediction", "maximize_cagr")
    exp = run["comparison"]["falsification"]
    assert exp["prediction"] == "maximize_cagr"
    assert exp["control_value"] == 0 and exp["outcome"] == "supported"
    assert cli("rank", "--extra-trials", "0")["finalist"] == "T001"

    cli("holdout", "T001", "hold.parquet", "--extra-trials", "0")
    Path("note.txt").write_text("Fixture review")
    with pytest.raises(ValueError, match="baseline holdout evaluation"):
        cli("attest", "T001", "unseen", "accept", "note.txt", "--reviewer", "fixture")

    cli("holdout", "T000", "hold.parquet")
    # Defense in depth: audit() must never pass a control check with undefined/None metrics.
    with sqlite3.connect("campaign.sqlite3") as db:
        records = c.rows(db)
        ho_records = c.holdout_rows(db)
    corrupted = json.loads(records[1]["gates"])
    corrupted["falsification"] = {
        **corrupted["falsification"],
        "control_value": None,
        "outcome": "supported",
    }
    tampered_records = [records[0], {**records[1], "gates": json.dumps(corrupted)}]
    ho_with_control_review = [
        {
            **ho_records[0],
            "reviews": {"control": {"verdict": "accept", "reviewer": "fixture"}},
        },
        ho_records[1],
    ]
    manifest = json.loads(Path("manifest.json").read_text())
    audit_bad = c.integrity.audit(
        tampered_records,
        ho_with_control_review,
        manifest,
        policy,
        c.load_trial,
        c.meets_limits,
        None,
        [],
    )
    assert audit_bad["questions"]["control"]["status"] == "pending"

    for topic in ("rationale", "control", "search", "robustness", "unseen"):
        if topic == "robustness":
            Path("note.txt").write_text(
                json.dumps(
                    {
                        "parameters": "Single EMA baseline check",
                        "alternative_samples": "Synthetic holdout fixture",
                        "execution": "Cost shock applied",
                        "point_in_time": "Synthetic clocks",
                        "inference": {
                            **cli("status")["inference_record"],
                            "decision": "override",
                            "justification": "Synthetic control-audit fixture",
                        },
                    }
                )
            )
        else:
            Path("note.txt").write_text("Fixture review")
        cli("attest", "T001", topic, "accept", "note.txt", "--reviewer", "fixture")
    runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"](tmp_path)
    report = cli("audit", "--registry", "registry.sqlite3")
    assert report["questions"]["control"]["status"] == "passed"
    assert report["promotion"] == "eligible"


def test_extra_trials_no_double_count_in_audit_and_registry(case, tmp_path, monkeypatch, capsys):
    c, _, raw = case
    prices = pl.Series(1000 + np.arange(raw.height) * 0.5)
    bars = raw.with_columns(open=prices, high=prices + 1, low=prices - 1, close=prices)
    freeze(bars.head(240), compare_baseline=False, holdout_constraints={"max_drawdown": 0.2})
    bars.write_parquet("hold.parquet")
    path = Path("gates.json")
    policy = json.loads(path.read_text())
    del policy["min_sharpe_gain"], policy["max_drawdown_increase"]
    policy.update(
        selection="constrained",
        objective="maximize_cagr",
        min_cagr=0.0,
        prior_trials_including_baseline=5,
        extra_trials=2,
        draws=20000,
        block_bars=[4],
    )
    del policy["min_sharpe"]
    path.write_text(json.dumps(policy))

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    cli("init", "ema50.py")
    cli("run", "ema10.py", "candidate")
    recheck = cli("recheck", "T001", "--extra-trials", "3")
    cli("holdout", "T001", "hold.parquet", "--extra-trials", "3")
    reg = runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"](tmp_path)
    audit = cli("audit", "--registry", "registry.sqlite3")
    # prior=5 already includes gates.json extra_trials=2; CLI adds 3; T001 adds 1 => 9 total.
    assert recheck["selection_bias"]["nominal"] == 9
    assert audit["questions"]["search"]["nominal"] == 9
    assert reg["declared_extra_trials"] == 3


def test_stationary_plan_skips_rng_below_minimum_budget(case, monkeypatch):
    cmp = importlib.import_module("compare")
    draws = 400
    minimum = 3 * draws * np.dtype(np.intp).itemsize
    plan, used = cmp._build_null_cagr_plan(1, 1, draws, 17, "stationary", minimum)
    assert plan is not None and used == minimum
    monkeypatch.setattr(np.random, "default_rng", lambda *_: pytest.fail("unexpected RNG"))
    assert cmp._build_null_cagr_plan(128, 4, draws, 17, "stationary", minimum - 1) == (None, 0)


@pytest.mark.parametrize("method", ["circular", "moving", "stationary"])
def test_adaptive_plan_budget(case, monkeypatch, method):
    cmp = importlib.import_module("compare")
    policy = {
        "draws": 400,
        "seed": 17,
        "block_bars": [],
        "bootstrap_method": method,
        "dependence_block": True,
        "objective": "maximize_cagr",
        "calibration": {"lag": 1, "rho": 0.95, "seed": 29, "replications": 4},
    }

    def replay():
        lengths = iter([4, 8, 4, 8])
        monkeypatch.setattr(
            nt.validation, "dependence_block_length", lambda *a, **kw: next(lengths)
        )
        return cmp.reference_counts(json.dumps(policy), 128, 1.0, 0.05)

    expected = replay()
    plan, used = cmp._build_null_cagr_plan(128, 4, 400, 17, method, cmp._PLAN_CACHE_BYTES)
    chunks = plan[1] if method == "stationary" else [plan[1:]]
    assert used == sum(a.nbytes for chunk in chunks for a in chunk)
    monkeypatch.setattr(cmp, "_PLAN_CACHE_BYTES", used)
    fallback = []
    bootstrap = cmp.bootstrap_bounds

    def batched(pair, block, *args, **kwargs):
        fallback.append(block)
        return bootstrap(pair, block, *args, **kwargs)

    monkeypatch.setattr(cmp, "bootstrap_bounds", batched)
    assert replay() == expected
    assert fallback == [8, 8]


@pytest.mark.parametrize("method", ["circular", "moving", "stationary"])
@pytest.mark.parametrize("use_dep", [False, True])
def test_reference_counts_fast_path_parity(case, method, use_dep):
    cmp = importlib.import_module("compare")
    policy = {
        "budget": 2,
        "prior_trials_including_baseline": 1,
        "min_fold_wins": 2,
        "draws": 400,
        "seed": 17,
        "block_bars": [4, 16],
        "bootstrap_method": method,
        "dependence_block": use_dep,
        "known_lags": [5] if use_dep else [],
        "fold_starts": [],
        "alpha": 0.05,
        "objective": "maximize_cagr",
        "calibration": {"lag": 1, "rho": 0.5, "seed": 29, "replications": 20},
    }
    n, years, q = 128, 128 / 365.25, 0.05
    fast = cmp.reference_counts(json.dumps(policy, sort_keys=True), n, years, q)
    # Slow reference using bootstrap_bounds directly.
    rng = np.random.default_rng(policy["calibration"]["seed"])
    hits = phits = 0
    for _ in range(policy["calibration"]["replications"]):
        x = rng.normal(0, 0.01, n)
        x[1:] *= np.sqrt(1 - 0.5**2)
        for i in range(1, n):
            x[i] += 0.5 * x[i - 1]
        pair = np.column_stack((np.zeros(n), np.expm1(x)))
        lengths = set(policy["block_bars"])
        if use_dep:
            lengths.add(
                nt.validation.dependence_block_length(
                    np.log1p(pair[:, 1]), known_lags=policy["known_lags"]
                )
            )
        covered = False
        for b in sorted(lengths):
            bound = cmp.bootstrap_bounds(pair, b, 1, policy, quantile=q, years=years)[1]
            assert bound is not None
            covered |= bound <= 0
        hits += int(covered)
        left, right, se = cmp.persistence_contrast(pair[:, 1], max(lengths))
        phits += int(abs(right - left) <= 1.96 * se)
    assert fast == (hits, phits)


def test_calibration_non_cache_error_not_swallowed(case, monkeypatch):
    cmp = importlib.import_module("compare")

    def boom(*_args, **_kwargs):
        raise RuntimeError("unexpected bug")

    monkeypatch.setattr(cmp, "cached_reference", boom)
    report = {
        "policy": {"calibration": {"lag": 1, "rho": 0.0, "seed": 1, "replications": 1000}},
        "bootstrap_method": "circular",
        "nominal_confidence": 0.975,
        "inference_risks": [],
    }
    with pytest.raises(RuntimeError, match="unexpected bug"):
        cmp.calibrate(report, 256, 1.0, 0.025, {})


def test_direct_finish_calibration_error_refreshes_tsv(case, monkeypatch, capsys):
    c, _, _ = case
    cmp = importlib.import_module("compare")
    path = Path("gates.json")
    policy = json.loads(path.read_text())
    del policy["min_sharpe"], policy["min_sharpe_gain"]
    policy.update(
        objective="maximize_cagr",
        budget=2,
        draws=4000,
        min_cagr_gain=0,
        calibration={"lag": 5, "rho": 0.8, "seed": 1, "replications": 1000},
    )
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(cmp, "reference_counts", lambda *args: (947, 800))

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    cli("init", "ema50.py")
    monkeypatch.setattr(cmp, "reference_counts", lambda *args: (_ for _ in ()).throw(OSError("io")))
    with pytest.raises(cmp.CalibrationError):
        cli("run", "ema10.py", "triggers calibration error")
    # Reset results.tsv to stale pending and verify direct finish still refreshes it on error.
    with Path("results.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    rows[-1]["decision"] = "pending"
    with Path("results.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=c.COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(cmp.CalibrationError):
        cli("finish", "T001")
    assert capsys.readouterr().err.count("campaign.py finish T001") == 2
    with Path("results.tsv").open() as stream:
        refreshed = list(csv.DictReader(stream, delimiter="\t"))
    assert refreshed[-1]["decision"] == "calibration_pending"


def test_load_trial_bool_and_nullable_int_signals(case):
    ev = importlib.import_module("evaluate")
    cmp = importlib.import_module("compare")
    out = Path("sig_fixture")
    out.mkdir()
    n = 16
    ts = np.arange(n, dtype=np.int64) * 86400_000_000_000
    returns = pl.DataFrame(
        {
            "ts_event": ts,
            "periods_per_year": np.full(n, 365.25),
            "net_return": np.zeros(n),
            "code_version": ["rev"] * n,
        }
    )
    equity = pl.DataFrame(
        {
            "ts_event": ts,
            "market_close": 100.0 + np.arange(n),
            "market_volume": np.array([10.0] * (n - 1) + [float("nan")]),
        }
    )
    signals = pl.DataFrame(
        {
            "ts_event": ts,
            "research_long_enter": [i % 2 == 0 for i in range(n)],
            "research_short_enter": [i % 3 == 0 for i in range(n)],
        }
    )
    fields = ["research_long_enter", "research_short_enter"]
    returns.write_parquet(out / "returns.parquet")
    equity.write_parquet(out / "equity.parquet")
    signals.write_parquet(out / "signals.parquet")
    (out / "trades.parquet").write_bytes(b"")
    meta = {
        "artifacts": {name: ev.digest(out / name) for name in ev.SIDECARS},
        "scored_bars": n,
        "candidate_sha256": "rev",
        "returns_sha256": ev.fingerprint(returns, ["net_return"]),
        "signals_sha256": ev.fingerprint(signals, fields),
        "signal_fields": fields,
        "manifest": {"symbol": "BTC"},
    }
    meta["metadata_sha256"] = ev.metadata_digest(meta)
    (out / "result.json").write_text(json.dumps(meta))
    _, frame = cmp.load_trial(out)
    assert frame["decision_score"].dtype == pl.Float64
    ep = cmp.edge_persistence(np.column_stack((np.zeros(n), np.zeros(n))), frame, 2)
    assert "volume" not in (ep["regimes"] or {})
    # Nullable integer research_weight must also cast cleanly to Float64.
    signals_w = pl.DataFrame(
        {"ts_event": ts, "research_weight": [1 if i % 2 else None for i in range(n)]}
    )
    signals_w.write_parquet(out / "signals.parquet")
    meta.pop("metadata_sha256")
    meta["artifacts"]["signals.parquet"] = ev.digest(out / "signals.parquet")
    meta["signals_sha256"] = ev.fingerprint(signals_w, ["research_weight"])
    meta["signal_fields"] = ["research_weight"]
    meta["metadata_sha256"] = ev.metadata_digest(meta)
    (out / "result.json").write_text(json.dumps(meta))
    _, frame_w = cmp.load_trial(out)
    assert frame_w["decision_score"].dtype == pl.Float64


def test_screen_accounting_and_archive(case, tmp_path, monkeypatch, capsys):
    c, _, _ = case

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        c.main()
        return json.loads(capsys.readouterr().out)

    manifest = json.loads(Path("manifest.json").read_text())
    manifest["research"]["screen_budget"] = 4
    Path("manifest.json").write_text(json.dumps(manifest))
    cli("init", "ema10.py")
    with pytest.raises(ValueError, match="conflicts"):
        cli(
            "run",
            "ema50.py",
            "test",
            "--prediction",
            "maximize_sharpe",
            "--control-metric",
            "max_drawdown",
        )
    cli("run", "ema50.py", "test", "--control-metric", "max_drawdown")
    before = cli("brief", "--role", "discovery")
    report = cli("recheck", "T001", "--extra-trials", "4")
    assert report["falsification"]["prediction"] == "minimize_max_drawdown"
    after = cli("brief", "--role", "discovery")
    assert before["snapshot"] != after["snapshot"]
    Path("spec").write_text("original")
    screen = cli("screen", "reserve", "m", "forecast", "spec", "--alternatives", "4")
    Path("spec").write_text("new")
    assert Path(screen["spec_path"]).read_text() == "original"
    with sqlite3.connect("campaign.sqlite3") as db:
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            db.execute("UPDATE screens SET record='{}'")
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            db.execute("""UPDATE screens SET finished=CURRENT_TIMESTAMP,
                record=json_set(record,'$.status','error','$.alternatives',1)""")
    for extra, reason in [("-4", "Invalid extra_trials"), ("0", "cannot decrease")]:
        with pytest.raises(ValueError, match=reason):
            cli("recheck", "T001", "--extra-trials", extra)
    with pytest.raises(ValueError, match="pending screens"):
        cli("holdout", "T001", "unread.parquet", "--extra-trials", "4")
    assert not cli("status")["inspections"]
    assert cli("brief", "--role", "review")["budget"]["total_counted_trials"] == 10
    refresh = runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"]
    assert refresh(tmp_path)["declared_extra_trials"] == 8
    done = cli("screen", "finish", "S001", "--status", "completed", "--summary", "spec")
    with (
        sqlite3.connect("campaign.sqlite3") as db,
        pytest.raises(sqlite3.IntegrityError, match="Immutable"),
    ):
        db.execute("INSERT OR REPLACE INTO screens(id,record) VALUES('S001','{}')")
    Path(done["summary"]).write_text("changed")
    with pytest.raises(ValueError, match="Screen evidence changed"):
        cli("audit")
    with pytest.raises(ValueError, match="Changed evidence"):
        refresh(tmp_path)


def test_screen_change_before_inspection(case, monkeypatch):
    c, _, raw = case
    manifest = json.loads(Path("manifest.json").read_text())
    manifest["research"]["screen_budget"] = 1
    Path("manifest.json").write_text(json.dumps(manifest))
    journal = Path("campaign.sqlite3")
    seed_review_pair(c, journal)
    holdout = Path("holdout.parquet")
    raw.slice(220).write_parquet(holdout)
    args = Namespace(trial="T001", holdout=holdout, extra_trials=0)
    policy = json.loads(Path("gates.json").read_text())

    def concurrent_change(*args):
        with sqlite3.connect(journal) as db:
            request = Namespace(
                action="screen",
                screen_action="reserve",
                mechanism_id="m",
                kind="forecast",
                alternatives=1,
                spec="gates.json",
                hypothesis=None,
            )
            c.update(db, request, policy)
        return {}, c.digest(holdout), None

    monkeypatch.setattr(c, "_check_holdout_reservation", concurrent_change)
    with pytest.raises(ValueError, match="Campaign changed"):
        c.preflight_holdout_action(journal, args, policy)
    with sqlite3.connect(journal) as db:
        assert not c.integrity.exposure_history(db)


def test_explicit_zero_budget_disables_screening(case):
    c, _, _ = case
    journal = Path("campaign.sqlite3")
    seed_review_pair(c, journal)
    policy = json.loads(Path("gates.json").read_text())
    with sqlite3.connect(journal) as db:
        request = Namespace(
            action="screen",
            screen_action="reserve",
            mechanism_id="m",
            kind="forecast",
            alternatives=1,
            spec="gates.json",
            hypothesis=None,
        )
        with pytest.raises(ValueError, match="Screen budget exceeded"):
            c.update(db, request, policy)
        assert not c.screen_rows(db)
