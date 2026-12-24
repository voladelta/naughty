"""Exercise the scaffolded development evaluator and independent equity checker."""

import hashlib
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

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/naughty"


def test_campaign_evaluator(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign"
    shutil.copytree(SKILL / "assets/research", campaign)
    candidate = campaign / "strategy.py"
    shutil.copyfile(ROOT / "src/naughty/_templates/project/strategies/ema_cross.py.tmpl", candidate)
    development = campaign / "development.parquet"
    runpy.run_path(str(candidate))["load_data"]().write_parquet(development)
    manifest = campaign / "manifest.json"
    config = json.loads(manifest.read_text())
    evaluate = runpy.run_path(str(campaign / "evaluate.py"))["evaluate"]
    output = campaign / "T001"
    with pytest.raises(ValueError, match="snapshot changed"):
        evaluate(candidate, output)
    config["sha256"] = hashlib.sha256(development.read_bytes()).hexdigest()
    config["settle_funding"] = False
    manifest.write_text(json.dumps(config))
    evaluate(candidate, output)
    evidence = json.loads((output / "result.json").read_text())
    assert evidence["diagnostics"]["trade_count"] > 0
    assert nt.validation.ReturnLedger.load(output / "returns.parquet").records
    with pytest.raises(FileExistsError):
        evaluate(candidate, output)
    bars = pl.read_parquet(development)
    config["holdout_start"] = "2026-01-15T00:00:00Z"
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="overlaps holdout"):
        evaluate(candidate, campaign / "T002")
    # Close stamps are in development but the last observation arrives in the holdout.
    config["holdout_start"] = "2026-02-01T00:00:00Z"
    bars.with_columns(ts_init=pl.col("timestamp") + pl.duration(days=40)).write_parquet(development)
    config["sha256"] = hashlib.sha256(development.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="overlaps holdout"):
        evaluate(candidate, campaign / "T003")


def test_linear_reconciliation() -> None:
    reconcile = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["reconcile"]
    rows = [
        {"event": "fill", "ts_ns": "1", "price": "10", "qty": "2", "fee": "1"},
        {"event": "funding", "ts_ns": "2", "price": "10", "rate": "0.01"},
        {"event": "mark", "ts_ns": "2", "price": "11", "equity": "100.8"},
        {"event": "fill", "ts_ns": "3", "price": "12", "qty": "-3", "fee": "-0.1"},
        {"event": "mark", "ts_ns": "4", "price": "11", "equity": "103.9"},
    ]
    assert reconcile(rows, "100", "0") == (2, -1)
    with pytest.raises(ValueError, match="Final mark"):
        reconcile(rows[:-1], "100", "0")
    rows[2]["equity"] = "101"
    with pytest.raises(ValueError, match="discrepancy"):
        reconcile(rows, "100", "0.01")


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        (".use(nt.Binance())", "attached adapters"),
        (".resolution('tick')", "tick data"),
        ("", "tick data"),
    ],
)
def test_skill_frozen_inputs_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builder: str, message: str
) -> None:
    def forbid_load(*args: object, **kwargs: object) -> None:
        pytest.fail("An attached adapter was called")

    monkeypatch.setattr(nt.Binance, "load_backtest", forbid_load)
    candidate = tmp_path / "strategy.py"
    order = "" if builder else ", order=nt.Order.limit(at=nt.close - 2, post_only=True)"
    candidate.write_text(
        "import naughty as nt\n"
        f"strategy = nt.Strategy('test').long(enter=nt.close > 0{order}).size(qty=1){builder}\n"
    )
    evaluate = runpy.run_path(str(SKILL / "assets/research/evaluate.py"))["evaluate"]
    with pytest.raises(ValueError, match=message):
        evaluate(candidate, tmp_path / "trial")
    assert not (tmp_path / "trial").exists()


def test_skill_common_scoring_window(tmp_path: Path) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    evaluate = runpy.run_path(str(tmp_path / "evaluate.py"))["evaluate"]
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    snapshot = tmp_path / "development.parquet"
    data.write_parquet(snapshot)
    manifest = tmp_path / "manifest.json"
    config = json.loads(manifest.read_text())
    config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    config["settle_funding"] = False
    manifest.write_text(json.dumps(config))
    candidate = tmp_path / "strategy.py"
    for period in (8, 16):
        candidate.write_text(
            "import naughty as nt\n"
            f"strategy = nt.Strategy('trend').long(enter=nt.close.sma({period}) > 0)"
            ".size(qty=1).max_hold('2b')\n"
        )
        output = tmp_path / str(period)
        evaluate(candidate, output)
        evidence = json.loads((output / "result.json").read_text())
        assert evidence["warmup_bars"] == 72
        assert evidence["scored_bars"] == 288
        assert evidence["diagnostics"]["trade_count"] == 1
        record = nt.validation.ReturnLedger.load(output / "returns.parquet").records[0]
        assert record.ts_event.tolist() == data["timestamp"].dt.epoch("ns")[72:].to_list()
        # The SMA must already be ready to open the only trade on the first scored bar.
        assert record.net_returns[1] != 0
        assert record.total_return == evidence["diagnostics"]["total_return"]

    config["score_start"] = "2026-01-04T00:30:00Z"
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="available development bar"):
        evaluate(candidate, tmp_path / "off_grid")

    config["score_start"] = "2026-01-01T08:00:00Z"
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Insufficient warmup"):
        evaluate(candidate, tmp_path / "too_short")


@pytest.mark.parametrize(("side", "terminal"), [("long", 1), ("short", -1)])
def test_trial_accounting(tmp_path: Path, side: str, terminal: int) -> None:
    """Carry a position through both an interior and the final settlement."""
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    evaluate = runpy.run_path(str(tmp_path / "evaluate.py"))["evaluate"]
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    index = pl.int_range(pl.len())
    rate = (
        pl.when(index.is_in([72, 80, 359]))
        .then(0.001)
        .when(index == 81)
        .then(float("nan"))
        .otherwise(None)
    )
    bars = data.with_columns(
        open=50000.0,
        high=50001.0,
        low=49999.0,
        close=50000.0,
        funding=0.001,
        funding_settlement=rate,
        mark_px=pl.when(index == 80).then(51000.0).otherwise(float("nan")),
    )
    snapshot = tmp_path / "development.parquet"
    bars.write_parquet(snapshot)
    manifest = tmp_path / "manifest.json"
    config = json.loads(manifest.read_text())
    config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(config))
    candidate = tmp_path / "strategy.py"
    candidate.write_text(
        "import naughty as nt\n"
        f"strategy = nt.Strategy('x').{side}(enter=nt.close > 0).size(qty=1).watch(px=nt.close)\n"
    )
    out = tmp_path / "trial"
    evaluate(candidate, out)
    evidence = json.loads((out / "result.json").read_text())
    assert evidence["terminal_qty"] == terminal
    assert evidence["open_trades"] == 1
    assert evidence["diagnostics"]["final_equity"] == pytest.approx(100000 - 25 - terminal * 101)
    assert check(out, snapshot, "0.01") == (288, terminal)
    signals = pl.read_parquet(out / "signals.parquet")
    assert signals["px"].to_list() == [50000.0] * 288
    assert evidence["signal_fields"] == [f"research_{side}_enter", f"research_{side}_exit"]
    assert evidence["signals_sha256"] and evidence["returns_sha256"]

    equity = pl.read_parquet(out / "equity.parquet")
    equity[8, "equity"] += 1
    equity.write_parquet(out / "equity.parquet")
    with pytest.raises(ValueError, match="discrepancy"):
        check(out, snapshot, "0.01")
    equity[8, "equity"] -= 1
    equity.write_parquet(out / "equity.parquet")
    ledger = pl.read_parquet(out / "returns.parquet")
    ledger.with_columns(net_return=0.0).write_parquet(out / "returns.parquet")
    with pytest.raises(ValueError, match="Return ledger"):
        check(out, snapshot, "0.01")
    ledger.write_parquet(out / "returns.parquet")
    bars[72, "volume"] = 0
    bars.write_parquet(snapshot)
    with pytest.raises(ValueError, match="snapshot changed"):
        check(out, snapshot, "0.01")
    evidence["manifest"]["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    (out / "result.json").write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="Zero-volume fill"):
        check(out, snapshot, "0.01")


def test_research_signal_and_return_duplicates(tmp_path: Path) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    evaluate = runpy.run_path(str(tmp_path / "evaluate.py"))["evaluate"]
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    snapshot = tmp_path / "development.parquet"
    data.write_parquet(snapshot)
    manifest = tmp_path / "manifest.json"
    config = json.loads(manifest.read_text())
    config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    config["settle_funding"] = False
    manifest.write_text(json.dumps(config))
    candidate = tmp_path / "strategy.py"
    evidence = []
    for i, (threshold, qty) in enumerate([(0, 1), (0, 2), (60000, 1), (70000, 2)]):
        candidate.write_text(
            "import naughty as nt\n"
            f"strategy = nt.Strategy('x').long(enter=nt.close > {threshold})"
            f".size(qty={qty}).watch(extra={i})\n"
        )
        out = tmp_path / str(i)
        evaluate(candidate, out)
        evidence.append(json.loads((out / "result.json").read_text()))
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    first = tmp_path / "0"
    trades = pl.read_parquet(first / "trades.parquet")
    assert trades["avg_px_open"][0] != data["close"][72]
    assert check(first, snapshot, "0.01") == (288, 1)
    trades[0, "avg_px_open"] += 0.0001
    trades.write_parquet(first / "trades.parquet")
    with pytest.raises(ValueError, match="Fill differs"):
        check(first, snapshot, "0.01")
    a, b, c, d = evidence
    assert a["signals_sha256"] == b["signals_sha256"] != c["signals_sha256"]
    assert a["returns_sha256"] != b["returns_sha256"]
    assert c["returns_sha256"] == d["returns_sha256"]
    assert c["terminal_qty"] == c["open_trades"] == 0


def test_decimal_price_roundtrip(tmp_path: Path) -> None:
    """Converting a fixed-price close back through float can introduce a spurious tick mismatch."""
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    evaluate = runpy.run_path(str(tmp_path / "evaluate.py"))["evaluate"]
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    snapshot = tmp_path / "development.parquet"
    data.with_columns(open=43753.3, high=43753.4, low=43753.2, close=43753.3).write_parquet(
        snapshot
    )
    path = tmp_path / "manifest.json"
    config = json.loads(path.read_text())
    config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    config["settle_funding"] = False
    path.write_text(json.dumps(config))
    strategy = tmp_path / "strategy.py"
    strategy.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('x').long(enter=nt.close>0).size(qty=1)"
    )
    trial = tmp_path / "trial"
    evaluate(strategy, trial)
    assert check(trial, snapshot, "0.01") == (288, 1)


def test_explicit_funding_preflight(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    evaluate = runpy.run_path(str(tmp_path / "evaluate.py"))["evaluate"]
    candidate = tmp_path / "strategy.py"
    candidate.write_text(
        "import naughty as nt\n"
        "strategy=nt.Strategy('x').long(enter=nt.funding.lag(1)<0.0005).size(qty=1)"
    )
    bars = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    manifest = tmp_path / "manifest.json"
    snapshot = tmp_path / "development.parquet"

    def freeze(frame: pl.DataFrame) -> None:
        frame.write_parquet(snapshot)
        config = json.loads(manifest.read_text())
        config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(config))

    for bad in (
        bars,
        bars.with_columns(funding=pl.lit("0.001")),
        bars.with_columns(
            funding=pl.when(pl.int_range(pl.len()) < 72).then(0.0).otherwise(float("nan"))
        ),
    ):
        freeze(bad)
        with pytest.raises(ValueError, match=r"Required streams.*funding"):
            evaluate(candidate, None)
    freeze(bars.with_columns(funding=0.0001, funding_settlement=0.0))
    evaluate(candidate, None)
    assert json.loads(capsys.readouterr().out)["required_stream_finite_rows"] == {"funding": 288}
    out = tmp_path / "trial"
    evaluate(candidate, out)
    result = json.loads((out / "result.json").read_text())
    assert result["signal_check"]["status"] == "matched"
    assert result["diagnostics"]["trade_count"] == 1
    candidate.write_text(
        "import naughty as nt\n"
        "strategy=nt.Strategy('x').long(enter=nt.hold(nt.funding>0,nt.close<0)).size(qty=1)"
    )
    with pytest.raises(ValueError, match="HoldExpr"):
        evaluate(candidate, None)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("reset", ["on_reset", "immediate"])
def test_signal_replay(side: str, reset: str) -> None:
    verify = runpy.run_path(str(SKILL / "assets/research/evaluate.py"))["verify_signals"]
    strategy = getattr(nt.Strategy("test"), side)(
        enter=nt.close > 1, exit=nt.close < 1, reenter=reset
    ).size(qty=1)
    clock = pl.Series("ts_event", range(6))
    signals = pl.DataFrame(
        {
            "ts_event": clock,
            f"research_{side}_enter": [1, 0, 1, 1, 0, 1],
            f"research_{side}_exit": [0, 1, 0, 0, 0, 0],
        }
    )
    trades = pl.DataFrame(
        {
            "side": ["BUY" if side == "long" else "SELL"] * 2,
            "ts_opened": [0, 5 if reset == "on_reset" else 2],
            "ts_closed": [1, None],
            "is_closed": [True, False],
        }
    )
    result = verify(strategy, signals, trades, clock)
    assert result["status"] == "matched" and result["expected_legs"] == 3
    assert result["locked_bars"] == (2 if reset == "on_reset" else 0)
    assert verify(strategy, signals, trades.head(1), clock)["status"] == "failed"
    assert verify(strategy, signals, trades, clock.reverse())["status"] == "failed"
    assert verify(strategy.max_hold("2b"), signals, trades, clock)["status"] == "manual"


def test_holdout_venue_casing_and_fingerprint(tmp_path: Path) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    eval_mod = runpy.run_path(str(tmp_path / "evaluate.py"))
    evaluate = eval_mod["evaluate"]
    fingerprint = eval_mod["fingerprint"]
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]

    # Signed zero must hash identically to +0.0.
    pos = pl.DataFrame({"ts_event": [1, 2], "net_return": [0.0, 1.0]})
    neg = pl.DataFrame({"ts_event": [1, 2], "net_return": [-0.0, 1.0]})
    assert fingerprint(pos, ["net_return"]) == fingerprint(neg, ["net_return"])

    # Mixed-case Timestamp + OHLCV columns and custom venue work through evaluate/reconcile_equity.
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    split_ts = data["timestamp"][240]
    casing = {
        "timestamp": "Timestamp",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    dev = data.slice(0, 240).rename(casing)
    holdout_data = data.rename(casing)
    dev_path = tmp_path / "development.parquet"
    holdout_path = tmp_path / "sealed_holdout.parquet"
    dev.write_parquet(dev_path)
    holdout_data.write_parquet(holdout_path)

    manifest = tmp_path / "manifest.json"
    config = json.loads(manifest.read_text())
    config["sha256"] = hashlib.sha256(dev_path.read_bytes()).hexdigest()
    config["holdout_start"] = split_ts.isoformat().replace("+00:00", "Z")
    config["venue"] = "BINANCE_SPOT"
    config["settle_funding"] = False
    manifest.write_text(json.dumps(config))

    candidate = tmp_path / "strategy.py"
    candidate.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('hold').long(enter=nt.close>0).size(qty=1)\n"
    )

    # Reject relative imports, unhashed sibling modules, and uninstantiated strategy templates.
    rel_cand = tmp_path / "rel.py"
    rel_cand.write_text("from . import helper\n")
    with pytest.raises(ValueError, match="without relative imports"):
        evaluate(rel_cand, None, quiet=True)

    (tmp_path / "helper.py").write_text("THRESH = 0\n")
    sib_cand = tmp_path / "sib.py"
    sib_cand.write_text(
        "import naughty as nt\nfrom helper import THRESH\n"
        "strategy = nt.Strategy('s').long(enter=nt.close > THRESH).size(qty=1)\n"
    )
    with pytest.raises(ValueError, match="Inline local module 'helper'"):
        evaluate(sib_cand, None, quiet=True)

    tmpl_cand = tmp_path / "tmpl.py"
    tmpl_cand.write_text(
        "import naughty as nt\n@nt.strategy\ndef strategy() -> nt.Strategy:\n"
        "    return nt.Strategy('t').long(enter=nt.close > 0).size(qty=1)\n"
    )
    with pytest.raises(TypeError, match=r"concrete nt\.Strategy"):
        evaluate(tmpl_cand, None, quiet=True)

    # Never allow check-only inspection of a sealed holdout or passing dev as holdout.
    with pytest.raises(ValueError, match="sealed holdout with check-only"):
        evaluate(candidate, None, holdout=holdout_path, quiet=True)
    with pytest.raises(ValueError, match="matches development snapshot"):
        evaluate(candidate, tmp_path / "dup_ho", holdout=dev_path)

    dev_out = tmp_path / "dev_trial"
    evaluate(candidate, dev_out)
    assert check(dev_out, dev_path, "0.01") == (168, 1)

    # One-time holdout evaluation uses holdout_start and reconciles cleanly.
    ho_out = tmp_path / "holdout_trial"
    evaluate(candidate, ho_out, holdout=holdout_path)
    ho_meta = json.loads((ho_out / "result.json").read_text())
    assert ho_meta["holdout_sha256"] == hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    assert ho_meta["warmup_bars"] == 240
    assert ho_meta["scored_bars"] == 120
    assert check(ho_out, holdout_path, "0.01") == (120, 1)

    # Tampering with result.json metadata is rejected by standalone reconcile_equity.
    ho_meta["metadata_sha256"] = "0" * 64
    (ho_out / "result.json").write_text(json.dumps(ho_meta))
    with pytest.raises(ValueError, match="Invalid result metadata"):
        check(ho_out, holdout_path, "0.01")


def test_reconcile_venues_fees_and_evaluate_determinism(tmp_path: Path) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    eval_mod = runpy.run_path(str(tmp_path / "evaluate.py"))
    evaluate = eval_mod["evaluate"]
    fingerprint = eval_mod["fingerprint"]
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]

    # Signed NaN values must hash identically to canonical +nan.
    pos_nan = pl.DataFrame({"ts_event": [1, 2], "w": [float("nan"), 1.0]})
    neg_nan = pl.DataFrame({"ts_event": [1, 2], "w": [-float("nan"), 1.0]})
    assert fingerprint(pos_nan, ["w"]) == fingerprint(neg_nan, ["w"])

    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    manifest = tmp_path / "manifest.json"
    base_cfg = json.loads(manifest.read_text())

    def setup_case(name: str, frame: pl.DataFrame, **overrides: object) -> tuple[Path, Path]:
        case_dir = tmp_path / name
        case_dir.mkdir()
        snap = case_dir / "development.parquet"
        frame.write_parquet(snap)
        cfg = {
            **base_cfg,
            "development": f"{name}/development.parquet",
            "sha256": hashlib.sha256(snap.read_bytes()).hexdigest(),
            **overrides,
        }
        manifest.write_text(json.dumps(cfg))
        return snap, case_dir

    # Warmup hydration quantization matches full batch nt.run() EMA values exactly.
    _, dir_q = setup_case("quant_warmup", data, settle_funding=False)
    cand_q = dir_q / "s.py"
    cand_q.write_text(
        "import naughty as nt\n"
        "strategy = nt.Strategy('q').long(enter=nt.close > nt.ta.ema(nt.close, 12))"
        ".size(qty=1).watch(e=nt.ta.ema(nt.close, 12))\n"
    )
    res_full = nt.run(
        runpy.run_path(str(cand_q))["strategy"],
        data=data,
        symbol="BTC",
        timeframe="1h",
        fees=nt.Fees(**base_cfg["fees"]),
    )
    evaluate(cand_q, dir_q / "out")
    w_eval = pl.read_parquet(dir_q / "out/signals.parquet")["e"].to_numpy()
    w_full = res_full.watched()["e"].to_numpy()[72:]
    assert float(np.max(np.abs(w_eval - w_full))) == 0.0

    # BINANCE_SPOT with settle_funding=True skips funding settlement in both engine and checker.
    snap_spot, dir_spot = setup_case(
        "spot_funding",
        data.with_columns(funding=0.001, funding_settlement=0.001),
        venue="BINANCE_SPOT",
    )
    cand_hold = dir_spot / "s.py"
    cand_hold.write_text(
        "import naughty as nt\nstrategy = nt.Strategy('t').long(enter=nt.close > 0).size(qty=1)\n"
    )
    spot_summary = evaluate(cand_hold, None, quiet=True)
    assert spot_summary is not None and "warnings" not in spot_summary
    evaluate(cand_hold, dir_spot / "out")
    assert check(dir_spot / "out", snap_spot, "0.01") == (288, 1)

    # Check-only warns when perp settle_funding=True has funding without funding_settlement.
    setup_case("perp_warn", data.with_columns(funding=0.0001), venue="BINANCE_PERP")
    warn_summary = evaluate(cand_hold, None, quiet=True)
    assert warn_summary is not None and warn_summary.get("warnings")
    setup_case(
        "perp_ok", data.with_columns(funding=0.0001, funding_settlement=0.0), venue="BINANCE_PERP"
    )
    ok_summary = evaluate(cand_hold, None, quiet=True)
    assert ok_summary is not None and "warnings" not in ok_summary

    # EQUITY venue with 50+ trades reconciles cleanly with USD cent-rounded commissions.
    start = datetime(2026, 1, 1, tzinfo=UTC)
    n = 400
    prices = 100.13 + 3.0 * np.sin(np.arange(n) * 1.1)
    eq_data = pl.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(n)],
            "open": prices,
            "high": prices + 0.5,
            "low": prices - 0.5,
            "close": prices,
            "volume": np.full(n, 1000.0),
        }
    )
    snap_eq, dir_eq = setup_case(
        "equity_rounding",
        eq_data,
        venue="EQUITY",
        settle_funding=False,
        fees={"maker": 0.0002, "taker": 0.00033},
    )
    cand_eq = dir_eq / "s.py"
    cand_eq.write_text(
        "import naughty as nt\n"
        "strategy = nt.Strategy('eq').long("
        "enter=nt.close > nt.close.lag(1), exit=nt.close < nt.close.lag(1), reenter='immediate'"
        ").size(qty=3)\n"
    )
    evaluate(cand_eq, dir_eq / "out")
    eq_meta = json.loads((dir_eq / "out/result.json").read_text())
    assert eq_meta["diagnostics"]["trade_count"] >= 50
    check(dir_eq / "out", snap_eq, "0.01")

    # fees={} and fees with include_spread=True + max_spread_bps reconcile cleanly.
    snap_empty, dir_empty = setup_case("fees_empty", data, fees={}, settle_funding=False)
    evaluate(cand_hold, dir_empty / "out")
    assert check(dir_empty / "out", snap_empty, "0.01") == (288, 1)

    snap_sp, dir_sp = setup_case(
        "fees_spread",
        data.with_columns(spread=1000.0),
        settle_funding=False,
        fees={"maker": 0.0002, "taker": 0.0005, "include_spread": True, "max_spread_bps": 50.0},
    )
    evaluate(cand_hold, dir_sp / "out")
    assert check(dir_sp / "out", snap_sp, "0.01") == (288, 1)

    # Funding fallback uses quantized close and quote-currency rounding matching PerpFundingModule.
    snap_fund, dir_fund = setup_case(
        "perp_funding_precision",
        data.with_columns(
            open=50000.123456789,
            high=50001.123456789,
            low=49999.123456789,
            close=50000.123456789,
            funding=0.000333333,
            funding_settlement=pl.when(pl.int_range(pl.len()) % 8 == 0).then(0.000333333),
        ),
        venue="BINANCE_PERP",
        settle_funding=True,
    )
    evaluate(cand_hold, dir_fund / "out")
    assert check(dir_fund / "out", snap_fund, "0.00000001") == (288, 1)


def test_reconcile_case_ns_and_evaluator_hardening(tmp_path: Path) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    eval_mod = runpy.run_path(str(tmp_path / "evaluate.py"))
    evaluate = eval_mod["evaluate"]
    check = runpy.run_path(str(SKILL / "scripts/reconcile_equity.py"))["check_trial"]
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    manifest = tmp_path / "manifest.json"
    base_cfg = json.loads(manifest.read_text())

    # Reject mismatched casing before enabled costs can silently disappear.
    case_dir = tmp_path / "upper_aux"
    case_dir.mkdir()
    snap = case_dir / "development.parquet"
    data.with_columns(
        Funding_Settlement=0.01,
        Funding=0.001,
        Spread=1000.0,
    ).write_parquet(snap)
    cfg = {
        **base_cfg,
        "development": "upper_aux/development.parquet",
        "sha256": hashlib.sha256(snap.read_bytes()).hexdigest(),
        "fees": {"maker": 0.0002, "taker": 0.0005, "include_spread": True},
    }
    manifest.write_text(json.dumps(cfg))
    cand = case_dir / "s.py"
    cand.write_text(
        "import naughty as nt\nstrategy = nt.Strategy('u').long(enter=nt.close > 0).size(qty=1)\n"
    )
    with pytest.raises(ValueError, match="Funding_Settlement"):
        evaluate(cand, None, quiet=True)
    with pytest.raises(ValueError, match="Funding_Settlement"):
        evaluate(cand, case_dir / "out")

    # String-valued cost fields must be converted explicitly.
    str_dir = tmp_path / "str_aux"
    str_dir.mkdir()
    str_snap = str_dir / "development.parquet"
    data.with_columns(
        funding_settlement=pl.lit("0.0"),
        mark_px=pl.lit("50000.0"),
    ).write_parquet(str_snap)
    manifest.write_text(
        json.dumps(
            {
                **base_cfg,
                "development": "str_aux/development.parquet",
                "sha256": hashlib.sha256(str_snap.read_bytes()).hexdigest(),
            }
        )
    )
    with pytest.raises(ValueError, match="funding_settlement"):
        evaluate(cand, str_dir / "out")

    # Sub-microsecond score_start filtering must not truncate to microseconds.
    ns_dir = tmp_path / "ns_bound"
    ns_dir.mkdir()
    ns_snap = ns_dir / "development.parquet"
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    ns_ts = [t0 + timedelta(hours=i) for i in range(80)]
    ns_df = pl.DataFrame(
        {
            "timestamp": pl.Series(ns_ts, dtype=pl.Datetime("ns", "UTC")),
            "open": [100.0] * 80,
            "high": [101.0] * 80,
            "low": [99.0] * 80,
            "close": [100.0] * 80,
            "volume": [10.0] * 80,
        }
    )
    ts_col = ns_df["timestamp"].dt.epoch("ns").to_list()
    ts_col[72] += 999
    ns_df = ns_df.with_columns(
        timestamp=pl.Series(ts_col, dtype=pl.Int64).cast(pl.Datetime("ns", "UTC"))
    )
    ns_df.write_parquet(ns_snap)
    ns_cfg = {
        **base_cfg,
        "settle_funding": False,
        "development": "ns_bound/development.parquet",
        "sha256": hashlib.sha256(ns_snap.read_bytes()).hexdigest(),
        "score_start": "2026-01-04T00:00:00.000000999Z",
    }
    manifest.write_text(json.dumps(ns_cfg))
    evaluate(cand, ns_dir / "out")
    assert check(ns_dir / "out", ns_snap, "0.01") == (8, 1)

    # PEP 420 namespace package and dynamic importlib imports are rejected.
    ns_pkg = tmp_path / "ncpkg"
    ns_pkg.mkdir()
    (ns_pkg / "secret.py").write_text("X = 1\n")
    ns_cand = tmp_path / "ns_cand.py"
    ns_cand.write_text(
        "import naughty as nt\nfrom ncpkg import secret\n"
        "strategy = nt.Strategy('n').long(enter=nt.close > secret.X).size(qty=1)\n"
    )
    with pytest.raises(ValueError, match="Inline local module 'ncpkg'"):
        evaluate(ns_cand, None, quiet=True)
    dyn_cand = tmp_path / "dyn_cand.py"
    dyn_cand.write_text(
        "import importlib, naughty as nt\nimportlib.import_module('math')\n"
        "strategy = nt.Strategy('d').long(enter=nt.close > 0).size(qty=1)\n"
    )
    with pytest.raises(ValueError, match=r"importlib\.import_module"):
        evaluate(dyn_cand, None, quiet=True)

    # Holdout rejects 1-bar snapshot and mutated warmup prefix.
    ho_dir = tmp_path / "ho_checks"
    ho_dir.mkdir()
    ho_dev = ho_dir / "development.parquet"
    data.slice(0, 240).write_parquet(ho_dev)
    split_iso = data["timestamp"][240].isoformat().replace("+00:00", "Z")
    manifest.write_text(
        json.dumps(
            {
                **base_cfg,
                "development": "ho_checks/development.parquet",
                "sha256": hashlib.sha256(ho_dev.read_bytes()).hexdigest(),
                "holdout_start": split_iso,
            }
        )
    )
    ho_short = ho_dir / "one_bar.parquet"
    data.slice(0, 241).write_parquet(ho_short)
    with pytest.raises(ValueError, match="at least 2 scored bars"):
        evaluate(cand, ho_dir / "out1", holdout=ho_short)
    ho_mut = ho_dir / "mut_prefix.parquet"
    data.with_columns(
        close=pl.when(pl.int_range(pl.len()) == 10).then(1.0).otherwise(pl.col("close"))
    ).write_parquet(ho_mut)
    with pytest.raises(ValueError, match="warmup prefix does not match"):
        evaluate(cand, ho_dir / "out2", holdout=ho_mut)

    # total_funding_pnl mismatch is caught by check_trial.
    full_dir = tmp_path / "fund_chk"
    full_dir.mkdir()
    f_snap = full_dir / "development.parquet"
    data.with_columns(
        funding=0.001,
        funding_settlement=pl.when(pl.int_range(pl.len()) == 80).then(0.001).otherwise(0.0),
    ).write_parquet(f_snap)
    manifest.write_text(
        json.dumps(
            {
                **base_cfg,
                "development": "fund_chk/development.parquet",
                "sha256": hashlib.sha256(f_snap.read_bytes()).hexdigest(),
            }
        )
    )
    evaluate(cand, full_dir / "out")
    meta = json.loads((full_dir / "out/result.json").read_text())
    meta["diagnostics"]["total_funding_pnl"] = 999.0
    (full_dir / "out/result.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Total funding PnL mismatch"):
        check(full_dir / "out", f_snap, "0.01")


def test_evaluate_holdout_overlap_min_bars_and_import_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    eval_path = tmp_path / "evaluate.py"
    eval_mod = runpy.run_path(str(eval_path))
    evaluate = eval_mod["evaluate"]
    verify = eval_mod["verify_signals"]
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]().with_columns(
        funding=0.0001, funding_settlement=0.0
    )
    dev_path = tmp_path / "development.parquet"
    data.slice(0, 240).write_parquet(dev_path)
    split_iso = data["timestamp"][240].isoformat().replace("+00:00", "Z")
    manifest = tmp_path / "manifest.json"
    base_cfg = {
        **json.loads(manifest.read_text()),
        "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        "holdout_start": split_iso,
    }
    manifest.write_text(json.dumps(base_cfg))
    cand = tmp_path / "s.py"
    cand.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('s').long(enter=nt.close>0).size(qty=1)\n"
    )

    # min_holdout_bars enforced in both evaluate() and standalone CLI --holdout.
    manifest.write_text(json.dumps({**base_cfg, "min_holdout_bars": 200}))
    ho_valid = tmp_path / "ho_valid.parquet"
    data.write_parquet(ho_valid)
    with pytest.raises(ValueError, match="at least 200 scored bars"):
        evaluate(cand, tmp_path / "out_min", holdout=ho_valid)
    cli_min = subprocess.run(
        [
            sys.executable,
            str(eval_path),
            str(cand),
            str(tmp_path / "out_cli"),
            "--holdout",
            str(ho_valid),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_min.returncode != 0 and "at least 200 scored bars" in cli_min.stderr

    # Warmup overlap rejects mutated funding, dropped dev bar, missing dev, and bad dev SHA-256.
    manifest.write_text(json.dumps(base_cfg))
    ho_mut_fund = tmp_path / "ho_mut_fund.parquet"
    data.with_columns(
        funding=pl.when(pl.int_range(pl.len()) == 20).then(0.05).otherwise(pl.col("funding"))
    ).write_parquet(ho_mut_fund)
    with pytest.raises(ValueError, match="funding"):
        evaluate(cand, tmp_path / "out_fund", holdout=ho_mut_fund)

    ho_dropped = tmp_path / "ho_dropped.parquet"
    data.filter(pl.int_range(pl.len()) != 50).write_parquet(ho_dropped)
    with pytest.raises(ValueError, match="warmup prefix does not match"):
        evaluate(cand, tmp_path / "out_drop", holdout=ho_dropped)

    dev_backup = dev_path.read_bytes()
    dev_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Development snapshot changed"):
        evaluate(cand, tmp_path / "out_bad_dev", holdout=ho_valid)
    dev_path.unlink()
    with pytest.raises(ValueError, match="Development snapshot not found"):
        evaluate(cand, tmp_path / "out_missing_dev", holdout=ho_valid)
    dev_path.write_bytes(dev_backup)

    # PYTHONPATH / extra sys.path sibling imports and aliased/from dynamic imports are rejected.
    ext_dir = tmp_path / "ext_helpers"
    ext_dir.mkdir()
    (ext_dir / "extmod.py").write_text("V = 1\n")
    monkeypatch.syspath_prepend(str(ext_dir))
    ext_cand = tmp_path / "ext_cand.py"
    ext_cand.write_text(
        "import naughty as nt\nimport extmod\n"
        "strategy = nt.Strategy('e').long(enter=nt.close > extmod.V).size(qty=1)\n"
    )
    with pytest.raises(ValueError, match="Inline local module 'extmod'"):
        evaluate(ext_cand, None, quiet=True)

    from_dyn = tmp_path / "from_dyn.py"
    from_dyn.write_text(
        "import naughty as nt\nfrom importlib import import_module as im\nim('math')\n"
        "strategy = nt.Strategy('fd').long(enter=nt.close > 0).size(qty=1)\n"
    )
    with pytest.raises(ValueError, match=r"importlib\.import_module"):
        evaluate(from_dyn, None, quiet=True)

    alias_dyn = tmp_path / "alias_dyn.py"
    alias_dyn.write_text(
        "import importlib as il, naughty as nt\nil.import_module('math')\n"
        "strategy = nt.Strategy('ad').long(enter=nt.close > 0).size(qty=1)\n"
    )
    with pytest.raises(ValueError, match=r"importlib\.import_module"):
        evaluate(alias_dyn, None, quiet=True)

    # verify_signals skips simultaneous long+short entry conflicts and handles locked + opposite.
    both = (
        nt.Strategy("both")
        .long(enter=nt.close > 0, exit=nt.close < 0)
        .short(enter=nt.close > 0, exit=nt.close < 0)
        .size(qty=1)
    )
    clock = pl.Series("ts_event", [0, 1, 2, 3])
    sig = pl.DataFrame(
        {
            "ts_event": clock,
            "research_long_enter": [1, 1, 0, 1],
            "research_long_exit": [0, 0, 1, 0],
            "research_short_enter": [1, 0, 0, 1],
            "research_short_exit": [0, 0, 0, 0],
        }
    )
    trades = pl.DataFrame(
        {
            "side": ["BUY", "SELL"],
            "ts_opened": [1, 3],
            "ts_closed": [2, None],
            "is_closed": [True, False],
        }
    )
    res = verify(both, sig, trades, clock)
    assert res["status"] == "matched" and res["locked_bars"] == 1 and res["expected_legs"] == 3


def test_evaluate_hardening_guards_and_holdout_pin(tmp_path: Path) -> None:
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    ev_mod = runpy.run_path(str(tmp_path / "evaluate.py"))
    evaluate = ev_mod["evaluate"]
    load_candidate = ev_mod["load_candidate"]
    preflight_holdout = ev_mod["preflight_holdout"]

    # Dynamic loaders, star-imports, and exec/eval/compile must be rejected.
    blocked_cases = [
        (
            "util_direct.py",
            "import importlib.util, naughty as nt\n"
            "importlib.util.spec_from_file_location('s', 'x.py')\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"importlib\.util\.spec_from_file_location",
        ),
        (
            "util_alias.py",
            "import importlib.util as u, naughty as nt\n"
            "u.spec_from_file_location('s', 'x.py')\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"importlib\.util\.spec_from_file_location",
        ),
        (
            "importlib_nested.py",
            "import importlib, naughty as nt\n"
            "importlib.util.spec_from_file_location('s', 'x.py')\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"importlib\.util\.spec_from_file_location",
        ),
        (
            "machinery_from.py",
            "from importlib.machinery import SourceFileLoader as SFL\nimport naughty as nt\n"
            "SFL('s', 'x.py')\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"importlib\.machinery\.SourceFileLoader",
        ),
        (
            "star_importlib.py",
            "from importlib import *\nimport naughty as nt\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"from importlib import \*",
        ),
        (
            "exec_call.py",
            "import naughty as nt\nexec('x = 1')\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"disallowed exec",
        ),
        (
            "eval_call.py",
            "import builtins as b, naughty as nt\nb.eval('1 + 1')\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"disallowed builtins\.eval",
        ),
        (
            "compile_call.py",
            "import naughty as nt\ncompile('1', '<x>', 'eval')\n"
            "strategy = nt.Strategy('a').long(enter=nt.close > 0).size(qty=1)\n",
            r"disallowed compile",
        ),
    ]
    for name, src, pattern in blocked_cases:
        cand = tmp_path / name
        cand.write_text(src)
        with pytest.raises(ValueError, match=pattern):
            load_candidate(cand, tmp_path)

    # Empty dir matching a builtin stdlib module name must not false-positive.
    (tmp_path / "sys").mkdir()
    builtin_cand = tmp_path / "builtin_ok.py"
    builtin_cand.write_text(
        "import sys, naughty as nt\n"
        "strategy = nt.Strategy('b').long(enter=nt.close > sys.float_info.epsilon).size(qty=1)\n"
    )
    _, loaded = load_candidate(builtin_cand, tmp_path)
    assert loaded.name == "b"

    # Check-only rejects malformed funding and settlement fields.
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    manifest = tmp_path / "manifest.json"
    base_cfg = json.loads(manifest.read_text())
    snap = tmp_path / "development.parquet"
    simple_cand = tmp_path / "simple.py"
    simple_cand.write_text(
        "import naughty as nt\nstrategy = nt.Strategy('s').long(enter=nt.close > 0).size(qty=1)\n"
    )

    data.with_columns(funding=0.0001, funding_settlement=pl.lit("bad")).write_parquet(snap)
    manifest.write_text(
        json.dumps({**base_cfg, "sha256": hashlib.sha256(snap.read_bytes()).hexdigest()})
    )
    with pytest.raises(ValueError, match="funding_settlement"):
        evaluate(simple_cand, None, quiet=True)

    data.with_columns(funding=pl.lit("not_numeric")).write_parquet(snap)
    manifest.write_text(
        json.dumps({**base_cfg, "sha256": hashlib.sha256(snap.read_bytes()).hexdigest()})
    )
    with pytest.raises(ValueError, match="funding"):
        evaluate(simple_cand, None, quiet=True)

    # preflight_holdout returns ho_sha and evaluate rejects a mismatched expected_holdout_sha256.
    dev_path = tmp_path / "development.parquet"
    ho_path = tmp_path / "ho.parquet"
    data.slice(0, 240).write_parquet(dev_path)
    data.write_parquet(ho_path)
    manifest.write_text(
        json.dumps(
            {
                **base_cfg,
                "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
                "settle_funding": False,
                "holdout_start": data["timestamp"][240].isoformat().replace("+00:00", "Z"),
            }
        )
    )
    ho_sha = preflight_holdout(simple_cand, ho_path)
    assert ho_sha == hashlib.sha256(ho_path.read_bytes()).hexdigest()
    ho_out = tmp_path / "ho_mismatch"
    with pytest.raises(ValueError, match="changed since preflight"):
        evaluate(simple_cand, ho_out, holdout=ho_path, expected_holdout_sha256="0" * 64)
    assert not ho_out.exists()
