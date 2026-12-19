"""Exercise the scaffolded development evaluator and independent equity checker."""

import hashlib
import json
import runpy
import shutil
from pathlib import Path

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
    path.write_text(json.dumps(config))
    strategy = tmp_path / "strategy.py"
    strategy.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('x').long(enter=nt.close>0).size(qty=1)"
    )
    trial = tmp_path / "trial"
    evaluate(strategy, trial)
    assert check(trial, snapshot, "0.01") == (288, 1)
