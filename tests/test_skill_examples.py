"""Exercise the skill as shipped, using only offline fixtures."""

import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.cli._loader import _load_strategy_target
from naughty.portfolio import BarSnapshot, PortfolioContext

EXAMPLES = Path(__file__).resolve().parents[1] / ".agents" / "skills" / "naughty" / "examples"


@pytest.mark.parametrize(
    ("example", "traded", "references"),
    [
        ("mode_a", {"xyz:XYZ100"}, {"^VIX", "^VXN"}),
        ("cross_venue", {"xyz:XYZ100"}, {"NQ=F", "^VIX", "^VXN"}),
        ("post_only", {"xyz:XYZ100"}, set()),
        ("mode_b", {"ETHUSDT", "BTCUSDT"}, set()),
        ("pit_momentum", set(), set()),  # Pool resolved after discovery.
        ("session_oco", {"XAUUSDT"}, set()),
        ("custom_indicator", {"ETH"}, set()),
    ],
)
def test_skill_strategy_plans(example: str, traded: set[str], references: set[str]) -> None:
    target = str(EXAMPLES / f"{example}.py")
    plan = runpy.run_path(target, run_name="__main__")["plan"]
    assert _load_strategy_target(target, {}).default_timeframe == plan.base_timeframe
    assert set(plan.traded_symbols) == traded
    assert set(plan.reference_symbols) == references
    assert not plan.warnings


def test_skill_offline_backtest() -> None:
    result = runpy.run_path(str(EXAMPLES / "minimal_offline.py"), run_name="__main__")["result"]
    assert result.diagnose()["trade_count"] > 0
    assert result.diagnose()["order_rejections"] == 0


def test_skill_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    demo = runpy.run_path(str(EXAMPLES / "validation.py"), run_name="__main__")
    assert len(demo["restored"].records) == len(demo["grid"].results) == 3
    assert demo["parity"].passed and demo["parity"].trade_parity_checked


def test_skill_validation_direct_subprocess(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / "validation.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_skill_unbound_plan_requires_resolution() -> None:
    strategy = runpy.run_path(str(EXAMPLES / "cross_venue.py"))["cme_lead_hl"]()
    unbound = strategy.inspect(timeframe="3m")
    assert unbound.tradable_symbols is None
    assert unbound.traded_symbols == ()
    bound = strategy.inspect(timeframe="3m", symbol="xyz:XYZ100")
    assert bound.traded_symbols == ("xyz:XYZ100",)
    assert set(bound.reference_symbols) == {"NQ=F", "^VIX", "^VXN"}


def test_skill_missing_stream_fails_before_loading() -> None:
    strategy = (
        nt.Strategy("missing_stream")
        .use(nt.Binance())
        .long(enter=nt.stream("unavailable_metric") > 0)
        .size(qty=1)
    )
    with pytest.raises(nt.CompilationError, match="unavailable_metric"):
        strategy.inspect(timeframe="1h", symbol="BTCUSDT")


def test_pairs_signal_invariant_to_quote_units() -> None:
    example = runpy.run_path(str(EXAMPLES / "mode_b.py"))
    strategy = example["pair_arb"].watch(z=example["z"])
    raw = runpy.run_path(str(EXAMPLES / "minimal_offline.py"))["load_data"]()
    x = np.arange(raw.height)
    prices = {
        "ETHUSDT": 2000 + 30 * np.cos(x / 15) + 40 * np.sin(x / 7),
        "BTCUSDT": 50000 + 800 * np.cos(x / 20) + 900 * np.sin(x / 7),
    }
    signals = []
    for scale in (1, 10):
        data = {
            symbol: raw.with_columns(
                open=price * scale,
                close=price * scale,
                high=(price + 1) * scale,
                low=(price - 1) * scale,
            )
            for symbol, price in prices.items()
        }
        result = nt.run(strategy, data=data, timeframe="1h")
        signals.append(result.watched()["z"].to_numpy())
    assert np.isfinite(signals[0]).any()
    np.testing.assert_allclose(*signals, atol=1e-8, rtol=0, equal_nan=True)


def test_dynamic_stop_missing_during_warmup() -> None:
    """A missing dynamic stop defers the TP only with arm_on_close."""

    raw = runpy.run_path(str(EXAMPLES / "minimal_offline.py"))["load_data"]()
    bars = raw.head(8).with_columns(
        open=100.0, high=pl.Series([102.0, 102.0] + [106.0] * 6), low=99.0, close=101.0
    )

    def simulate(arm: bool, *, risk: bool) -> pl.DataFrame:
        strategy = nt.Strategy("warmup_stop").long(enter=nt.close > 100.0)
        strategy = strategy.size(risk_pct=0.01) if risk else strategy.size(qty=1)
        strategy = strategy.stop_loss(
            at=nt.close.lag(20) - 5.0, dynamic=True, arm_on_close=arm
        ).take_profit(at=105.0)
        strategy.inspect(timeframe="1h", symbol="BTC")
        return nt.run(strategy, data=bars, symbol="BTC", timeframe="1h").trades()

    assert simulate(False, risk=False)["ts_closed"].to_list() == [
        bars["timestamp"].dt.epoch("ns")[2]
    ]
    assert simulate(True, risk=False)["ts_closed"].to_list() == [None]
    assert simulate(False, risk=True).is_empty()
    assert simulate(True, risk=True).is_empty()


def test_stateful_reserve_across_folds() -> None:

    demo = runpy.run_path(str(EXAMPLES / "stateful_portfolio.py"), run_name="__main__")
    result = demo["result"]
    assert result.diagnose()["order_denials"] == result.diagnose()["order_rejections"] == 0
    assert len(demo["endpoints"]) == 7
    assert demo["endpoints"][-1] == result.final_equity

    def context(equity: float, weight: float) -> PortfolioContext:
        return PortfolioContext(
            ts_event=1,
            symbols=("RISK", "RESERVE"),
            close={"RISK": 100.0, "RESERVE": 100.0},
            volume={},
            aux={},
            positions={"RISK": equity * weight / 100},
            actual_weights={},
            equity=equity,
            active_mask={"RISK": True, "RESERVE": True},
        )

    model = demo["ReserveModel"]()
    for t in range(demo["FOLD"]):
        model.on_bar(t, {"RISK": BarSnapshot(100, 100, 100, 100, 1)}, {})
    model.target_weights(context(1000, 0.6))
    assert model.target_weights(context(900, 0.6))["RISK"] == pytest.approx(0.5)
    restored = demo["ReserveModel"]()
    restored.load_state(model.save_state())
    for strategy in (model, restored):
        strategy.on_bar(20, {"RISK": BarSnapshot(100, 100, 100, 100, 1)}, {})
        assert strategy.high == 1000 and strategy.reduced
        reduced = strategy.target_weights(context(930, 0.4))
        assert reduced["RISK"] == pytest.approx(0.35)
        assert sum(reduced.values()) == pytest.approx(0.9)
        assert strategy.target_weights(context(980, 0.35))["RISK"] == pytest.approx(0.45)
    assert restored.save_state() == model.save_state()


def test_continuous_forecast_example() -> None:
    demo = runpy.run_path(str(EXAMPLES / "continuous_forecast.py"), run_name="__main__")
    plan = demo["plan"]
    stress = demo["stress"]
    drag = demo["drag"]
    assert plan.traded_symbols == ("BTCUSDT",)
    assert not plan.warnings
    assert len(stress.points) == 4
    assert float(stress.points[0].result.metrics["total_commissions"]) == 0.0
    assert isinstance(drag, nt.CostDragResult)
