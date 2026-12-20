"""Mode B risk exits must take precedence over scheduled target weights."""

from typing import Any

import pytest

from conftest import make_bars_from_closes, make_linear_perp, run_engine
from naughty.compiler import compile_strategy
from naughty.compiler.rebalancer import RebalancerFSM, StopCooldownState
from naughty.expr import close, when
from naughty.strategy import StopCooldown, Strategy


def _run_weights(spec: Strategy, closes: list[float]) -> dict[str, Any]:
    inst = make_linear_perp("BTCUSDT")
    strategy = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    return run_engine(strategy, instruments=[inst], bars=make_bars_from_closes(inst, closes))


@pytest.mark.parametrize("bell", ["01:00", "02:00"])
def test_flatten_bell_blocks_new_entry_even_when_flat(bell: str) -> None:
    spec = (
        Strategy("bell")
        .weights({"BTCUSDT": when(close.on("BTCUSDT") > 100, 0.25).otherwise(0.0)})
        .session_flatten(bell, tz="UTC")
    )
    result = _run_weights(spec, [101.0] if bell == "01:00" else [99.0, 101.0])
    assert result["net_positions"]["BTCUSDT.BINANCE"] == 0.0
    assert result["diagnostics"]["session_flattens"] == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_stop_requires_opposite_target_after_neutral_bar(side: int) -> None:
    price = close.on("BTCUSDT")
    weight = (
        when(price == 100, side * 0.25).when(abs(price - 100) > 15, -side * 0.25).otherwise(0.0)
    )
    spec = (
        Strategy("flip")
        .weights({"BTCUSDT": weight})
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="on_sign_flip")
    )
    closes = [100.0, 100.0 - side * 10, 100.0 - side * 5, 100.0]
    stopped = _run_weights(spec, closes)
    assert stopped["diagnostics"]["stop_hits"] == 1
    assert stopped["net_positions"]["BTCUSDT.BINANCE"] == 0.0
    flipped = _run_weights(spec, [*closes, 100.0 + side * 20])
    assert flipped["net_positions"]["BTCUSDT.BINANCE"] * side < 0.0


def test_flatten_closes_existing_leg_and_allows_next_bar_rebalance() -> None:
    spec = Strategy("held").weights({"BTCUSDT": 0.25}).session_flatten("02:00", tz="UTC")
    at_bell = _run_weights(spec, [100.0, 100.0])
    assert at_bell["diagnostics"]["session_flattens"] == 1
    assert at_bell["net_positions"]["BTCUSDT.BINANCE"] == 0.0
    after = _run_weights(spec, [100.0, 100.0, 100.0])
    assert after["net_positions"]["BTCUSDT.BINANCE"] > 0.0


def test_invalid_or_dust_target_cannot_unlock_sign_flip_cooldown() -> None:
    fsm = RebalancerFSM(num_legs=1, cooldown_policy=StopCooldown.ON_SIGN_FLIP)
    fsm.trigger_leg_stop(leg_idx=0, position_sign=1, ts_event=1, close_order_id=None)
    for ts, weight in enumerate([float("nan"), -float("inf"), -1e-20], start=2):
        assert fsm.resolve_effective_weight(leg_idx=0, raw_weight=weight, ts_event=ts) == 0.0
        assert fsm.ctx.legs[0].state is StopCooldownState.COOLDOWN_SIGN_FLIP
        assert fsm.ctx.legs[0].cooldown_from_sign == 1
