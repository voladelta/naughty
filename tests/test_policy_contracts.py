"""Mode C construction invariants and replay through the actual order engine."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

import naughty as nt
from conftest import HOUR_NS, T0_NS
from naughty.compiler import NaughtyStrategy
from naughty.compiler.policy import PolicyStrategy
from naughty.expr import ExprDType

p = nt.policy


def _plan() -> p.OrderPlan:
    return p.order_plan(slots=[p.Action.once("enter", when=p.pos.is_flat, side="buy", qty=1)])


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "modifier",
    [
        lambda s: s.stop_loss(pct=0.01),
        lambda s: s.size(qty=2),
        lambda s: s.universe(where=False),
        lambda s: s.with_runtime(NaughtyStrategy),
        lambda s: s.take_profit(pct=0.01),
    ],
)
def test_unsupported_policy_modifiers_in_both_orders(modifier: Any, first: bool) -> None:
    s = nt.Strategy("policy_modifiers")
    original = s.policy(_plan()) if first else modifier(s)
    apply = modifier if first else lambda spec: spec.policy(_plan())
    with pytest.raises(nt.InvalidExprError, match="cannot combine policy"):
        apply(original)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_policy_minimums(bad: float) -> None:
    with pytest.raises(nt.InvalidExprError, match="min_notional"):
        p.order_plan(slots=_plan().slots, min_notional=bad)
    with pytest.raises(nt.InvalidExprError, match="min_notional"):
        p.Slot.limit_or_market("a", side="buy", price=2, qty=1, when=True, min_notional=bad)
    with pytest.raises(nt.InvalidExprError, match="min_notional"):
        p.Ladder.create(
            "a",
            side="buy",
            max_levels=2,
            when=True,
            min_notional=bad,
            price=lambda *_: 2,
            qty=lambda *_: 1,
        )


def test_policy_buy_cannot_reduce_long() -> None:
    with pytest.raises(nt.InvalidExprError, match="reduce-only"):
        p.Action.once("bad", side="buy", qty=1, when=True, reduce_only=True)


def test_compound_expression_is_frozen_and_hashable() -> None:
    a = (p.market(nt.close.ema(3)) + p.bar.close) / 2
    b = (p.market(nt.close.ema(3)) + p.bar.close) / 2
    assert a.structural_eq(b)
    assert hash(a) == hash(b)
    with pytest.raises(FrozenInstanceError):
        setattr(a, "args", ())  # noqa: B010


def test_lot_flooring() -> None:
    s = nt.Strategy("lots").policy(_plan()).compile(timeframe="1h", instruments={"BTC": "BTC.SIM"})
    assert isinstance(s, PolicyStrategy)
    s._policy_inst = SimpleNamespace(size_precision=3, size_increment=0.001)
    assert s._quantize_qty(0.123999) == 0.123
    assert s._quantize_qty(0.000999) is None
    assert s._quantize_qty(0.3 - 0.2) == 0.1


def _counter() -> nt.Strategy:
    count = p.StateVar("count", on_bar=p.state_ref("count", ExprDType.FLOAT, prev=True) + 1)
    return nt.Strategy("counter").policy(
        p.order_plan(
            state=[count],
            slots=[
                p.Action.once(
                    "entry", side="buy", when=p.state_ref("count", ExprDType.FLOAT) == 7, qty=1
                ),
                p.Slot.limit_or_market(
                    "exit",
                    side="sell",
                    reduce_only=True,
                    price=105,
                    qty=p.pos.qty,
                    when=p.pos.is_long,
                ),
            ],
        )
    )


def _bars() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts_event": [T0_NS + i * HOUR_NS for i in range(1, 15)],
            "open": [100.0] * 14,
            "high": [100.0] * 12 + [106.0] * 2,
            "low": [100.0] * 14,
            "close": [100.0] * 14,
            "volume": [100.0] * 14,
        }
    )


def test_policy_parity_open_position_and_resting_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    fills = []
    original = PolicyStrategy._handle_policy_fill

    def record(self: PolicyStrategy, event: Any) -> None:
        fills.append((event.ts_event - T0_NS) // HOUR_NS)
        original(self, event)

    monkeypatch.setattr(PolicyStrategy, "_handle_policy_fill", record)
    report = nt.verify_parity(
        _counter(), data={"BTC": _bars()}, timeframe="1h", warmup_bars=5, restart_bar=10
    )
    assert report.passed, report.summary()
    assert fills == [7, 13] * 3


def test_policy_parity_catches_equal_counts_with_different_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PolicyStrategy, "_queue_policy_warmup", lambda *_: None)
    report = nt.verify_parity(
        _counter(), data={"BTC": _bars()}, timeframe="1h", warmup_bars=5, restart_bar=10
    )
    assert report.batch_trades == report.hydrated_trades == 1
    assert not report.passed
    assert any("policy fill[0]" in message for message in report.mismatches)


def test_emergency_slot_is_reserved() -> None:
    with pytest.raises(nt.InvalidExprError, match="reserved"):
        p.order_plan(slots=[p.Action.once("__late_fill_close__", side="buy", when=True, qty=1)])


def test_unready_market_reducer_retains_checkpointable_value() -> None:
    var = p.StateVar("price", init=10.0, on_bar=p.market(nt.close.ema(3)))
    strategy = nt.Strategy("unready").policy(p.order_plan(state=[var], slots=_plan().slots))
    compiled = strategy.compile(timeframe="1h", instruments={"BTC": "BTC.SIM"})
    assert isinstance(compiled, PolicyStrategy)
    compiled._apply_state("bar", p.PolicyEvalContext())
    restored = strategy.compile(timeframe="1h", instruments={"BTC": "BTC.SIM"})
    assert isinstance(restored, PolicyStrategy)
    restored.on_load(compiled.on_save())
    assert restored.naughty_policy_values() == {"price": 10.0}


def test_partial_close_preserves_exact_remaining_lots() -> None:
    # A real fill sequence left 0.13785499999999962 BTC in the float ledger.
    # Flooring that value a second time stranded a one-lot position below $10.
    plan = p.order_plan(
        slots=[
            p.Action.once("entry", when=p.pos.is_flat, side="buy", qty=3.056963),
            p.Action.once(
                "partial",
                when=p.pos.qty > 1,
                side="sell",
                reduce_only=True,
                qty=2.919108,
            ),
            p.Action.once(
                "exit",
                when=p.pos.is_long & (p.pos.qty < 1),
                side="sell",
                reduce_only=True,
                qty=p.pos.qty,
            ),
        ]
    )
    s = nt.Strategy("partial_close").policy(plan)
    result = nt.run(
        s,
        data={"BTC": _bars().head(4)},
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=100_000,
    )
    assert result.trades()["ts_closed"][0] == T0_NS + 3 * HOUR_NS


def test_policy_parity_hydrates_at_venue_precision() -> None:
    peak = p.running_peak("peak", p.bar.high, on="bar")
    strategy = nt.Strategy("precision").policy(
        p.order_plan(
            state=[peak],
            slots=[p.Action.once("entry", side="buy", when=False, qty=1)],
        )
    )
    bars = _bars().with_columns(pl.Series("high", [110.1234567891] + [106.0] * 13))
    report = nt.verify_parity(
        strategy, data={"BTC": bars}, timeframe="1h", warmup_bars=5, restart_bar=10
    )
    assert report.passed, report.summary()
