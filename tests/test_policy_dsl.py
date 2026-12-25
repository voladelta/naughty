"""Declarative position-policy DSL tests (Mode C / OrderPlan)."""

from __future__ import annotations

import math
import types
from typing import Any
from unittest.mock import PropertyMock, patch

import polars as pl
import pytest

import naughty as nt
from conftest import HOUR_NS, T0_NS
from naughty.compiler.policy import PolicyStrategy
from naughty.expr import ExprDType, close
from naughty.policy.expr import PolicyEvalContext, evaluate, state_ref
from naughty.policy.specs import ActionSpec, LadderSpec, SlotSpec, StateVar, trailing_extrema
from naughty.strategy import StrategyMode


def _bars(closes: list[float], *, start_ns: int = T0_NS, step_ns: int = HOUR_NS) -> pl.DataFrame:
    rows = []
    for i, c in enumerate(closes):
        ts = start_ns + (i + 1) * step_ns
        hi = max(c + 1.0, c * 1.01)
        lo = min(c - 1.0, c * 0.99)
        rows.append(
            {"ts_event": ts, "open": c, "high": hi, "low": lo, "close": c, "volume": 1000.0}
        )
    return pl.DataFrame(rows)


def _bar_env(
    state: dict[str, float | bool],
    *,
    high: float,
    low: float,
    close_px: float,
    after_last_fill: bool = True,
) -> PolicyEvalContext:
    env = PolicyEvalContext()
    env.bar_high = high
    env.bar_low = low
    env.bar_close = close_px
    env.bar_open = close_px
    env.after_last_fill = after_last_fill
    env.state = state
    env.tick_size = 0.01
    return env


def test_policy_inspect_warmup_market_slots_and_fingerprint() -> None:
    p = nt.policy
    ema = close.ema(20)
    plan = p.order_plan(
        state=[p.trailing_extrema("trail"), p.running_peak("peak", p.wallet.net_realized)],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (ema > 0.0),
                price=ema * 0.99,
                qty=p.wallet.balance * 0.05 / close,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.02),
                qty=p.pos.qty,
            ),
        ],
    )
    strat = nt.Strategy("policy_inspect").policy(plan)
    inspected = strat.inspect("1h", symbol="BTC")
    assert inspected.mode is StrategyMode.MODE_POLICY
    assert inspected.warmup_by_tf["1h"] >= 20
    assert inspected.policy_spec is plan
    assert len(inspected.policy_market_slots) == len(p.iter_market_exprs(plan))

    compiled = strat.compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
    fp1 = compiled.naughty_plan_fingerprint()

    plan2 = p.order_plan(
        state=[p.trailing_extrema("trail"), p.running_peak("peak", p.wallet.net_realized)],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (ema > 0.0),
                price=ema * 0.98,
                qty=p.wallet.balance * 0.05 / close,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.02),
                qty=p.pos.qty,
            ),
        ],
    )
    fp2 = (
        nt.Strategy("policy_inspect")
        .policy(plan2)
        .compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
        .naughty_plan_fingerprint()
    )
    assert fp1 != fp2


def test_policy_validation_rejects_invalid_combinations() -> None:
    p = nt.policy
    base_slot = p.Slot.limit_or_market(
        "entry",
        side="buy",
        when=p.pos.is_flat,
        price=p.bar.close,
        qty=1.0,
    )
    plan = p.order_plan(slots=[base_slot])
    with pytest.raises(nt.InvalidExprError, match="cannot combine policy mode"):
        nt.Strategy("bad").long(enter=close > 0, exit=close < 0).size(qty=1).policy(plan)
    with pytest.raises(nt.CompilationError, match="exactly one tradable symbol"):
        nt.Strategy("bad").policy(plan).inspect(
            "1h",
            instruments={
                "BTC": "BTC-USD-PERP.HYPERLIQUID",
                "ETH": "ETH-USD-PERP.HYPERLIQUID",
            },
        )
    with pytest.raises(nt.InvalidExprError, match="bar-native"):
        nt.Strategy("bad").policy(plan).resolution("tick").inspect("1h", symbol="BTC")
    with pytest.raises(nt.InvalidExprError, match="non-reduce-only"):
        p.Slot.limit_or_market("short", side="sell", when=p.pos.is_flat, price=100.0, qty=1.0)
    with pytest.raises(nt.InvalidExprError, match="previous-state"):
        StateVar(
            "bad",
            ExprDType.FLOAT,
            0.0,
            on_bar=state_ref("bad", ExprDType.FLOAT, prev=False),
        )
    with pytest.raises(nt.InvalidExprError, match="Duplicate policy slot"):
        p.order_plan(slots=[base_slot, base_slot])
    with pytest.raises(nt.InvalidExprError, match="blocks unknown"):
        p.order_plan(
            slots=[
                p.Action.once(
                    "a",
                    side="sell",
                    reduce_only=True,
                    when=p.pos.is_long,
                    qty=1.0,
                    blocks=("missing",),
                )
            ]
        )


def test_trailing_extrema_state_reset_and_causal_skip() -> None:
    trail = trailing_extrema("tr")
    state = {v.name: v.init for v in trail.declarations}

    def apply_bar(high: float, low: float, close_px: float, *, eligible: bool = True) -> None:
        env = _bar_env(state, high=high, low=low, close_px=close_px, after_last_fill=eligible)
        updates: dict[str, float | bool] = {}
        for var in trail.declarations:
            assert var.on_bar is not None
            updates[var.name] = float(evaluate(var.on_bar, env))
        state.update(updates)

    apply_bar(10.0, 8.0, 9.0)
    assert state["tr.max_since_open"] == 10.0
    assert state["tr.min_since_max"] == 9.0  # new high resets to close, not low
    assert state["tr.min_since_open"] == 8.0
    assert state["tr.max_since_min"] == 9.0

    apply_bar(11.0, 9.0, 10.0)
    assert state["tr.max_since_open"] == 11.0
    assert state["tr.min_since_max"] == 10.0

    apply_bar(10.0, 7.0, 8.0)
    assert state["tr.max_since_open"] == 11.0
    assert state["tr.min_since_max"] == 7.0
    assert state["tr.min_since_open"] == 7.0
    assert state["tr.max_since_min"] == 8.0

    before = dict(state)
    apply_bar(20.0, 6.0, 18.0, eligible=False)
    assert state == before

    # fill resets every field to its initial value
    env = _bar_env(state, high=1.0, low=1.0, close_px=1.0)
    env.fill_qty = 1.0
    env.fill_px = 100.0
    env.fill_is_buy = True
    for var in trail.declarations:
        assert var.on_fill is not None
        state[var.name] = float(evaluate(var.on_fill, env))
    assert state == {v.name: v.init for v in trail.declarations}


def test_policy_backtest_entry_action_once_and_trade_accounting() -> None:
    p = nt.policy
    plan = p.order_plan(
        state=[],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=p.bar.close * 1.01,
                qty=p.wallet.balance * 0.10 / p.bar.close,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.02),
                qty=p.pos.qty,
            ),
        ],
    )
    strat = nt.Strategy("policy_backtest").policy(plan)
    df = _bars([100.0, 100.0, 101.0, 102.0, 103.0])
    res = nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) == 1
    assert float(trades["realized_pnl"][0]) > 0.0
    assert float(trades["qty"][0]) == pytest.approx(100.0)


def test_policy_ladder_runs_and_is_projected() -> None:
    p = nt.policy
    base_qty = p.wallet.balance * 0.05 / p.bar.close
    plan = p.order_plan(
        state=[],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=p.bar.close * 1.01,
                qty=base_qty,
                min_notional=1.0,
            ),
            p.Ladder.create(
                "grid",
                side="buy",
                max_levels=2,
                when=p.pos.is_long & (p.pos.entry_notional < p.wallet.balance),
                price=lambda a, level: a.avg_entry * (0.98 if level == 1 else 0.96),
                qty=lambda a, px, level: a.qty,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.05),
                qty=p.pos.qty,
            ),
        ],
    )
    strat = nt.Strategy("policy_ladder").policy(plan)
    df = _bars([100.0, 100.0, 97.0, 94.0, 95.0, 98.0, 102.0, 110.0])
    res = nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) >= 1
    assert float(trades["realized_pnl"][0]) > 0.0
    assert float(trades["qty"][0]) > 100.0


def test_policy_checkpoint_state_roundtrip() -> None:
    p = nt.policy
    trail = p.trailing_extrema("tr")
    plan = p.order_plan(
        state=[trail],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close,
                qty=1.0,
            )
        ],
    )
    compiled = (
        nt.Strategy("policy_ckpt")
        .policy(plan)
        .compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
    )
    assert isinstance(compiled, PolicyStrategy)
    compiled._policy_initialized = True
    compiled._policy_initial_balance = 123_456.0
    compiled._policy_realized = 42.0
    compiled._policy_fees = 1.5
    compiled._policy_qty = 2.0
    compiled._policy_avg_px = 101.0
    compiled._policy_last_fill_ts = 77
    compiled._policy_values["tr.max_since_open"] = 110.0
    compiled._policy_values["tr.min_since_max"] = 105.0
    blob = compiled.naughty_policy_save_state()
    clone = (
        nt.Strategy("policy_ckpt")
        .policy(plan)
        .compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
    )
    assert isinstance(clone, PolicyStrategy)
    clone.naughty_policy_load_state(blob)
    assert clone._policy_initialized is True
    assert clone._policy_initial_balance == 123_456.0
    assert clone._policy_realized == 42.0
    assert clone._policy_fees == 1.5
    assert clone._policy_qty == 2.0
    assert clone._policy_avg_px == 101.0
    assert clone._policy_last_fill_ts == 77
    assert clone._policy_values["tr.max_since_open"] == 110.0
    assert clone._policy_values["tr.min_since_max"] == 105.0
    assert math.isfinite(clone._policy_values["tr.min_since_open"])


def test_policy_resting_limit_entry_and_base_checkpoint_roundtrip() -> None:
    p = nt.policy
    trail = p.trailing_extrema("tr")
    plan = p.order_plan(
        state=[trail],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=99.0,
                qty=10.0,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.05),
                qty=p.pos.qty,
            ),
        ],
    )
    strat = nt.Strategy("policy_resting").policy(plan)
    df = _bars([100.0, 100.0, 98.0, 100.0, 106.0])
    res = nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) == 1
    assert float(trades["avg_px_open"][0]) == pytest.approx(99.0)
    assert float(trades["realized_pnl"][0]) > 0.0

    compiled = strat.compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
    clone = strat.compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
    assert isinstance(compiled, PolicyStrategy)
    assert isinstance(clone, PolicyStrategy)
    compiled._policy_values["tr.max_since_open"] = 111.0
    state = compiled.on_save()
    clone.on_load(state)
    assert clone._policy_values["tr.max_since_open"] == 111.0


def test_policy_resting_buy_and_reduce_only_exit_coexist_and_flatten_invalidates_grid() -> None:
    p = nt.policy
    plan = p.order_plan(
        state=[],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=p.bar.close * 1.01,
                qty=1.0,
                min_notional=1.0,
            ),
            p.Slot.limit_or_market(
                "grid",
                side="buy",
                when=p.pos.is_long,
                price=90.0,
                qty=1.0,
                min_notional=1.0,
            ),
            p.Slot.limit_or_market(
                "tp",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long,
                price=105.0,
                qty=p.pos.qty,
                min_notional=1.0,
            ),
        ],
    )

    class Obs:
        def __init__(self) -> None:
            self.fills: list[tuple[bool, float]] = []

        def on_order_filled(self, event: Any, *, strategy: Any) -> None:
            del strategy
            self.fills.append((bool(event.is_buy), float(event.last_px.as_double())))

        def on_position_opened(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_changed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_closed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    strat = nt.Strategy("policy_coexist").policy(plan)
    df = _bars([100.0, 100.0, 100.0])
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 2)
        .then(pl.lit(106.0))
        .otherwise(pl.col("high"))
        .alias("high")
    )
    df = pl.concat(
        [
            df,
            pl.DataFrame(
                [
                    {
                        "ts_event": int(df["ts_event"][-1]) + HOUR_NS,
                        "open": 50.0,
                        "high": 50.0,
                        "low": 50.0,
                        "close": 50.0,
                        "volume": 1000.0,
                    }
                ]
            ),
        ]
    )
    obs = Obs()
    res = nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
        observer=obs,
    )
    del res
    assert any((not is_buy and px == pytest.approx(105.0)) for is_buy, px in obs.fills)
    assert not any(is_buy and px == pytest.approx(90.0) for is_buy, px in obs.fills)


def test_policy_risk_limits_block_increasing_orders() -> None:
    p = nt.policy
    plan = p.order_plan(
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close * 1.01,
                qty=100.0,
                min_notional=1.0,
            )
        ]
    )
    strat = nt.Strategy("policy_risk").policy(plan)
    compiled = strat.compile(
        timeframe="1h",
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        risk_limits=nt.RiskLimits(max_order_notional_usd=50.0),
    )
    assert isinstance(compiled, PolicyStrategy)
    compiled._policy_initial_balance = 100_000.0
    compiled._policy_qty = 0.0
    assert compiled._policy_risk_ok(100.0, 100.0, reduce_only=False) is False
    assert compiled.naughty_diagnostics()["risk_blocks"] == 1
    assert compiled._policy_risk_ok(0.1, 100.0, reduce_only=False) is True


def test_policy_action_min_notional_and_noop_blocks() -> None:
    p = nt.policy
    plan = p.order_plan(
        min_notional=100.0,
        slots=[
            p.Action.once(
                "tiny",
                side="buy",
                when=p.pos.is_flat,
                qty=0.01,
                blocks=("entry",),
            ),
            p.Action.once(
                "zero",
                side="buy",
                when=p.pos.is_long,
                qty=0.0,
                blocks=("entry2",),
            ),
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close * 1.01,
                qty=10.0,
                min_notional=1.0,
            ),
            p.Slot.limit_or_market(
                "entry2",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close * 1.02,
                qty=10.0,
                min_notional=1.0,
            ),
        ],
    )
    strat = nt.Strategy("policy_action_min").policy(plan)
    res = nt.run(
        strat,
        data={"BTC": _bars([100.0, 100.0, 100.0])},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) == 1
    assert float(trades["qty"][0]) == pytest.approx(20.0)


def test_policy_fingerprint_distinguishes_swapped_market_leaves() -> None:
    p = nt.policy
    e_a = close.ema(10) + 1.0
    e_b = close.ema(20) + 1.0

    def make(a, b):
        return nt.Strategy("fp").policy(
            p.order_plan(
                slots=[
                    p.Slot.limit_or_market("s0", side="buy", when=p.pos.is_flat, price=a, qty=1.0),
                    p.Slot.limit_or_market("s1", side="buy", when=p.pos.is_flat, price=b, qty=1.0),
                ]
            )
        )

    fp1 = (
        make(e_a, e_b)
        .compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
        .naughty_plan_fingerprint()
    )
    fp2 = (
        make(e_b, e_a)
        .compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
        .naughty_plan_fingerprint()
    )
    assert fp1 != fp2


def test_policy_expr_and_spec_structural_equality_and_fill_scope() -> None:
    p = nt.policy
    s1 = p.Slot.limit_or_market("e", side="buy", when=p.pos.is_flat, price=100.0, qty=1.0)
    s2 = p.Slot.limit_or_market("e", side="buy", when=p.pos.is_flat, price=100.0, qty=1.0)
    assert s1 == s2
    env = PolicyEvalContext()
    assert evaluate(p.fill.is_sell, env) is False
    with pytest.raises(nt.InvalidExprError, match="fill facts are only valid"):
        p.Slot.limit_or_market("bad", side="buy", when=p.fill.is_buy, price=100.0, qty=1.0)
    with pytest.raises(nt.InvalidExprError, match="only block later-priority"):
        p.order_plan(
            slots=[
                p.Slot.limit_or_market("early", side="buy", when=p.pos.is_flat, price=1.0, qty=1.0),
                p.Action.once(
                    "a",
                    side="sell",
                    reduce_only=True,
                    when=p.pos.is_long,
                    qty=1.0,
                    blocks=("early",),
                ),
            ]
        )


def test_policy_checkpoint_restore_rebinds_instrument_even_when_initialized() -> None:
    p = nt.policy
    plan = p.order_plan(
        slots=[
            p.Slot.limit_or_market("entry", side="buy", when=p.pos.is_flat, price=100.0, qty=1.0)
        ]
    )
    compiled = (
        nt.Strategy("policy_rebind")
        .policy(plan)
        .compile(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
    )
    fake_inst = types.SimpleNamespace(price_increment=0.01, min_notional=10.0)

    class FakeCache:
        def instrument(self, instrument_id: Any) -> Any:
            del instrument_id
            return fake_inst

        def orders_open(self, **kwargs: Any) -> list[Any]:
            del kwargs
            return []

    assert isinstance(compiled, PolicyStrategy)
    compiled._policy_initialized = True
    compiled._policy_loaded_from_checkpoint = True
    compiled._policy_inst = None
    compiled._policy_tick = 0.0
    with patch.object(PolicyStrategy, "cache", new_callable=PropertyMock, return_value=FakeCache()):
        assert compiled._policy_ensure_initialized() is True
    assert compiled._policy_inst is fake_inst
    assert compiled._policy_tick == pytest.approx(0.01)
    assert compiled._policy_min_notional == pytest.approx(10.0)


def test_policy_moving_limit_replaces_after_cancel_ack() -> None:
    p = nt.policy
    plan = p.order_plan(
        min_notional=1.0,
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close - 5.0,
                qty=1.0,
            )
        ],
    )
    strat = nt.Strategy("policy_moving_limit").policy(plan)

    class Obs:
        def __init__(self) -> None:
            self.fills: list[tuple[bool, float]] = []

        def on_order_filled(self, event: Any, *, strategy: Any) -> None:
            del strategy
            self.fills.append((bool(event.is_buy), float(event.last_px.as_double())))

        def on_position_opened(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_changed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_closed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    base = 1_704_067_200_000_000_000
    rows = []
    for i, (o, h, low, c) in enumerate(
        [(100.0, 101.0, 99.0, 100.0), (97.0, 98.0, 96.0, 97.0), (94.0, 96.0, 91.0, 94.0)]
    ):
        rows.append(
            {
                "ts_event": base + (i + 1) * HOUR_NS,
                "open": o,
                "high": h,
                "low": low,
                "close": c,
                "volume": 1000.0,
            }
        )
    obs = Obs()
    nt.run(
        strat,
        data={"BTC": pl.DataFrame(rows)},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
        observer=obs,
    )
    assert obs.fills == [(True, 92.0)]


def test_policy_bool_ordering_and_spec_type_guards() -> None:
    p = nt.policy
    with pytest.raises(nt.InvalidExprError, match="requires float operands"):
        _ = p.pos.is_flat < p.pos.is_long
    with pytest.raises(nt.InvalidExprError, match="requires float operands"):
        _ = p.pos.is_flat >= p.literal(True)

    # Equality on bool PolicyExpr still evaluates without coercing bools to float.
    env = _bar_env({}, high=10.0, low=9.0, close_px=9.5)
    assert evaluate(p.pos.is_flat == p.literal(True), env) is True
    assert evaluate(p.pos.is_flat != p.literal(False), env) is True

    # Direct spec construction rejects non-PolicyExpr fields with InvalidExprError.
    not_expr: Any = True
    not_expr_f: Any = 1.0
    not_expr_stop: Any = False
    with pytest.raises(nt.InvalidExprError, match=r"Slot\.when must be bool"):
        SlotSpec(
            name="bad",
            side="buy",
            when=not_expr,
            price=p.literal(1.0),
            qty=p.literal(1.0),
        )
    with pytest.raises(nt.InvalidExprError, match=r"Action\.when must be bool"):
        ActionSpec(
            name="bad",
            side="buy",
            when=p.literal(True),
            qty=not_expr_f,
        )
    with pytest.raises(nt.InvalidExprError, match=r"Ladder\.stop_when entries"):
        LadderSpec(
            name="bad",
            side="buy",
            max_levels=1,
            when=p.literal(True),
            stop_when=(not_expr_stop,),
            price=(p.literal(1.0),),
            qty=(p.literal(1.0),),
        )
