"""Declarative position-policy DSL tests (Mode C / OrderPlan)."""

from __future__ import annotations

import math

import polars as pl
import pytest

import naughty as nt
from conftest import HOUR_NS, T0_NS
from naughty.compiler.policy import PolicyStrategy
from naughty.expr import ExprDType, close
from naughty.policy.expr import PolicyEvalContext, evaluate, state_ref
from naughty.policy.specs import StateVar, trailing_extrema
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

    compiled = strat.compile(
        timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}
    )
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
    fp2 = nt.Strategy("policy_inspect").policy(plan2).compile(
        timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}
    ).naughty_plan_fingerprint()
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
        p.Slot.limit_or_market(
            "short", side="sell", when=p.pos.is_flat, price=100.0, qty=1.0
        )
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
    compiled = nt.Strategy("policy_ckpt").policy(plan).compile(
        timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}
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
    clone = nt.Strategy("policy_ckpt").policy(plan).compile(
        timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}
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

    compiled = strat.compile(
        timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}
    )
    clone = strat.compile(
        timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}
    )
    assert isinstance(compiled, PolicyStrategy)
    assert isinstance(clone, PolicyStrategy)
    compiled._policy_values["tr.max_since_open"] = 111.0
    state = compiled.on_save()
    clone.on_load(state)
    assert clone._policy_values["tr.max_since_open"] == 111.0
