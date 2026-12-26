"""Differential checks for the bound Mode C runtime."""

import math

import pytest

import naughty as nt
from naughty import policy as p
from naughty.compiler.policy import PolicyStrategy
from naughty.expr import ExprDType
from naughty.policy._bound import bind
from naughty.policy.expr import ProjectedPosition, projected_price


def test_bound_readers_follow_event_values_and_reference_semantics() -> None:
    mark = p.market(nt.close)
    last = p.state_ref("last", ExprDType.FLOAT)
    a = ProjectedPosition()
    expressions = (
        p.when(p.pos.is_flat, p.bar.close, p.pos.avg_entry_px),
        p.pos.is_long & (p.pos.qty >= last),
        p.bar.after_last_fill | (p.bar.low <= p.bar.high),
        p.min(p.bar.open, mark),
        p.max(p.pos.entry_notional, p.bar.close),
        (p.wallet.balance * 0.1 + last - p.fill.commission) / mark,
        a.qty * a.avg_entry + a.entry_notional - projected_price(),
        (mark > 0) & (mark < 2),
        p.floor_tick(p.bar.close),
    )
    readers = tuple(map(bind, expressions))
    env = p.PolicyEvalContext()
    for i, value in enumerate((0.0, 1e-12, 1.25, -1.0, math.inf, math.nan)):
        env.state = {"last": float(i)}
        env.market = {} if i == 0 else {nt.close.cse_key(): value}
        env.qty = env.bar_close = env.projected_price = value
        env.avg_px = env.bar_open = env.projected_avg = 10.0
        env.entry_notional = env.projected_entry_notional = 30.0
        env.projected_qty = 3.0
        env.bar_low, env.bar_high = 9.0, 11.0
        env.after_last_fill = i % 2 == 0
        env.tick_size = 0.01
        for expr, reader in zip(expressions, readers, strict=True):
            actual, expected = reader(env), p.evaluate(expr, env)
            assert type(actual) is type(expected)
            assert actual == expected or (math.isnan(actual) and math.isnan(expected))


def test_when_is_lazy_but_logic_reads_both_sides() -> None:
    missing = p.state_ref("missing", ExprDType.BOOL)
    env = p.PolicyEvalContext()
    assert bind(p.when(p.pos.is_flat, True, missing))(env) is True
    with pytest.raises(KeyError, match="missing"):
        bind(p.pos.is_flat | missing)(env)
    with pytest.raises(KeyError, match="missing"):
        bind(p.pos.is_long & missing)(env)


def test_state_rules_publish_simultaneously_and_reset() -> None:
    prev = p.state_ref("count", ExprDType.FLOAT, prev=True)
    plan = p.order_plan(
        state=[
            p.StateVar("count", on_bar=prev + 1),
            p.StateVar("prior", on_bar=prev),
            p.StateVar("price", init=5.0, on_bar=p.bar.close),
        ],
        slots=[p.Action.once("entry", side="buy", when=p.pos.is_flat, qty=1)],
    )
    runtime = (
        nt.Strategy("state").policy(plan).compile(timeframe="1m", instruments={"BTC": "BTC.SIM"})
    )
    assert isinstance(runtime, PolicyStrategy)
    env = p.PolicyEvalContext()
    runtime._apply_state("bar", env)
    assert env.state == {"count": 1.0, "prior": 0.0, "price": 5.0}
    env.bar_close = 9.0
    runtime._apply_state("bar", env)
    assert env.state == {"count": 2.0, "prior": 1.0, "price": 9.0}
    runtime.naughty_policy_reset()
    runtime._apply_state("bar", env)
    assert env.state == {"count": 1.0, "prior": 0.0, "price": 9.0}
