"""Bind immutable Mode C expression operators once, without caching event values."""

import math
import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

from naughty.policy.expr import _POLICY_QTY_EPS, PolicyEvalContext, _safe_div, evaluate

if TYPE_CHECKING:
    from naughty.policy.expr import PolicyExpr

type Evaluator = Callable[[PolicyEvalContext], float | bool]

# Keep uncommon operators on the reference evaluator. Use fixed readers rather
# than resolving arbitrary user-supplied AST fields as Python attributes.
_READERS: Final[frozendict[tuple[str, str], Evaluator]] = frozendict(
    {
        ("pos", "is_flat"): lambda e: abs(e.qty) <= _POLICY_QTY_EPS,
        ("pos", "is_long"): lambda e: e.qty > 0.0,
        ("pos", "qty"): lambda e: e.qty,
        ("pos", "avg_entry_px"): lambda e: e.avg_px,
        ("pos", "entry_notional"): lambda e: e.entry_notional,
        ("bar", "close"): lambda e: e.bar_close,
        ("bar", "high"): lambda e: e.bar_high,
        ("bar", "low"): lambda e: e.bar_low,
        ("bar", "open"): lambda e: e.bar_open,
        ("bar", "after_last_fill"): lambda e: e.after_last_fill,
        ("projected", "qty"): lambda e: e.projected_qty,
        ("projected", "avg_entry"): lambda e: e.projected_avg,
        ("projected", "entry_notional"): lambda e: e.projected_entry_notional,
        ("projected", "price"): lambda e: e.projected_price,
    }
)

_NUMERIC: Final[frozendict[str, Callable[[float, float], float | bool]]] = frozendict[
    str, Callable[[float, float], float | bool]
](
    {
        "add": operator.add,
        "sub": operator.sub,
        "mul": operator.mul,
        "div": _safe_div,
        "gt": operator.gt,
        "ge": operator.ge,
        "lt": operator.lt,
        "le": operator.le,
    }
)


def bind(expr: PolicyExpr) -> Evaluator:
    """Select direct readers and reducers for the common policy hot paths."""
    op, args = expr.op, expr.args
    if op == "literal":
        value = args[0]
        return lambda env: value
    if op == "state":
        name = args[0]
        return lambda env: env.state[name]
    if op == "market":
        key = args[1]
        return lambda env: env.market.get(key, math.nan)
    if op in ("pos", "bar", "projected"):
        reader = _READERS.get((op, args[0]))
        if reader is not None:
            return reader
    if op == "when":
        cond, yes, no = map(bind, args)
        return lambda env: yes(env) if cond(env) else no(env)
    if op in ("min", "max") and len(args) == 2:
        first, second = map(bind, args)
        reduce_pair = min if op == "min" else max

        def pair(env: PolicyEvalContext) -> float:
            a, b = float(first(env)), float(second(env))
            return reduce_pair(a, b) if math.isfinite(a) and math.isfinite(b) else math.nan

        return pair
    numeric = _NUMERIC.get(op)
    if numeric is not None:
        lhs, rhs = map(bind, args)
        return lambda env: numeric(float(lhs(env)), float(rhs(env)))
    if op in ("and", "or"):
        left, right = map(bind, args)
        # Both operands are evaluated, even when the first determines the result.
        combine = operator.and_ if op == "and" else operator.or_
        return lambda env: combine(bool(left(env)), bool(right(env)))
    return lambda env: evaluate(expr, env)
