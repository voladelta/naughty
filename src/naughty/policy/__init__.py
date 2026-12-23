"""Declarative position-policy DSL (Mode C) for fill-aware strategies."""

from naughty.policy import expr
from naughty.policy.expr import (
    PolicyEvalContext,
    PolicyExpr,
    all_of,
    any_of,
    bar,
    ceil_tick,
    clamp,
    evaluate,
    fill,
    floor_tick,
    lerp,
    literal,
    market,
    not_,
    pos,
    state_ref,
    wallet,
    when,
)
from naughty.policy.expr import (
    max as _max_expr,
)
from naughty.policy.expr import (
    min as _min_expr,
)
from naughty.policy.specs import (
    Action,
    ActionSpec,
    Ladder,
    LadderSpec,
    OrderPlan,
    Slot,
    SlotSpec,
    StateBundle,
    StateVar,
    iter_market_exprs,
    order_plan,
    running_peak,
    trailing_extrema,
)

min = _min_expr  # noqa: A001
max = _max_expr  # noqa: A001

__all__ = [
    "Action",
    "ActionSpec",
    "Ladder",
    "LadderSpec",
    "OrderPlan",
    "PolicyEvalContext",
    "PolicyExpr",
    "Slot",
    "SlotSpec",
    "StateBundle",
    "StateVar",
    "all_of",
    "any_of",
    "bar",
    "ceil_tick",
    "clamp",
    "evaluate",
    "expr",
    "fill",
    "floor_tick",
    "iter_market_exprs",
    "lerp",
    "literal",
    "market",
    "max",
    "min",
    "not_",
    "order_plan",
    "pos",
    "running_peak",
    "state_ref",
    "trailing_extrema",
    "wallet",
    "when",
]
