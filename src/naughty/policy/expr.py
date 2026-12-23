"""Pure, typed policy expression AST evaluated against engine facts and market tape slots."""

from __future__ import annotations

import builtins
import dataclasses
import math
from collections.abc import Mapping
from typing import Any, Final, overload

from naughty.expr.ast import Expr, ExprDType, ExprKey
from naughty.expr.errors import InvalidExprError

_FLOAT: Final = ExprDType.FLOAT
_BOOL: Final = ExprDType.BOOL


def _coerce_dtype(value: Any, context: str) -> ExprDType:
    if isinstance(value, ExprDType):
        return value
    if value in ("float", "bool"):
        return ExprDType(value)
    raise InvalidExprError(f"{context}: dtype must be 'float' or 'bool', got {value!r}.")


@dataclasses.dataclass(frozen=True, slots=True, eq=False, repr=False)
class PolicyExpr:
    """Immutable policy expression node.

    Unlike the market-data ``Expr`` AST, policy expressions may read engine-owned
    position/ledger facts, current bar facts, and explicitly declared state variables.
    Market expressions are lifted in as pure tape leaves by :func:`market`.
    """

    op: str
    args: tuple[Any, ...]
    dtype: ExprDType

    def __init__(self, op: str, args: tuple[Any, ...], dtype: ExprDType) -> None:
        if not isinstance(op, str) or not op:
            raise InvalidExprError("PolicyExpr op must be a non-empty string.")
        if not isinstance(args, tuple):
            raise InvalidExprError("PolicyExpr args must be a tuple.")
        object.__setattr__(self, "op", op)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "dtype", _coerce_dtype(dtype, "PolicyExpr"))

    def __repr__(self) -> str:
        return f"PolicyExpr({self.op!r}, {self.args!r}, {self.dtype.value!r})"

    def __bool__(self) -> Any:
        raise TypeError(
            "PolicyExpr cannot be evaluated as a Python bool; "
            "use policy.when/all_of/any_of or explicit comparisons."
        )

    def structural_eq(self, other: Any) -> bool:
        return isinstance(other, PolicyExpr) and _policy_key(self) == _policy_key(other)

    def __hash__(self) -> int:
        return hash(_policy_key(self))

    # --- arithmetic -------------------------------------------------------
    def __add__(self, other: Any) -> PolicyExpr:
        return _bin("add", self, other, _FLOAT)

    def __radd__(self, other: Any) -> PolicyExpr:
        return _bin("add", other, self, _FLOAT)

    def __sub__(self, other: Any) -> PolicyExpr:
        return _bin("sub", self, other, _FLOAT)

    def __rsub__(self, other: Any) -> PolicyExpr:
        return _bin("sub", other, self, _FLOAT)

    def __mul__(self, other: Any) -> PolicyExpr:
        return _bin("mul", self, other, _FLOAT)

    def __rmul__(self, other: Any) -> PolicyExpr:
        return _bin("mul", other, self, _FLOAT)

    def __truediv__(self, other: Any) -> PolicyExpr:
        return _bin("div", self, other, _FLOAT)

    def __rtruediv__(self, other: Any) -> PolicyExpr:
        return _bin("div", other, self, _FLOAT)

    def __neg__(self) -> PolicyExpr:
        _require_numeric(self, "unary -")
        return PolicyExpr("neg", (self,), _FLOAT)

    def __abs__(self) -> PolicyExpr:
        _require_numeric(self, "abs")
        return PolicyExpr("abs", (self,), _FLOAT)

    # --- comparisons / booleans ------------------------------------------
    def __lt__(self, other: Any) -> PolicyExpr:
        return _bin("lt", self, other, _BOOL)

    def __le__(self, other: Any) -> PolicyExpr:
        return _bin("le", self, other, _BOOL)

    def __gt__(self, other: Any) -> PolicyExpr:
        return _bin("gt", self, other, _BOOL)

    def __ge__(self, other: Any) -> PolicyExpr:
        return _bin("ge", self, other, _BOOL)

    @overload
    def __eq__(self, other: PolicyExpr | Expr[Any] | float | int | bool, /) -> PolicyExpr: ...
    @overload
    def __eq__(self, other: object, /) -> Any: ...
    def __eq__(self, other: object, /) -> Any:
        return _bin("eq", self, other, _BOOL)

    @overload
    def __ne__(self, other: PolicyExpr | Expr[Any] | float | int | bool, /) -> PolicyExpr: ...
    @overload
    def __ne__(self, other: object, /) -> Any: ...
    def __ne__(self, other: object, /) -> Any:
        return _bin("ne", self, other, _BOOL)

    def __and__(self, other: Any) -> PolicyExpr:
        return _logical("and", self, other)

    def __rand__(self, other: Any) -> PolicyExpr:
        return _logical("and", other, self)

    def __or__(self, other: Any) -> PolicyExpr:
        return _logical("or", self, other)

    def __ror__(self, other: Any) -> PolicyExpr:
        return _logical("or", other, self)

    def __invert__(self) -> PolicyExpr:
        _require_bool(self, "unary ~")
        return PolicyExpr("not", (self,), _BOOL)

    def walk(self):
        """Yield this node and every descendant ``PolicyExpr`` in deterministic pre-order."""
        stack = [self]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(
                arg for arg in reversed(node.args) if isinstance(arg, PolicyExpr)
            )


def _expr_canonical(expr: Expr[Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if dataclasses.is_dataclass(expr):
        for f in dataclasses.fields(expr):
            if not f.compare:
                continue
            val = getattr(expr, f.name)
            params[f.name] = _canonical_arg(val)
    return {
        "op": f"{type(expr).__module__}.{type(expr).__qualname__}",
        "params": params,
    }


def _canonical_arg(arg: Any) -> Any:
    if isinstance(arg, PolicyExpr):
        return canonical_policy_value(arg)
    if isinstance(arg, Expr):
        return _expr_canonical(arg)
    if isinstance(arg, Mapping):
        return {
            str(k): _canonical_arg(v)
            for k, v in sorted(arg.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(arg, (tuple, list)):
        return [_canonical_arg(v) for v in arg]
    if isinstance(arg, float):
        if math.isnan(arg):
            return "__NaN__"
        if math.isinf(arg):
            return "__Inf__" if arg > 0 else "__-Inf__"
        return arg
    if isinstance(arg, bool | int | str) or arg is None:
        return arg
    if hasattr(arg, "value"):
        return str(arg.value)
    if dataclasses.is_dataclass(arg) and not isinstance(arg, type):
        return {
            "__type__": f"{type(arg).__module__}.{type(arg).__qualname__}",
            **{
                f.name: _canonical_arg(getattr(arg, f.name))
                for f in dataclasses.fields(arg)
                if f.compare
            },
        }
    return f"{type(arg).__module__}.{type(arg).__qualname__}:{arg!r}"


def _policy_key(node: PolicyExpr) -> Any:
    return (
        node.op,
        node.dtype.value,
        tuple(_hashable_arg(_canonical_arg(a)) for a in node.args),
    )


def _hashable_arg(arg: Any) -> Any:
    if isinstance(arg, dict):
        return tuple((k, _hashable_arg(v)) for k, v in sorted(arg.items()))
    if isinstance(arg, list):
        return tuple(_hashable_arg(v) for v in arg)
    return arg


def literal(value: float | bool) -> PolicyExpr:
    """Create a typed literal policy expression."""
    if isinstance(value, bool):
        return PolicyExpr("literal", (value,), _BOOL)
    if isinstance(value, int | float) and not isinstance(value, bool):
        f = float(value)
        if not math.isfinite(f):
            raise InvalidExprError(f"Policy literal must be finite, got {value!r}.")
        return PolicyExpr("literal", (f,), _FLOAT)
    raise InvalidExprError(f"Policy literal must be bool or finite number, got {value!r}.")


def market(expr: Expr[Any]) -> PolicyExpr:
    """Lift a causal market-data ``Expr`` into a precomputed tape leaf."""
    if not isinstance(expr, Expr):
        raise InvalidExprError(f"policy.market expects Expr, got {type(expr).__name__}.")
    if expr.has_cs_node():
        raise InvalidExprError("Policy market leaves cannot contain cross-sectional operations.")
    dtype = _coerce_dtype(expr.dtype, "policy.market")
    return PolicyExpr("market", (expr, expr.cse_key()), dtype)


def _as_policy(value: Any) -> PolicyExpr:
    if isinstance(value, PolicyExpr):
        return value
    if isinstance(value, Expr):
        return market(value)
    if isinstance(value, bool | int | float):
        return literal(value)
    raise InvalidExprError(
        f"Expected PolicyExpr, market Expr, or scalar literal, got {type(value).__name__}."
    )


def _require_numeric(value: PolicyExpr, context: str) -> None:
    if value.dtype is not _FLOAT:
        raise InvalidExprError(f"{context} requires float operands, got {value.dtype.value}.")


def _require_bool(value: PolicyExpr, context: str) -> None:
    if value.dtype is not _BOOL:
        raise InvalidExprError(f"{context} requires bool operands, got {value.dtype.value}.")


def _bin(op: str, left: Any, right: Any, dtype: ExprDType) -> PolicyExpr:
    a = _as_policy(left)
    b = _as_policy(right)
    if op in ("add", "sub", "mul", "div"):
        _require_numeric(a, op)
        _require_numeric(b, op)
    elif op in ("lt", "le", "gt", "ge"):
        if a.dtype is not b.dtype:
            raise InvalidExprError(
                f"Comparison {op} requires operands with matching dtype, "
                f"got {a.dtype.value} and {b.dtype.value}."
            )
    elif op in ("eq", "ne") and a.dtype is not b.dtype:
        raise InvalidExprError(
            f"Equality {op} requires operands with matching dtype, "
            f"got {a.dtype.value} and {b.dtype.value}."
        )
    return PolicyExpr(op, (a, b), dtype)


def _logical(op: str, left: Any, right: Any) -> PolicyExpr:
    a = _as_policy(left)
    b = _as_policy(right)
    _require_bool(a, op)
    _require_bool(b, op)
    return PolicyExpr(op, (a, b), _BOOL)


def all_of(*args: Any) -> PolicyExpr:
    if not args:
        return literal(True)
    result: PolicyExpr = _as_policy(args[0])
    _require_bool(result, "all_of")
    for item in args[1:]:
        result = result & item
    return result


def any_of(*args: Any) -> PolicyExpr:
    if not args:
        return literal(False)
    result: PolicyExpr = _as_policy(args[0])
    _require_bool(result, "any_of")
    for item in args[1:]:
        result = result | item
    return result


def not_(value: Any) -> PolicyExpr:
    v = _as_policy(value)
    _require_bool(v, "not_")
    return ~v


def when(condition: Any, then_value: Any, else_value: Any) -> PolicyExpr:
    cond = _as_policy(condition)
    _require_bool(cond, "when")
    a = _as_policy(then_value)
    b = _as_policy(else_value)
    if a.dtype is not b.dtype:
        raise InvalidExprError(
            f"when branches must share dtype, got {a.dtype.value} and {b.dtype.value}."
        )
    return PolicyExpr("when", (cond, a, b), a.dtype)


def min(*values: Any) -> PolicyExpr:  # noqa: A001
    if len(values) < 2:
        if not values:
            raise InvalidExprError("min requires at least two arguments.")
        a = _as_policy(values[0])
        _require_numeric(a, "min")
        return a
    args = tuple(_as_policy(v) for v in values)
    for a in args:
        _require_numeric(a, "min")
    return PolicyExpr("min", args, _FLOAT)


def max(*values: Any) -> PolicyExpr:  # noqa: A001
    if len(values) < 2:
        if not values:
            raise InvalidExprError("max requires at least two arguments.")
        a = _as_policy(values[0])
        _require_numeric(a, "max")
        return a
    args = tuple(_as_policy(v) for v in values)
    for a in args:
        _require_numeric(a, "max")
    return PolicyExpr("max", args, _FLOAT)


def clamp(value: Any, low: Any, high: Any) -> PolicyExpr:
    v, lo, hi = _as_policy(value), _as_policy(low), _as_policy(high)
    for a in (v, lo, hi):
        _require_numeric(a, "clamp")
    return PolicyExpr("clamp", (v, lo, hi), _FLOAT)


def lerp(a: Any, b: Any, t: Any) -> PolicyExpr:
    aa, bb, tt = _as_policy(a), _as_policy(b), _as_policy(t)
    for value in (aa, bb, tt):
        _require_numeric(value, "lerp")
    return PolicyExpr("lerp", (aa, bb, tt), _FLOAT)


def floor_tick(value: Any) -> PolicyExpr:
    v = _as_policy(value)
    _require_numeric(v, "floor_tick")
    return PolicyExpr("floor_tick", (v,), _FLOAT)


def ceil_tick(value: Any) -> PolicyExpr:
    v = _as_policy(value)
    _require_numeric(v, "ceil_tick")
    return PolicyExpr("ceil_tick", (v,), _FLOAT)


def floor(value: Any) -> PolicyExpr:
    v = _as_policy(value)
    _require_numeric(v, "floor")
    return PolicyExpr("floor", (v,), _FLOAT)


def ceil(value: Any) -> PolicyExpr:
    v = _as_policy(value)
    _require_numeric(v, "ceil")
    return PolicyExpr("ceil", (v,), _FLOAT)


def tick_size() -> PolicyExpr:
    return PolicyExpr("tick_size", (), _FLOAT)


def _fact(op: str, field: str, dtypes: dict[str, ExprDType]) -> PolicyExpr:
    try:
        dtype = dtypes[field]
    except KeyError as exc:
        raise InvalidExprError(f"Unknown {op} field {field!r}; expected {sorted(dtypes)}.") from exc
    return PolicyExpr(op, (field,), dtype)


_POS_DTYPES: Final = {
    "qty": _FLOAT,
    "abs_qty": _FLOAT,
    "avg_entry_px": _FLOAT,
    "entry_notional": _FLOAT,
    "is_long": _BOOL,
    "is_flat": _BOOL,
}
_WALLET_DTYPES: Final = {
    "initial": _FLOAT,
    "realized": _FLOAT,
    "fees": _FLOAT,
    "funding": _FLOAT,
    "net_realized": _FLOAT,
    "balance": _FLOAT,
    "equity": _FLOAT,
}
_BAR_DTYPES: Final = {
    "open": _FLOAT,
    "high": _FLOAT,
    "low": _FLOAT,
    "close": _FLOAT,
    "after_last_fill": _BOOL,
}
_FILL_DTYPES: Final = {
    "qty": _FLOAT,
    "px": _FLOAT,
    "is_buy": _BOOL,
    "is_sell": _BOOL,
    "commission": _FLOAT,
}


class _Namespace:
    __slots__ = ("_dtypes", "_op")

    def __init__(self, op: str, dtypes: dict[str, ExprDType]) -> None:
        self._op = op
        self._dtypes = dtypes

    def __getattr__(self, name: str) -> PolicyExpr:
        if name.startswith("_"):
            raise AttributeError(name)
        return _fact(self._op, name, self._dtypes)


pos = _Namespace("pos", _POS_DTYPES)
wallet = _Namespace("wallet", _WALLET_DTYPES)
bar = _Namespace("bar", _BAR_DTYPES)
fill = _Namespace("fill", _FILL_DTYPES)


def state_ref(name: str, dtype: ExprDType, *, prev: bool = False) -> PolicyExpr:
    if not isinstance(name, str) or not name:
        raise InvalidExprError("state_ref name must be a non-empty string.")
    if not isinstance(prev, bool):
        raise InvalidExprError("state_ref prev must be a bool.")
    return PolicyExpr("state", (name, prev), dtype)


class ProjectedPosition:
    """Symbolic projected-position view supplied to ladder builder expressions."""

    __slots__ = ("avg_entry", "entry_notional", "qty")

    def __init__(self) -> None:
        self.qty: PolicyExpr = PolicyExpr("projected", ("qty",), _FLOAT)
        self.avg_entry: PolicyExpr = PolicyExpr("projected", ("avg_entry",), _FLOAT)
        self.entry_notional: PolicyExpr = PolicyExpr("projected", ("entry_notional",), _FLOAT)


def projected_price() -> PolicyExpr:
    return PolicyExpr("projected", ("price",), _FLOAT)


def walk_exprs(*exprs: PolicyExpr) -> list[PolicyExpr]:
    out: list[PolicyExpr] = []
    seen: set[int] = set()
    for expr in exprs:
        for node in expr.walk():
            nid = id(node)
            if nid not in seen:
                seen.add(nid)
                out.append(node)
    return out


def collect_market_exprs(*exprs: PolicyExpr) -> tuple[Expr[Any], ...]:
    seen: set[ExprKey] = set()
    out: list[Expr[Any]] = []
    for node in walk_exprs(*exprs):
        if node.op != "market":
            continue
        expr = node.args[0]
        key = node.args[1]
        if key not in seen:
            seen.add(key)
            out.append(expr)
    return tuple(out)


def collect_state_refs(*exprs: PolicyExpr) -> list[tuple[str, bool]]:
    return [
        (node.args[0], bool(node.args[1]))
        for node in walk_exprs(*exprs)
        if node.op == "state"
    ]


class PolicyEvalContext:
    """Mutable per-event evaluation context owned by the policy runtime."""

    __slots__ = (
        "after_last_fill",
        "avg_px",
        "bar_close",
        "bar_close_ts",
        "bar_high",
        "bar_low",
        "bar_open",
        "bar_open_ts",
        "entry_notional",
        "fill_commission",
        "fill_is_buy",
        "fill_px",
        "fill_qty",
        "fill_ts",
        "last_fill_ts",
        "market",
        "projected_avg",
        "projected_entry_notional",
        "projected_price",
        "projected_qty",
        "qty",
        "state",
        "tick_size",
        "wallet_fees",
        "wallet_funding",
        "wallet_initial",
        "wallet_realized",
    )

    def __init__(self) -> None:
        self.market: dict[ExprKey, float | bool] = {}
        self.qty = 0.0
        self.avg_px = 0.0
        self.entry_notional = 0.0
        self.last_fill_ts = 0
        self.wallet_initial = 0.0
        self.wallet_realized = 0.0
        self.wallet_fees = 0.0
        self.wallet_funding = 0.0
        self.bar_open = math.nan
        self.bar_high = math.nan
        self.bar_low = math.nan
        self.bar_close = math.nan
        self.bar_open_ts = 0
        self.bar_close_ts = 0
        self.after_last_fill = True
        self.fill_qty = 0.0
        self.fill_px = 0.0
        self.fill_is_buy = False
        self.fill_commission = 0.0
        self.fill_ts = 0
        self.state: dict[str, float | bool] = {}
        self.tick_size = 0.0
        self.projected_qty = 0.0
        self.projected_avg = 0.0
        self.projected_entry_notional = 0.0
        self.projected_price = 0.0


def _safe_div(a: float, b: float) -> float:
    if b == 0.0:
        return math.nan
    return a / b


def evaluate(expr: PolicyExpr, env: PolicyEvalContext) -> float | bool:
    """Evaluate ``expr`` in ``env``. Invalid numeric domains propagate as NaN."""
    op = expr.op
    args = expr.args
    if op == "literal":
        return args[0]
    if op == "market":
        return env.market.get(args[1], math.nan)
    if op == "state":
        return env.state[args[0]]
    if op == "pos":
        field = args[0]
        if field == "qty":
            return env.qty
        if field == "abs_qty":
            return abs(env.qty)
        if field == "avg_entry_px":
            return env.avg_px
        if field == "entry_notional":
            return env.entry_notional
        if field == "is_long":
            return env.qty > 0.0
        if field == "is_flat":
            return abs(env.qty) <= 1e-12
    if op == "wallet":
        field = args[0]
        net = env.wallet_realized - env.wallet_fees + env.wallet_funding
        if field == "initial":
            return env.wallet_initial
        if field == "realized":
            return env.wallet_realized
        if field == "fees":
            return env.wallet_fees
        if field == "funding":
            return env.wallet_funding
        if field == "net_realized":
            return net
        if field == "balance":
            return env.wallet_initial + net
        if field == "equity":
            unreal = (
                (env.bar_close - env.avg_px) * env.qty
                if env.qty > 0.0 and math.isfinite(env.bar_close)
                else 0.0
            )
            return env.wallet_initial + net + unreal
    if op == "bar":
        field = args[0]
        if field == "open":
            return env.bar_open
        if field == "high":
            return env.bar_high
        if field == "low":
            return env.bar_low
        if field == "close":
            return env.bar_close
        if field == "after_last_fill":
            return env.after_last_fill
    if op == "fill":
        field = args[0]
        if field == "qty":
            return env.fill_qty
        if field == "px":
            return env.fill_px
        if field == "is_buy":
            return env.fill_is_buy
        if field == "is_sell":
            return env.fill_qty > 0.0 and not env.fill_is_buy
        if field == "commission":
            return env.fill_commission
    if op == "projected":
        field = args[0]
        if field == "qty":
            return env.projected_qty
        if field == "avg_entry":
            return env.projected_avg
        if field == "entry_notional":
            return env.projected_entry_notional
        if field == "price":
            return env.projected_price
    if op == "floor":
        v = float(evaluate(args[0], env))
        return math.floor(v) if math.isfinite(v) else v
    if op == "ceil":
        v = float(evaluate(args[0], env))
        return math.ceil(v) if math.isfinite(v) else v
    if op == "tick_size":
        return env.tick_size
    if op == "neg":
        return -float(evaluate(args[0], env))
    if op == "abs":
        return abs(float(evaluate(args[0], env)))
    if op == "not":
        return not bool(evaluate(args[0], env))
    if op == "when":
        return evaluate(args[1], env) if bool(evaluate(args[0], env)) else evaluate(args[2], env)
    if op == "min":
        vals = [float(evaluate(a, env)) for a in args]
        return builtins.min(vals) if all(math.isfinite(v) for v in vals) else math.nan
    if op == "max":
        vals = [float(evaluate(a, env)) for a in args]
        return builtins.max(vals) if all(math.isfinite(v) for v in vals) else math.nan
    if op == "clamp":
        v, lo, hi = (float(evaluate(a, env)) for a in args)
        if not (math.isfinite(v) and math.isfinite(lo) and math.isfinite(hi)):
            return math.nan
        return builtins.min(builtins.max(v, lo), hi)
    if op == "lerp":
        a, b, t = (float(evaluate(x, env)) for x in args)
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(t)):
            return math.nan
        return a + (b - a) * t
    if op in ("floor_tick", "ceil_tick"):
        v = float(evaluate(args[0], env))
        tick = env.tick_size
        if not (math.isfinite(v) and math.isfinite(tick) and tick > 0.0):
            return math.nan
        units = v / tick
        if op == "floor_tick":
            return math.floor(units + 1e-12) * tick
        return math.ceil(units - 1e-12) * tick
    if op in ("add", "sub", "mul", "div", "lt", "le", "gt", "ge", "eq", "ne", "and", "or"):
        left = evaluate(args[0], env)
        right = evaluate(args[1], env)
        if op == "and":
            return bool(left) and bool(right)
        if op == "or":
            return bool(left) or bool(right)
        a = float(left)
        b = float(right)
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div":
            return _safe_div(a, b)
        if op == "lt":
            return a < b
        if op == "le":
            return a <= b
        if op == "gt":
            return a > b
        if op == "ge":
            return a >= b
        if op in ("eq", "ne"):
            equal = a == b if isinstance(left, float) else left == right
            return equal if op == "eq" else not equal
    raise InvalidExprError(f"Unsupported PolicyExpr operation {op!r}.")


def canonical_policy_value(value: Any) -> Any:
    """Deterministic JSON-safe representation for checkpoint/plan fingerprinting."""
    if isinstance(value, PolicyExpr):
        return {
            "policy_op": value.op,
            "dtype": value.dtype.value,
            "args": [_canonical_arg(a) for a in value.args],
        }
    if isinstance(value, Expr):
        return _expr_canonical(value)
    if isinstance(value, ExprKey):
        return canonical_policy_value(value.expr)
    if isinstance(value, tuple | list):
        return [canonical_policy_value(v) for v in value]
    if isinstance(value, Mapping):
        return {
            str(k): canonical_policy_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, ExprDType):
        return value.value
    if isinstance(value, bool | int | str) or value is None:
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "__NaN__"
        if math.isinf(value):
            return "__Inf__" if value > 0 else "__-Inf__"
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
            **{
                f.name: canonical_policy_value(getattr(value, f.name))
                for f in dataclasses.fields(value)
                if f.compare
            },
        }
    if isinstance(value, Mapping):
        return {
            str(k): canonical_policy_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    return f"{type(value).__module__}.{type(value).__qualname__}:{value!r}"
