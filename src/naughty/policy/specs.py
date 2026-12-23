"""Immutable specifications for Naughty's declarative position-policy DSL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Literal

from naughty.expr import Expr, ExprDType, InvalidExprError
from naughty.policy import expr as pe
from naughty.policy.expr import (
    PolicyExpr,
    ProjectedPosition,
    _as_policy,
    collect_market_exprs,
    collect_state_refs,
    literal,
    projected_price,
    state_ref,
    when,
)
from naughty.policy.expr import (
    max as _max,
)
from naughty.policy.expr import (
    min as _min,
)

_FLOAT: Final = ExprDType.FLOAT
_BOOL: Final = ExprDType.BOOL
SideLiteral = Literal["buy", "sell"]
FillReconcileLiteral = Literal["after_bar_action", "defer_to_bar"]


def _require_bool(value: Any, context: str) -> PolicyExpr:
    expr = _as_policy(value)
    if expr.dtype is not _BOOL:
        raise InvalidExprError(f"{context} must be bool PolicyExpr, got {expr.dtype.value}.")
    return expr


def _require_float(value: Any, context: str) -> PolicyExpr:
    expr = _as_policy(value)
    if expr.dtype is not _FLOAT:
        raise InvalidExprError(f"{context} must be float PolicyExpr, got {expr.dtype.value}.")
    return expr


def _validate_name(name: str, context: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise InvalidExprError(f"{context} name must be a non-empty string.")
    if any(ch.isspace() for ch in name):
        raise InvalidExprError(f"{context} name must not contain whitespace, got {name!r}.")
    return name


def _validate_side(side: str, reduce_only: bool, context: str) -> SideLiteral:
    if side not in ("buy", "sell"):
        raise InvalidExprError(f"{context}.side must be 'buy' or 'sell', got {side!r}.")
    if not isinstance(reduce_only, bool):
        raise InvalidExprError(f"{context}.reduce_only must be bool.")
    if not reduce_only and side != "buy":
        raise InvalidExprError(
            f"{context}: policy v1 supports long-only opening orders; "
            "non-reduce-only orders must have side='buy'."
        )
    return side


@dataclass(frozen=True, slots=True)
class StateVar:
    """Explicit typed strategy state with pure bar/fill reducers."""

    name: str
    dtype: ExprDType = _FLOAT
    init: float | bool = 0.0
    on_bar: PolicyExpr | None = None
    on_fill: PolicyExpr | None = None
    scope: Literal["symbol"] = "symbol"

    def __post_init__(self) -> None:
        _validate_name(self.name, "StateVar")
        dtype = pe._coerce_dtype(self.dtype, "StateVar")
        object.__setattr__(self, "dtype", dtype)
        if self.scope != "symbol":
            raise InvalidExprError("Policy v1 only supports symbol-scoped StateVar declarations.")
        if dtype is _FLOAT:
            if isinstance(self.init, bool) or not isinstance(self.init, int | float):
                raise InvalidExprError(f"StateVar {self.name!r} float init must be numeric.")
            iv = float(self.init)
            if iv != iv or iv in (float("inf"), float("-inf")):
                raise InvalidExprError(f"StateVar {self.name!r} float init must be finite.")
            object.__setattr__(self, "init", iv)
        elif not isinstance(self.init, bool):
            raise InvalidExprError(f"StateVar {self.name!r} bool init must be bool.")
        for attr in ("on_bar", "on_fill"):
            expr = getattr(self, attr)
            if expr is not None:
                if not isinstance(expr, PolicyExpr) or expr.dtype is not dtype:
                    raise InvalidExprError(
                        f"StateVar {self.name!r}.{attr} must be a {dtype.value} PolicyExpr."
                    )
                current_refs = [
                    name for name, is_prev in collect_state_refs(expr) if not is_prev
                ]
                if current_refs:
                    raise InvalidExprError(
                        f"StateVar {self.name!r}.{attr} must use previous-state references "
                        "(state_ref(..., prev=True)), found current refs "
                        f"{sorted(set(current_refs))}."
                    )


@dataclass(frozen=True, slots=True)
class StateBundle:
    """Named collection of declared state vars and their current-value expressions."""

    declarations: tuple[StateVar, ...]
    fields: dict[str, PolicyExpr] = field(default_factory=dict)

    def __getattr__(self, name: str) -> PolicyExpr:
        fields = object.__getattribute__(self, "fields")
        if name in fields:
            return fields[name]
        raise AttributeError(name)

    def current(self, field_name: str) -> PolicyExpr:
        return self.fields[field_name]


def _bundle_from_fields(
    prefix: str,
    *,
    fields: dict[str, tuple[PolicyExpr, float]],
    on_fill: PolicyExpr | None = None,
) -> StateBundle:
    declarations: list[StateVar] = []
    refs: dict[str, PolicyExpr] = {}
    for field_name, (on_bar_expr, init) in fields.items():
        full_name = f"{prefix}.{field_name}"
        declarations.append(
            StateVar(
                name=full_name,
                dtype=_FLOAT,
                init=init,
                on_bar=on_bar_expr,
                on_fill=on_fill,
            )
        )
        refs[field_name] = state_ref(full_name, _FLOAT, prev=False)
    return StateBundle(tuple(declarations), refs)


def trailing_extrema(
    name: str = "trail",
    *,
    reset_on_fill: bool = True,
    close_reset: bool = True,
) -> StateBundle:
    """Build the four Passivbot-style trailing extrema state variables.

    The bundle is explicit strategy state, not an engine special case. On every fill
    the fields reset to their initial values. On each base bar whose open timestamp
    is at or after the last fill timestamp, the fields update from OHLC with the
    close-reset convention (a new high initializes ``min_since_max`` to the bar close).
    """
    _validate_name(name, "trailing_extrema")
    if not close_reset:
        raise InvalidExprError("Policy v1 trailing_extrema supports close_reset=True only.")
    prefix = f"{name}"
    n_max = f"{prefix}.max_since_open"
    n_min_max = f"{prefix}.min_since_max"
    n_min = f"{prefix}.min_since_open"
    n_max_min = f"{prefix}.max_since_min"

    p_max = state_ref(n_max, _FLOAT, prev=True)
    p_min_max = state_ref(n_min_max, _FLOAT, prev=True)
    p_min = state_ref(n_min, _FLOAT, prev=True)
    p_max_min = state_ref(n_max_min, _FLOAT, prev=True)
    eligible = pe.bar.after_last_fill if reset_on_fill else literal(True)

    high = pe.bar.high
    low = pe.bar.low
    close = pe.bar.close

    on_bar_max = when(eligible, _max(p_max, high), p_max)
    on_bar_min_max = when(
        eligible,
        when(high > p_max, close, _min(p_min_max, low)),
        p_min_max,
    )
    on_bar_min = when(eligible, _min(p_min, low), p_min)
    on_bar_max_min = when(
        eligible,
        when(low < p_min, close, _max(p_max_min, high)),
        p_max_min,
    )
    init_max = 0.0
    init_min = 1.0e308
    init_max_min = 0.0
    declarations = (
        StateVar(
            n_max, _FLOAT, init_max, on_bar_max,
            literal(init_max) if reset_on_fill else None,
        ),
        StateVar(
            n_min_max, _FLOAT, init_min, on_bar_min_max,
            literal(init_min) if reset_on_fill else None,
        ),
        StateVar(
            n_min, _FLOAT, init_min, on_bar_min,
            literal(init_min) if reset_on_fill else None,
        ),
        StateVar(
            n_max_min, _FLOAT, init_max_min, on_bar_max_min,
            literal(init_max_min) if reset_on_fill else None,
        ),
    )
    fields = {
        "max_since_open": state_ref(n_max, _FLOAT),
        "min_since_max": state_ref(n_min_max, _FLOAT),
        "min_since_open": state_ref(n_min, _FLOAT),
        "max_since_min": state_ref(n_max_min, _FLOAT),
    }
    return StateBundle(declarations, fields)


def running_peak(
    name: str,
    value: Any,
    *,
    init: float = 0.0,
    on: Literal["fill", "bar"] = "fill",
) -> StateBundle:
    """Track a running peak of a float policy expression on fill or bar events."""
    _validate_name(name, "running_peak")
    if on not in ("fill", "bar"):
        raise InvalidExprError("running_peak on must be 'fill' or 'bar'.")
    expr = _require_float(value, "running_peak.value")
    prev = state_ref(name, _FLOAT, prev=True)
    reducer = _max(prev, expr)
    var = StateVar(
        name=name,
        dtype=_FLOAT,
        init=init,
        on_fill=reducer if on == "fill" else None,
        on_bar=reducer if on == "bar" else None,
    )
    return StateBundle((var,), {"value": state_ref(name, _FLOAT)})


@dataclass(frozen=True, slots=True)
class SlotSpec:
    """Level-triggered resting order slot; becomes marketable when its price crosses."""

    name: str
    side: SideLiteral
    when: PolicyExpr
    price: PolicyExpr
    qty: PolicyExpr
    reduce_only: bool = False
    min_notional: float | None = None

    def __post_init__(self) -> None:
        _validate_name(self.name, "Slot")
        _validate_side(self.side, self.reduce_only, "Slot")
        if self.when.dtype is not _BOOL:
            raise InvalidExprError("Slot.when must be bool.")
        if self.price.dtype is not _FLOAT or self.qty.dtype is not _FLOAT:
            raise InvalidExprError("Slot.price and Slot.qty must be float.")
        if self.min_notional is not None and (
            isinstance(self.min_notional, bool)
            or not isinstance(self.min_notional, int | float)
            or self.min_notional < 0.0
        ):
            raise InvalidExprError("Slot.min_notional must be a non-negative number.")


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """Edge-triggered one-shot bar action (market order at most once per bar)."""

    name: str
    side: SideLiteral
    when: PolicyExpr
    qty: PolicyExpr
    reduce_only: bool = False
    on: Literal["bar"] = "bar"
    blocks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.name, "Action")
        _validate_side(self.side, self.reduce_only, "Action")
        if self.when.dtype is not _BOOL or self.qty.dtype is not _FLOAT:
            raise InvalidExprError("Action.when must be bool and Action.qty must be float.")
        if self.on != "bar":
            raise InvalidExprError("Policy v1 Action.once supports on='bar' only.")
        if not all(isinstance(x, str) and x for x in self.blocks):
            raise InvalidExprError("Action.blocks must be slot names (non-empty strings).")


@dataclass(frozen=True, slots=True)
class LadderSpec:
    """Bounded pure projected-position ladder (static level slots)."""

    name: str
    side: SideLiteral
    max_levels: int
    when: PolicyExpr
    stop_when: tuple[PolicyExpr, ...]
    price: tuple[PolicyExpr, ...]
    qty: tuple[PolicyExpr, ...]
    min_notional: float | None = None
    reduce_only: bool = False

    def __post_init__(self) -> None:
        _validate_name(self.name, "Ladder")
        _validate_side(self.side, self.reduce_only, "Ladder")
        if isinstance(self.max_levels, bool) or not isinstance(self.max_levels, int) or not (
            1 <= self.max_levels <= 5
        ):
            raise InvalidExprError("Ladder.max_levels must be an integer in [1, 5].")
        n = self.max_levels
        for label, values, dtype in (
            ("stop_when", self.stop_when, _BOOL),
            ("price", self.price, _FLOAT),
            ("qty", self.qty, _FLOAT),
        ):
            if len(values) != n:
                raise InvalidExprError(f"Ladder.{label} must have max_levels entries.")
            if any(e.dtype is not dtype for e in values):
                raise InvalidExprError(f"Ladder.{label} entries must have dtype {dtype.value}.")
        if self.when.dtype is not _BOOL:
            raise InvalidExprError("Ladder.when must be bool.")

    def slot_names(self) -> tuple[str, ...]:
        return tuple(f"{self.name}[{i}]" for i in range(1, self.max_levels + 1))


@dataclass(frozen=True, slots=True)
class OrderPlan:
    """Declarative position-policy specification attached to ``Strategy.policy(...)``."""

    state: tuple[StateVar, ...] = ()
    slots: tuple[SlotSpec | ActionSpec | LadderSpec, ...] = ()
    fill_reconcile: FillReconcileLiteral = "after_bar_action"
    min_notional: float = 0.0

    def __post_init__(self) -> None:
        if self.fill_reconcile not in ("after_bar_action", "defer_to_bar"):
            raise InvalidExprError(
                "OrderPlan.fill_reconcile must be 'after_bar_action' or 'defer_to_bar'."
            )
        if (
            isinstance(self.min_notional, bool)
            or not isinstance(self.min_notional, int | float)
            or self.min_notional < 0.0
        ):
            raise InvalidExprError("OrderPlan.min_notional must be a non-negative number.")
        object.__setattr__(self, "state", tuple(self.state))
        object.__setattr__(self, "slots", tuple(self.slots))
        if not self.slots:
            raise InvalidExprError("OrderPlan requires at least one order slot/action.")
        names: set[str] = set()
        for item in self.slots:
            if not isinstance(item, (SlotSpec, ActionSpec, LadderSpec)):
                raise InvalidExprError(
                    "OrderPlan.slots entries must be Slot, Action, or Ladder specs."
                )
            item_names = (
                (item.name,)
                if isinstance(item, (SlotSpec, ActionSpec))
                else item.slot_names()
            )
            for nm in item_names:
                if nm in names:
                    raise InvalidExprError(f"Duplicate policy slot name {nm!r}.")
                names.add(nm)
        state_names: set[str] = set()
        for var in self.state:
            if not isinstance(var, StateVar):
                raise InvalidExprError("OrderPlan.state entries must be StateVar objects.")
            if var.name in state_names:
                raise InvalidExprError(f"Duplicate StateVar name {var.name!r}.")
            state_names.add(var.name)
        # Validate all state references and declared state names.
        all_exprs = list(self._all_exprs())
        refs = collect_state_refs(*all_exprs)
        referenced = {name for name, _ in refs}
        unknown = sorted(referenced - state_names)
        if unknown:
            raise InvalidExprError(f"Policy references undeclared state variable(s) {unknown}.")
        # Validate action block targets resolve to later/known slots.
        for item in self.slots:
            if isinstance(item, ActionSpec):
                missing = [b for b in item.blocks if b not in names]
                if missing:
                    raise InvalidExprError(
                        f"Action {item.name!r} blocks unknown slot(s) {missing}."
                    )

    def _all_exprs(self):
        for var in self.state:
            if var.on_bar is not None:
                yield var.on_bar
            if var.on_fill is not None:
                yield var.on_fill
        for item in self.slots:
            yield item.when
            if isinstance(item, SlotSpec):
                yield item.price
                yield item.qty
            elif isinstance(item, ActionSpec):
                yield item.qty
            else:
                yield from item.stop_when
                yield from item.price
                yield from item.qty


def _flatten_state(values: Any) -> tuple[StateVar, ...]:
    if values is None:
        return ()
    if isinstance(values, (StateVar, StateBundle)):
        values = (values,)
    out: list[StateVar] = []
    for value in values:
        if isinstance(value, StateBundle):
            out.extend(value.declarations)
        elif isinstance(value, StateVar):
            out.append(value)
        else:
            raise InvalidExprError(
                "OrderPlan.state accepts StateVar or StateBundle objects."
            )
    return tuple(out)


class Slot:
    """Namespace for resting-order slot specifications."""

    @staticmethod
    def limit_or_market(
        name: str,
        *,
        side: SideLiteral,
        when: Any,
        price: Any,
        qty: Any,
        reduce_only: bool = False,
        min_notional: float | None = None,
    ) -> SlotSpec:
        return SlotSpec(
            name=name,
            side=side,
            when=_require_bool(when, "Slot.when"),
            price=_require_float(price, "Slot.price"),
            qty=_require_float(qty, "Slot.qty"),
            reduce_only=reduce_only,
            min_notional=min_notional,
        )


class Action:
    """Namespace for edge-triggered one-shot action specifications."""

    @staticmethod
    def once(
        name: str,
        *,
        side: SideLiteral,
        when: Any,
        qty: Any,
        on: Literal["bar"] = "bar",
        reduce_only: bool = False,
        blocks: tuple[str, ...] = (),
    ) -> ActionSpec:
        return ActionSpec(
            name=name,
            side=side,
            when=_require_bool(when, "Action.when"),
            qty=_require_float(qty, "Action.qty"),
            on=on,
            reduce_only=reduce_only,
            blocks=tuple(blocks),
        )


class Ladder:
    """Namespace for bounded projected-position ladders."""

    @staticmethod
    def create(
        name: str,
        *,
        side: SideLiteral,
        max_levels: int,
        when: Any,
        price: Any,
        qty: Any,
        stop_when: Any | None = None,
        min_notional: float | None = None,
        reduce_only: bool = False,
    ) -> LadderSpec:
        if isinstance(max_levels, bool) or not isinstance(max_levels, int) or not (
            1 <= max_levels <= 5
        ):
            raise InvalidExprError("Ladder.max_levels must be an integer in [1, 5].")
        if not callable(price) or not callable(qty):
            raise InvalidExprError("Ladder.price and Ladder.qty must be callables.")
        if stop_when is not None and not callable(stop_when):
            raise InvalidExprError("Ladder.stop_when must be a callable or None.")
        price_exprs: list[PolicyExpr] = []
        qty_exprs: list[PolicyExpr] = []
        stop_exprs: list[PolicyExpr] = []
        for level in range(1, max_levels + 1):
            projected = ProjectedPosition()
            price_expr = _require_float(price(projected, level), f"Ladder.level{level}.price")
            price_ref = projected_price()
            qty_expr = _require_float(
                qty(projected, price_ref, level), f"Ladder.level{level}.qty"
            )
            stop_expr = (
                _require_bool(stop_when(projected, level), f"Ladder.level{level}.stop_when")
                if stop_when is not None
                else literal(False)
            )
            price_exprs.append(price_expr)
            qty_exprs.append(qty_expr)
            stop_exprs.append(stop_expr)
        return LadderSpec(
            name=name,
            side=side,
            max_levels=max_levels,
            when=_require_bool(when, "Ladder.when"),
            stop_when=tuple(stop_exprs),
            price=tuple(price_exprs),
            qty=tuple(qty_exprs),
            min_notional=min_notional,
            reduce_only=reduce_only,
        )


def order_plan(
    *,
    state: Any = (),
    slots: Any = (),
    fill_reconcile: FillReconcileLiteral = "after_bar_action",
    min_notional: float = 0.0,
) -> OrderPlan:
    """Convenience constructor accepting ``StateBundle``/``StateVar`` values."""
    return OrderPlan(
        state=_flatten_state(state),
        slots=tuple(slots),
        fill_reconcile=fill_reconcile,
        min_notional=min_notional,
    )


def iter_market_exprs(plan: OrderPlan) -> tuple[Expr[Any], ...]:
    """Return unique market ``Expr`` leaves in deterministic traversal order."""
    exprs: list[PolicyExpr] = list(plan._all_exprs())
    return collect_market_exprs(*exprs)


def all_policy_exprs(plan: OrderPlan) -> list[PolicyExpr]:
    return list(plan._all_exprs())
