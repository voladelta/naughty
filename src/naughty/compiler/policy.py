"""Declarative position-policy runtime (Mode C) for fill-aware strategies.

The policy itself is an immutable ``OrderPlan``. This runtime owns only explicit,
checkpointed execution state and translates evaluated intents into Nautilus orders
through a small non-reentrant slot reconciler.
"""

import json
import logging
import math
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final, Literal

from nautilus_trader.model import ClientOrderId, OrderSide, OrderType, TimeInForce

from naughty.compiler._primitives import _QTY_EPS, _build_inst_meta, _quantize_qty_down
from naughty.compiler.persistence import CheckpointCompatibilityError
from naughty.compiler.strategy import NaughtyStrategy, NaughtyStrategyConfig
from naughty.expr import CompilationError, ExprDType
from naughty.policy._bound import Evaluator, bind
from naughty.policy.expr import PolicyEvalContext
from naughty.policy.specs import (
    _LATE_FILL_CLOSE,
    ActionSpec,
    LadderSpec,
    OrderPlan,
    SlotSpec,
    StateVar,
    iter_market_exprs,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from naughty.strategy.builder import Strategy
    from naughty.strategy.plan import StrategyPlan

logger = logging.getLogger(__name__)
_BOOL_DT: Final = ExprDType.BOOL
_LATE_FILL_HALT_REASON: Final[str] = "late_fill_after_flatten"


class _PolicyOrderKind(StrEnum):
    LIMIT = "limit"
    ACTION = "action"


class _PolicyOrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class _PolicyStartupState(StrEnum):
    """Explicit startup/verification phase for a ``PolicyStrategy`` runtime."""

    UNINITIALIZED = "uninitialized"
    CHECKPOINT_PENDING = "checkpoint_pending"
    STARTING_FRESH = "starting_fresh"
    STARTING_CHECKPOINT = "starting_checkpoint"
    READY = "ready"


class _PolicyReconcilePhase(StrEnum):
    """Explicit non-reentrant reconciliation phase."""

    IDLE = "idle"
    QUEUED = "queued"
    ACTIVE = "active"
    REQUEUE = "requeue"
    INVALIDATED = "invalidated"


class _PolicyOrderState(StrEnum):
    """Explicit lifecycle state for an active Mode C policy order."""

    ACTIVE = "active"
    CANCELING = "canceling"
    INVALIDATED = "invalidated"
    INVALIDATED_CANCELING = "invalidated_canceling"

    @classmethod
    def from_flags(cls, *, pending_cancel: bool, invalidated: bool) -> _PolicyOrderState:
        if invalidated:
            return cls.INVALIDATED_CANCELING if pending_cancel else cls.INVALIDATED
        return cls.CANCELING if pending_cancel else cls.ACTIVE

    @property
    def is_pending_cancel(self) -> bool:
        return self in (_PolicyOrderState.CANCELING, _PolicyOrderState.INVALIDATED_CANCELING)

    @property
    def is_invalidated(self) -> bool:
        return self in (_PolicyOrderState.INVALIDATED, _PolicyOrderState.INVALIDATED_CANCELING)

    def with_pending_cancel(self, pending_cancel: bool) -> _PolicyOrderState:
        return _PolicyOrderState.from_flags(
            pending_cancel=pending_cancel, invalidated=self.is_invalidated
        )

    def invalidated(self) -> _PolicyOrderState:
        return _PolicyOrderState.from_flags(pending_cancel=self.is_pending_cancel, invalidated=True)


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if hasattr(value, "as_double"):
            return float(value.as_double())
        return float(value)
    except TypeError, ValueError:
        return default


@dataclass(slots=True)
class _PolicyOrder:
    cid: Any
    slot: str
    kind: _PolicyOrderKind
    side: _PolicyOrderSide
    price: float
    qty: float
    reduce_only: bool
    filled: float = 0.0
    state: _PolicyOrderState = _PolicyOrderState.ACTIVE

    @property
    def remaining(self) -> float:
        return max(0.0, self.qty - self.filled)

    @property
    def is_pending_cancel(self) -> bool:
        return self.state.is_pending_cancel

    @property
    def is_invalidated(self) -> bool:
        return self.state.is_invalidated

    def mark_canceling(self) -> None:
        self.state = self.state.with_pending_cancel(True)

    def clear_canceling(self) -> None:
        self.state = self.state.with_pending_cancel(False)

    def invalidate(self) -> None:
        self.state = self.state.invalidated()


@dataclass(frozen=True, slots=True)
class _RestingIntent:
    slot: str
    side: _PolicyOrderSide
    price: float
    qty: float
    reduce_only: bool


@dataclass(frozen=True, slots=True)
class _ActionIntent:
    slot: str
    side: _PolicyOrderSide
    qty: float
    reduce_only: bool
    ref_price: float = 0.0


@dataclass(frozen=True, slots=True)
class _BoundAction:
    spec: ActionSpec
    when: Evaluator
    qty: Evaluator


@dataclass(frozen=True, slots=True)
class _BoundSlot:
    spec: SlotSpec
    when: Evaluator
    price: Evaluator
    qty: Evaluator


@dataclass(frozen=True, slots=True)
class _BoundLadderLevel:
    slot_name: str
    stop_when: Evaluator
    price: Evaluator
    qty: Evaluator


@dataclass(frozen=True, slots=True)
class _BoundLadder:
    spec: LadderSpec
    when: Evaluator
    levels: tuple[_BoundLadderLevel, ...]


def _bind_plan_slots(
    spec: OrderPlan,
) -> tuple[
    tuple[_BoundAction, ...],
    tuple[_BoundSlot | _BoundLadder, ...],
    tuple[frozenset[str], ...],
]:
    actions: list[_BoundAction] = []
    limits: list[_BoundSlot | _BoundLadder] = []
    ladders: list[frozenset[str]] = []
    for item in spec.slots:
        if isinstance(item, ActionSpec):
            actions.append(_BoundAction(spec=item, when=bind(item.when), qty=bind(item.qty)))
        elif isinstance(item, SlotSpec):
            limits.append(
                _BoundSlot(
                    spec=item,
                    when=bind(item.when),
                    price=bind(item.price),
                    qty=bind(item.qty),
                )
            )
        elif isinstance(item, LadderSpec):
            slot_names = item.slot_names()
            ladders.append(frozenset(slot_names))
            limits.append(
                _BoundLadder(
                    spec=item,
                    when=bind(item.when),
                    levels=tuple(
                        _BoundLadderLevel(
                            slot_name=slot_name,
                            stop_when=bind(stop_expr),
                            price=bind(price_expr),
                            qty=bind(qty_expr),
                        )
                        for slot_name, stop_expr, price_expr, qty_expr in zip(
                            slot_names, item.stop_when, item.price, item.qty, strict=True
                        )
                    ),
                )
            )
        else:
            raise CompilationError(f"Unsupported policy slot spec {type(item).__name__!r}.")
    return tuple(actions), tuple(limits), tuple(ladders)


class PolicyStrategy(NaughtyStrategy):
    """Executes an immutable ``OrderPlan`` with explicit state and slot reconciliation."""

    def __init__(
        self,
        config: NaughtyStrategyConfig,
        *,
        strategy_spec: Strategy,
        plan: StrategyPlan,
    ) -> None:
        super().__init__(config=config, strategy_spec=strategy_spec, plan=plan)
        if plan.mode.value != "policy" or plan.policy_spec is None:
            raise CompilationError("PolicyStrategy requires a policy-mode StrategyPlan.")
        spec = plan.policy_spec
        if not isinstance(spec, OrderPlan):
            raise CompilationError("StrategyPlan.policy_spec must be an OrderPlan.")
        self._policy_plan: OrderPlan = spec
        self._policy_state_vars: tuple[StateVar, ...] = tuple(spec.state)
        self._policy_state_names: tuple[str, ...] = tuple(v.name for v in self._policy_state_vars)
        self._policy_values: dict[str, float | bool] = {
            v.name: v.init for v in self._policy_state_vars
        }
        self._policy_on_bar: tuple[tuple[StateVar, Evaluator], ...] = tuple(
            (v, bind(v.on_bar)) for v in spec.state if v.on_bar is not None
        )
        self._policy_on_fill: tuple[tuple[StateVar, Evaluator], ...] = tuple(
            (v, bind(v.on_fill)) for v in spec.state if v.on_fill is not None
        )
        self._policy_actions, self._policy_limits, self._policy_ladders = _bind_plan_slots(spec)
        market_keys = tuple(e.cse_key() for e in iter_market_exprs(spec))
        if len(market_keys) != len(plan.policy_market_slots):
            raise CompilationError(
                "Policy market-slot compilation mismatch between policy spec and StrategyPlan."
            )
        self._policy_market_reads = tuple(
            (key, sid, plan.slots[sid].dtype is _BOOL_DT)
            for key, sid in zip(market_keys, plan.policy_market_slots, strict=True)
        )
        self._policy_iid = self._tradable_inst_ids[0]
        self._policy_symbol = self._tradable_symbols[0]
        sym_idx = self._tape.sym_to_idx.get(self._policy_symbol)
        if sym_idx is None:
            raise CompilationError("Policy strategy symbol is not present in the compiled tape.")
        self._policy_sym_idx: int = sym_idx
        self._policy_inst: Any = None
        self._policy_tick = 0.0
        self._policy_min_notional = 0.0
        self._policy_startup_state = _PolicyStartupState.UNINITIALIZED
        self._policy_initial_balance = 0.0
        self._policy_realized = 0.0
        self._policy_fees = 0.0
        self._policy_qty = 0.0
        self._policy_avg_px = 0.0
        self._policy_last_fill_ts = 0
        self._policy_last_flatten_ts = 0
        self._policy_active: dict[Any, _PolicyOrder] = {}
        self._policy_last_action_bar: dict[str, int] = {}
        self._policy_env = PolicyEvalContext()
        self._policy_last_bar: tuple[float, float, float, float, int] | None = None
        self._policy_reconcile_phase = _PolicyReconcilePhase.IDLE
        self._policy_startup_error: str | None = None
        self._policy_ledger_error: str | None = None
        self._policy_last_blocked: set[str] = set()
        self._policy_deferred: dict[str, int] = {}
        self._policy_failures: dict[str, int] = {}
        self._policy_retry_after: dict[str, int] = {}
        self._policy_action_blocks: dict[str, tuple[str, ...]] = {
            bound.spec.name: bound.spec.blocks for bound in self._policy_actions
        }
        self._policy_bar_ts_ns = int(self._tape.sub_tapes[self._tape.base_tf_idx].tf_ns)
        self._policy_warmup: list[
            tuple[int, float, float, float, float, dict[Any, float | bool]]
        ] = []
        self._policy_qty_meta = None

    @property
    def _policy_initialized(self) -> bool:
        return self._policy_startup_state in (
            _PolicyStartupState.CHECKPOINT_PENDING,
            _PolicyStartupState.STARTING_CHECKPOINT,
            _PolicyStartupState.READY,
        )

    @property
    def _policy_is_reconciling(self) -> bool:
        return self._policy_reconcile_phase in (
            _PolicyReconcilePhase.ACTIVE,
            _PolicyReconcilePhase.REQUEUE,
            _PolicyReconcilePhase.INVALIDATED,
        )

    def _queue_reconcile_while_active(self) -> None:
        if self._policy_reconcile_phase is _PolicyReconcilePhase.ACTIVE:
            self._policy_reconcile_phase = _PolicyReconcilePhase.REQUEUE

    def on_start(self) -> None:
        super().on_start()
        self._policy_ensure_initialized()

    def naughty_policy_reset(self) -> None:
        self._policy_values = {v.name: v.init for v in self._policy_state_vars}
        self._policy_startup_state = _PolicyStartupState.UNINITIALIZED
        self._policy_inst = None
        self._policy_qty_meta = None
        self._policy_initial_balance = 0.0
        self._policy_realized = 0.0
        self._policy_fees = 0.0
        self._policy_qty = 0.0
        self._policy_avg_px = 0.0
        self._policy_last_fill_ts = 0
        self._policy_last_flatten_ts = 0
        self._policy_active.clear()
        self._policy_last_action_bar.clear()
        self._policy_last_bar = None
        self._policy_reconcile_phase = _PolicyReconcilePhase.IDLE
        self._policy_startup_error = None
        self._policy_warmup.clear()
        self._policy_ledger_error = None
        self._policy_last_blocked.clear()
        self._policy_deferred.clear()
        self._policy_failures.clear()
        self._policy_retry_after.clear()

    def _bind_policy_instrument(self) -> bool:
        if self._policy_inst is not None:
            return True
        try:
            inst = self.cache.instrument(self._policy_iid)
        except RuntimeError:
            return False
        if inst is None:
            return False
        self._policy_inst = inst
        price_inc = getattr(inst, "price_increment", None)
        tick = _as_float(price_inc, 0.0)
        if tick <= 0.0:
            tick = _as_float(getattr(inst, "tick_size", None), 0.0)
        self._policy_tick = tick
        self._policy_min_notional = _as_float(getattr(inst, "min_notional", None), 0.0)
        return True

    @property
    def policy_startup_error(self) -> str | None:
        """Last discrepancy blocking startup, cleared after successful verification."""
        return self._policy_startup_error

    def _policy_reconcile_orders(self) -> None:
        # Requery until orphan cancellations have actually left the open set.
        # Keep the old map intact on incomplete snapshots or failed cancellations.
        rebuilt: dict[Any, _PolicyOrder] = {}
        orphans = []
        for order in self.cache.orders_open(instrument_id=self._policy_iid):
            cid = order.client_order_id
            saved = self._policy_active.get(cid)
            if order.strategy_id != self.strategy_id:
                if saved is not None or order.strategy_id is None:
                    raise ValueError(f"Ambiguous policy order ownership for {cid}")
                continue
            if order.instrument_id != self._policy_iid or cid in rebuilt:
                raise ValueError(f"Invalid policy order identity for {cid}")
            if saved is None:
                orphans.append(order)
                continue
            expected_type = OrderType.LIMIT if saved.kind == "limit" else OrderType.MARKET
            expected_side = OrderSide.BUY if saved.side == "buy" else OrderSide.SELL
            if (
                order.side != expected_side
                or order.order_type != expected_type
                or order.is_reduce_only != saved.reduce_only
            ):
                raise ValueError(f"Policy order terms mismatch for {cid}")
            qty = float(order.quantity)
            filled = float(order.filled_qty)
            leaves = float(order.leaves_qty)
            price = float(order.price) if saved.kind == "limit" else 0.0
            if (
                not all(math.isfinite(n) for n in (qty, filled, leaves, price))
                or filled < 0
                or leaves <= 0
                or abs(qty - filled - leaves) > _QTY_EPS
                or (saved.kind is _PolicyOrderKind.LIMIT and price <= 0)
            ):
                raise ValueError(f"Invalid policy order quantities or price for {cid}")
            rebuilt[cid] = replace(
                saved,
                price=price,
                qty=qty,
                filled=filled,
                state=saved.state.with_pending_cancel(bool(order.is_pending_cancel)),
            )
        for order in orphans:
            if not order.is_pending_cancel:
                self.cancel_order(order.client_order_id)
        if orphans:
            raise ValueError("Awaiting cancellation of unrecognized policy orders")
        # Submitted and pending-cancel orders may temporarily disappear from
        # orders_open before the venue acknowledges them.
        if self._barrier.is_live and self.cache.orders_inflight(
            instrument_id=self._policy_iid, strategy_id=self.strategy_id
        ):
            raise ValueError("Awaiting outstanding policy order acknowledgements")
        for cid in self._policy_active.keys() - rebuilt.keys():
            order = self.cache.order(cid)
            if order is not None and not order.is_closed:
                raise ValueError(f"Unresolved policy order {cid}")
        self._policy_active = rebuilt

    def _policy_position(self) -> tuple[float, float]:
        net = float(self.portfolio.net_position(self._policy_iid))
        if not math.isfinite(net) or net < 0:
            raise ValueError(f"Invalid long-only broker position {net}")
        positions = self.cache.positions_open(
            instrument_id=self._policy_iid, strategy_id=self.strategy_id
        )
        if len(positions) == 0 and net == 0:
            return 0.0, 0.0
        if len(positions) != 1:
            raise ValueError(f"Ambiguous policy position ownership for broker quantity {net}")
        pos = positions[0]
        qty = float(pos.signed_qty)
        avg = float(pos.avg_px_open)
        if (
            pos.strategy_id != self.strategy_id
            or pos.instrument_id != self._policy_iid
            or not math.isfinite(qty)
            or qty <= 0
            or abs(qty - net) > _QTY_EPS
            or not math.isfinite(avg)
            or avg <= 0
        ):
            raise ValueError("Invalid policy position ownership, quantity or cost basis")
        return qty, avg

    def _verify_policy_startup(self) -> None:
        if not self._bind_policy_instrument():
            raise ValueError("Policy instrument unavailable")
        self._policy_reconcile_orders()
        if not self._policy_initialized or self._barrier.is_live:
            qty, avg = self._policy_position()
            if self._policy_initialized:
                if abs(qty - self._policy_qty) > _QTY_EPS or not math.isclose(
                    avg, self._policy_avg_px, rel_tol=1e-9, abs_tol=_QTY_EPS
                ):
                    raise ValueError(
                        f"Policy checkpoint position mismatch: ledger={self._policy_qty}"
                        f" @ {self._policy_avg_px}, broker={qty} @ {avg}"
                    )
            else:
                eq = float(self.naughty_current_equity())
                unreal = (
                    self._valuation.compute_strategy_unrealized_pnl(
                        portfolio=self.portfolio,
                        cache=self.cache,
                        tape=self._tape,
                        precomp=self._precomp,
                    )
                    if qty
                    else 0.0
                )
                if not math.isfinite(eq) or eq <= 0 or not math.isfinite(eq - unreal):
                    raise ValueError("Policy equity unavailable")
                self._policy_initial_balance = eq - unreal
                self._policy_qty = qty
                self._policy_avg_px = avg

    def _policy_ensure_initialized(self) -> bool:
        match self._policy_startup_state:
            case _PolicyStartupState.READY:
                return self._policy_ledger_error is None
            case _PolicyStartupState.STARTING_FRESH | _PolicyStartupState.STARTING_CHECKPOINT:
                return False
            case _PolicyStartupState.UNINITIALIZED:
                prior_state = _PolicyStartupState.UNINITIALIZED
                self._policy_startup_state = _PolicyStartupState.STARTING_FRESH
            case _PolicyStartupState.CHECKPOINT_PENDING:
                prior_state = _PolicyStartupState.CHECKPOINT_PENDING
                self._policy_startup_state = _PolicyStartupState.STARTING_CHECKPOINT
        try:
            self._verify_policy_startup()
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            if self._policy_startup_error != error:
                logger.warning("Policy startup pending: %s", error)
            self._policy_startup_error = error
            self._policy_startup_state = prior_state
            return False
        self._policy_startup_state = _PolicyStartupState.READY
        self._policy_startup_error = None
        self._drain_policy_warmup()
        return self._policy_ledger_error is None

    def _policy_save_state(self) -> bytes:
        payload = {
            "version": 1,
            "instrument_id": str(self._policy_iid),
            "ledger_error": self._policy_ledger_error,
            "last_blocked": sorted(self._policy_last_blocked),
            "deferred": self._policy_deferred,
            "retry_after": self._policy_retry_after,
            "failures": self._policy_failures,
            "initialized": self._policy_initialized,
            "initial_balance": self._policy_initial_balance,
            "realized": self._policy_realized,
            "fees": self._policy_fees,
            "qty": self._policy_qty,
            "avg_px": self._policy_avg_px,
            "last_fill_ts": self._policy_last_fill_ts,
            "last_flatten_ts": self._policy_last_flatten_ts,
            "last_action_bar": dict(self._policy_last_action_bar),
            "last_bar": list(self._policy_last_bar) if self._policy_last_bar is not None else None,
            "state": self._policy_values,
            "orders": [
                {
                    "cid": str(o.cid),
                    "slot": o.slot,
                    "kind": o.kind.value,
                    "side": o.side.value,
                    "price": o.price,
                    "qty": o.qty,
                    "reduce_only": o.reduce_only,
                    "filled": o.filled,
                    "invalidated": o.is_invalidated,
                    "pending_cancel": o.is_pending_cancel,
                }
                for o in self._policy_active.values()
            ],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    def naughty_policy_values(self) -> dict[str, float | bool]:
        return dict(self._policy_values)

    def naughty_policy_save_state(self) -> bytes:
        return self._policy_save_state()

    def on_load(self, state: dict[str, bytes]) -> None:
        # Stage the policy before the shared loader mutates the tape. Commit only
        # after the shared plan, symbols and state have also been accepted.
        restore = self._prepare_policy_restore(state.get("policy_state", b""))
        super().on_load(state)
        restore()

    def naughty_policy_load_state(self, payload: bytes) -> None:
        self._prepare_policy_restore(payload)()

    def _prepare_policy_restore(self, payload: bytes) -> Callable[[], None]:
        if not isinstance(payload, bytes) or not payload:
            raise CheckpointCompatibilityError("Missing policy_state checkpoint")
        try:
            data = json.loads(payload)
            return self._validate_policy_state(data)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CheckpointCompatibilityError(f"Invalid policy_state checkpoint: {exc}") from exc

    def _validate_policy_state(self, data: dict[str, Any]) -> Callable[[], None]:
        if not isinstance(data, dict):
            raise TypeError("expected object")

        def number(value: Any) -> float:
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"expected finite number, got {value!r}")
            return float(value)

        def integer(value: Any) -> int:
            if type(value) is not int or value < 0:
                raise ValueError(f"expected nonnegative integer, got {value!r}")
            return value

        def boolean(value: Any) -> bool:
            if not isinstance(value, bool):
                raise TypeError(f"expected boolean, got {value!r}")
            return value

        if integer(data["version"]) != 1:
            raise ValueError("unsupported policy version")
        if data["instrument_id"] != str(self._policy_iid):
            raise ValueError("policy instrument_id mismatch")
        initialized = boolean(data["initialized"])
        balance = number(data["initial_balance"])
        realized = number(data["realized"])
        fees = number(data["fees"])
        qty = number(data["qty"])
        avg = number(data["avg_px"])
        if qty < 0 or avg < 0 or (qty == 0) != (avg == 0):
            raise ValueError("invalid position quantity or cost basis")
        fill_ts = integer(data["last_fill_ts"])
        flatten_ts = integer(data["last_flatten_ts"])
        error = data["ledger_error"]
        if error is not None and (not isinstance(error, str) or not error):
            raise ValueError("invalid ledger_error")
        bar = data["last_bar"]
        last_bar = None
        if bar is not None:
            if not isinstance(bar, list) or len(bar) != 5:
                raise ValueError("invalid last_bar")
            last_bar = (
                number(bar[0]),
                number(bar[1]),
                number(bar[2]),
                number(bar[3]),
                integer(bar[4]),
            )
        state = data["state"]
        if not isinstance(state, dict) or state.keys() != set(self._policy_state_names):
            raise ValueError("state variables do not match policy")
        values = {
            var.name: boolean(state[var.name]) if var.dtype is _BOOL_DT else number(state[var.name])
            for var in self._policy_state_vars
        }
        slots = {}
        groups = set()
        for item in self._policy_plan.slots:
            if isinstance(item, ActionSpec | SlotSpec):
                slots[item.name] = item
            else:
                groups.add(item.name)
                slots.update(dict.fromkeys(item.slot_names(), item))
        valid_slots = set(slots) | {_LATE_FILL_CLOSE}

        def counters(key: str) -> dict[str, int]:
            section = data[key]
            if not isinstance(section, dict) or not section.keys() <= valid_slots:
                raise ValueError(f"invalid {key}")
            return {name: integer(value) for name, value in section.items()}

        actions = counters("last_action_bar")
        deferred = counters("deferred")
        retry = counters("retry_after")
        failures = counters("failures")
        if any(not 1 <= count <= 4 for count in failures.values()):
            raise ValueError("invalid failure count")
        blocked = data["last_blocked"]
        if not isinstance(blocked, list) or not set(blocked) <= valid_slots | groups:
            raise ValueError("invalid blocked slots")
        active = {}
        occupied = set()
        if not isinstance(data["orders"], list):
            raise TypeError("invalid orders")
        for raw in data["orders"]:
            if (
                not isinstance(raw, dict)
                or not isinstance(raw["cid"], str)
                or not raw["cid"].strip()
            ):
                raise ValueError("invalid order")
            cid = ClientOrderId(raw["cid"])
            slot = raw["slot"]
            kind = raw["kind"]
            side = raw["side"]
            price = number(raw["price"])
            size = number(raw["qty"])
            filled = number(raw["filled"])
            reduce = boolean(raw["reduce_only"])
            spec = slots.get(slot)
            if (
                cid in active
                or slot in occupied
                or slot not in valid_slots
                or kind not in ("action", "limit")
                or (kind == "limit" and (price <= 0 or isinstance(spec, ActionSpec)))
                or (kind == "action" and price != 0)
                or (spec is None and kind != "action")
                or side != (spec.side if spec else "sell")
                or reduce != (spec.reduce_only if spec else True)
                or not 0 <= filled < size
            ):
                raise ValueError(f"invalid order terms for {cid}")
            occupied.add(slot)
            active[cid] = _PolicyOrder(
                cid,
                slot,
                _PolicyOrderKind(kind),
                _PolicyOrderSide(side),
                price,
                size,
                reduce,
                filled,
                state=_PolicyOrderState.from_flags(
                    pending_cancel=boolean(raw["pending_cancel"]),
                    invalidated=boolean(raw["invalidated"]),
                ),
            )
        if not initialized and (qty or active or balance or fees or realized or fill_ts):
            raise ValueError("uninitialized policy has ledger activity")

        def restore() -> None:
            self._policy_startup_state = (
                _PolicyStartupState.CHECKPOINT_PENDING
                if initialized
                else _PolicyStartupState.UNINITIALIZED
            )
            self._policy_initial_balance = balance
            self._policy_realized = realized
            self._policy_fees = fees
            self._policy_qty = qty
            self._policy_avg_px = avg
            self._policy_last_fill_ts = fill_ts
            self._policy_last_flatten_ts = flatten_ts
            self._policy_last_action_bar = actions
            self._policy_last_bar = last_bar
            self._policy_values = values
            self._policy_active = active
            self._policy_ledger_error = error
            self._policy_last_blocked = set(blocked)
            self._policy_deferred = deferred
            self._policy_retry_after = retry
            self._policy_failures = failures
            self._policy_warmup.clear()

        return restore

    # --------------------------------------------------------------- facts
    def _current_ohlcv(self) -> tuple[float, float, float, float, float]:
        base_idx = self._tape.base_tf_idx
        if self._precomp.active and self._precomp.row is not None:
            assert self._precomp.ohlcv_base is not None
            row = self._precomp.ohlcv_base[self._precomp.row]
            arr = row[self._policy_sym_idx]
        else:
            arr = self._tape.ohlcv[base_idx][self._policy_sym_idx]
        return (
            float(arr[0]),
            float(arr[1]),
            float(arr[2]),
            float(arr[3]),
            float(arr[4]),
        )

    def _market_values(self) -> dict[Any, float | bool]:
        vals: dict[Any, float | bool] = {}
        for key, sid, is_bool in self._policy_market_reads:
            if is_bool:
                vals[key] = bool(self._precomp.read_bool(self._tape, sid, self._policy_sym_idx))
            else:
                vals[key] = float(self._precomp.read_float(self._tape, sid, self._policy_sym_idx))
        return vals

    def _populate_common_env(
        self,
        *,
        market: dict[Any, float | bool],
        bar: tuple[float, float, float, float, int] | None,
        after_last_fill: bool,
    ) -> PolicyEvalContext:
        env = self._policy_env
        env.market = market
        env.qty = self._policy_qty
        env.avg_px = self._policy_avg_px
        env.entry_notional = self._policy_qty * self._policy_avg_px
        env.last_fill_ts = self._policy_last_fill_ts
        env.wallet_initial = self._policy_initial_balance
        env.wallet_realized = self._policy_realized
        env.wallet_fees = self._policy_fees
        env.wallet_funding = 0.0
        if bar is not None:
            o, h, low, c, ts = bar
            env.bar_open = o
            env.bar_high = h
            env.bar_low = low
            env.bar_close = c
            env.bar_close_ts = ts
            env.bar_open_ts = ts - self._policy_bar_ts_ns
        else:
            env.bar_open = math.nan
            env.bar_high = math.nan
            env.bar_low = math.nan
            env.bar_close = math.nan
            env.bar_close_ts = 0
            env.bar_open_ts = 0
        env.after_last_fill = after_last_fill
        env.fill_qty = 0.0
        env.fill_px = 0.0
        env.fill_is_buy = False
        env.fill_commission = 0.0
        env.fill_ts = 0
        env.tick_size = self._policy_tick
        env.state = self._policy_values
        env.projected_qty = self._policy_qty
        env.projected_avg = self._policy_avg_px
        env.projected_entry_notional = env.entry_notional
        env.projected_price = 0.0
        return env

    def _prepare_fill_env(self) -> PolicyEvalContext:
        return self._populate_common_env(
            market=self._market_values() if self._policy_last_bar is not None else {},
            bar=self._policy_last_bar,
            after_last_fill=False,
        )

    def _policy_wallet_balance(self) -> float:
        return self._policy_initial_balance + self._policy_realized - self._policy_fees

    def _policy_mark(self, fallback: float) -> float:
        if self._policy_last_bar is not None:
            close = self._policy_last_bar[3]
            if math.isfinite(close) and close > 0:
                return close
        return self._policy_avg_px or fallback

    def _policy_gross_notional(self, ref_price: float) -> float:
        mark = self._policy_mark(ref_price)
        gross = abs(self._policy_qty) * mark
        for order in self._policy_active.values():
            if not order.reduce_only:
                gross += order.remaining * max(mark, order.price)
        return gross

    def _policy_risk_ok(self, qty: float, ref_price: float, *, reduce_only: bool) -> bool:
        mark = self._policy_mark(ref_price)
        # Runtime valuation includes funding and capital flows. Before the
        # engine starts only the explicitly seeded ledger is available.
        equity = (
            self.naughty_current_equity()
            if self.is_running() and not reduce_only and self.naughty_risk_max_gross() is not None
            else self._policy_wallet_balance() + self._policy_qty * (mark - self._policy_avg_px)
        )
        return self.naughty_check_new_order(
            self._policy_symbol,
            order_notional=qty * max(mark, ref_price),
            current_gross_notional=self._policy_gross_notional(ref_price),
            equity=max(equity, 0.0),
            is_reduce_only=reduce_only,
        )

    def _prepare_base_env(
        self, *, o: float, h: float, low: float, c: float, ts_event: int
    ) -> PolicyEvalContext:
        bar_open_ts = ts_event - self._policy_bar_ts_ns
        return self._populate_common_env(
            market=self._market_values(),
            bar=(o, h, low, c, ts_event),
            after_last_fill=self._policy_last_fill_ts == 0
            or bar_open_ts >= self._policy_last_fill_ts,
        )

    def _apply_state(self, event: Literal["bar", "fill"], env: PolicyEvalContext) -> None:
        # All readers see pre-event values. Publish only after every rule succeeds.
        env.state = self._policy_values
        rules = self._policy_on_bar if event == "bar" else self._policy_on_fill
        if not rules:
            return
        updates: dict[str, float | bool] = {}
        for var, read in rules:
            value = read(env)
            if var.dtype is _BOOL_DT:
                updates[var.name] = bool(value)
            elif math.isfinite(value):
                # An indicator can still be warming up. Preserve the prior finite
                # value so that every checkpoint the runtime writes can reload.
                updates[var.name] = float(value)
        self._policy_values.update(updates)

    @property
    def _policy_warmup_callback(self) -> Callable[[int], None] | None:
        return self._queue_policy_warmup if self._policy_state_vars else None

    def _queue_policy_warmup(self, ts_event: int) -> None:
        # The tape advances before a backtest has an instrument or account. Keep
        # each bar's causal inputs until tick size and wallet facts are available.
        o, h, low, c, _ = self._current_ohlcv()
        if math.isfinite(c):
            self._policy_warmup.append((ts_event, o, h, low, c, self._market_values()))
            if self._policy_startup_state is _PolicyStartupState.READY:
                self._drain_policy_warmup()

    def _drain_policy_warmup(self) -> None:
        for ts, o, h, low, c, market in self._policy_warmup:
            if self._policy_last_bar is not None and ts <= self._policy_last_bar[-1]:
                continue
            env = self._prepare_base_env(o=o, h=h, low=low, c=c, ts_event=ts)
            env.market = market
            self._apply_state("bar", env)
            self._policy_last_bar = (o, h, low, c, ts)
        self._policy_warmup.clear()

    # ---------------------------------------------------------- evaluation
    def _quantize_price(self, raw: float) -> float | None:
        if not math.isfinite(raw) or raw <= 0.0 or self._policy_inst is None:
            return None
        try:
            px = self._policy_inst.make_price(raw)
            value = float(px.as_double())
        except Exception:
            return None
        if not math.isfinite(value) or value <= 0.0:
            return None
        return value

    def _quantize_qty(self, raw: float) -> float | None:
        if not math.isfinite(raw) or raw <= 0.0 or self._policy_inst is None:
            return None
        try:
            meta = self._policy_qty_meta
            if meta is None or meta.inst is not self._policy_inst:
                meta = self._policy_qty_meta = _build_inst_meta(self._policy_inst)
            # A sum of valid fills can land a few ulps below the final lot.
            # Correct only that floating-point error, never round a partial lot up.
            value, _ = _quantize_qty_down(meta, raw + 4 * math.ulp(raw))
            if value < meta.min_qty:
                return None
        except Exception:
            return None
        if not math.isfinite(value) or value <= _QTY_EPS:
            return None
        return value

    def _effective_min_notional(self, slot_min: float | None = None) -> float:
        base = max(0.0, self._policy_min_notional, self._policy_plan.min_notional)
        return base if slot_min is None else max(base, float(slot_min))

    def _passes_min(self, qty: float, price: float, slot_min: float | None) -> bool:
        if not (math.isfinite(qty) and math.isfinite(price)) or qty <= 0.0 or price <= 0.0:
            return False
        return qty * price >= self._effective_min_notional(slot_min) - 1e-12

    def _is_crossed(self, side: str, limit_price: float, close: float) -> bool:
        if not math.isfinite(close) or not math.isfinite(limit_price):
            return False
        return close <= limit_price if side == "buy" else close >= limit_price

    def _evaluate_plan(
        self,
        env: PolicyEvalContext,
        *,
        include_actions: bool = True,
        deferred_only: bool = False,
    ) -> tuple[dict[str, _RestingIntent], dict[str, _ActionIntent]]:
        blocked = self._policy_last_blocked.copy()

        def eligible(slot: str) -> bool:
            return (
                self._policy_retry_after.get(slot, 0) <= env.bar_close_ts
                and self._policy_last_action_bar.get(slot) != env.bar_close_ts
                and (not deferred_only or self._policy_deferred.get(slot) == env.bar_close_ts)
            )

        actions: dict[str, _ActionIntent] = {}
        close = env.bar_close
        ref_close = close if math.isfinite(close) and close > 0.0 else 0.0
        entry_blocked = (
            self._policy_last_flatten_ts > 0
            and env.bar_close_ts > 0
            and env.bar_close_ts <= self._policy_last_flatten_ts
        )
        if include_actions:
            for bound_action in self._policy_actions:
                item = bound_action.spec
                if not eligible(item.name):
                    continue
                if entry_blocked and not item.reduce_only:
                    continue
                if item.name in blocked or not bool(bound_action.when(env)):
                    continue
                qty_raw = float(bound_action.qty(env))
                if item.reduce_only and item.side == "sell":
                    qty_raw = min(qty_raw, self._policy_qty)
                qty = self._quantize_qty(qty_raw)
                if qty is None:
                    continue
                ref_price = ref_close if ref_close > 0.0 else (env.avg_px or 1.0)
                if not self._passes_min(qty, ref_price, None):
                    continue
                if not item.reduce_only and not self._policy_risk_ok(
                    qty, ref_price, reduce_only=False
                ):
                    continue
                actions[item.name] = _ActionIntent(
                    item.name, _PolicyOrderSide(item.side), qty, item.reduce_only, ref_price
                )
                blocked.update(item.blocks)

        resting: dict[str, _RestingIntent] = {}
        for bound_limit in self._policy_limits:
            if isinstance(bound_limit, _BoundSlot):
                slot_spec = bound_limit.spec
                if entry_blocked and not slot_spec.reduce_only:
                    continue
                if slot_spec.name in blocked or not bool(bound_limit.when(env)):
                    continue
                price = self._quantize_price(float(bound_limit.price(env)))
                qty_raw = float(bound_limit.qty(env))
                if slot_spec.reduce_only and slot_spec.side == "sell":
                    qty_raw = min(qty_raw, self._policy_qty)
                qty = self._quantize_qty(qty_raw)
                if price is None or qty is None:
                    continue
                if not self._passes_min(qty, price, slot_spec.min_notional):
                    continue
                slot_side = _PolicyOrderSide(slot_spec.side)
                if self._is_crossed(slot_side, price, close):
                    if include_actions and eligible(slot_spec.name):
                        actions[slot_spec.name] = _ActionIntent(
                            slot_spec.name,
                            slot_side,
                            qty,
                            slot_spec.reduce_only,
                            price,
                        )
                else:
                    resting[slot_spec.name] = _RestingIntent(
                        slot_spec.name, slot_side, price, qty, slot_spec.reduce_only
                    )
                continue

            ladder_spec = bound_limit.spec
            if entry_blocked and not ladder_spec.reduce_only:
                continue
            if ladder_spec.name in blocked or not bool(bound_limit.when(env)):
                continue
            ladder_side = _PolicyOrderSide(ladder_spec.side)
            proj_qty = self._policy_qty
            proj_notional = self._policy_qty * self._policy_avg_px
            proj_avg = self._policy_avg_px if proj_qty > _QTY_EPS else 0.0
            for level in bound_limit.levels:
                if level.slot_name in blocked:
                    continue
                env.projected_qty = proj_qty
                env.projected_entry_notional = proj_notional
                env.projected_avg = proj_avg
                env.projected_price = 0.0
                if bool(level.stop_when(env)):
                    break
                price = self._quantize_price(float(level.price(env)))
                if price is None:
                    break
                env.projected_price = price
                qty_raw = float(level.qty(env))
                if ladder_spec.reduce_only and ladder_side is _PolicyOrderSide.SELL:
                    qty_raw = min(qty_raw, proj_qty)
                qty = self._quantize_qty(qty_raw)
                if qty is None or not self._passes_min(qty, price, ladder_spec.min_notional):
                    break
                resting[level.slot_name] = _RestingIntent(
                    level.slot_name, ladder_side, price, qty, ladder_spec.reduce_only
                )
                if ladder_side is _PolicyOrderSide.BUY:
                    proj_qty += qty
                    proj_notional += qty * price
                    proj_avg = proj_notional / proj_qty if proj_qty > _QTY_EPS else 0.0
                else:
                    proj_qty = max(0.0, proj_qty - qty)
                    if proj_qty <= _QTY_EPS:
                        proj_qty = 0.0
                        proj_notional = 0.0
                        proj_avg = 0.0
                    else:
                        proj_notional = proj_qty * proj_avg
        env.projected_qty = self._policy_qty
        env.projected_avg = self._policy_avg_px
        env.projected_entry_notional = self._policy_qty * self._policy_avg_px
        env.projected_price = 0.0
        return resting, actions

    # ----------------------------------------------------------- reconciler
    def _active_for_slot(self, slot: str) -> _PolicyOrder | None:
        if not self._policy_active:
            return None
        for order in self._policy_active.values():
            if order.slot == slot:
                return order
        return None

    def _request_cancel(self, order: _PolicyOrder) -> None:
        if order.is_pending_cancel:
            return
        order.mark_canceling()
        try:
            self.cancel_order(order.cid)
        except Exception as exc:
            order.clear_canceling()
            logger.warning("policy cancel request failed for %s: %s", order.cid, exc)

    def _same_order(self, order: _PolicyOrder, intent: _RestingIntent) -> bool:
        if order.kind is not _PolicyOrderKind.LIMIT or order.side is not intent.side:
            return False
        if bool(order.reduce_only) != bool(intent.reduce_only):
            return False
        price_tol = max(1e-9, (self._policy_tick or 0.0) * 1e-6)
        qty_tol = 1e-9
        return (
            abs(order.price - intent.price) <= price_tol
            and abs(order.remaining - intent.qty) <= qty_tol
        )

    def _cancel_reduce_only_for_increase(self) -> bool:
        """Cancel working reduce-only limits before an increase; return True if any remain."""
        if not self._policy_active:
            return False
        for order in list(self._policy_active.values()):
            if (
                order.reduce_only
                and order.kind is _PolicyOrderKind.LIMIT
                and not order.is_pending_cancel
            ):
                self._request_cancel(order)
        return any(
            o.reduce_only and o.kind is _PolicyOrderKind.LIMIT for o in self._policy_active.values()
        )

    def _submit_limit(self, intent: _RestingIntent) -> bool:
        if self._policy_inst is None:
            return False
        if (
            self._policy_last_bar
            and self._policy_retry_after.get(intent.slot, 0) > self._policy_last_bar[4]
        ):
            return False
        active = self._active_for_slot(intent.slot)
        if active is not None:
            return False
        if intent.side == "sell" and intent.reduce_only:
            qty = min(intent.qty, self._policy_qty)
            if qty <= _QTY_EPS:
                return False
        else:
            qty = intent.qty
        if not self._policy_risk_ok(qty, intent.price, reduce_only=intent.reduce_only):
            return False
        try:
            q_obj = self._policy_inst.make_qty(qty)
            p_obj = self._policy_inst.make_price(intent.price)
        except Exception:
            return False
        q_f = float(q_obj.as_double())
        p_f = float(p_obj.as_double())
        if q_f <= _QTY_EPS or p_f <= 0.0:
            return False
        if not self._passes_min(q_f, p_f, None):
            return False
        if (
            intent.reduce_only
            and intent.side == _PolicyOrderSide.SELL
            and q_f > self._policy_qty + _QTY_EPS
        ):
            return False
        order = self.order_factory.limit(
            instrument_id=self._policy_iid,
            order_side=OrderSide.BUY if intent.side == _PolicyOrderSide.BUY else OrderSide.SELL,
            quantity=q_obj,
            price=p_obj,
            time_in_force=TimeInForce.GTC,
            reduce_only=intent.reduce_only,
        )
        cid = order.client_order_id
        self._policy_active[cid] = _PolicyOrder(
            cid=cid,
            slot=intent.slot,
            kind=_PolicyOrderKind.LIMIT,
            side=intent.side,
            price=p_f,
            qty=q_f,
            reduce_only=intent.reduce_only,
        )
        self.naughty_track_order_tca(
            cid,
            decision_px=p_f,
            reduce_only=intent.reduce_only,
            order_context=intent.slot,
            ts_submitted=int(self.clock.timestamp_ns()),
        )
        self.submit_order(order)
        return True

    def _submit_action(self, intent: _ActionIntent, bar_ts: int) -> bool:
        if self._policy_inst is None:
            return False
        if self._active_for_slot(intent.slot) is not None:
            return False
        if self._policy_retry_after.get(intent.slot, 0) > bar_ts:
            return False
        if self._policy_last_action_bar.get(intent.slot) == bar_ts:
            return False
        qty = intent.qty
        if intent.side == "sell" and intent.reduce_only:
            qty = min(qty, self._policy_qty)
        if qty <= _QTY_EPS:
            return False
        ref_price = intent.ref_price
        if not math.isfinite(ref_price) or ref_price <= 0.0:
            ref_price = self._policy_last_bar[3] if self._policy_last_bar is not None else 0.0
        if not math.isfinite(ref_price) or ref_price <= 0.0:
            ref_price = self._policy_avg_px
        if intent.slot != _LATE_FILL_CLOSE and not self._passes_min(qty, ref_price, None):
            return False
        if not self._policy_risk_ok(qty, ref_price, reduce_only=intent.reduce_only):
            return False
        try:
            q_obj = self._policy_inst.make_qty(qty)
        except Exception:
            return False
        q_f = float(q_obj.as_double())
        if q_f <= _QTY_EPS:
            return False
        order = self.order_factory.market(
            instrument_id=self._policy_iid,
            order_side=OrderSide.BUY if intent.side == _PolicyOrderSide.BUY else OrderSide.SELL,
            quantity=q_obj,
            reduce_only=intent.reduce_only,
        )
        cid = order.client_order_id
        self._policy_active[cid] = _PolicyOrder(
            cid=cid,
            slot=intent.slot,
            kind=_PolicyOrderKind.ACTION,
            side=intent.side,
            price=0.0,
            qty=q_f,
            reduce_only=intent.reduce_only,
        )
        self._policy_last_action_bar[intent.slot] = bar_ts
        self.naughty_track_order_tca(
            cid,
            decision_px=ref_price,
            reduce_only=intent.reduce_only,
            order_context=intent.slot,
            ts_submitted=int(self.clock.timestamp_ns()),
        )
        self.submit_order(order)
        # A venue may reject synchronously inside submit_order.
        return self._policy_retry_after.get(intent.slot, 0) <= bar_ts

    def _decision_invalidated(self) -> bool:
        """A callback during cancel or submit can invalidate all remaining intents."""
        return (
            self._policy_reconcile_phase is _PolicyReconcilePhase.INVALIDATED
            or self._policy_ledger_error is not None
        )

    def _reconcile(
        self,
        resting: dict[str, _RestingIntent],
        actions: dict[str, _ActionIntent],
        *,
        bar_ts: int,
        suppress_increases: bool = False,
    ) -> None:
        if actions:
            self._policy_deferred.clear()
        # Keep all leaves reserved until the venue confirms cancellation. If any
        # level changes, wait before populating vacancies in the same ladder.
        for order in list(self._policy_active.values()):
            if order.kind is not _PolicyOrderKind.LIMIT:
                continue
            desired = resting.get(order.slot)
            if order.is_invalidated or desired is None or not self._same_order(order, desired):
                self._request_cancel(order)
        if self._decision_invalidated():
            return

        def accept(intent: _ActionIntent) -> bool:
            active = self._active_for_slot(intent.slot)
            if active is not None:
                if active.kind is _PolicyOrderKind.LIMIT:
                    self._policy_deferred[intent.slot] = bar_ts
                return False
            if not self._submit_action(intent, bar_ts):
                return False
            blocks = self._policy_action_blocks.get(intent.slot)
            if blocks:
                self._policy_last_blocked.update(blocks)
            return True

        reduced = False
        reduction_requested = False
        for intent in actions.values():
            if not intent.reduce_only:
                continue
            reduction_requested = True
            if accept(intent):
                reduced = True
            if self._decision_invalidated():
                return
        if reduced:
            self._queue_reconcile_while_active()
            return

        if reduction_requested:
            resting, _ = self._evaluate_plan(self._policy_env, include_actions=False)
            suppress_increases = True

        if suppress_increases:
            for order in list(self._policy_active.values()):
                if not order.reduce_only and order.kind is _PolicyOrderKind.LIMIT:
                    self._request_cancel(order)
        else:
            increased = False
            for intent in actions.values():
                if intent.reduce_only or self._policy_last_action_bar.get(intent.slot) == bar_ts:
                    continue
                active = self._active_for_slot(intent.slot)
                if active is not None:
                    if active.kind is _PolicyOrderKind.LIMIT:
                        self._policy_deferred[intent.slot] = bar_ts
                    continue
                if not self._policy_risk_ok(intent.qty, intent.ref_price, reduce_only=False):
                    continue
                if self._cancel_reduce_only_for_increase():
                    self._policy_deferred[intent.slot] = bar_ts
                    return
                if self._decision_invalidated():
                    return
                if accept(intent):
                    if self._decision_invalidated():
                        return
                    increased = True
                    continue
                env = self._policy_env
                resting, _ = self._evaluate_plan(env, include_actions=False)
                suppress_increases = True
                break
            if increased:
                return

        if not resting:
            return
        conflicts: set[str] = set()
        for order in self._policy_active.values():
            desired = resting.get(order.slot)
            if order.is_pending_cancel or desired is None or not self._same_order(order, desired):
                conflicts.add(order.slot)
        for ladder in self._policy_ladders:
            if conflicts.intersection(ladder):
                conflicts.update(ladder)
        for limit in resting.values():
            if limit.slot in conflicts or (suppress_increases and not limit.reduce_only):
                continue
            if self._active_for_slot(limit.slot) is None:
                self._submit_limit(limit)
                if self._decision_invalidated():
                    return

    def _finish_reconcile(self) -> None:
        self._policy_reconcile_phase = (
            _PolicyReconcilePhase.IDLE
            if self._policy_reconcile_phase is _PolicyReconcilePhase.ACTIVE
            else _PolicyReconcilePhase.QUEUED
        )

    def _execute_reconcile(
        self,
        resting: dict[str, _RestingIntent],
        actions: dict[str, _ActionIntent],
        *,
        bar_ts: int,
        suppress_increases: bool = False,
    ) -> None:
        if not (resting or actions or self._policy_active):
            self._policy_reconcile_phase = _PolicyReconcilePhase.IDLE
            return
        self._policy_reconcile_phase = _PolicyReconcilePhase.ACTIVE
        try:
            self._reconcile(
                resting,
                actions,
                bar_ts=bar_ts,
                suppress_increases=suppress_increases,
            )
        finally:
            self._finish_reconcile()

    def _policy_run_event_reconcile(
        self,
        *,
        include_actions: bool,
        suppress_increases: bool = False,
    ) -> None:
        if (
            self._policy_is_reconciling
            or self._policy_last_bar is None
            or self._policy_ledger_error is not None
            or not self._policy_ensure_initialized()
        ):
            return
        o, h, low, c, ts = self._policy_last_bar
        env = self._prepare_base_env(o=o, h=h, low=low, c=c, ts_event=ts)
        resting, actions = self._evaluate_plan(
            env, include_actions=include_actions, deferred_only=True
        )
        if include_actions:
            self._policy_deferred.clear()
        self._execute_reconcile(
            resting,
            actions,
            bar_ts=ts,
            suppress_increases=suppress_increases,
        )

    # -------------------------------------------------------------- bar step
    def naughty_policy_step(self, ts_event: int, *, allow_orders: bool) -> None:
        if not self._policy_ensure_initialized():
            return
        if self._policy_ledger_error is not None:
            return
        o, h, low, c, _ = self._current_ohlcv()
        if not math.isfinite(c):
            return
        if not self._policy_last_bar or ts_event != self._policy_last_bar[4]:
            self._policy_deferred.clear()
            if allow_orders:
                self._policy_last_blocked.clear()
        self._policy_last_bar = (o, h, low, c, ts_event)
        env = self._prepare_base_env(o=o, h=h, low=low, c=c, ts_event=ts_event)
        self._apply_state("bar", env)
        if not allow_orders:
            return
        if self._halt_reason == _LATE_FILL_HALT_REASON and self._policy_qty > _QTY_EPS:
            self._close_late_fill(ts_event, c)
            return
        resting, actions = self._evaluate_plan(env, include_actions=True)
        self._execute_reconcile(resting, actions, bar_ts=ts_event)
        if self._policy_reconcile_phase is _PolicyReconcilePhase.QUEUED:
            self._policy_run_event_reconcile(include_actions=False)

    def on_order_filled(self, event: Any) -> None:
        super().on_order_filled(event)
        if not hasattr(self, "_policy_plan"):
            return
        if not self._policy_ensure_initialized():
            return
        self._handle_policy_fill(event)

    def _close_late_fill(self, ts: int, price: float) -> None:
        self._submit_action(
            _ActionIntent(_LATE_FILL_CLOSE, _PolicyOrderSide.SELL, self._policy_qty, True, price),
            ts,
        )

    def _handle_policy_fill(self, event: Any) -> None:
        event_iid = getattr(event, "instrument_id", None)
        if event_iid is not None and str(event_iid) != str(self._policy_iid):
            return
        fill_qty = _as_float(getattr(event, "last_qty", None), 0.0)
        fill_px = _as_float(getattr(event, "last_px", None), 0.0)
        if fill_qty <= 0.0 or fill_px <= 0.0:
            return
        is_buy = bool(getattr(event, "is_buy", False))
        commission = _as_float(getattr(event, "commission", None), 0.0)
        cid = getattr(event, "client_order_id", None)
        meta = self._policy_active.get(cid)
        prev_qty = self._policy_qty
        if is_buy:
            new_qty = prev_qty + fill_qty
            if new_qty > _QTY_EPS:
                self._policy_avg_px = (
                    prev_qty * self._policy_avg_px + fill_qty * fill_px
                ) / new_qty
            self._policy_qty = new_qty
        else:
            sell_qty = min(fill_qty, prev_qty) if prev_qty > 0.0 else 0.0
            self._policy_realized += (fill_px - self._policy_avg_px) * sell_qty
            new_qty = max(0.0, prev_qty - fill_qty)
            self._policy_qty = new_qty
            if new_qty <= _QTY_EPS:
                self._policy_qty = 0.0
                self._policy_avg_px = 0.0
        # Fills are exact instrument lots. A partial sell can lose many ulps
        # through subtraction, leaving a phantom lot when the next sell floors.
        precision = getattr(self._policy_inst, "size_precision", None)
        if precision is not None:
            self._policy_qty = round(self._policy_qty, int(precision))
        self._policy_fees += commission
        ts_event = int(getattr(event, "ts_event", 0))
        self._policy_last_fill_ts = ts_event
        if meta is not None:
            self._policy_failures.pop(meta.slot, None)
            self._policy_retry_after.pop(meta.slot, None)
            meta.filled += fill_qty
            if meta.remaining <= _QTY_EPS:
                self._policy_active.pop(cid, None)
        if is_buy and self._policy_qty > prev_qty + _QTY_EPS:
            for order in list(self._policy_active.values()):
                if (
                    order.reduce_only
                    and order.kind is _PolicyOrderKind.LIMIT
                    and not order.is_pending_cancel
                ):
                    self._request_cancel(order)
        flattened = prev_qty > _QTY_EPS and self._policy_qty <= _QTY_EPS
        if flattened:
            self._policy_last_flatten_ts = ts_event
            self._policy_deferred.clear()
            for order in self._policy_active.values():
                if not order.reduce_only:
                    order.invalidate()
            for order in list(self._policy_active.values()):
                if not order.reduce_only and not order.is_pending_cancel:
                    self._request_cancel(order)
        env = self._prepare_fill_env()
        env.fill_qty = fill_qty
        env.fill_px = fill_px
        env.fill_is_buy = is_buy
        env.fill_commission = commission
        env.fill_ts = self._policy_last_fill_ts
        self._apply_state("fill", env)
        is_reconciling = self._policy_is_reconciling
        if is_reconciling:
            self._policy_reconcile_phase = _PolicyReconcilePhase.INVALIDATED
        if is_buy and meta is not None and meta.is_invalidated:
            self.naughty_halt(_LATE_FILL_HALT_REASON)
            self._close_late_fill(self._policy_last_fill_ts, fill_px)
            return
        if is_reconciling:
            return
        if (
            self._policy_plan.fill_reconcile == "after_bar_action"
            and self._policy_last_bar is not None
        ):
            self._policy_run_event_reconcile(include_actions=False, suppress_increases=flattened)
        else:
            self._policy_reconcile_phase = _PolicyReconcilePhase.QUEUED

    def _handle_terminal_nonfill_order(
        self,
        cid: Any,
        inst_id: Any,
        *,
        is_rejected: bool = False,
        reason: str = "",
    ) -> None:
        meta = self._policy_active.pop(cid, None)
        super()._handle_terminal_nonfill_order(cid, inst_id, is_rejected=is_rejected, reason=reason)
        if meta is None:
            return
        is_reconciling = self._policy_is_reconciling
        if is_rejected or not meta.is_pending_cancel or reason == "expired":
            failures = min(4, self._policy_failures.get(meta.slot, 0) + 1)
            self._policy_failures[meta.slot] = failures
            ts = self._policy_last_bar[4] if self._policy_last_bar else 0
            self._policy_retry_after[meta.slot] = (
                ts + (1 << (failures - 1)) * self._policy_bar_ts_ns
            )
            self._policy_deferred.pop(meta.slot, None)
            if meta.kind is _PolicyOrderKind.ACTION and not meta.reduce_only:
                if is_reconciling:
                    self._queue_reconcile_while_active()
                else:
                    self._policy_run_event_reconcile(include_actions=False, suppress_increases=True)
            return
        if is_reconciling:
            self._queue_reconcile_while_active()
        else:
            self._policy_run_event_reconcile(include_actions=bool(self._policy_deferred))

    def on_order_expired(self, event: Any) -> None:
        self._order_tca.pop(event.client_order_id, None)
        self._handle_terminal_nonfill_order(
            event.client_order_id, event.instrument_id, reason="expired"
        )

    def on_order_cancel_rejected(self, event: Any) -> None:
        cid = getattr(event, "client_order_id", None)
        meta = self._policy_active.get(cid)
        if meta is not None:
            meta.clear_canceling()
        super().on_order_cancel_rejected(event)

    def on_order_updated(self, event: Any) -> None:
        super().on_order_updated(event)
        if not hasattr(self, "_policy_plan"):
            return
        cid = getattr(event, "client_order_id", None)
        if cid is None:
            return
        meta = self._policy_active.get(cid)
        if meta is None:
            return
        try:
            order = self.cache.order(cid)
        except RuntimeError:
            order = None
        if order is None:
            return
        try:
            qty = float(order.quantity.as_double())
            filled = float(order.filled_qty.as_double())
            if qty > _QTY_EPS:
                meta.qty = qty
            meta.filled = filled
            leaves = getattr(order, "leaves_qty", None)
            if leaves is not None and float(leaves.as_double()) <= _QTY_EPS:
                self._policy_active.pop(cid, None)
        except Exception:
            return

    def _submit_emergency_close(
        self,
        *,
        idx: int,
        sym: str,
        iid: Any,
        net_pos: Any,
        net_f: float,
        reason: str,
    ) -> dict[str, Any] | None:
        del idx, net_pos
        if self._policy_inst is None:
            return None
        try:
            qty = self._policy_inst.make_qty(abs(net_f))
        except Exception:
            return None
        if float(qty.as_double()) <= _QTY_EPS:
            return None
        order = self.order_factory.market(
            instrument_id=iid,
            order_side=OrderSide.SELL if net_f > 0.0 else OrderSide.BUY,
            quantity=qty,
            reduce_only=True,
        )
        cid = order.client_order_id
        self.submit_order(order)
        return {
            "symbol": sym,
            "instrument_id": str(iid),
            "side": "SELL" if net_f > 0.0 else "BUY",
            "qty": abs(net_f),
            "client_order_id": str(cid),
            "reduce_only": True,
            "reason": reason,
        }
