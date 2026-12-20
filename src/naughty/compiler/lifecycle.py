"""Mode A per-symbol OMS lifecycle state machine."""

import math
from dataclasses import dataclass, field
from enum import StrEnum
lazy from collections.abc import Mapping

lazy from nautilus_trader.model import ClientOrderId, OrderSide

from naughty.strategy import (
    DurationKind,
    DurationSpec,
    OppositePolicy,
    PriceRuleKind,
    ReenterMode,
    SessionFlattenSpec,
    SideRule,
    StopAnchor,
)
from naughty.strategy.specs import EntryConflictPolicy, _resolve_directional_pair
lazy from naughty.compiler._primitives import (
    _QTY_EPS,
    _decode_opt_float,
    _encode_opt_float,
    _fmt_cid,
    _next_flatten_ts_ns,
    _parse_cid,
    _parse_int,
    _parse_opt_int,
)


class LifecycleState(StrEnum):
    """Explicit per-symbol OMS lifecycle state for Mode A discrete trades."""

    FLAT_READY = "flat_ready"
    FLAT_LOCKOUT = "flat_lockout"
    ENTRY_WORKING = "entry_working"
    OPEN_PROTECTED = "open_protected"
    EXITING = "exiting"
    REVERSING = "reversing"


class ScaleOutPhase(StrEnum):
    READY = "ready"
    PENDING = "pending"
    COMPLETE = "complete"


class StopPhase(StrEnum):
    """Which rule governs SL/TP placement, independent of exchange order status."""

    DEFERRED = "deferred"
    DEFAULT = "default"
    BREAKEVEN = "breakeven"


class LifecycleActionKind(StrEnum):
    """Command emitted by ``LifecycleFSM`` step evaluation."""

    NONE = "none"
    CANCEL_EXPIRED_ENTRY = "cancel_expired_entry"
    CLOSE_SIGNAL = "close_signal"
    CLOSE_MAX_HOLD = "close_max_hold"
    CLOSE_SESSION_FLATTEN = "close_session_flatten"
    REVERSE_POSITION = "reverse_position"


class UnfilledTerminationOutcome(StrEnum):
    """Explicit action returned by ``LifecycleFSM.on_order_terminated_unfilled``."""

    NONE = "none"
    CANCEL_BRACKET_CHILDREN = "cancel_bracket_children"
    CANCEL_OCO_SIBLING = "cancel_oco_sibling"
    RESIZE_PARTIAL_PROTECTION = "resize_partial_protection"
    RECOVER_OPEN_POSITION = "recover_open_position"
    RECOVER_FLAT_POSITION = "recover_flat_position"
    RECOVER_SCALE_OUT = "recover_scale_out"
    RECOVER_PROTECTION = "recover_protection"


@dataclass(frozen=True, slots=True)
class LifecycleStepDecision:
    """Pure decision returned by ``LifecycleFSM.on_step`` for open/working/lockout states."""

    action: LifecycleActionKind = LifecycleActionKind.NONE
    target_side: OrderSide | None = None


_NO_ACTION = LifecycleStepDecision()


@dataclass(slots=True)
class FrozenRiskSpec:
    """Risk distances frozen at Mode A entry-order submission time."""

    sl_anchor: StopAnchor = StopAnchor.FILL_PRICE
    limit_anchor_px: float = math.nan
    sl_kind: PriceRuleKind | None = None
    sl_val: float = math.nan
    tp_kind: PriceRuleKind | None = None
    tp_val: float = math.nan
    trail_kind: PriceRuleKind | None = None
    trail_val: float = math.nan

    def to_dict(self) -> dict[str, str | float | None]:
        return {
            "sl_anchor": self.sl_anchor.value,
            "limit_anchor_px": _encode_opt_float(self.limit_anchor_px),
            "sl_kind": self.sl_kind.value if self.sl_kind is not None else None,
            "sl_val": _encode_opt_float(self.sl_val),
            "tp_kind": self.tp_kind.value if self.tp_kind is not None else None,
            "tp_val": _encode_opt_float(self.tp_val),
            "trail_kind": self.trail_kind.value if self.trail_kind is not None else None,
            "trail_val": _encode_opt_float(self.trail_val),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> FrozenRiskSpec:
        sl_k = raw["sl_kind"]
        tp_k = raw["tp_kind"]
        tr_k = raw["trail_kind"]
        return cls(
            sl_anchor=StopAnchor(str(raw["sl_anchor"])),
            limit_anchor_px=_decode_opt_float(raw["limit_anchor_px"]),
            sl_kind=PriceRuleKind(str(sl_k)) if sl_k is not None else None,
            sl_val=_decode_opt_float(raw["sl_val"]),
            tp_kind=PriceRuleKind(str(tp_k)) if tp_k is not None else None,
            tp_val=_decode_opt_float(raw["tp_val"]),
            trail_kind=PriceRuleKind(str(tr_k)) if tr_k is not None else None,
            trail_val=_decode_opt_float(raw["trail_val"]),
        )


_CID_FIELDS: tuple[str, ...] = (
    "entry_order_id",
    "oco_entry_order_id",
    "sl_order_id",
    "tp_order_id",
    "trail_order_id",
    "exit_order_id",
    "scale_out_order_id",
)


def _parse_side(val: object) -> OrderSide | None:
    return OrderSide.BUY if val == "BUY" else (OrderSide.SELL if val == "SELL" else None)


def _fmt_side(side: OrderSide | None) -> str | None:
    return side.name if side is not None else None


@dataclass(slots=True)
class LifecycleContext:
    """Explicit mutable state context for one tradable instrument's ``LifecycleFSM``."""

    state: LifecycleState = LifecycleState.FLAT_READY
    side: OrderSide | None = None
    lockout_side: OrderSide | None = None
    pending_reverse_side: OrderSide | None = None
    entry_order_id: ClientOrderId | None = None
    oco_side: OrderSide | None = None
    oco_entry_order_id: ClientOrderId | None = None
    oco_entry_deadline_ns: int | None = None
    oco_frozen_risk: FrozenRiskSpec | None = None
    sl_order_id: ClientOrderId | None = None
    tp_order_id: ClientOrderId | None = None
    trail_order_id: ClientOrderId | None = None
    exit_order_id: ClientOrderId | None = None
    entry_submitted_ts: int = 0
    entry_bars_elapsed: int = 0
    entry_deadline_ns: int | None = None
    opened_ts_event: int = 0
    hold_bars_elapsed: int = 0
    filled_qty: float = 0.0
    protected_qty: float = 0.0
    avg_entry_px: float = math.nan
    flatten_deadline_ns: int | None = None
    scale_out_done: bool = False
    scale_out_order_id: ClientOrderId | None = None
    be_moved: bool = False
    be_price: float = math.nan
    sl_arm_deferred: bool = False
    protection_rearm_attempts: int = 0
    frozen_risk: FrozenRiskSpec = field(default_factory=FrozenRiskSpec)

    # Derive the phases from the persisted fields. Keeping a
    # second mutable copy would let restored contexts disagree with the executor.
    @property
    def scale_out_phase(self) -> ScaleOutPhase:
        if self.scale_out_order_id is not None:
            return ScaleOutPhase.PENDING
        return ScaleOutPhase.COMPLETE if self.scale_out_done else ScaleOutPhase.READY

    @property
    def can_start_automatic_scale_out(self) -> bool:
        return (
            self.state is LifecycleState.OPEN_PROTECTED
            and self.side is not None
            and self.entry_order_id is None
            and self.oco_entry_order_id is None
            and self.scale_out_phase is ScaleOutPhase.READY
        )

    @property
    def stop_phase(self) -> StopPhase:
        if self.sl_arm_deferred:
            return StopPhase.DEFERRED
        return StopPhase.BREAKEVEN if self.be_moved else StopPhase.DEFAULT

    def track_scale_out(self, cid: ClientOrderId, protected_qty: float) -> None:
        """Both automatic and manual trims reserve the runner before submitting."""
        if self.state is not LifecycleState.OPEN_PROTECTED or self.side is None:
            raise RuntimeError(f"Cannot scale out from {self.state}.")
        if self.scale_out_phase is ScaleOutPhase.PENDING:
            raise RuntimeError(f"Scale-out order {self.scale_out_order_id} is already pending.")
        if not math.isfinite(protected_qty) or protected_qty <= 0.0:
            raise ValueError("Scale-out requires a positive finite remaining quantity.")
        self.scale_out_order_id = cid
        self.scale_out_done = True
        self.protected_qty = protected_qty

    def finish_scale_out(self, cid: ClientOrderId, *, filled: bool) -> None:
        if cid != self.scale_out_order_id:
            raise RuntimeError(f"Cannot settle untracked scale-out order {cid}.")
        self.scale_out_order_id = None
        self.scale_out_done = filled

    def arm_deferred_stop(self) -> None:
        if (
            self.state is not LifecycleState.OPEN_PROTECTED
            or self.stop_phase is not StopPhase.DEFERRED
        ):
            raise RuntimeError("Expected an open position with deferred protection.")
        self.sl_arm_deferred = False

    def move_to_breakeven(self, price: float) -> None:
        if (
            self.state is not LifecycleState.OPEN_PROTECTED
            or self.stop_phase is not StopPhase.DEFAULT
        ):
            raise RuntimeError(
                f"Cannot move stop to breakeven from {self.state}/{self.stop_phase}."
            )
        if not math.isfinite(price) or price <= 0.0:
            raise ValueError("Breakeven requires a positive finite price.")
        self.be_price = price
        self.be_moved = True

    def clear_position_fields(self) -> None:
        self.side = None
        self.entry_order_id = None
        self.oco_side = None
        self.oco_entry_order_id = None
        self.oco_entry_deadline_ns = None
        self.oco_frozen_risk = None
        self.sl_order_id = None
        self.tp_order_id = None
        self.trail_order_id = None
        self.exit_order_id = None
        self.entry_submitted_ts = 0
        self.entry_bars_elapsed = 0
        self.entry_deadline_ns = None
        self.opened_ts_event = 0
        self.hold_bars_elapsed = 0
        self.filled_qty = 0.0
        self.protected_qty = 0.0
        self.avg_entry_px = math.nan
        self.flatten_deadline_ns = None
        self.scale_out_done = False
        self.scale_out_order_id = None
        self.be_moved = False
        self.be_price = math.nan
        self.sl_arm_deferred = False
        self.protection_rearm_attempts = 0
        self.frozen_risk = FrozenRiskSpec()

    def tracked_order_ids(self) -> tuple[ClientOrderId, ...]:
        """Return all non-None order IDs currently tracked by this lifecycle."""
        return tuple(cid for name in _CID_FIELDS if (cid := getattr(self, name)) is not None)

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "side": _fmt_side(self.side),
            "lockout_side": _fmt_side(self.lockout_side),
            "pending_reverse_side": _fmt_side(self.pending_reverse_side),
            "entry_order_id": _fmt_cid(self.entry_order_id),
            "oco_side": _fmt_side(self.oco_side),
            "oco_entry_order_id": _fmt_cid(self.oco_entry_order_id),
            "oco_entry_deadline_ns": self.oco_entry_deadline_ns,
            "oco_frozen_risk": (
                self.oco_frozen_risk.to_dict() if self.oco_frozen_risk is not None else None
            ),
            "sl_order_id": _fmt_cid(self.sl_order_id),
            "tp_order_id": _fmt_cid(self.tp_order_id),
            "trail_order_id": _fmt_cid(self.trail_order_id),
            "exit_order_id": _fmt_cid(self.exit_order_id),
            "entry_submitted_ts": self.entry_submitted_ts,
            "entry_bars_elapsed": self.entry_bars_elapsed,
            "entry_deadline_ns": self.entry_deadline_ns,
            "opened_ts_event": self.opened_ts_event,
            "hold_bars_elapsed": self.hold_bars_elapsed,
            "filled_qty": self.filled_qty,
            "protected_qty": self.protected_qty,
            "protection_rearm_attempts": self.protection_rearm_attempts,
            "avg_entry_px": _encode_opt_float(self.avg_entry_px),
            "flatten_deadline_ns": self.flatten_deadline_ns,
            "scale_out_done": self.scale_out_done,
            "scale_out_order_id": _fmt_cid(self.scale_out_order_id),
            "be_moved": self.be_moved,
            "be_price": _encode_opt_float(self.be_price),
            "sl_arm_deferred": self.sl_arm_deferred,
            "frozen_risk": self.frozen_risk.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LifecycleContext:
        fr_raw = raw["frozen_risk"]
        oco_fr_raw = raw["oco_frozen_risk"]
        if not isinstance(fr_raw, Mapping) or (
            oco_fr_raw is not None and not isinstance(oco_fr_raw, Mapping)
        ):
            raise ValueError("Invalid frozen risk in lifecycle checkpoint.")

        def quantity(key: str) -> float:
            qty = raw[key]
            if (
                isinstance(qty, bool)
                or not isinstance(qty, int | float)
                or not math.isfinite(qty)
                or qty < 0
            ):
                raise ValueError(f"Invalid {key} in lifecycle checkpoint.")
            return float(qty)

        attempts = raw["protection_rearm_attempts"]
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            raise ValueError("Invalid protection_rearm_attempts in lifecycle checkpoint.")

        return cls(
            state=LifecycleState(str(raw["state"])),
            side=_parse_side(raw["side"]),
            lockout_side=_parse_side(raw["lockout_side"]),
            pending_reverse_side=_parse_side(raw["pending_reverse_side"]),
            entry_order_id=_parse_cid(raw["entry_order_id"]),
            oco_side=_parse_side(raw["oco_side"]),
            oco_entry_order_id=_parse_cid(raw["oco_entry_order_id"]),
            oco_entry_deadline_ns=_parse_opt_int(raw["oco_entry_deadline_ns"]),
            oco_frozen_risk=(
                FrozenRiskSpec.from_dict(oco_fr_raw) if oco_fr_raw is not None else None
            ),
            sl_order_id=_parse_cid(raw["sl_order_id"]),
            tp_order_id=_parse_cid(raw["tp_order_id"]),
            trail_order_id=_parse_cid(raw["trail_order_id"]),
            exit_order_id=_parse_cid(raw["exit_order_id"]),
            entry_submitted_ts=_parse_int(raw["entry_submitted_ts"]),
            entry_bars_elapsed=_parse_int(raw["entry_bars_elapsed"]),
            entry_deadline_ns=_parse_opt_int(raw["entry_deadline_ns"]),
            opened_ts_event=_parse_int(raw["opened_ts_event"]),
            hold_bars_elapsed=_parse_int(raw["hold_bars_elapsed"]),
            filled_qty=quantity("filled_qty"),
            protected_qty=quantity("protected_qty"),
            protection_rearm_attempts=attempts,
            avg_entry_px=_decode_opt_float(raw["avg_entry_px"]),
            flatten_deadline_ns=_parse_opt_int(raw["flatten_deadline_ns"]),
            scale_out_done=bool(raw["scale_out_done"]),
            scale_out_order_id=_parse_cid(raw["scale_out_order_id"]),
            be_moved=bool(raw["be_moved"]),
            be_price=_decode_opt_float(raw["be_price"]),
            sl_arm_deferred=bool(raw["sl_arm_deferred"]),
            frozen_risk=FrozenRiskSpec.from_dict(fr_raw),
        )


class LifecycleFSM:
    """Explicit ``match/case`` OMS state machine for a single Mode A symbol."""

    __slots__ = (
        "_entry_conflict",
        "_long_max_hold",
        "_long_rule",
        "_runner_max_hold",
        "_session_flatten",
        "_short_max_hold",
        "_short_rule",
        "ctx",
        "symbol",
    )

    def __init__(
        self,
        *,
        symbol: str,
        long_rule: SideRule | None,
        short_rule: SideRule | None,
        max_hold: DurationSpec | None,
        long_max_hold: DurationSpec | None = None,
        short_max_hold: DurationSpec | None = None,
        runner_max_hold: DurationSpec | None = None,
        session_flatten: SessionFlattenSpec | None = None,
        entry_conflict: EntryConflictPolicy = EntryConflictPolicy.SKIP,
    ) -> None:
        self.symbol = symbol
        self._long_rule = long_rule
        self._short_rule = short_rule
        self._long_max_hold, self._short_max_hold = _resolve_directional_pair(
            max_hold, long_max_hold, short_max_hold
        )
        self._runner_max_hold = runner_max_hold
        self._session_flatten = session_flatten
        self._entry_conflict = entry_conflict
        self.ctx = LifecycleContext()

    @property
    def occupies_slot(self) -> bool:
        return self.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT)

    @property
    def session_flatten(self) -> SessionFlattenSpec | None:
        """The configured session-flatten window, if any."""
        return self._session_flatten

    def start_flatten_window(self, anchor_ts: int) -> None:
        """Refresh the flatten deadline from a recovered position's open timestamp."""
        if self._session_flatten is not None and anchor_ts > 0:
            self.ctx.flatten_deadline_ns = _next_flatten_ts_ns(anchor_ts, self._session_flatten)

    def _rule_for_side(self, side: OrderSide | None) -> SideRule | None:
        if side is OrderSide.BUY:
            return self._long_rule
        return self._short_rule if side is OrderSide.SELL else None

    def _check_entry_expiry(
        self,
        ts_event: int,
        legs: tuple[tuple[SideRule | None, int | None], ...],
    ) -> bool:
        active = [
            (r.order.expire, dl) for r, dl in legs if r is not None and r.order.expire is not None
        ]
        if ts_event > self.ctx.entry_submitted_ts and any(
            exp.kind is DurationKind.BARS for exp, _ in active
        ):
            self.ctx.entry_bars_elapsed += 1
        return any(
            (exp.bars is not None and self.ctx.entry_bars_elapsed >= exp.bars)
            if exp.kind is DurationKind.BARS
            else (dl is not None and ts_event >= dl)
            for exp, dl in active
        )

    def _max_hold_reached(self, ts_event: int) -> bool:
        if ts_event > self.ctx.opened_ts_event:
            self.ctx.hold_bars_elapsed += 1
        mh = (
            self._runner_max_hold
            if (
                self._runner_max_hold is not None
                and self.ctx.scale_out_phase is not ScaleOutPhase.READY
            )
            else (
                self._long_max_hold
                if self.ctx.side is OrderSide.BUY
                else (self._short_max_hold if self.ctx.side is OrderSide.SELL else None)
            )
        )
        if mh is None:
            return False
        match mh.kind:
            case DurationKind.BARS:
                assert mh.bars is not None
                return self.ctx.hold_bars_elapsed >= mh.bars
            case DurationKind.WALL:
                assert mh.nanoseconds is not None
                return (ts_event - self.ctx.opened_ts_event) >= mh.nanoseconds

    def _session_flatten_reached(self, ts_event: int) -> bool:
        if self._session_flatten is None:
            return False
        if self.ctx.flatten_deadline_ns is None:
            anchor_ts = (
                self.ctx.opened_ts_event
                if self.ctx.opened_ts_event > 0
                else self.ctx.entry_submitted_ts
            )
            if anchor_ts <= 0:
                return False
            self.ctx.flatten_deadline_ns = _next_flatten_ts_ns(anchor_ts, self._session_flatten)
        return ts_event >= self.ctx.flatten_deadline_ns

    def on_step(
        self,
        *,
        ts_event: int,
        long_enter: bool,
        long_exit: bool,
        short_enter: bool,
        short_exit: bool,
    ) -> tuple[LifecycleStepDecision, bool]:
        """Advance working/open/lockout state on an active base bar.

        Returns ``(decision, conflict_detected)``.
        """
        match self.ctx.state:
            case LifecycleState.FLAT_READY:
                return _NO_ACTION, False

            case LifecycleState.FLAT_LOCKOUT:
                locked = self.ctx.lockout_side
                still_signaling = (
                    long_enter
                    if locked is OrderSide.BUY
                    else (short_enter if locked is OrderSide.SELL else (long_enter or short_enter))
                )
                if not still_signaling:
                    self.ctx.lockout_side = None
                    self.ctx.state = LifecycleState.FLAT_READY
                return _NO_ACTION, False

            case LifecycleState.ENTRY_WORKING:
                oco_rule = (
                    self._rule_for_side(self.ctx.oco_side)
                    if self.ctx.oco_entry_order_id is not None
                    else None
                )
                if self._session_flatten_reached(ts_event) or self._check_entry_expiry(
                    ts_event,
                    (
                        (self._rule_for_side(self.ctx.side), self.ctx.entry_deadline_ns),
                        (oco_rule, self.ctx.oco_entry_deadline_ns),
                    ),
                ):
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                        False,
                    )
                return _NO_ACTION, False

            case LifecycleState.OPEN_PROTECTED:
                rule = self._rule_for_side(self.ctx.side)
                expired_partial = (
                    self._check_entry_expiry(ts_event, ((rule, self.ctx.entry_deadline_ns),))
                    if self.ctx.entry_order_id is not None
                    else False
                )

                if self._session_flatten_reached(ts_event):
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CLOSE_SESSION_FLATTEN),
                        False,
                    )

                if self._max_hold_reached(ts_event):
                    return LifecycleStepDecision(action=LifecycleActionKind.CLOSE_MAX_HOLD), False

                same_enter = long_enter if self.ctx.side is OrderSide.BUY else short_enter
                same_exit = long_exit if self.ctx.side is OrderSide.BUY else short_exit
                opp_enter = short_enter if self.ctx.side is OrderSide.BUY else long_enter
                opp_side = OrderSide.SELL if self.ctx.side is OrderSide.BUY else OrderSide.BUY

                # Simultaneous long.enter & short.enter conflict
                if same_enter and opp_enter:
                    is_conflict = self._entry_conflict is EntryConflictPolicy.SKIP
                    if same_exit:
                        return (
                            LifecycleStepDecision(action=LifecycleActionKind.CLOSE_SIGNAL),
                            is_conflict,
                        )
                    if expired_partial:
                        return (
                            LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                            is_conflict,
                        )
                    return _NO_ACTION, is_conflict

                # Opposite signal with REVERSE policy (unless same-side enter is also True)
                if (
                    opp_enter
                    and rule is not None
                    and rule.on_opposite is OppositePolicy.REVERSE
                    and not same_enter
                ):
                    return (
                        LifecycleStepDecision(
                            action=LifecycleActionKind.REVERSE_POSITION,
                            target_side=opp_side,
                        ),
                        False,
                    )

                # Same-bar exit > enter precedence
                if same_exit:
                    return LifecycleStepDecision(action=LifecycleActionKind.CLOSE_SIGNAL), False

                if expired_partial:
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                        False,
                    )
                return _NO_ACTION, False

            case LifecycleState.EXITING | LifecycleState.REVERSING:
                return _NO_ACTION, False

    def begin_entry(
        self,
        *,
        side: OrderSide,
        entry_order_id: ClientOrderId,
        ts_event: int,
        deadline_ns: int | None,
        frozen_risk: FrozenRiskSpec,
        sl_order_id: ClientOrderId | None = None,
        tp_order_id: ClientOrderId | None = None,
        trail_order_id: ClientOrderId | None = None,
        oco_side: OrderSide | None = None,
        oco_entry_order_id: ClientOrderId | None = None,
        oco_deadline_ns: int | None = None,
        oco_frozen_risk: FrozenRiskSpec | None = None,
    ) -> None:
        """Transition ``FLAT_READY | FLAT_LOCKOUT -> ENTRY_WORKING`` BEFORE submitting entry."""
        if self.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            raise RuntimeError(
                f"Invalid begin_entry transition for {self.symbol} from {self.ctx.state}."
            )
        if (
            self.ctx.state is LifecycleState.FLAT_LOCKOUT
            and self.ctx.lockout_side is not None
            and (
                side is self.ctx.lockout_side
                or (oco_side is not None and oco_side is self.ctx.lockout_side)
            )
        ):
            raise RuntimeError(
                f"Cannot enter locked-out side {self.ctx.lockout_side} "
                f"for {self.symbol} in FLAT_LOCKOUT."
            )
        self.ctx.clear_position_fields()
        self.ctx.state = LifecycleState.ENTRY_WORKING
        self.ctx.side = side
        self.ctx.lockout_side = None
        self.ctx.pending_reverse_side = None
        self.ctx.entry_order_id = entry_order_id
        self.ctx.oco_side = oco_side
        self.ctx.oco_entry_order_id = oco_entry_order_id
        self.ctx.oco_entry_deadline_ns = oco_deadline_ns
        self.ctx.oco_frozen_risk = oco_frozen_risk
        self.ctx.sl_order_id = sl_order_id
        self.ctx.tp_order_id = tp_order_id
        self.ctx.trail_order_id = trail_order_id
        self.ctx.entry_submitted_ts = ts_event
        self.ctx.entry_deadline_ns = deadline_ns
        self.ctx.flatten_deadline_ns = (
            _next_flatten_ts_ns(ts_event, self._session_flatten)
            if self._session_flatten is not None and ts_event > 0
            else None
        )
        self.ctx.frozen_risk = frozen_risk

    def clear_oco_entry(self) -> ClientOrderId | None:
        """Clear sibling OCO entry metadata and return its order ID if present."""
        oco_cid = self.ctx.oco_entry_order_id
        self.ctx.oco_entry_order_id = None
        self.ctx.oco_side = None
        self.ctx.oco_entry_deadline_ns = None
        self.ctx.oco_frozen_risk = None
        return oco_cid

    def promote_oco_entry(self) -> ClientOrderId | None:
        """Promote the sibling OCO entry leg into the primary slot, returning old primary ID."""
        if (
            self.ctx.state is not LifecycleState.ENTRY_WORKING
            or self.ctx.oco_entry_order_id is None
            or self.ctx.oco_side is None
        ):
            raise RuntimeError(f"No working OCO sibling to promote for {self.symbol}.")
        old_primary = self.ctx.entry_order_id
        self.ctx.entry_order_id = self.ctx.oco_entry_order_id
        self.ctx.side = self.ctx.oco_side
        self.ctx.entry_deadline_ns = self.ctx.oco_entry_deadline_ns
        if self.ctx.oco_frozen_risk is not None:
            self.ctx.frozen_risk = self.ctx.oco_frozen_risk
        self.clear_oco_entry()
        return old_primary

    def begin_exit(
        self,
        *,
        exit_order_id: ClientOrderId,
        reverse_to: OrderSide | None = None,
    ) -> None:
        """Transition ``OPEN_PROTECTED -> EXITING | REVERSING`` BEFORE submitting market close."""
        if self.ctx.state is not LifecycleState.OPEN_PROTECTED:
            return
        self.ctx.entry_order_id = None
        self.clear_oco_entry()
        self.ctx.sl_order_id = None
        self.ctx.tp_order_id = None
        self.ctx.trail_order_id = None
        # A full exit cancels the outstanding trim. If the exit fails, protect
        # the live position without clamping it to the abandoned runner size.
        if self.ctx.scale_out_order_id is not None:
            self.ctx.finish_scale_out(self.ctx.scale_out_order_id, filled=False)
        self.ctx.sl_arm_deferred = False
        self.ctx.exit_order_id = exit_order_id
        self.ctx.pending_reverse_side = reverse_to
        self.ctx.state = (
            LifecycleState.REVERSING if reverse_to is not None else LifecycleState.EXITING
        )

    def begin_scale_out(
        self,
        *,
        scale_out_order_id: ClientOrderId,
        protected_qty: float,
    ) -> None:
        """Record a pending reduce-only scale-out order in ``OPEN_PROTECTED``."""
        if self.ctx.state is not LifecycleState.OPEN_PROTECTED or self.ctx.side is None:
            raise RuntimeError(
                f"Invalid begin_scale_out transition for {self.symbol} from {self.ctx.state}."
            )
        if self.ctx.entry_order_id is not None or self.ctx.oco_entry_order_id is not None:
            raise RuntimeError(
                f"Cannot begin_scale_out for {self.symbol} while an entry order is still open."
            )
        self.ctx.track_scale_out(scale_out_order_id, protected_qty)

    def on_entry_fill(
        self,
        *,
        fill_qty: float,
        fill_px: float,
        leaves_qty: float,
        ts_event: int,
        sl_arm_on_close: bool = False,
    ) -> None:
        """Record full or partial entry fill and transition ``ENTRY_WORKING -> OPEN_PROTECTED``."""
        if (
            self.ctx.state not in (LifecycleState.ENTRY_WORKING, LifecycleState.OPEN_PROTECTED)
            or self.ctx.entry_order_id is None
        ):
            raise RuntimeError(f"No working entry to fill for {self.symbol}.")
        prev_qty = self.ctx.filled_qty
        if (
            prev_qty <= 0.0
            and sl_arm_on_close
            and (self.ctx.sl_order_id is not None or self.ctx.tp_order_id is not None)
        ):
            raise RuntimeError("Cannot defer an already submitted SL/TP bracket.")
        new_qty = prev_qty + fill_qty
        if prev_qty <= 0.0 or not math.isfinite(self.ctx.avg_entry_px):
            self.ctx.avg_entry_px = fill_px
        elif new_qty > 0.0:
            self.ctx.avg_entry_px = (
                prev_qty * self.ctx.avg_entry_px + fill_qty * fill_px
            ) / new_qty
        self.ctx.filled_qty = new_qty
        if prev_qty <= 0.0 and sl_arm_on_close:
            self.ctx.sl_arm_deferred = True

        if leaves_qty <= _QTY_EPS:
            self.ctx.entry_order_id = None

        if self.ctx.state is LifecycleState.ENTRY_WORKING:
            self.clear_oco_entry()
            self.ctx.opened_ts_event = ts_event
            self.ctx.hold_bars_elapsed = 0
            if self._session_flatten is not None and ts_event > 0:
                self.ctx.flatten_deadline_ns = _next_flatten_ts_ns(ts_event, self._session_flatten)
            self.ctx.state = LifecycleState.OPEN_PROTECTED

    def _clear_protection_cid(self, cid: ClientOrderId) -> bool:
        for attr in ("sl_order_id", "tp_order_id", "trail_order_id"):
            if getattr(self.ctx, attr) == cid:
                setattr(self.ctx, attr, None)
                return True
        return False

    def on_order_terminated_unfilled(
        self,
        cid: ClientOrderId,
        *,
        is_position_flat: bool,
    ) -> UnfilledTerminationOutcome:
        """Handle ``OrderRejected`` / ``OrderCanceled`` / ``OrderExpired`` / ``OrderDenied``.

        Unfilled entry terminations ALWAYS return to ``FLAT_READY`` (NEVER ``FLAT_LOCKOUT``).
        Rejected/denied/canceled close orders in ``EXITING``/``REVERSING`` recover cleanly to
        ``OPEN_PROTECTED`` (or ``on_position_flat`` if already flat) without wedging.
        Unfilled scale-out orders revert ``scale_out_done`` and trigger protection restoration.
        """
        match self.ctx.state:
            case LifecycleState.ENTRY_WORKING:
                if self.ctx.entry_order_id == cid:
                    if self.ctx.oco_entry_order_id is not None:
                        self.promote_oco_entry()
                        return UnfilledTerminationOutcome.CANCEL_OCO_SIBLING
                    has_children = any(
                        getattr(self.ctx, attr) is not None
                        for attr in ("sl_order_id", "tp_order_id", "trail_order_id")
                    )
                    self.ctx.clear_position_fields()
                    self.ctx.state = LifecycleState.FLAT_READY
                    return (
                        UnfilledTerminationOutcome.CANCEL_BRACKET_CHILDREN
                        if has_children
                        else UnfilledTerminationOutcome.NONE
                    )
                if self.ctx.oco_entry_order_id == cid:
                    self.clear_oco_entry()
                    if self.ctx.entry_order_id is None:
                        self.ctx.clear_position_fields()
                        self.ctx.state = LifecycleState.FLAT_READY
                        return UnfilledTerminationOutcome.NONE
                    return UnfilledTerminationOutcome.CANCEL_OCO_SIBLING
                self._clear_protection_cid(cid)
                return UnfilledTerminationOutcome.NONE

            case LifecycleState.OPEN_PROTECTED:
                # Partial fill remainder canceled/expired: keep OPEN_PROTECTED & resize SL/TP!
                if self.ctx.entry_order_id == cid:
                    self.ctx.entry_order_id = None
                    return UnfilledTerminationOutcome.RESIZE_PARTIAL_PROTECTION
                if self.ctx.scale_out_order_id == cid:
                    self.ctx.finish_scale_out(cid, filled=False)
                    return UnfilledTerminationOutcome.RECOVER_SCALE_OUT
                if self._clear_protection_cid(cid):
                    return (
                        UnfilledTerminationOutcome.NONE
                        if is_position_flat
                        else UnfilledTerminationOutcome.RECOVER_PROTECTION
                    )
                return UnfilledTerminationOutcome.NONE

            case LifecycleState.EXITING | LifecycleState.REVERSING:
                if self.ctx.exit_order_id == cid:
                    self.ctx.exit_order_id = None
                    if is_position_flat:
                        return UnfilledTerminationOutcome.RECOVER_FLAT_POSITION
                    self.ctx.pending_reverse_side = None
                    self.ctx.state = LifecycleState.OPEN_PROTECTED
                    return UnfilledTerminationOutcome.RECOVER_OPEN_POSITION
                return UnfilledTerminationOutcome.NONE

            case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
                return UnfilledTerminationOutcome.NONE

    def on_position_flat(self) -> OrderSide | None:
        """Transition open/exiting/reversing state upon confirmed flat position.

        Returns ``OrderSide`` to immediately enter if ``REVERSING``, else ``None``.
        """
        closed_side = self.ctx.side
        rule = self._rule_for_side(closed_side)

        match self.ctx.state:
            case LifecycleState.REVERSING:
                rev_side = self.ctx.pending_reverse_side
                self.ctx.pending_reverse_side = None
                self.ctx.clear_position_fields()
                self.ctx.state = LifecycleState.FLAT_READY
                return rev_side

            case (
                LifecycleState.OPEN_PROTECTED
                | LifecycleState.EXITING
                | LifecycleState.ENTRY_WORKING
            ):
                self.ctx.pending_reverse_side = None
                self.ctx.clear_position_fields()
                if rule is not None and rule.reenter is ReenterMode.ON_RESET:
                    self.ctx.lockout_side = closed_side
                    self.ctx.state = LifecycleState.FLAT_LOCKOUT
                else:
                    self.ctx.lockout_side = None
                    self.ctx.state = LifecycleState.FLAT_READY
                return None

            case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
                return None
