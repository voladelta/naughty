"""Recovery planning: an immutable venue snapshot in, tagged decisions out.

Recovery is the riskiest moment of a live run: a restart must reconcile the
strategy's checkpointed intent with what the venue actually holds. This module
keeps that reasoning pure. ``ModeARecovery`` and ``ModeBRecovery`` consume an
immutable :class:`VenueSnapshot` plus an immutable context view and return a
list of :class:`RecoveryDecision` values. Applying those decisions is the OMS
port's job (``_ModeAExecutor`` / ``RebalancerFSM``), never the planner's.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, OrderType

from naughty.compiler._primitives import _QTY_EPS
from naughty.compiler.lifecycle import LifecycleState, StopPhase

if TYPE_CHECKING:
    from collections.abc import Sequence

    from naughty.compiler.rebalancer import RebalancePhase
    from naughty.strategy import SessionFlattenSpec


# --- Venue snapshot -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VenueOrder:
    """One open venue order, normalized to what recovery reasons about."""

    client_order_id: ClientOrderId
    order_type: OrderType
    reduce_only: bool


@dataclass(frozen=True, slots=True)
class VenueInstrument:
    """Open state for one instrument: net position plus its open orders."""

    instrument_id: InstrumentId
    net_position: float
    average_entry_px: float | None
    position_opened_ts_ns: int | None
    open_orders: tuple[VenueOrder, ...] = ()


@dataclass(frozen=True, slots=True)
class VenueSnapshot:
    """Immutable view of open venue state, ordered like the tradable universe."""

    instruments: tuple[VenueInstrument, ...]

    @property
    def open_order_ids(self) -> frozenset[ClientOrderId]:
        return frozenset(
            order.client_order_id for inst in self.instruments for order in inst.open_orders
        )

    def is_order_open(self, cid: ClientOrderId) -> bool:
        return cid in self.open_order_ids


# --- Context views --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LifecycleView:
    """Read-only projection of one ``LifecycleContext`` for planning."""

    state: LifecycleState
    side: OrderSide | None
    oco_side: OrderSide | None
    entry_order_id: ClientOrderId | None
    oco_entry_order_id: ClientOrderId | None
    sl_order_id: ClientOrderId | None
    tp_order_id: ClientOrderId | None
    trail_order_id: ClientOrderId | None
    exit_order_id: ClientOrderId | None
    scale_out_order_id: ClientOrderId | None
    stop_phase: StopPhase
    avg_entry_px: float
    session_flatten: SessionFlattenSpec | None = None


@dataclass(frozen=True, slots=True)
class ModeAContext:
    """Immutable inputs the Mode A planner needs beyond the venue snapshot."""

    lifecycles: tuple[LifecycleView, ...]
    now_ns: int


@dataclass(frozen=True, slots=True)
class LegStopView:
    stop_close_order_id: ClientOrderId | None
    resting_stop_order_id: ClientOrderId | None


@dataclass(frozen=True, slots=True)
class ModeBContext:
    """Immutable projection of the Mode B rebalancer context."""

    phase: RebalancePhase
    pending_p1_ids: frozenset[ClientOrderId]
    pending_p2_ids: frozenset[ClientOrderId]
    legs: tuple[LegStopView, ...]


# --- Decisions ------------------------------------------------------------


class RecoveryDecision:
    """Marker base class for the tagged recovery decision union."""

    __slots__ = ()


class ProtectionKind(StrEnum):
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TRAILING_STOP = "trailing_stop"


class LegStopKind(StrEnum):
    STOP_CLOSE = "stop_close"
    RESTING = "resting"


@dataclass(frozen=True, slots=True)
class CancelOrder(RecoveryDecision):
    inst_idx: int
    client_order_id: ClientOrderId
    track_oco: bool = False


@dataclass(frozen=True, slots=True)
class RegisterOrder(RecoveryDecision):
    inst_idx: int
    client_order_id: ClientOrderId


@dataclass(frozen=True, slots=True)
class PromoteOco(RecoveryDecision):
    inst_idx: int


@dataclass(frozen=True, slots=True)
class ClearOco(RecoveryDecision):
    inst_idx: int


@dataclass(frozen=True, slots=True)
class AdoptPosition(RecoveryDecision):
    inst_idx: int
    side: OrderSide
    filled_qty: float
    avg_entry_px: float


@dataclass(frozen=True, slots=True)
class OpenProtectedPosition(RecoveryDecision):
    inst_idx: int
    opened_ts_event: int
    reset_hold: bool
    clear_lockout: bool
    refresh_flatten_deadline: bool


@dataclass(frozen=True, slots=True)
class ClearOrderRefs(RecoveryDecision):
    inst_idx: int
    fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SettleScaleOut(RecoveryDecision):
    inst_idx: int
    client_order_id: ClientOrderId


@dataclass(frozen=True, slots=True)
class AdoptProtection(RecoveryDecision):
    inst_idx: int
    kind: ProtectionKind
    client_order_id: ClientOrderId


@dataclass(frozen=True, slots=True)
class ArmDeferredStop(RecoveryDecision):
    inst_idx: int


@dataclass(frozen=True, slots=True)
class ProtectPosition(RecoveryDecision):
    inst_idx: int


@dataclass(frozen=True, slots=True)
class RecoverExitToProtected(RecoveryDecision):
    inst_idx: int


@dataclass(frozen=True, slots=True)
class MarkFlat(RecoveryDecision):
    inst_idx: int
    call_on_position_flat: bool


@dataclass(frozen=True, slots=True)
class ClearPositionToFlat(RecoveryDecision):
    inst_idx: int


@dataclass(frozen=True, slots=True)
class CheckLifecycleInvariant(RecoveryDecision):
    inst_idx: int


@dataclass(frozen=True, slots=True)
class PrunePendingOrders(RecoveryDecision):
    phase: RebalancePhase
    kept_ids: frozenset[ClientOrderId]


@dataclass(frozen=True, slots=True)
class ResetRebalancePhase(RecoveryDecision):
    pass


@dataclass(frozen=True, slots=True)
class ForgetLegStop(RecoveryDecision):
    leg_idx: int
    kind: LegStopKind


@dataclass(frozen=True, slots=True)
class RebuildStopIndex(RecoveryDecision):
    pass


@dataclass(frozen=True, slots=True)
class CheckRebalancerInvariant(RecoveryDecision):
    pass


class RecoverySink(Protocol):
    """The port that applies planned decisions; implemented by each OMS mode."""

    def apply_recovery(self, decisions: Sequence[RecoveryDecision]) -> None: ...


# --- Planners -------------------------------------------------------------


def _check_aligned(lengths: tuple[int, ...], label: str) -> None:
    if len(set(lengths)) > 1:
        raise ValueError(f"{label} must align across snapshot and context, got {lengths}.")


class ModeARecovery:
    """Plan Mode A recovery from a venue snapshot and lifecycle views."""

    __slots__ = ()

    def plan(
        self, snapshot: VenueSnapshot, context: ModeAContext
    ) -> list[RecoveryDecision]:
        _check_aligned(
            (len(snapshot.instruments), len(context.lifecycles)), "Mode A instruments"
        )
        decisions: list[RecoveryDecision] = []
        for idx, (venue, view) in enumerate(
            zip(snapshot.instruments, context.lifecycles, strict=True)
        ):
            decisions.extend(self._plan_instrument(idx, venue, view, context.now_ns))
        return decisions

    def _plan_instrument(
        self,
        idx: int,
        venue: VenueInstrument,
        view: LifecycleView,
        now_ns: int,
    ) -> list[RecoveryDecision]:
        decisions: list[RecoveryDecision] = []
        open_by_cid = {order.client_order_id: order for order in venue.open_orders}
        net_qty = venue.net_position

        # Mirror the lifecycle context locally: planning never mutates the view,
        # but each decision changes what later decisions see, exactly like the
        # in-place reconciliation it replaces.
        state = view.state
        entry_id = view.entry_order_id
        oco_id = view.oco_entry_order_id
        oco_side = view.oco_side
        sl_id = view.sl_order_id
        tp_id = view.tp_order_id
        trail_id = view.trail_order_id
        exit_id = view.exit_order_id
        scale_id = view.scale_out_order_id

        if abs(net_qty) > _QTY_EPS:
            side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
            avg_px = (
                venue.average_entry_px
                if venue.average_entry_px is not None
                else view.avg_entry_px
            )
            opened_ts = (
                venue.position_opened_ts_ns
                if venue.position_opened_ts_ns is not None
                and venue.position_opened_ts_ns > 0
                else now_ns
            )
            was_entry_working = state is LifecycleState.ENTRY_WORKING
            recovered_from_exit = False

            if was_entry_working:
                if oco_side is side and oco_id is not None:
                    decisions.append(PromoteOco(idx))
                    sibling_cid = entry_id
                    entry_id = oco_id
                else:
                    decisions.append(ClearOco(idx))
                    sibling_cid = oco_id
                oco_id = None
                oco_side = None
                if sibling_cid is not None and sibling_cid in open_by_cid:
                    decisions.append(CancelOrder(idx, sibling_cid, track_oco=True))
                decisions.append(
                    OpenProtectedPosition(
                        idx,
                        opened_ts_event=opened_ts,
                        reset_hold=True,
                        clear_lockout=False,
                        refresh_flatten_deadline=view.session_flatten is not None
                        and opened_ts > 0,
                    )
                )
                state = LifecycleState.OPEN_PROTECTED
            elif state in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                decisions.append(
                    OpenProtectedPosition(
                        idx,
                        opened_ts_event=opened_ts,
                        reset_hold=False,
                        clear_lockout=True,
                        refresh_flatten_deadline=False,
                    )
                )
                state = LifecycleState.OPEN_PROTECTED
            elif state in (LifecycleState.EXITING, LifecycleState.REVERSING):
                if exit_id is not None and exit_id in open_by_cid:
                    decisions.append(AdoptPosition(idx, side, abs(net_qty), avg_px))
                    decisions.append(RegisterOrder(idx, exit_id))
                    for order in venue.open_orders:
                        if order.client_order_id != exit_id:
                            decisions.append(
                                CancelOrder(
                                    idx,
                                    order.client_order_id,
                                    track_oco=not order.reduce_only,
                                )
                            )
                    decisions.append(CheckLifecycleInvariant(idx))
                    return decisions
                decisions.append(RecoverExitToProtected(idx))
                exit_id = None
                state = LifecycleState.OPEN_PROTECTED
                recovered_from_exit = True

            decisions.append(AdoptPosition(idx, side, abs(net_qty), avg_px))

            had_sl = sl_id is not None
            had_tp = tp_id is not None
            had_trail = trail_id is not None

            vanished: list[str] = []
            for name, cid in (
                ("entry_order_id", entry_id),
                ("sl_order_id", sl_id),
                ("tp_order_id", tp_id),
                ("trail_order_id", trail_id),
            ):
                if cid is not None and cid not in open_by_cid:
                    vanished.append(name)
            if "entry_order_id" in vanished:
                entry_id = None
            if "sl_order_id" in vanished:
                sl_id = None
            if "tp_order_id" in vanished:
                tp_id = None
            if "trail_order_id" in vanished:
                trail_id = None
            if vanished:
                decisions.append(ClearOrderRefs(idx, tuple(vanished)))
            if scale_id is not None and scale_id not in open_by_cid:
                decisions.append(SettleScaleOut(idx, scale_id))
                scale_id = None

            for order in venue.open_orders:
                cid = order.client_order_id
                decisions.append(RegisterOrder(idx, cid))
                if not order.reduce_only:
                    if cid != entry_id:
                        decisions.append(CancelOrder(idx, cid, track_oco=True))
                elif order.order_type is OrderType.STOP_MARKET:
                    sl_id = cid
                    decisions.append(AdoptProtection(idx, ProtectionKind.STOP_LOSS, cid))
                elif order.order_type is OrderType.LIMIT:
                    tp_id = cid
                    decisions.append(AdoptProtection(idx, ProtectionKind.TAKE_PROFIT, cid))
                elif order.order_type is OrderType.TRAILING_STOP_MARKET:
                    trail_id = cid
                    decisions.append(AdoptProtection(idx, ProtectionKind.TRAILING_STOP, cid))

            if view.stop_phase is StopPhase.DEFERRED and (
                sl_id is not None or tp_id is not None
            ):
                decisions.append(ArmDeferredStop(idx))

            lost_protection = (
                (had_sl and sl_id is None)
                or (had_tp and tp_id is None)
                or (had_trail and trail_id is None)
            )
            if was_entry_working or recovered_from_exit or lost_protection:
                decisions.append(ProtectPosition(idx))
        elif state is LifecycleState.ENTRY_WORKING:
            primary_open = entry_id is not None and entry_id in open_by_cid
            oco_open = oco_id is not None and oco_id in open_by_cid
            if primary_open and oco_open:
                assert entry_id is not None
                assert oco_id is not None
                decisions.append(RegisterOrder(idx, entry_id))
                decisions.append(RegisterOrder(idx, oco_id))
            elif primary_open or oco_open:
                should_cancel = oco_open or oco_id is not None
                if oco_open:
                    decisions.append(PromoteOco(idx))
                    assert oco_id is not None
                    entry_id = oco_id
                else:
                    decisions.append(ClearOco(idx))
                oco_id = None
                assert entry_id is not None
                decisions.append(RegisterOrder(idx, entry_id))
                if should_cancel:
                    decisions.append(CancelOrder(idx, entry_id))
            else:
                for stale_cid in (sl_id, tp_id, trail_id):
                    if stale_cid is not None and stale_cid in open_by_cid:
                        decisions.append(CancelOrder(idx, stale_cid))
                decisions.append(ClearPositionToFlat(idx))
        else:
            for order in venue.open_orders:
                decisions.append(
                    CancelOrder(idx, order.client_order_id, track_oco=not order.reduce_only)
                )
            if state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                decisions.append(MarkFlat(idx, call_on_position_flat=True))

        decisions.append(CheckLifecycleInvariant(idx))
        return decisions


class ModeBRecovery:
    """Plan Mode B recovery from a venue snapshot and rebalancer view."""

    __slots__ = ()

    def plan(
        self, snapshot: VenueSnapshot, context: ModeBContext
    ) -> list[RecoveryDecision]:
        from naughty.compiler.rebalancer import RebalancePhase

        open_ids = snapshot.open_order_ids
        decisions: list[RecoveryDecision] = []

        if context.phase is not RebalancePhase.IDLE:
            kept_p1 = frozenset(cid for cid in context.pending_p1_ids if cid in open_ids)
            kept_p2 = frozenset(cid for cid in context.pending_p2_ids if cid in open_ids)
            if kept_p1 != context.pending_p1_ids:
                decisions.append(PrunePendingOrders(RebalancePhase.PHASE1_REDUCING, kept_p1))
            if kept_p2 != context.pending_p2_ids:
                decisions.append(PrunePendingOrders(RebalancePhase.PHASE2_INCREASING, kept_p2))
            if (
                context.phase is RebalancePhase.PHASE1_REDUCING and not kept_p1
            ) or (context.phase is RebalancePhase.PHASE2_INCREASING and not kept_p2):
                decisions.append(ResetRebalancePhase())

        changed_stops = False
        for leg_idx, leg in enumerate(context.legs):
            if (
                leg.stop_close_order_id is not None
                and leg.stop_close_order_id not in open_ids
            ):
                decisions.append(ForgetLegStop(leg_idx, LegStopKind.STOP_CLOSE))
                changed_stops = True
            if (
                leg.resting_stop_order_id is not None
                and leg.resting_stop_order_id not in open_ids
            ):
                decisions.append(ForgetLegStop(leg_idx, LegStopKind.RESTING))
                changed_stops = True
        if changed_stops:
            decisions.append(RebuildStopIndex())

        decisions.append(CheckRebalancerInvariant())
        return decisions
