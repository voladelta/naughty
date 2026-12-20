"""Table-driven recovery planning: snapshot in, tagged decisions out."""

from dataclasses import replace
lazy from collections.abc import Sequence

import pytest
from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, OrderType

from naughty.compiler.lifecycle import LifecycleState, StopPhase
from naughty.compiler.persistence import reconcile_open_state
from naughty.compiler.rebalancer import RebalancePhase
from naughty.compiler.recovery import (
    AdoptPosition,
    AdoptProtection,
    ArmDeferredStop,
    CancelOrder,
    CheckLifecycleInvariant,
    CheckRebalancerInvariant,
    ClearOco,
    ClearOrderRefs,
    ClearPositionToFlat,
    ForgetLegStop,
    LegStopKind,
    LegStopView,
    LifecycleView,
    MarkFlat,
    ModeAContext,
    ModeARecovery,
    ModeBContext,
    ModeBRecovery,
    OpenProtectedPosition,
    PromoteOco,
    ProtectionKind,
    ProtectPosition,
    PrunePendingOrders,
    RebuildStopIndex,
    RecoverExitToProtected,
    RecoveryDecision,
    RegisterOrder,
    ResetRebalancePhase,
    SettleScaleOut,
    VenueInstrument,
    VenueOrder,
    VenueSnapshot,
)
from naughty.strategy import StrategyMode

IID = InstrumentId.from_str("BTCUSDT.BINANCE")
INV = CheckLifecycleInvariant(0)


def cid(value: str) -> ClientOrderId:
    return ClientOrderId(value)


def order(value: str, kind: OrderType, *, reduce_only: bool) -> VenueOrder:
    return VenueOrder(cid(value), kind, reduce_only)


def venue(
    *,
    net: float = 0.0,
    avg: float | None = None,
    opened_ts: int | None = None,
    orders: tuple[VenueOrder, ...] = (),
) -> VenueInstrument:
    return VenueInstrument(IID, net, avg, opened_ts, orders)


def view(**overrides: object) -> LifecycleView:
    base = LifecycleView(
        state=LifecycleState.FLAT_READY,
        side=None,
        oco_side=None,
        entry_order_id=None,
        oco_entry_order_id=None,
        sl_order_id=None,
        tp_order_id=None,
        trail_order_id=None,
        exit_order_id=None,
        scale_out_order_id=None,
        stop_phase=StopPhase.DEFAULT,
        avg_entry_px=100.0,
    )
    return replace(base, **overrides)


def plan_a(
    v: VenueInstrument, lc: LifecycleView, *, now: int = 1_000
) -> list[RecoveryDecision]:
    return ModeARecovery().plan(VenueSnapshot((v,)), ModeAContext((lc,), now))


# --- Mode A: flat instrument ------------------------------------------------


def test_mode_a_flat_ready_with_no_orders_plans_nothing() -> None:
    assert plan_a(venue(), view()) == [INV]


def test_mode_a_flat_with_stray_order_cancels_and_marks_flat() -> None:
    stray = order("O-STRAY", OrderType.LIMIT, reduce_only=False)
    decisions = plan_a(venue(orders=(stray,)), view(state=LifecycleState.OPEN_PROTECTED))
    assert decisions == [
        CancelOrder(0, stray.client_order_id, track_oco=True),
        MarkFlat(0, call_on_position_flat=True),
        INV,
    ]


def test_mode_a_flat_entry_working_without_orders_clears_to_flat() -> None:
    decisions = plan_a(venue(), view(state=LifecycleState.ENTRY_WORKING))
    assert decisions == [ClearPositionToFlat(0), INV]


def test_mode_a_flat_entry_working_primary_only_promotes_and_cancels_primary() -> None:
    primary = order("O-PRIMARY", OrderType.LIMIT, reduce_only=False)
    lc = view(
        state=LifecycleState.ENTRY_WORKING,
        entry_order_id=primary.client_order_id,
        oco_entry_order_id=cid("O-OCO"),
    )
    decisions = plan_a(venue(orders=(primary,)), lc)
    assert decisions == [
        ClearOco(0),
        RegisterOrder(0, primary.client_order_id),
        CancelOrder(0, primary.client_order_id),
        INV,
    ]


def test_mode_a_flat_entry_working_oco_only_promotes_then_cancels_promoted() -> None:
    oco = order("O-OCO", OrderType.LIMIT, reduce_only=False)
    lc = view(
        state=LifecycleState.ENTRY_WORKING,
        entry_order_id=cid("O-PRIMARY"),
        oco_entry_order_id=oco.client_order_id,
    )
    decisions = plan_a(venue(orders=(oco,)), lc)
    assert decisions == [
        PromoteOco(0),
        RegisterOrder(0, oco.client_order_id),
        CancelOrder(0, oco.client_order_id),
        INV,
    ]


# --- Mode A: open position ------------------------------------------------


def test_mode_a_open_position_from_entry_working_promotes_matching_oco() -> None:
    oco = order("O-OCO", OrderType.STOP_MARKET, reduce_only=False)
    primary = order("O-PRIMARY", OrderType.STOP_MARKET, reduce_only=False)
    lc = view(
        state=LifecycleState.ENTRY_WORKING,
        oco_side=OrderSide.BUY,
        entry_order_id=primary.client_order_id,
        oco_entry_order_id=oco.client_order_id,
    )
    decisions = plan_a(
        venue(net=2.0, avg=101.0, opened_ts=500, orders=(primary, oco)), lc
    )
    assert decisions == [
        PromoteOco(0),
        CancelOrder(0, primary.client_order_id, track_oco=True),
        OpenProtectedPosition(
            0,
            opened_ts_event=500,
            reset_hold=True,
            clear_lockout=False,
            refresh_flatten_deadline=False,
        ),
        AdoptPosition(0, OrderSide.BUY, 2.0, 101.0),
        RegisterOrder(0, primary.client_order_id),
        CancelOrder(0, primary.client_order_id, track_oco=True),
        RegisterOrder(0, oco.client_order_id),
        ProtectPosition(0),
        INV,
    ]


def test_mode_a_open_position_adopts_existing_stop_and_does_not_reprotect() -> None:
    stop = order("O-SL", OrderType.STOP_MARKET, reduce_only=True)
    lc = view(state=LifecycleState.OPEN_PROTECTED, sl_order_id=stop.client_order_id)
    decisions = plan_a(venue(net=2.0, avg=101.0, orders=(stop,)), lc)
    assert decisions == [
        AdoptPosition(0, OrderSide.BUY, 2.0, 101.0),
        RegisterOrder(0, stop.client_order_id),
        AdoptProtection(0, ProtectionKind.STOP_LOSS, stop.client_order_id),
        INV,
    ]


def test_mode_a_open_position_lost_stop_clears_ref_and_reprotects() -> None:
    lc = view(state=LifecycleState.OPEN_PROTECTED, sl_order_id=cid("O-SL-VANISHED"))
    decisions = plan_a(venue(net=2.0, avg=101.0), lc)
    assert decisions == [
        AdoptPosition(0, OrderSide.BUY, 2.0, 101.0),
        ClearOrderRefs(0, ("sl_order_id",)),
        ProtectPosition(0),
        INV,
    ]


def test_mode_a_open_position_settles_vanished_scale_out() -> None:
    lc = view(
        state=LifecycleState.OPEN_PROTECTED,
        scale_out_order_id=cid("O-TRIM"),
        sl_order_id=cid("O-SL"),
    )
    stop = order("O-SL", OrderType.STOP_MARKET, reduce_only=True)
    decisions = plan_a(venue(net=1.0, avg=101.0, orders=(stop,)), lc)
    assert decisions == [
        AdoptPosition(0, OrderSide.BUY, 1.0, 101.0),
        SettleScaleOut(0, cid("O-TRIM")),
        RegisterOrder(0, stop.client_order_id),
        AdoptProtection(0, ProtectionKind.STOP_LOSS, stop.client_order_id),
        INV,
    ]


def test_mode_a_open_position_arms_deferred_stop_when_protection_present() -> None:
    stop = order("O-SL", OrderType.STOP_MARKET, reduce_only=True)
    lc = view(state=LifecycleState.OPEN_PROTECTED, stop_phase=StopPhase.DEFERRED)
    decisions = plan_a(venue(net=2.0, avg=101.0, orders=(stop,)), lc)
    assert ArmDeferredStop(0) in decisions


def test_mode_a_exit_order_still_open_keeps_it_and_cancels_siblings() -> None:
    exit_order = order("O-EXIT", OrderType.STOP_MARKET, reduce_only=True)
    stray = order("O-STRAY", OrderType.LIMIT, reduce_only=False)
    lc = view(state=LifecycleState.EXITING, exit_order_id=exit_order.client_order_id)
    decisions = plan_a(venue(net=2.0, avg=101.0, orders=(exit_order, stray)), lc)
    assert decisions == [
        AdoptPosition(0, OrderSide.BUY, 2.0, 101.0),
        RegisterOrder(0, exit_order.client_order_id),
        CancelOrder(0, stray.client_order_id, track_oco=True),
        INV,
    ]


def test_mode_a_exit_order_vanished_recovers_protection() -> None:
    lc = view(state=LifecycleState.EXITING, exit_order_id=cid("O-EXIT-VANISHED"))
    decisions = plan_a(venue(net=2.0, avg=101.0), lc)
    assert decisions == [
        RecoverExitToProtected(0),
        AdoptPosition(0, OrderSide.BUY, 2.0, 101.0),
        ProtectPosition(0),
        INV,
    ]


def test_mode_a_open_position_without_venue_position_falls_back_to_context_avg() -> None:
    decisions = plan_a(venue(net=-3.0), view(state=LifecycleState.OPEN_PROTECTED))
    assert decisions[0] == AdoptPosition(0, OrderSide.SELL, 3.0, 100.0)


# --- Mode A: purity --------------------------------------------------------


@pytest.mark.parametrize(
    ("v", "lc"),
    [
        (venue(), view()),
        (
            venue(
                net=2.0,
                avg=101.0,
                orders=(order("O-SL", OrderType.STOP_MARKET, reduce_only=True),),
            ),
            view(state=LifecycleState.OPEN_PROTECTED, sl_order_id=cid("O-SL")),
        ),
        (
            venue(orders=(order("O-STRAY", OrderType.LIMIT, reduce_only=False),)),
            view(state=LifecycleState.OPEN_PROTECTED),
        ),
        (venue(), view(state=LifecycleState.ENTRY_WORKING, oco_entry_order_id=cid("O-OCO"))),
    ],
)
def test_mode_a_plan_does_not_mutate_inputs(v: VenueInstrument, lc: LifecycleView) -> None:
    snapshot = VenueSnapshot((v,))
    context = ModeAContext((lc,), 1_000)
    before = (snapshot, context)
    ModeARecovery().plan(snapshot, context)
    assert (snapshot, context) == before


def test_mode_a_plan_rejects_misaligned_snapshot_and_context() -> None:
    with pytest.raises(ValueError, match="must align"):
        ModeARecovery().plan(VenueSnapshot((venue(),)), ModeAContext((), 0))


def test_dispatcher_plans_then_applies_through_the_sink() -> None:
    class RecordingSink:
        def __init__(self) -> None:
            self.seen: list[RecoveryDecision] = []

        def apply_recovery(self, decisions: Sequence[RecoveryDecision]) -> None:
            self.seen.extend(decisions)

    sink = RecordingSink()
    returned = reconcile_open_state(
        mode=StrategyMode.MODE_A,
        snapshot=VenueSnapshot((venue(),)),
        mode_a_context=ModeAContext((view(),), 1_000),
        sink=sink,
    )
    assert returned == (INV,)
    assert sink.seen == [INV]


# --- Mode B ---------------------------------------------------------------


def plan_b(
    *,
    open_ids: tuple[str, ...] = (),
    phase: str = "phase1_reducing",
    p1: tuple[str, ...] = (),
    p2: tuple[str, ...] = (),
    legs: tuple[LegStopView, ...] = (),
) -> list[RecoveryDecision]:
    snapshot = VenueSnapshot(
        (
            venue(
                orders=tuple(
                    order(value, OrderType.LIMIT, reduce_only=False) for value in open_ids
                )
            ),
        )
    )
    context = ModeBContext(
        phase=RebalancePhase(phase),
        pending_p1_ids=frozenset(cid(value) for value in p1),
        pending_p2_ids=frozenset(cid(value) for value in p2),
        legs=legs,
    )
    return ModeBRecovery().plan(snapshot, context)


def test_mode_b_idle_with_no_legs_plans_only_invariant() -> None:
    assert plan_b(phase="idle") == [CheckRebalancerInvariant()]


def test_mode_b_prunes_closed_pending_and_resets_drained_phase() -> None:
    decisions = plan_b(open_ids=("O-OPEN",), p1=("O-OPEN", "O-CLOSED"))
    assert decisions == [
        PrunePendingOrders(RebalancePhase.PHASE1_REDUCING, frozenset({cid("O-OPEN")})),
        CheckRebalancerInvariant(),
    ]


def test_mode_b_resets_phase_when_every_pending_order_is_gone() -> None:
    decisions = plan_b(p1=("O-GONE",))
    assert decisions == [
        PrunePendingOrders(RebalancePhase.PHASE1_REDUCING, frozenset()),
        ResetRebalancePhase(),
        CheckRebalancerInvariant(),
    ]


def test_mode_b_forgets_vanished_leg_stops_and_rebuilds_index() -> None:
    legs = (
        LegStopView(stop_close_order_id=cid("O-CLOSE-GONE"), resting_stop_order_id=None),
        LegStopView(stop_close_order_id=None, resting_stop_order_id=cid("O-REST-GONE")),
    )
    decisions = plan_b(phase="idle", legs=legs)
    assert decisions == [
        ForgetLegStop(0, LegStopKind.STOP_CLOSE),
        ForgetLegStop(1, LegStopKind.RESTING),
        RebuildStopIndex(),
        CheckRebalancerInvariant(),
    ]


def test_mode_b_keeps_leg_stops_that_are_still_open() -> None:
    legs = (LegStopView(stop_close_order_id=cid("O-CLOSE"), resting_stop_order_id=None),)
    decisions = plan_b(open_ids=("O-CLOSE",), phase="idle", legs=legs)
    assert decisions == [CheckRebalancerInvariant()]
