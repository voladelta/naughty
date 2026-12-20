"""Scale-out eligibility and recovery when an exit supersedes a trim."""

import pytest
from nautilus_trader.model import ClientOrderId, OrderSide

from naughty.compiler.lifecycle import (
    FrozenRiskSpec,
    LifecycleFSM,
    ScaleOutPhase,
    StopPhase,
)


def _partial_entry() -> LifecycleFSM:
    fsm = LifecycleFSM(symbol="BTC", long_rule=None, short_rule=None, max_hold=None)
    fsm.begin_entry(
        side=OrderSide.BUY,
        entry_order_id=ClientOrderId("entry"),
        ts_event=1,
        deadline_ns=None,
        frozen_risk=FrozenRiskSpec(),
    )
    fsm.on_entry_fill(fill_qty=2, fill_px=10, leaves_qty=2, ts_event=2)
    return fsm


def test_scale_out_waits_until_entry_remainder_is_terminal() -> None:
    fsm = _partial_entry()
    assert not fsm.ctx.can_start_automatic_scale_out
    fsm.on_order_terminated_unfilled(ClientOrderId("entry"), is_position_flat=False)
    assert fsm.ctx.can_start_automatic_scale_out


@pytest.mark.parametrize("filled", [True, False])
def test_rejected_close_preserves_only_completed_trims(filled: bool) -> None:
    fsm = _partial_entry()
    fsm.on_entry_fill(fill_qty=2, fill_px=10, leaves_qty=0, ts_event=3)
    trim = ClientOrderId("trim")
    fsm.begin_scale_out(scale_out_order_id=trim, protected_qty=2)
    fsm.ctx.move_to_breakeven(10)
    if filled:
        fsm.ctx.finish_scale_out(trim, filled=True)
    close = ClientOrderId("close")
    fsm.begin_exit(exit_order_id=close)
    fsm.on_order_terminated_unfilled(trim, is_position_flat=False)
    fsm.on_order_terminated_unfilled(close, is_position_flat=False)
    assert fsm.ctx.scale_out_phase is (ScaleOutPhase.COMPLETE if filled else ScaleOutPhase.READY)
    assert fsm.ctx.stop_phase is StopPhase.BREAKEVEN
