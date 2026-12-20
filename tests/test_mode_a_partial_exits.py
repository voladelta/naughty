"""Mode A exit races using the offline exchange."""

from decimal import Decimal

import pytest

from test_stateful_oms import (
    LifecycleState,
    OrderSide,
    Strategy,
    _build_sim_strategy,
    check_mode_a_lifecycle_invariant,
    close,
    make_linear_perp,
)


def _open_long():
    btc = make_linear_perp("BTCUSDT")
    spec = (
        Strategy("exit_races")
        .long(enter=close > 100.0)
        .size(qty=10.0)
        .stop_loss(pct=0.1)
        .take_profit(pct=0.2)
    )
    ex, strat = _build_sim_strategy(spec, {"BTCUSDT": btc})
    ex.push_bar(strat, 1, [(btc, 105.0)])
    assert ex.deliver_fill(strat, ex.open_cids()[0])
    return ex, strat, btc


@pytest.mark.parametrize("slot", ["sl_order_id", "tp_order_id"])
def test_partial_protection_cancel_rearms_only_remainder(slot):
    ex, strat, btc = _open_long()
    ctx = strat.lifecycle_fsms[0].ctx
    cid = getattr(ctx, slot)
    assert ex.deliver_fill(strat, cid, fraction=0.4)
    ex.deliver_terminal_nonfill(strat, cid, kind="cancel")
    assert ex.net_pos[btc.id] == 6
    replacement = getattr(ctx, slot)
    assert replacement is not None and replacement != cid
    assert ex.orders[replacement].quantity == 6
    assert ctx.filled_qty == ctx.protected_qty == 6
    check_mode_a_lifecycle_invariant(ctx, symbol="BTCUSDT")


@pytest.mark.parametrize("reverse", [None, OrderSide.SELL])
def test_repeat_close_during_partial_exit_preserves_original_order(reverse):
    ex, strat, btc = _open_long()
    ctx = strat.lifecycle_fsms[0].ctx
    oms = strat._mode_a
    oms.close_position(0, reverse_to=reverse, precomp=strat._precomp, is_live=False)
    cid = ctx.exit_order_id
    assert cid is not None and ex.deliver_fill(strat, cid, fraction=0.4)
    mark = len(ex.submitted_log)
    oms.close_position(0, reverse_to=None, precomp=strat._precomp, is_live=False)
    assert len(ex.submitted_log) == mark
    assert ctx.exit_order_id == cid
    assert ctx.pending_reverse_side == reverse
    ex.deliver_terminal_nonfill(strat, cid, kind="cancel")
    assert ctx.state is LifecycleState.OPEN_PROTECTED
    assert ctx.filled_qty == ctx.protected_qty == ex.net_pos[btc.id] == 6
    check_mode_a_lifecycle_invariant(ctx, symbol="BTCUSDT")


def test_below_lot_close_keeps_resting_protection() -> None:
    ex, strat, btc = _open_long()
    ctx = strat.lifecycle_fsms[0].ctx
    ex.net_pos[btc.id] = Decimal("0.0001")
    strat._mode_a.close_position(0, reverse_to=None, precomp=strat._precomp, is_live=False)
    assert ctx.state is LifecycleState.OPEN_PROTECTED
    assert ctx.exit_order_id is None
    for cid in (ctx.sl_order_id, ctx.tp_order_id):
        assert cid is not None and not ex.orders[cid].pending_cancel
    check_mode_a_lifecycle_invariant(ctx, symbol="BTCUSDT")
