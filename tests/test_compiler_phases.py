"""Transition boundaries that don't require an exchange simulator."""

import json

import pytest
from nautilus_trader.indicators import BollingerBands, MovingAverageType
from nautilus_trader.model import ClientOrderId, OrderSide

import naughty as nt
from naughty.compiler._primitives import _FlatGuardedBollingerBands
from naughty.compiler.lifecycle import (
    FrozenRiskSpec,
    LifecycleContext,
    LifecycleFSM,
    ScaleOutPhase,
    StopPhase,
)
from naughty.compiler.persistence import CheckpointCompatibilityError
from naughty.compiler.precompute import PrecomputedTapeState, PrecomputePhase
from naughty.compiler.rebalancer import RebalancerFSM, RebalanceStage
from naughty.strategy import StopCooldown


def test_scheduled_replay_cannot_skip_a_partial_timestamp_or_reactivate_after_fallback() -> None:
    tape = PrecomputedTapeState(
        active=True, fast_barrier_ready=True, all_ts=[10, 20], expected_counts=[2, 1]
    )
    tape.begin_timestamp(10)
    with pytest.raises(RuntimeError, match="collecting"):
        tape.begin_timestamp(20)
    with pytest.raises(RuntimeError, match="No scheduled collection"):
        tape.collect_bar(20)
    assert (tape.cur_ts, tape.cur_count, tape.flush_cursor) == (10, 1, 1)
    tape.reset_cursors()
    tape.begin_timestamp(10)
    assert tape.collect_bar(10)
    with pytest.raises(RuntimeError, match="already complete"):
        tape.collect_bar(10)
    tape.finish_timestamp()
    tape.begin_timestamp(30)
    assert tape.active and not tape.fast_barrier_ready
    tape.reset_cursors()
    assert tape.phase is PrecomputePhase.STANDARD
    tape.disable()
    tape.use_standard_barrier()
    assert not tape.active
    with pytest.raises(RuntimeError, match="disabled"):
        tape.begin_timestamp(10)


def test_flat_window_ema_disqualification_lasts_until_reset() -> None:
    ema = _FlatGuardedBollingerBands(
        BollingerBands(3, 2.0, MovingAverageType.Exponential), 3, _pure_const_only=True
    )
    sma = _FlatGuardedBollingerBands(BollingerBands(3, 2.0, MovingAverageType.Simple), 3)
    for bands in (ema, sma):
        for value in (1.0, 2.0, 2.0, 2.0):
            bands.update_raw(value)
        assert bands.initialized
    assert sma.extract_with_width() == (2.0, 2.0, 2.0, 0.0)
    assert ema.extract_with_width()[1] != 2.0
    ema.reset()
    assert not ema.initialized
    for _ in range(3):
        ema.update_raw(2.0)
    assert ema.extract_with_width() == (2.0, 2.0, 2.0, 0.0)


def test_partial_fill_does_not_redefer_stop_and_trim_survives_checkpoint() -> None:
    fsm = LifecycleFSM(symbol="BTC", long_rule=None, short_rule=None, max_hold=None)
    fsm.begin_entry(
        side=OrderSide.BUY,
        entry_order_id=ClientOrderId("entry"),
        ts_event=1,
        deadline_ns=None,
        frozen_risk=FrozenRiskSpec(),
    )
    with pytest.raises(RuntimeError, match="OCO sibling"):
        fsm.promote_oco_entry()
    fsm.on_entry_fill(fill_qty=1, fill_px=10, leaves_qty=1, ts_event=2, sl_arm_on_close=True)
    assert fsm.ctx.stop_phase is StopPhase.DEFERRED
    with pytest.raises(RuntimeError, match="breakeven"):
        fsm.ctx.move_to_breakeven(10)
    fsm.ctx.arm_deferred_stop()
    fsm.on_entry_fill(fill_qty=1, fill_px=10, leaves_qty=0, ts_event=3, sl_arm_on_close=True)
    assert fsm.ctx.stop_phase is StopPhase.DEFAULT
    with pytest.raises(RuntimeError, match="working entry"):
        fsm.on_entry_fill(fill_qty=1, fill_px=10, leaves_qty=0, ts_event=4)
    assert fsm.ctx.filled_qty == 2

    trim = ClientOrderId("trim")
    fsm.begin_scale_out(scale_out_order_id=trim, protected_qty=1)
    fsm.ctx.move_to_breakeven(10)
    fsm.ctx.protection_rearm_attempts = 2
    payload = fsm.ctx.to_dict()
    assert payload["scale_out_done"] is True and payload["be_moved"] is True
    fsm.ctx = LifecycleContext.from_dict(payload)
    assert fsm.ctx.protection_rearm_attempts == 2
    assert fsm.ctx.to_dict() == payload
    assert fsm.ctx.scale_out_phase is ScaleOutPhase.PENDING
    with pytest.raises(RuntimeError, match="untracked"):
        fsm.ctx.finish_scale_out(ClientOrderId("stale"), filled=True)
    fsm.on_order_terminated_unfilled(trim, is_position_flat=False)
    assert fsm.ctx.scale_out_phase is ScaleOutPhase.READY
    assert fsm.ctx.stop_phase is StopPhase.BREAKEVEN
    retry = ClientOrderId("retry")
    fsm.begin_scale_out(scale_out_order_id=retry, protected_qty=1)
    fsm.ctx.finish_scale_out(retry, filled=True)
    assert fsm.ctx.scale_out_phase is ScaleOutPhase.COMPLETE


def test_increases_wait_for_reductions_and_consume_targets_once() -> None:
    fsm = RebalancerFSM(num_legs=1, cooldown_policy=StopCooldown.NEXT_REBALANCE)
    cid = ClientOrderId("reduce")
    fsm.start_phase1(ts_event=1, p1_ids={cid}, p2_targets=[(0, -0.5)], alert_name=None)
    assert fsm.ctx.stage is RebalanceStage.WAITING
    with pytest.raises(RuntimeError, match="Cannot begin increases"):
        fsm.take_phase2_targets()
    with pytest.raises(RuntimeError, match="idle"):
        fsm.start_phase2_direct(ts_event=2, p2_targets=[(0, 1.0)])
    assert fsm.on_order_terminal(cid)
    assert not fsm.on_order_terminal(cid)
    assert fsm.take_phase2_targets() == [(0, -0.5)]
    with pytest.raises(RuntimeError, match="Cannot begin increases"):
        fsm.take_phase2_targets()
    fsm.finish_phase2()
    assert fsm.ctx.stage is RebalanceStage.IDLE


def test_compiler_requires_current_complete_checkpoint_before_restore() -> None:
    strategy = nt.Strategy("strict").long(enter=nt.close > 1).size(pct_equity=0.2)
    compiled = strategy.compile(instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, timeframe="1h")
    blob = compiled.on_save()["naughty_state"]
    original = json.loads(blob)
    with pytest.raises(CheckpointCompatibilityError):
        compiled.on_load({"unknown": blob})
    for field in (
        "timeframe",
        "timeframes",
        "plan_hash",
        "all_symbols",
        "tradable_symbols",
        "hold_latches",
        "lifecycles",
        "rebalancer",
        "valuation",
        "diagnostics",
    ):
        data = dict(original)
        del data[field]
        with pytest.raises(CheckpointCompatibilityError, match=field):
            compiled.on_load({"naughty_state": json.dumps(data).encode()})
    for field in ("protected_qty", "protection_rearm_attempts"):
        data = json.loads(blob)
        del data["lifecycles"]["BTC"][field]
        with pytest.raises(CheckpointCompatibilityError, match=field):
            compiled.on_load({"naughty_state": json.dumps(data).encode()})
    assert compiled.on_save()["naughty_state"] == blob
