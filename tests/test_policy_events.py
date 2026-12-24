"""Policy callbacks can arrive out of order, including during a synchronous submit."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import polars as pl
import pytest

import naughty as nt
from conftest import HOUR_NS, T0_NS
from naughty.compiler.policy import PolicyStrategy, _PolicyOrder
from naughty.runner.venues import PRESET_VENUES

p = nt.policy
BID = p.Slot.limit_or_market("bid", side="buy", when=p.pos.is_long, price=90.0, qty=1.0)
EXIT = p.Slot.limit_or_market(
    "tp",
    side="sell",
    reduce_only=True,
    when=p.pos.is_long,
    price=105.0,
    qty=p.pos.qty,
)
ADD = p.Action.once("add", side="buy", when=p.pos.is_long, qty=2.0)
SELL = p.Action.once(
    "sell", side="sell", when=p.pos.qty > 1.0, qty=1.0, reduce_only=True, blocks=("bid",)
)


def runtime(monkeypatch: pytest.MonkeyPatch, *slots: Any, cap: float = 10.0) -> PolicyStrategy:
    strategy = (
        nt.Strategy("events")
        .policy(p.order_plan(slots=list(slots)))
        .compile(
            timeframe="1h",
            instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
            risk_limits=nt.RiskLimits(max_gross_leverage=cap),
        )
    )
    assert isinstance(strategy, PolicyStrategy)
    strategy._policy_initialized = True
    strategy._policy_initial_balance = 1000.0
    strategy._policy_qty = 1.0
    strategy._policy_avg_px = 100.0
    strategy._policy_last_bar = (100.0, 100.0, 100.0, 100.0, T0_NS)
    monkeypatch.setattr(PolicyStrategy, "_policy_ensure_initialized", lambda self: True)
    monkeypatch.setattr(PolicyStrategy, "_quantize_qty", lambda self, x: x)
    monkeypatch.setattr(PolicyStrategy, "_quantize_price", lambda self, x: x)
    monkeypatch.setattr(PolicyStrategy, "_current_ohlcv", lambda self: (100.0,) * 5)
    monkeypatch.setattr(PolicyStrategy, "cancel_order", Mock())
    return strategy


def test_marked_leverage(monkeypatch: pytest.MonkeyPatch) -> None:
    s = runtime(monkeypatch, BID, cap=1.0)
    s._policy_qty = 10.0
    s._policy_last_bar = (100.0, 100.0, 80.0, 80.0, T0_NS)
    assert s._policy_wallet_balance() == 1000.0
    assert s._policy_gross_notional(30.0) == 800.0
    for price in (30.0, 80.0):
        assert not s._policy_risk_ok(2.0, price, reduce_only=False)
    assert s._policy_risk_ok(2.0, 80.0, reduce_only=True)


def test_increase_preflight_and_cancel_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    s = runtime(monkeypatch, ADD, EXIT, cap=0.2)
    exit_order = _PolicyOrder("tp", "tp", "limit", "sell", 105.0, 1.0, True)
    s._policy_active["tp"] = exit_order
    submit = Mock(return_value=False)
    limit = Mock()
    monkeypatch.setattr(PolicyStrategy, "_submit_action", submit)
    monkeypatch.setattr(PolicyStrategy, "_submit_limit", limit)
    s.naughty_policy_step(T0_NS, allow_orders=True)
    assert not exit_order.pending_cancel
    s._policy_initial_balance = 2000.0
    s.naughty_policy_step(T0_NS + HOUR_NS, allow_orders=True)
    assert exit_order.pending_cancel
    assert s._policy_deferred == {"add": T0_NS + HOUR_NS}
    submit.assert_not_called()
    s._handle_terminal_nonfill_order("tp", s._policy_iid)
    assert submit.call_args.args[0].slot == "add"
    assert limit.call_args.args[0].slot == "tp"


def test_cancel_cannot_discover_action(monkeypatch: pytest.MonkeyPatch) -> None:
    s = runtime(monkeypatch, SELL, BID)
    submit = Mock()
    monkeypatch.setattr(PolicyStrategy, "_submit_action", submit)
    monkeypatch.setattr(PolicyStrategy, "_submit_limit", Mock())
    s._policy_active["bid"] = _PolicyOrder(
        "bid", "bid", "limit", "buy", 90.0, 1.0, False, pending_cancel=True
    )
    s._handle_policy_fill(
        SimpleNamespace(is_buy=True, last_qty=1.0, last_px=80.0, ts_event=T0_NS + 1)
    )
    s._handle_terminal_nonfill_order("bid", s._policy_iid)
    submit.assert_not_called()


def test_accepted_blocks_latch_until_next_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    s = runtime(monkeypatch, SELL, BID)
    s._policy_qty = 2.0
    s._policy_active["bid"] = _PolicyOrder("bid", "bid", "limit", "buy", 90.0, 1.0, False)
    limit = Mock()
    monkeypatch.setattr(PolicyStrategy, "_submit_action", Mock(return_value=True))
    monkeypatch.setattr(PolicyStrategy, "_submit_limit", limit)
    s.naughty_policy_step(T0_NS, allow_orders=True)
    assert s._policy_last_blocked == {"bid"}
    s._handle_policy_fill(
        SimpleNamespace(is_buy=False, last_qty=1.0, last_px=100.0, ts_event=T0_NS)
    )
    s._handle_terminal_nonfill_order("bid", s._policy_iid)
    limit.assert_not_called()
    clone = runtime(monkeypatch, SELL, BID)
    clone.naughty_policy_load_state(s.naughty_policy_save_state())
    assert clone._policy_last_blocked == {"bid"}
    clone.naughty_policy_step(T0_NS + HOUR_NS, allow_orders=True)
    limit.assert_called_once()


@pytest.mark.parametrize("reduce", [False, True])
def test_rejections_back_off(monkeypatch: pytest.MonkeyPatch, reduce: bool) -> None:
    s = runtime(monkeypatch, EXIT if reduce else BID)
    submit = Mock()
    monkeypatch.setattr(PolicyStrategy, "_policy_run_event_reconcile", submit)
    slot = "tp" if reduce else "bid"
    for delay in (1, 2, 4, 8, 8):
        s._policy_active[slot] = _PolicyOrder(
            slot, slot, "limit", "sell" if reduce else "buy", 105.0 if reduce else 90.0, 1.0, reduce
        )
        s._handle_terminal_nonfill_order(slot, s._policy_iid, is_rejected=True)
        submit.assert_not_called()
        assert s._policy_retry_after[slot] == T0_NS + HOUR_NS * delay


def test_ladder_generation_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    ladder = p.Ladder.create(
        "grid",
        side="buy",
        max_levels=2,
        when=p.pos.is_long,
        price=lambda a, level: a.avg_entry * 0.9,
        qty=lambda a, px, level: a.qty,
    )
    s = runtime(monkeypatch, ladder)
    s._policy_active["old"] = _PolicyOrder("old", "grid[2]", "limit", "buy", 90.0, 1.0, False)
    submit = Mock()
    monkeypatch.setattr(PolicyStrategy, "_submit_limit", submit)
    s.naughty_policy_step(T0_NS, allow_orders=True)
    assert s._policy_active["old"].pending_cancel
    submit.assert_not_called()
    s._handle_terminal_nonfill_order("old", s._policy_iid)
    assert [call.args[0].slot for call in submit.call_args_list] == ["grid[1]", "grid[2]"]


@pytest.mark.parametrize("low_first", [False, True])
def test_intrabar_flatten_race(monkeypatch: pytest.MonkeyPatch, low_first: bool) -> None:
    entry = p.Action.once("entry", side="buy", when=p.pos.is_flat, qty=1.0)
    strat = nt.Strategy("race").policy(p.order_plan(slots=[entry, EXIT, BID]))
    fills = []
    original = PolicyStrategy._handle_policy_fill

    def record(self: PolicyStrategy, event: Any) -> None:
        fills.append((event.is_buy, event.last_px.as_double(), self))
        original(self, event)

    monkeypatch.setattr(PolicyStrategy, "_handle_policy_fill", record)
    bars = pl.DataFrame(
        {
            "ts_event": [T0_NS + HOUR_NS * i for i in range(1, 6)],
            "open": [100.0, 100.0, 92.0 if low_first else 100.0, 95.0, 95.0],
            "high": [100.0, 100.0, 106.0, 95.0, 95.0],
            "low": [100.0, 100.0, 85.0, 95.0, 95.0],
            "close": [100.0, 100.0, 95.0, 95.0, 95.0],
            "volume": [1000.0] * 5,
        }
    )
    venue = replace(PRESET_VENUES["HYPERLIQUID_PERP"], bar_adaptive_high_low_ordering=low_first)
    nt.run(strat, data={"BTC": bars}, symbol="BTC", timeframe="1h", venue=venue, capital=100000.0)
    assert fills[1][:2] == ((True, 90.0) if low_first else (False, 105.0))
    if low_first:
        assert not fills[-1][2].is_halted
    else:
        assert fills[2][:2] == (True, 90.0)
        assert [buy for buy, _, _ in fills] == [True, False, True, False]
        assert fills[-1][2].is_halted
        assert fills[-1][2]._policy_qty == 0.0


def test_revalidate_only_deferred_action(monkeypatch: pytest.MonkeyPatch) -> None:
    add = p.Action.once("add", side="buy", when=p.pos.qty < 2.0, qty=1.0)
    s = runtime(monkeypatch, add, EXIT, SELL, BID)
    submit = Mock()
    monkeypatch.setattr(PolicyStrategy, "_submit_action", submit)
    monkeypatch.setattr(PolicyStrategy, "_submit_limit", Mock())
    s._policy_active["tp"] = _PolicyOrder("tp", "tp", "limit", "sell", 105.0, 1.0, True)
    s.naughty_policy_step(T0_NS, allow_orders=True)
    assert s._policy_deferred == {"add": T0_NS}
    s._handle_policy_fill(
        SimpleNamespace(is_buy=True, last_qty=1.0, last_px=80.0, ts_event=T0_NS + 1)
    )
    s._handle_terminal_nonfill_order("tp", s._policy_iid)
    submit.assert_not_called()
    assert not s._policy_deferred


@pytest.mark.parametrize("with_add", [False, True])
def test_failed_reduction_restores_exit_without_increasing(
    monkeypatch: pytest.MonkeyPatch, with_add: bool
) -> None:
    close = p.Action.once(
        "close", side="sell", reduce_only=True, when=p.pos.is_long, qty=p.pos.qty, blocks=("tp",)
    )
    s = runtime(monkeypatch, close, EXIT, BID, *([ADD] if with_add else []))
    submit = Mock(return_value=False)
    limit = Mock()
    monkeypatch.setattr(PolicyStrategy, "_submit_action", submit)
    monkeypatch.setattr(PolicyStrategy, "_submit_limit", limit)
    s.naughty_policy_step(T0_NS, allow_orders=True)
    assert [call.args[0].slot for call in submit.call_args_list] == ["close"]
    assert [call.args[0].slot for call in limit.call_args_list] == ["tp"]
