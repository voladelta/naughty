import pytest

from conftest import HOUR_NS
from naughty.funding import FundingLedgerFSM


def _settle(ledger, symbol, *, hour=1, qty=3.0):
    return ledger.settle(
        ts_event=hour * HOUR_NS,
        symbol=symbol,
        rate=0.001,
        mark_price=1000.0,
        current_qty={symbol: qty},
    )


@pytest.mark.parametrize("order", [("BTC", "ETH"), ("ETH", "BTC")])
def test_rotation_funding_is_independent_of_delivery_order_across_restart(order):
    ledger = FundingLedgerFSM()
    ledger.record_rebalance_cutoff(HOUR_NS, {"BTC": 2.0})
    for symbol in order:
        ledger = FundingLedgerFSM.from_json(ledger.to_json())
        _settle(ledger, symbol, qty=0.0 if symbol == "BTC" else 3.0)
    assert ledger.cumulative_funding == -2.0
    assert ledger.settlement_seq == 1
    assert not ledger.pending_snapshots


@pytest.mark.parametrize("replay", [{}, {"BTC": -3.0}])
def test_replayed_cutoff_cannot_replace_pre_flip_exposure(replay):
    ledger = FundingLedgerFSM()
    ledger.record_rebalance_cutoff(HOUR_NS, {"BTC": 2.0})
    ledger.record_rebalance_cutoff(HOUR_NS, replay)
    record = _settle(ledger, "BTC", qty=-3.0)
    assert record is not None and record.cashflow == -2.0


def test_later_completed_cutoff_cannot_hide_earlier_outstanding_debit():
    ledger = FundingLedgerFSM()
    ledger.record_rebalance_cutoff(HOUR_NS, {"BTC": 2.0})
    ledger.record_rebalance_cutoff(2 * HOUR_NS, {"ETH": -1.0})
    _settle(ledger, "ETH", hour=2)
    assert _settle(ledger, "SOL", hour=2) is None
    _settle(ledger, "BTC")
    assert ledger.cumulative_funding == -1.0
    assert not ledger.pending_snapshots


def test_later_snapshot_does_not_reopen_closed_rotation():
    ledger = FundingLedgerFSM()
    ledger.record_rebalance_cutoff(HOUR_NS, {"BTC": 2.0})
    ledger.record_rebalance_cutoff(2 * HOUR_NS, {"ETH": 3.0})
    _settle(ledger, "BTC")
    before = ledger.state
    assert _settle(ledger, "ETH") is None
    assert ledger.state == before
    _settle(ledger, "ETH", hour=2)
    assert ledger.cumulative_funding == -5.0


@pytest.mark.parametrize("historical_hour", [1, 2])
def test_startup_watermark_is_inclusive_even_with_a_later_snapshot(historical_hour):
    ledger = FundingLedgerFSM(initial_watermark_ns=2 * HOUR_NS)
    ledger.record_rebalance_cutoff(3 * HOUR_NS, {"BTC": 2.0})
    before = ledger.state
    assert _settle(ledger, "BTC", hour=historical_hour) is None
    assert ledger.state == before
    record = _settle(ledger, "BTC", hour=3)
    assert record is not None and record.attributed_via_snapshot
    assert record.cashflow == -2.0
