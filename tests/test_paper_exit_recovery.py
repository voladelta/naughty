"""Restart after the execution cache persisted an exit ahead of SQLite."""

from types import SimpleNamespace
from typing import Any, cast
lazy from pathlib import Path

import pytest
from nautilus_trader.core import UUID4
from nautilus_trader.model import (
    AccountId,
    ClientOrderId,
    LiquiditySide,
    Money,
    OrderFilled,
    OrderSide,
    OrderType,
    Position,
    PositionId,
    StrategyId,
    TradeId,
    TraderId,
    VenueOrderId,
)

from conftest import T0_NS, make_hl_instrument, start_ledger_session, upsert_open_position
from naughty.live import LiveLedger, LiveLedgerObserver
from naughty.live.sinks import EventSeverity, LiveEvent


@pytest.mark.parametrize("stale_cash", [False, True])
def test_paper_exit_recovery(
    tmp_path: Path, stale_cash: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst = make_hl_instrument()
    strategy_id = StrategyId("demo-001")
    account_id = AccountId("HYPERLIQUID-001")
    currency = inst.quote_currency

    def fill(index: int, side: OrderSide, price: float) -> OrderFilled:
        ts = T0_NS + index
        return OrderFilled(
            TraderId("NAUGHTY-PAPER"),
            strategy_id,
            inst.id,
            ClientOrderId(f"C-{index}"),
            VenueOrderId(f"V-{index}"),
            account_id,
            TradeId(f"T-{index}"),
            side,
            OrderType.MARKET,
            inst.make_qty(1.0),
            inst.make_price(price),
            currency,
            LiquiditySide.TAKER,
            UUID4(),
            ts,
            ts,
            False,
            PositionId("P"),
            Money(1, currency),
        )

    entry = fill(0, OrderSide.BUY, 50000)
    exit_fill = fill(1, OrderSide.SELL, 50100)
    position = Position(inst, entry)
    position.apply(exit_fill)
    cash = {"USDC": 50098.0}
    account = SimpleNamespace(id=account_id, balances_total=lambda: cash)
    store = {"naughty:paper_session": f"NAUGHTY-PAPER:{T0_NS}".encode()}
    cache = SimpleNamespace(
        account_for_venue=lambda venue: account,
        positions_open=list,
        orders_open=list,
        position=lambda pid: position if pid == position.id else None,
        instrument=lambda iid: inst,
        get=store.get,
    )
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        start_ledger_session(ledger, "demo", 50000, started_at_ns=T0_NS)
        ledger.record_event(LiveEvent(T0_NS, EventSeverity.INFO, "paper_cache_bound"))
        observer = LiveLedgerObserver(ledger, symbol_by_inst_id={inst.id: "BTC"})
        observer.on_order_filled(
            entry,
            strategy=cast(
                "Any", SimpleNamespace(cache=cache, naughty_pop_order_tca=lambda cid: {})
            ),
        )
        upsert_open_position(ledger, "P", "BTC", 1, 50000, -1, 1, T0_NS, T0_NS)

    with LiveLedger.for_state_dir(tmp_path) as ledger:

        def verify() -> None:
            balance = ledger.paper_starting_balance(
                mode="paper",
                capital=50000,
                quote_currency="USDC",
                funding_ledger=None,
                cache_trader_id="NAUGHTY-PAPER",
            )
            ledger.validate_paper_cache(
                cache, strategy_id=strategy_id, instruments={inst.id: "BTC"}, expected_cash=balance
            )

        with monkeypatch.context() as patch:
            patch.setitem(store, "naughty:paper_session", b"other")
            with pytest.raises(RuntimeError, match="different ledger"):
                verify()
        other = Position(inst, fill(0, OrderSide.BUY, 50000))
        other.apply(exit_fill)
        with monkeypatch.context() as patch:
            patch.setattr(cache, "position", lambda pid: other)
            with pytest.raises(RuntimeError, match="fill history"):
                verify()
        cash["USDC"] = 50097
        with pytest.raises(RuntimeError, match="cash"):
            verify()
        assert ledger.current_pnl_totals() == (-1, 0, 0, 1)
        cash["USDC"] = 50098
        with monkeypatch.context() as patch:

            def interrupt(**kwargs: Any) -> None:
                raise RuntimeError("interrupted before close")

            patch.setattr(ledger, "close_position", interrupt)
            with pytest.raises(RuntimeError, match="interrupted"):
                verify()
        with ledger.open_readonly(tmp_path) as reader:
            assert len(reader.fills()) == len(reader.positions()) == 1
            assert not reader.trades()
        if stale_cash:
            cash["USDC"] = 49999
            with pytest.raises(RuntimeError, match="restart"):
                verify()
        cash["USDC"] = 50098
        verify()
        verify()
        with ledger.open_readonly(tmp_path) as reader:
            assert not reader.positions()
            assert [f.event_id for f in reader.fills()] == [
                str(entry.event_id),
                str(exit_fill.event_id),
            ]
            assert sum(e.event == "paper_exit_recovered" for e in reader.events()) == 1
            (trade,) = reader.trades()
            assert (trade.net_pnl, trade.commission, trade.gross_pnl) == (98, 2, 100)
