lazy from pathlib import Path

import pytest

from conftest import make_fill_kwargs, upsert_open_position
from naughty.live.ledger import LiveLedger


def _close(ledger: LiveLedger, opened: int, entry: float, fees: float) -> None:
    ledger.close_position(
        position_id="P",
        instrument_id="BTC-USD-PERP.HYPERLIQUID",
        symbol="BTC",
        side="LONG",
        qty=1,
        avg_px_open=entry,
        avg_px_close=entry + 100,
        realized_pnl=100 - fees,
        ts_opened=opened,
        ts_closed=opened + 1,
    )


def _fill(ledger: LiveLedger, ts: int, price: float, fee: float, side: str) -> None:
    fill = make_fill_kwargs(ts, "BTC", 1, price, fee, ts, position_id="P")
    fill["side"] = side
    assert ledger.record_fill(**fill)


@pytest.mark.parametrize("replay", ["close", "open", "flat_open"])
def test_restart_replayed_position_events_preserve_accounting(tmp_path: Path, replay: str) -> None:
    flat = replay == "flat_open"
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        _fill(ledger, 10, 50000, 1, "BUY")
        upsert_open_position(ledger, "P", "BTC", 1, 50000, -1, 1, 10, 10)
        _fill(ledger, 11, 50100, 1, "SELL")
        _close(ledger, 10, 50000, 2)
        if not flat:
            _fill(ledger, 20, 51000, 3, "BUY")
            upsert_open_position(ledger, "P", "BTC", 1, 51000, -3, 3, 20, 20)

    with LiveLedger.for_state_dir(tmp_path) as ledger:
        if replay == "close":
            _close(ledger, 10, 50000, 2)
        else:
            upsert_open_position(ledger, "P", "BTC", 1, 50000, -1, 1, 10, 10)
        assert ledger.current_pnl_totals() == ((98, 0, 0, 0) if flat else (95, 0, 0, 1))
        assert ledger.paper_starting_balance(
            mode="paper",
            capital=100000,
            quote_currency="USDC",
            funding_ledger=None,
            cache_trader_id=None if flat else "PAPER",
        ) == (100098 if flat else 100095)
        if not flat:
            _fill(ledger, 21, 51100, 3, "SELL")
            _close(ledger, 20, 51000, 6)

    with LiveLedger.open_readonly(tmp_path) as reader:
        trades = reader.trades(newest_first=False)
        assert [t.commission for t in trades] == ([2] if flat else [2, 6])
        assert all(t.gross_pnl == 100 for t in trades)
