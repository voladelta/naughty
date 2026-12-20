from unittest.mock import Mock
lazy from pathlib import Path

from conftest import make_fill_kwargs, upsert_open_position
from naughty.live.ledger import LiveLedger, LiveLedgerObserver


def _close(ledger: LiveLedger, opened: int) -> None:
    ledger.close_position(
        position_id="P",
        instrument_id="BTC-USD-PERP.HYPERLIQUID",
        symbol="BTC",
        side="LONG",
        qty=1,
        avg_px_open=100,
        avg_px_close=110,
        realized_pnl=9,
        ts_opened=opened,
        ts_closed=opened + 1,
    )


def test_delayed_close_preserves_reused_position_and_its_commission(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 1, 100, -1, 1, 20, 20)
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        _close(ledger, 10)
        assert ledger.current_pnl_totals() == (8, 0, 0, 1)
        _close(ledger, 20)
    with LiveLedger.open_readonly(tmp_path) as reader:
        assert [trade.commission for trade in reader.trades(newest_first=False)] == [0, 1]


def test_delayed_open_cannot_replace_newer_position(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 1, 100, -1, 1, 20, 20)
        upsert_open_position(ledger, "P", "BTC", 2, 110, -2, 2, 10, 10)
        assert ledger.current_pnl_totals() == (-1, 0, 0, 1)
        _close(ledger, 20)
    with LiveLedger.open_readonly(tmp_path) as reader:
        assert reader.trades()[0].commission == 1


def test_position_observer_ignores_fees_from_reused_cache_entry(tmp_path: Path) -> None:
    strategy = Mock(spec=["cache"])
    position = strategy.cache.position.return_value
    position.ts_opened = 20
    position.commissions.return_value = [3.0]
    event = Mock(
        instrument_id="BTC-USD-PERP.HYPERLIQUID",
        position_id="P",
        ts_opened=10,
        ts_closed=11,
        duration=1,
        entry="BUY",
        peak_quantity=1,
        last_qty=1,
        avg_px_open=100,
        avg_px_close=110,
        last_px=110,
        realized_pnl=9,
    )
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 1, 100, -1, 1, 10, 10)
        observer = LiveLedgerObserver(ledger, symbol_by_inst_id={})
        observer.on_position_closed(event, strategy=strategy)
    with LiveLedger.open_readonly(tmp_path) as reader:
        assert reader.trades()[0].commission == 1


def test_replay_cannot_roll_back_position_or_mark_after_restart(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 2, 100, -2, 2, 10, 12)
        assert ledger.update_mark_prices({"BTC": 125}, ts_updated=20) == 1
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 1, 90, -1, 1, 10, 11)
        assert ledger.current_pnl_totals() == (-2, 50, 0, 1)
        assert ledger.update_mark_prices({"BTC": 99}, ts_updated=19) == 0
        # A fill can be newer than the position but older than the mark.
        upsert_open_position(ledger, "P", "BTC", 3, 110, -3, 3, 10, 15)
        assert ledger.current_pnl_totals() == (-3, 45, 0, 1)
    with LiveLedger.open_readonly(tmp_path) as reader:
        position = reader.positions()[0]
        assert (position.ts_updated, position.mark_px, position.commission) == (20, 125, 3)


def test_delayed_close_recovers_fees_from_its_own_fills(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 1, 100, -2, 2, 10, 10)
        upsert_open_position(ledger, "P", "BTC", 1, 100, -1, 1, 20, 20)
        fill = make_fill_kwargs(1, "BTC", 1, 110, 3, 11, position_id="P")
        fill["side"] = "SELL"
        assert ledger.record_fill(**fill)
        _close(ledger, 10)
        _close(ledger, 20)
    with LiveLedger.open_readonly(tmp_path) as reader:
        assert [trade.commission for trade in reader.trades(newest_first=False)] == [5, 1]


def test_restart_between_fill_and_close_preserves_commission(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 1, 100, -2, 2, 10, 10)
        fill = make_fill_kwargs(1, "BTC", 1, 110, 3, 11, position_id="P")
        fill["side"] = "SELL"
        assert ledger.record_fill(**fill)
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        assert not ledger.record_fill(**fill)
        _close(ledger, 10)
    with LiveLedger.open_readonly(tmp_path) as reader:
        assert reader.trades()[0].commission == 5


def test_close_and_reopen_at_same_time_conserve_fees(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        assert ledger.record_fill(**make_fill_kwargs(1, "BTC", 1, 100, 1, 10, position_id="P"))
        assert ledger.record_fill(**make_fill_kwargs(2, "BTC", 1, 110, 2, 11, position_id="P"))
        _close(ledger, 10)
        assert ledger.record_fill(**make_fill_kwargs(3, "BTC", 1, 100, 3, 11, position_id="P"))
        _close(ledger, 11)
    with LiveLedger.open_readonly(tmp_path) as reader:
        assert [trade.commission for trade in reader.trades(newest_first=False)] == [3, 3]
        assert sum(t.commission for t in reader.trades()) == sum(
            f.commission for f in reader.fills()
        )


def test_flat_ledger_rejects_open_older_than_last_round_trip(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        _close(ledger, 20)
        upsert_open_position(ledger, "P", "BTC", 1, 100, -2, 2, 10, 10)
        assert ledger.current_pnl_totals() == (9, 0, 0, 0)


def test_commission_survives_repeated_writer_restarts(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        upsert_open_position(ledger, "P", "BTC", 1, 100, -2, 2, 10, 10)
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        assert ledger.record_fill(**make_fill_kwargs(1, "BTC", 1, 110, 1, 11, position_id="P"))
    for _ in range(2):
        with LiveLedger.for_state_dir(tmp_path) as ledger:
            _close(ledger, 10)
    with LiveLedger.open_readonly(tmp_path) as reader:
        assert [trade.commission for trade in reader.trades()] == [3]
