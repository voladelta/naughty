import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
lazy from pathlib import Path

import pytest

from conftest import start_ledger_session, upsert_open_position
from naughty.live.ledger import LiveLedger, LiveLedgerReader, SessionMetaRecord


def test_report_uses_one_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger, LiveLedgerReader(ledger.path) as reader:
        start_ledger_session(ledger, "demo", 100, 1)
        ledger.record_equity_snapshot(ts_event=2, equity=100)
        read_meta = reader.meta

        def concurrent_write() -> SessionMetaRecord | None:
            meta = read_meta()
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(ledger.record_equity_snapshot, ts_event=3, equity=120).result()
            return meta

        monkeypatch.setattr(reader, "meta", concurrent_write)
        assert reader.query_report().summary.equity == 100
        assert reader.query_report().summary.equity == 120


def test_failed_metadata_update_rolls_back_before_next_commit(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        start_ledger_session(ledger, "demo", 100, 1)
        with closing(sqlite3.connect(ledger.path)) as conn:
            conn.execute("""
                CREATE TRIGGER reject_update BEFORE UPDATE ON session_meta
                WHEN NEW.updated_at_ns = 2 BEGIN SELECT RAISE(ABORT, 'failed'); END
            """)
        with pytest.raises(sqlite3.IntegrityError):
            ledger.record_equity_snapshot(ts_event=2, equity=120)
        with pytest.raises(sqlite3.IntegrityError):
            ledger.record_capital_flow(ts_event=2, amount=20)
        ledger.record_equity_snapshot(ts_event=3, equity=100)

    with LiveLedgerReader(ledger.path) as reader:
        assert reader.capital_flows() == ()
        assert [row.ts_event for row in reader.equity_snapshots()] == [3]


def test_empty_compaction_releases_writer_lock(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        assert ledger.compact_equity_snapshots(now_ns=100, max_age_ns=50) == 0
        conn = sqlite3.connect(ledger.path, timeout=0)
        try:
            conn.execute("BEGIN IMMEDIATE")
        finally:
            conn.close()


def test_failed_mark_batch_does_not_commit_first_position(tmp_path: Path) -> None:
    with LiveLedger.for_state_dir(tmp_path) as ledger:
        for symbol in ("BTC", "ETH"):
            upsert_open_position(ledger, symbol, symbol, 1, 100, 0, 0, 1, 1)
        with closing(sqlite3.connect(ledger.path)) as conn:
            conn.execute("""
                CREATE TRIGGER reject_second BEFORE UPDATE ON positions
                WHEN EXISTS (SELECT 1 FROM positions WHERE ts_updated = 2)
                BEGIN SELECT RAISE(ABORT, 'second mark failed'); END
            """)
        with pytest.raises(sqlite3.IntegrityError, match="second mark failed"):
            ledger.update_mark_prices({"BTC": 110, "ETH": 120}, ts_updated=2)
        ledger.record_equity_snapshot(ts_event=3, equity=100)
        with LiveLedgerReader(ledger.path) as reader:
            assert [row.mark_px for row in reader.positions()] == [100, 100]
