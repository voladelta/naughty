from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
from nautilus_trader.trading import Strategy as NautilusStrategy

from naughty.runner.results import (
    _compute_trade_streaks,
    _extract_trades_columns,
    _reconstruct_fallback_equity,
)
from naughty.runner.session import _ReusableBacktestSession


def _position(order, opened, closed, pnl):
    return SimpleNamespace(
        id=order,
        opening_order_id=order,
        instrument_id="BTC.SIM",
        ts_opened=opened,
        ts_closed=closed,
        ts_last=closed,
        is_closed=True,
        duration_ns=closed - opened,
        realized_pnl=SimpleNamespace(as_double=lambda: pnl),
        commissions=list,
        entry=SimpleNamespace(name="BUY"),
        peak_qty=SimpleNamespace(as_double=lambda: 1),
        avg_px_open=100,
        avg_px_close=100 + pnl,
    )


def test_simultaneous_entries_preserve_both_orders_but_count_snapshot_once():
    first = _position("A", 1, 2, 10)
    snapshot = _position("A", 1, 2, 10)
    snapshot.id = "A-snapshot"
    positions = [snapshot, first, _position("B", 1, 3, -4)]
    points = _reconstruct_fallback_equity(
        merged_ts=np.arange(1, 5),
        initial_capital=100,
        final_equity=106,
        positions=positions,
    )
    assert points == [(1, 100), (2, 110), (3, 106), (4, 106)]
    assert _extract_trades_columns(positions)[1] == [10, -4]


def test_overlapping_positions_streak_uses_realization_order():
    trades, pnl, durations = _extract_trades_columns(
        [
            _position("A", 1, 6, 10),
            _position("B", 2, 4, -4),
            _position("C", 3, 5, 2),
        ]
    )
    assert trades["ts_opened"] == [1, 2, 3]
    assert _compute_trade_streaks(pnl) == (2, 1)
    assert durations == [2, 2, 5]


def test_tick_exit_after_last_bar_does_not_rewrite_prior_equity():
    session = Mock(
        spec=_ReusableBacktestSession,
        _base_ts_union=[np.array([1, 2])],
        _init_cap=100,
        _collect_snapshot_equity=lambda **kwargs: None,
    )
    _, points, *_ = _ReusableBacktestSession._extract_strategy_telemetry(
        session,
        NautilusStrategy(),
        final_equity=110,
        positions=[_position("A", 1, 3, 10)],
    )
    assert points == [(1, 100), (2, 100), (3, 110)]


def test_compiled_equity_preserves_mark_before_tick_exit():
    strategy = SimpleNamespace(
        naughty_ingest_aux_series=lambda *_: None,
        naughty_precompute_backtest_tape=lambda *_: True,
        naughty_equity_arrays=lambda: (np.array([1, 2]), np.array([100.0, 103.0])),
        naughty_watched_columns=dict,
        naughty_diagnostics=dict,
    )
    arrays, *_ = _ReusableBacktestSession._extract_strategy_telemetry(
        Mock(spec=_ReusableBacktestSession),
        cast("NautilusStrategy", strategy),
        final_equity=110,
        positions=[_position("A", 1, 3, 10)],
    )
    assert arrays is not None
    assert arrays[0].tolist() == [1, 2, 3]
    assert arrays[1].tolist() == [100, 103, 110]
