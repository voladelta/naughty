import math

import numpy as np
import polars as pl
import pytest

from naughty.adapters.base import AdapterDataBundle
from naughty.expr import InvalidExprError
from naughty.runner.data import (
    BarArraySeries,
    CompilationError,
    InstrumentId,
    _complete_timeframes,
    _extract_timestamps_ns,
    _prepare_dataset,
    _validate_or_normalize_bar_series,
    resample_closed_bars,
)
from naughty.runner.results import (
    ReturnLedger,
    _compute_return_metrics,
    _summarize_drawdown_episodes,
)
from naughty.runner.tearsheet import _compute_benchmark_stats, detect_drawdown_episodes
from naughty.runner.venues import resolve_venue_spec


@pytest.mark.parametrize(("end", "expected"), [(101.0, math.expm1(700.0)), (0.0, -1.0)])
def test_short_backtest_and_benchmark_cagr(end, expected):
    minute = 60_000_000_000
    ts = np.array([minute, 2 * minute])
    equity = np.array([100.0, end])
    metrics = _compute_return_metrics(
        ts, equity, initial_capital=100.0, final_equity=end, tf_ns=minute
    )
    assert metrics[3] == pytest.approx(expected)
    stats = _compute_benchmark_stats(
        ts, equity, equity, initial_capital=100.0, tf_ns=minute, ppy=525960.0
    )
    assert stats.cagr == pytest.approx(expected)


def test_ledger_loss_cannot_recover_after_wipeout():
    fine = ReturnLedger.from_matrix(np.array([[-1.0], [1_000_000.0]]), timeframe="30m")
    coarse = ReturnLedger.from_matrix(np.array([[0.0]]), timeframe="1h")
    assert fine[0].total_return == -1.0
    _, returns, _ = (fine + coarse).aligned_return_matrix()
    assert returns.tolist() == [[-1.0, 0.0]]


def test_ledger_best_total_return_scores_only_the_shared_bar():
    first = ReturnLedger.from_matrix(np.array([[1.0], [-0.1]]), ts_event=np.array([1, 2]))
    second = ReturnLedger.from_matrix(np.array([[0.1], [-0.9]]), ts_event=np.array([2, 3]))
    combined = first + second
    assert combined.best("total_return") is combined[1]
    with pytest.raises(InvalidExprError, match="aligned"):
        combined.best("sharpe")


def test_ledger_cannot_choose_winner_on_disjoint_dates():
    first = ReturnLedger.from_matrix(np.array([[1.0]]), ts_event=np.array([1]))
    second = ReturnLedger.from_matrix(np.array([[0.1]]), ts_event=np.array([2]))
    with pytest.raises(InvalidExprError, match="aligned"):
        (first + second).best("total_return")


@pytest.mark.parametrize(
    "timestamp",
    [
        pl.Series([2**64 - 1], dtype=pl.UInt64),
        pl.Series([10_000_000_000]),
        pl.Series([float(2**63)]),
        pl.Series([12_000_000_000_000_000], dtype=pl.Datetime("us")),
        pl.Series(["2500-01-01 00:00:00"]),
    ],
)
def test_timestamp_cannot_wrap_to_an_earlier_date(timestamp):
    with pytest.raises(CompilationError, match="int64"):
        _extract_timestamps_ns(pl.DataFrame({"ts_event": timestamp}))


def test_open_timestamp_shift_checks_range_before_applying_init_floor():
    last = 2**63 - 1
    frame = pl.DataFrame({"ts_event": [last - 1], "ts_init": [last - 1]})
    assert _extract_timestamps_ns(frame, shift_open_ns=1).tolist() == [last]
    with pytest.raises(CompilationError, match="int64"):
        _extract_timestamps_ns(frame, shift_open_ns=2)


@pytest.mark.parametrize("dtype", [np.uint64, np.float64])
def test_overflowing_bar_array_timestamp_is_rejected(dtype):
    one = np.ones(1)
    series = BarArraySeries(np.array([2**63], dtype=dtype), one, one, one, one, one)
    with pytest.raises(CompilationError, match="int64"):
        _validate_or_normalize_bar_series(series)


def test_string_timestamp_keeps_nanoseconds_at_both_limits():
    frame = pl.DataFrame(
        {"timestamp": ["1677-09-21 00:12:43.145224192", "2262-04-11 23:47:16.854775807"]}
    )
    assert _extract_timestamps_ns(frame).tolist() == [-(2**63), 2**63 - 1]


@pytest.mark.parametrize("required", [("3m", "5m"), ("5m", "3m")])
def test_derived_timeframes_do_not_change_each_others_buckets(required):
    minute = 60_000_000_000
    price = np.arange(1, 11)
    base = BarArraySeries(price * minute, price, price, price, price, np.ones(10))
    result = _complete_timeframes(
        {"BTC": {"1m": base}},
        {"BTC": InstrumentId.from_str("BTC.SIM")},
        timeframe="1m",
        required_timeframes=required,
        reference_symbols=frozenset(),
        precisions={"BTC": 2},
    )
    assert result["BTC"]["5m"].close.tolist() == [5, 10]
    assert result["BTC"]["5m"].volume.tolist() == [5, 5]


@pytest.mark.parametrize("at_start", [False, True])
@pytest.mark.parametrize(("target", "minutes"), [("5m", 5), ("1w", 7 * 1440)])
def test_resampling_drops_partial_edges_without_signed_wrap(at_start, target, minutes):
    minute = 60_000_000_000
    width = minutes * minute
    origin = 4 * 1440 * minute if target == "1w" else 0
    start = -(2**63) if at_start else 2**63 - 1 - 2 * width
    prices = np.arange(2 * minutes + 1)
    ts = start + prices * minute
    result = resample_closed_bars(
        BarArraySeries(ts, prices, prices, prices, prices, np.ones(len(ts))),
        base_timeframe="1m",
        target_timeframe=target,
    )
    closes = {((int(t) - origin - 1) // width + 1) * width + origin for t in ts}
    expected = sorted(t for t in closes if start - minute + width <= t <= int(ts[-1]))
    assert result.ts_event.tolist() == expected
    assert result.volume.tolist() == [minutes] * len(expected)


def test_drawdown_summary_and_tearsheet_share_episode_boundaries():
    day = 86_400_000_000_000
    ts = np.array([1, 2, 3, 5, 6, 8]) * day
    depths = np.array([1e-12, 0.2, 0.2, 0, 0.1, 0.4])

    assert _summarize_drawdown_episodes(ts, depths, day) == pytest.approx((0.3, 3, 4, 4 / 6))
    ongoing, closed = detect_drawdown_episodes(ts, depths, day)
    assert (ongoing.peak_ts, ongoing.trough_ts, ongoing.recovery_ts) == (5 * day, 8 * day, None)
    assert (ongoing.duration_bars, ongoing.duration_days, ongoing.recovery_bars) == (2, 4, None)
    assert (closed.peak_ts, closed.trough_ts, closed.recovery_ts) == (day, 2 * day, 5 * day)
    assert (closed.duration_bars, closed.duration_days, closed.recovery_bars) == (3, 4, 2)


def test_drawdowns_preserve_long_spans_and_ignore_gaps():
    day = 86_400_000_000_000
    ts = np.array([-6, -5, 5, 6]) * 10**18
    depths = np.array([0.1, 0.1, np.nan, 0.2])
    days = 11 * 10**18 / day
    assert _summarize_drawdown_episodes(ts, depths, day) == pytest.approx((0.15, 2, days, 0.75))
    ongoing, closed = detect_drawdown_episodes(ts, depths, day)
    assert closed.duration_days == days
    assert closed.trough_ts == ts[0]
    assert ongoing.recovery_ts is None


def test_adapter_bundle_overlap_does_not_bypass_base_timeframe_check():
    ts_1h = [1_700_000_000_000_000_000 + i * 3_600_000_000_000 for i in range(4)]
    ts_4h = [1_700_000_000_000_000_000 + i * 4 * 3_600_000_000_000 for i in range(2)]
    btc_1h = pl.DataFrame(
        {
            "ts_event": ts_1h,
            "open": [100.0] * 4,
            "high": [101.0] * 4,
            "low": [99.0] * 4,
            "close": [100.5] * 4,
            "volume": [10.0] * 4,
        }
    )
    eth_4h = pl.DataFrame(
        {
            "ts_event": ts_4h,
            "open": [200.0] * 2,
            "high": [201.0] * 2,
            "low": [199.0] * 2,
            "close": [200.5] * 2,
            "volume": [10.0] * 2,
        }
    )
    bundle = AdapterDataBundle(
        bars={"BTC": {"1h": btc_1h}, "ETH": {"4h": eth_4h}},
        tradeable_symbols=frozenset(("BTC", "ETH")),
        reference_symbols=frozenset(("ETH",)),
    )
    with pytest.raises(CompilationError, match=r"ETH.*1h|1h.*ETH"):
        _prepare_dataset(
            bundle,
            timeframe="1h",
            required_timeframes=(),
            venue_spec=resolve_venue_spec("BINANCE"),
        )
