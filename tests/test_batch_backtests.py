"""Parity and lifetime checks for dataset reuse and OHLCV conversion."""

from typing import Any

import numpy as np
import polars as pl
import pytest
from nautilus_trader.model import Bar, InstrumentId, Price, Quantity

import naughty as nt
from naughty.runner import (
    PRESET_VENUES,
    build_synthetic_instrument,
    make_bar_type,
    normalize_ohlcv_frame,
    series_to_nautilus_bars,
)
from naughty.runner import session as sessions

_HOUR = 3_600_000_000_000


def _bars(n: int = 160) -> pl.DataFrame:
    t = np.arange(n)
    c = 100 + np.sin(t / 3)
    o = np.r_[c[0], c[:-1]]
    return pl.DataFrame(
        {
            "ts_event": 1_704_067_200_000_000_000 + t * _HOUR,
            "open": o,
            "high": np.maximum(o, c),
            "low": np.minimum(o, c),
            "close": c,
            "volume": np.where(t % 7, 100, 120),
        }
    )


def test_batch_matches_independent_backtests(monkeypatch: pytest.MonkeyPatch) -> None:
    signal = nt.close > nt.close.sma(6)
    long = nt.Strategy("trend").long(enter=signal, exit=~signal).size(qty=1).watch(c=nt.close)
    short = nt.Strategy("short").short(enter=signal, exit=~signal).size(qty=2)
    weighted = nt.Strategy("portfolio").weights(nt.when(signal, 0.25).otherwise(0.0))
    strategies = [long, short, weighted, long]
    df = _bars()
    reference = [nt.run(s, data=df, timeframe="1h", symbol="BTC") for s in strategies]
    calls = 0
    build = sessions._series_to_bars_and_quantized

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return build(*args, **kwargs)

    monkeypatch.setattr(sessions, "_series_to_bars_and_quantized", counted)
    results = nt.run_many(strategies, data=df, timeframe="1h", symbol="BTC")
    assert calls == 1
    for before, after in zip(reference, results, strict=True):
        assert before.trades().height > 0
        assert before.trades().drop("position_id").equals(after.trades().drop("position_id"))
        assert before.equity_curve().equals(after.equity_curve())
        assert before.watched().equals(after.watched())
        assert before.diagnose()["diagnostics"] == after.diagnose()["diagnostics"]
    # A later call must see changed input, even on the same symbols and window.
    changed = df.with_columns(pl.col("open", "high", "low", "close") * 1.1)
    [fresh] = nt.run_many([long], data=changed, timeframe="1h", symbol="BTC")
    assert calls == 2
    assert not fresh.watched().equals(results[0].watched())


def test_batch_checks_compatibility() -> None:
    df = _bars()
    assert nt.run_many([], data=df, timeframe="1h") == []
    a = nt.Strategy("base").long(enter=nt.close > 100).size(qty=1)
    b = nt.Strategy("slow").long(enter=nt.close.tf("4h") > 100).size(qty=1)
    with pytest.raises(nt.InvalidExprError, match="same timeframes"):
        nt.run_many([a, b], data=df, timeframe="1h")
    with pytest.raises(nt.InvalidExprError, match="without adapters"):
        nt.run_many([a.use(nt.Hyperliquid())], data=df, timeframe="1h")


def test_normalize_nullable_columns_permuted_window() -> None:
    df = _bars(5).with_columns(
        pl.Series("a", [7, None, 1, 2, 3], dtype=pl.Int32),
        pl.Series("b", [0.0, 1.0, None, 3.0, 4.0]),
    )
    s = normalize_ohlcv_frame(
        df.reverse(), timeframe="1h", start_ns=df["ts_event"][1], end_ns=df["ts_event"][3]
    )
    np.testing.assert_equal(s.aux["a"], [np.nan, 1.0, 2.0])
    np.testing.assert_equal(s.aux["b"], [1.0, np.nan, 3.0])
    np.testing.assert_equal(s.close, df["close"].to_numpy()[1:4])


def test_batch_conversion_crosses_chunk_boundary() -> None:
    s = normalize_ohlcv_frame(_bars(8200), timeframe="1h")
    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=2,
    )
    converted = series_to_nautilus_bars(s, instrument=inst, timeframe="1h")
    assert len(converted) == len(s)
    bt = make_bar_type(inst.id, "1h")
    for i in (0, 1, 8191, 8192, 8193, 8199):
        t = int(s.ts_event[i])
        expected = Bar(
            bt,
            Price(float(s.open[i]), 2),
            Price(float(s.high[i]), 2),
            Price(float(s.low[i]), 2),
            Price(float(s.close[i]), 2),
            Quantity(float(s.volume[i]), inst.size_precision),
            t,
            t,
        )
        assert converted[i] == expected


def test_irregular_opens_and_varying_volume() -> None:
    n = 96
    df = _bars(n).with_columns(
        (pl.col("close") + 0.25).alias("open"),
        pl.Series("volume", np.arange(n) + 1),
    )
    series = normalize_ohlcv_frame(df, timeframe="1h")
    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=2,
    )
    bars = series_to_nautilus_bars(series, instrument=inst, timeframe="1h")
    assert len(bars) == n
    for i, bar in enumerate(bars):
        assert bar.open == Price(float(series.open[i]), 2)
        assert bar.high == Price(max(float(series.open[i]), float(series.high[i])), 2)
        assert bar.low == Price(min(float(series.close[i]), float(series.low[i])), 2)
        assert bar.volume == Quantity(i + 1, inst.size_precision)
