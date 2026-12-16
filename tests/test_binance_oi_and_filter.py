"""Tests for Binance Vision 5m Open Interest (metrics) loading and symbol/contract filtering."""

from __future__ import annotations

import io
import math
import pickle
import zipfile
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import httpx
import polars as pl
import pytest

import naughty as nt
from naughty.adapters import base
from naughty.adapters import binance as bn
from naughty.adapters.binance.adapter import CATALOG_SYMBOLS_FILE

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

MIN_MS = 60_000
FIVE_MIN_MS = 5 * MIN_MS
HOUR_MS = 3_600_000
NS_PER_MS = 1_000_000


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1000)


def _zip_bytes(filename: str, content: str | bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, content.encode("utf-8") if isinstance(content, str) else content)
    return buf.getvalue()


def _s3_common_prefixes_xml(prefixes: Sequence[str]) -> str:
    body = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>false</IsTruncated>{body}"
        "</ListBucketResult>"
    )


def _s3_contents_xml(keys: Sequence[str]) -> str:
    body = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>false</IsTruncated>{body}"
        "</ListBucketResult>"
    )


def _kline_csv(start_ms: int, count: int, *, step_ms: int = HOUR_MS) -> bytes:
    header = (
        "open_time,open,high,low,close,volume,close_time,quote_asset_volume,"
        "count,taker_buy_volume,taker_buy_quote_volume,ignore"
    )
    rows = [header]
    for i in range(count):
        o_ts = start_ms + i * step_ms
        c_ts = o_ts + step_ms - 1
        px = 100.0 + i
        rows.append(f"{o_ts},{px},{px + 1},{px - 1},{px + 0.5},10.0,{c_ts},1000.0,5,5.0,500.0,0")
    return ("\n".join(rows) + "\n").encode("utf-8")


def _metrics_csv(
    symbol: str,
    points: Sequence[tuple[int, float]],
    *,
    include_header: bool = True,
    quote_oi: bool = False,
) -> bytes:
    rows: list[str] = []
    if include_header:
        rows.append(
            "create_time,symbol,sum_open_interest,sum_open_interest_value,"
            "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
            "count_long_short_ratio,sum_taker_long_short_vol_ratio"
        )
    for ts_ms, oi_val in points:
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
        oi_str = f'"{oi_val}"' if quote_oi else f"{oi_val}"
        rows.append(f"{dt},{symbol},{oi_str},{oi_val * 100.0},1.0,1.0,1.0,1.0")
    return ("\n".join(rows) + "\n").encode("utf-8")


def _mock_transport(
    *,
    common_prefixes: Mapping[str, Sequence[str]] | None = None,
    contents: Mapping[str, Sequence[str]] | None = None,
    files: Mapping[str, bytes] | None = None,
    calls: list[str] | None = None,
) -> httpx.MockTransport:
    cp_map = common_prefixes or {}
    ct_map = contents or {}
    file_map = files or {}

    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        if request.url.host == "s3-ap-northeast-1.amazonaws.com":
            prefix = request.url.params.get("prefix", "")
            delimiter = request.url.params.get("delimiter")
            if delimiter == "/":
                if prefix in cp_map:
                    return httpx.Response(200, text=_s3_common_prefixes_xml(cp_map[prefix]))
                return httpx.Response(200, text=_s3_common_prefixes_xml(()))
            if prefix in ct_map:
                return httpx.Response(200, text=_s3_contents_xml(ct_map[prefix]))
            return httpx.Response(200, text=_s3_contents_xml(()))
        key = request.url.path.lstrip("/")
        if key in file_map:
            return httpx.Response(200, content=file_map[key])
        return httpx.Response(404, text="not found")

    return httpx.MockTransport(handler)


class TestParseBinanceMetricsCsv:
    def test_headered_and_headerless_parse_identically(self) -> None:
        t0 = _utc_ms(2026, 1, 2, 0, 5)
        t1 = _utc_ms(2026, 1, 2, 0, 10)
        pts = [(t0, 85_123.5), (t1, 86_000.25)]

        df_hdr = bn.parse_binance_metrics_csv(_metrics_csv("BTCUSDT", pts, include_header=True))
        df_no_hdr = bn.parse_binance_metrics_csv(
            _metrics_csv("BTCUSDT", pts, include_header=False, quote_oi=True)
        )

        assert df_hdr.columns == ["ts_event", "oi"]
        assert df_hdr.height == 2
        assert df_no_hdr.height == 2
        assert df_hdr["ts_event"].to_list() == [t0 * NS_PER_MS, t1 * NS_PER_MS]
        assert df_hdr["oi"].to_list() == [85_123.5, 86_000.25]
        assert df_no_hdr.equals(df_hdr)

    def test_iso_and_epoch_timestamps_and_invalid_row_filtering(self) -> None:
        t0 = _utc_ms(2026, 1, 2, 1, 0)
        t1 = _utc_ms(2026, 1, 2, 1, 5)
        csv_bytes = (
            "create_time,symbol,sum_open_interest,sum_open_interest_value\n"
            f"{t1},BTCUSDT,200.0,20000.0\n"
            "2026-01-02T01:00:00Z,BTCUSDT,100.0,10000.0\n"
            "2026-01-02 01:10:00,BTCUSDT,0.0,0.0\n"
            "2026-01-02 01:15:00,BTCUSDT,-5.0,-500.0\n"
            "2026-01-02 01:20:00,BTCUSDT,nan,0.0\n"
            "bad-ts,BTCUSDT,300.0,30000.0\n"
        ).encode()

        df = bn.parse_binance_metrics_csv(csv_bytes)
        assert df["ts_event"].to_list() == [t0 * NS_PER_MS, t1 * NS_PER_MS]
        assert df["oi"].to_list() == [100.0, 200.0]

    def test_numeric_only_epoch_timestamps_parse_without_format_inference_error(self) -> None:
        t0 = _utc_ms(2026, 1, 2, 1, 0)
        t1 = _utc_ms(2026, 1, 2, 1, 5)
        csv_bytes = (
            "create_time,symbol,sum_open_interest,sum_open_interest_value\n"
            f"{t0},BTCUSDT,150.5,15050.0\n"
            f"{t1},BTCUSDT,175.25,17525.0\n"
        ).encode()

        df = bn.parse_binance_metrics_csv(csv_bytes)
        assert df["ts_event"].to_list() == [t0 * NS_PER_MS, t1 * NS_PER_MS]
        assert df["oi"].to_list() == [150.5, 175.25]

    def test_empty_and_malformed_csv(self) -> None:
        assert bn.parse_binance_metrics_csv(b"").is_empty()
        with pytest.raises(base.AdapterError, match="expected at least 3 columns"):
            bn.parse_binance_metrics_csv(b"create_time,symbol\n2026-01-02 00:05:00,BTCUSDT\n")


class TestAlignBinanceOi:
    def test_causal_t_minus_5m_lag_and_t_minus_23h_comparison(self) -> None:
        # 25 hourly bars closing at 01:00 .. next day 01:00
        start_close = _utc_ms(2026, 1, 2, 1, 0)
        bar_closes = [start_close + i * HOUR_MS for i in range(25)]
        bars_df = pl.DataFrame(
            {
                "ts_event": [t * NS_PER_MS for t in bar_closes],
                "open": [100.0] * 25,
                "high": [101.0] * 25,
                "low": [99.0] * 25,
                "close": [100.5] * 25,
                "volume": [10.0] * 25,
                "quote_vol": [1000.0] * 25,
            }
        )

        # Emit 5m readings at T-5m and T for every bar; T reading has a sentinel +99999
        # so any lookahead past T-5m would immediately fail the assertion.
        oi_ts: list[int] = []
        oi_vals: list[float] = []
        for idx, close_ms in enumerate(bar_closes):
            oi_ts.append((close_ms - FIVE_MIN_MS) * NS_PER_MS)
            oi_vals.append(1000.0 + idx * 10.0)
            oi_ts.append(close_ms * NS_PER_MS)
            oi_vals.append(99_999.0)
        oi_df = pl.DataFrame({"ts_event": oi_ts, "oi": oi_vals})

        aligned = bn.align_binance_oi(bars_df, oi_df, oi_lag="5m", oi_max_age="20m")
        oi_series = aligned["oi"].to_list()
        assert oi_series == [1000.0 + idx * 10.0 for idx in range(25)]

        # Verify T-5m vs T-23h-5m OI change on bar 23 (00:00 next day vs 01:00 day 1)
        oi_chg_23 = oi_series[23] / oi_series[0] - 1.0
        assert oi_chg_23 == pytest.approx(1230.0 / 1000.0 - 1.0)

        # Without lag, exact T reading is visible
        aligned_no_lag = bn.align_binance_oi(bars_df, oi_df)
        assert aligned_no_lag["oi"].to_list() == [99_999.0] * 25

    def test_max_age_marks_stale_readings_nan_and_validates_durations(self) -> None:
        t_bar0 = _utc_ms(2026, 1, 2, 1, 0)
        t_bar1 = _utc_ms(2026, 1, 2, 2, 0)
        bars_df = pl.DataFrame({"ts_event": [t_bar0 * NS_PER_MS, t_bar1 * NS_PER_MS]})
        # Single OI reading at 00:40:00:
        # - For bar0 (boundary 00:55): age = 15m <= 20m -> fresh (500.0)
        # - For bar1 (boundary 01:55): age = 75m > 20m -> NaN
        oi_df = pl.DataFrame({"ts_event": [_utc_ms(2026, 1, 2, 0, 40) * NS_PER_MS], "oi": [500.0]})

        aligned = bn.align_binance_oi(
            bars_df, oi_df, oi_lag=timedelta(minutes=5), oi_max_age=timedelta(minutes=20)
        )
        assert aligned["oi"][0] == pytest.approx(500.0)
        assert math.isnan(aligned["oi"][1])

        with pytest.raises(ValueError, match="oi_max_age must be > 0"):
            bn.align_binance_oi(bars_df, oi_df, oi_max_age="0m")
        with pytest.raises(TypeError, match="oi_lag must be a duration string"):
            bn.align_binance_oi(bars_df, oi_df, oi_lag=300)  # ty: ignore[invalid-argument-type]


class TestBinanceOiIntegration:
    def test_capabilities_and_spot_guard(self, tmp_path: Path) -> None:
        usdm_default = nt.Binance(cache_dir=tmp_path / "u0")
        assert "oi" not in usdm_default.capabilities().provides_streams

        usdm_oi = nt.Binance(cache_dir=tmp_path / "u1", include_oi=True)
        assert "oi" in usdm_oi.capabilities().provides_streams

        spot_oi = nt.Binance(market="spot", cache_dir=tmp_path / "s1", include_oi=True)
        assert spot_oi.include_oi is False
        assert "oi" not in spot_oi.capabilities().provides_streams

    def test_pickle_roundtrip_restores_unpicklable_client_and_enum_state(
        self, tmp_path: Path
    ) -> None:
        adapter = nt.Binance(cache_dir=tmp_path / "pickle", margin_type="cross")
        restored = pickle.loads(pickle.dumps(adapter))

        assert repr(restored) == repr(adapter)
        assert restored.environment_label == adapter.environment_label
        assert restored.venue_spec == adapter.venue_spec
        assert restored.capabilities() == adapter.capabilities()

    def test_load_bars_downloads_caches_and_aligns_5m_oi(self, tmp_path: Path) -> None:
        start_ms = _utc_ms(2026, 1, 2, 0, 0)
        kline_key = "data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01.zip"
        metrics_key = "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-01-02.zip"

        # 4 hourly bars: closes at 01:00, 02:00, 03:00, 04:00
        kline_zip = _zip_bytes("BTCUSDT-1h-2026-01.csv", _kline_csv(start_ms, 4, step_ms=HOUR_MS))
        metrics_pts = [
            (_utc_ms(2026, 1, 2, 0, 55), 110.0),
            (_utc_ms(2026, 1, 2, 1, 0), 999.0),
            (_utc_ms(2026, 1, 2, 1, 55), 120.0),
            (_utc_ms(2026, 1, 2, 2, 55), 130.0),
            # Deliberate gap before 03:55 (> 20m old from 02:55) -> bar closing at 04:00 is NaN
        ]
        metrics_zip = _zip_bytes(
            "BTCUSDT-metrics-2026-01-02.csv", _metrics_csv("BTCUSDT", metrics_pts)
        )

        calls: list[str] = []
        transport = _mock_transport(
            contents={
                "data/futures/um/monthly/klines/BTCUSDT/1h/": [kline_key],
                "data/futures/um/daily/metrics/BTCUSDT/": [metrics_key],
            },
            files={kline_key: kline_zip, metrics_key: metrics_zip},
            calls=calls,
        )

        adapter = nt.Binance(
            cache_dir=tmp_path,
            include_funding=False,
            include_oi=True,
            oi_lag="5m",
            oi_max_age="20m",
            transport=transport,
        )
        bundle = adapter.load_bars("BTCUSDT", timeframe="1h", start="2026-01-02", end="2026-01-02")
        df = bundle.bars["BTCUSDT"]["1h"]
        assert "oi" in df.columns
        assert df.height == 4
        assert df["oi"][0] == pytest.approx(110.0)
        assert df["oi"][1] == pytest.approx(120.0)
        assert df["oi"][2] == pytest.approx(130.0)
        assert math.isnan(df["oi"][3])

        # Second load is a pure cache hit (zero HTTP requests)
        calls_before = len(calls)
        bundle2 = adapter.load_bars("BTCUSDT", timeframe="1h", start="2026-01-02", end="2026-01-02")
        assert len(calls) == calls_before
        assert bundle2.bars["BTCUSDT"]["1h"]["oi"][:3].to_list() == [110.0, 120.0, 130.0]

    def test_load_bars_resampling_preserves_exact_oi_boundary(self, tmp_path: Path) -> None:
        # 10m is not a native Binance Vision timeframe, so adapter fetches 1m and resamples -> 10m.
        start_ms = _utc_ms(2026, 1, 2, 0, 0)
        kline_key = "data/futures/um/monthly/klines/ETHUSDT/1m/ETHUSDT-1m-2026-01.zip"
        metrics_key = "data/futures/um/daily/metrics/ETHUSDT/ETHUSDT-metrics-2026-01-02.zip"
        kline_zip = _zip_bytes("ETHUSDT-1m-2026-01.csv", _kline_csv(start_ms, 20, step_ms=MIN_MS))
        metrics_zip = _zip_bytes(
            "ETHUSDT-metrics-2026-01-02.csv",
            _metrics_csv(
                "ETHUSDT",
                [
                    (_utc_ms(2026, 1, 2, 0, 5), 500.0),
                    (_utc_ms(2026, 1, 2, 0, 10), 999.0),
                    (_utc_ms(2026, 1, 2, 0, 15), 650.0),
                ],
            ),
        )
        transport = _mock_transport(
            contents={
                "data/futures/um/monthly/klines/ETHUSDT/1m/": [kline_key],
                "data/futures/um/daily/metrics/ETHUSDT/": [metrics_key],
            },
            files={kline_key: kline_zip, metrics_key: metrics_zip},
        )
        adapter = nt.Binance(
            cache_dir=tmp_path,
            include_funding=False,
            include_oi=True,
            oi_lag="5m",
            transport=transport,
        )
        bundle = adapter.load_bars("ETHUSDT", timeframe="10m", start="2026-01-02", end="2026-01-02")
        df = bundle.bars["ETHUSDT"]["10m"]
        assert df.height == 2
        assert df["oi"].to_list() == [500.0, 650.0]

    def test_end_to_end_dsl_strategy_using_nt_oi(self, tmp_path: Path) -> None:
        start_ms = _utc_ms(2026, 1, 2, 0, 0)
        kline_key = "data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01.zip"
        metrics_key = "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-01-02.zip"
        metrics_key2 = "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-01-03.zip"

        kline_zip = _zip_bytes("BTCUSDT-1h-2026-01.csv", _kline_csv(start_ms, 30, step_ms=HOUR_MS))
        pts_d1 = [
            (start_ms + (i + 1) * HOUR_MS - FIVE_MIN_MS, 1000.0 + i * 25.0) for i in range(24)
        ]
        pts_d2 = [
            (
                start_ms + (i + 1) * HOUR_MS - FIVE_MIN_MS,
                (1000.0 + i * 25.0) if i < 27 else 800.0,
            )
            for i in range(24, 30)
        ]
        transport = _mock_transport(
            contents={
                "data/futures/um/monthly/klines/BTCUSDT/1h/": [kline_key],
                "data/futures/um/daily/metrics/BTCUSDT/": [metrics_key, metrics_key2],
            },
            files={
                kline_key: kline_zip,
                metrics_key: _zip_bytes(
                    "BTCUSDT-metrics-2026-01-02.csv", _metrics_csv("BTCUSDT", pts_d1)
                ),
                metrics_key2: _zip_bytes(
                    "BTCUSDT-metrics-2026-01-03.csv", _metrics_csv("BTCUSDT", pts_d2)
                ),
            },
        )
        adapter = nt.Binance(
            cache_dir=tmp_path,
            include_funding=False,
            include_oi=True,
            oi_lag="5m",
            oi_max_age="20m",
            transport=transport,
        )

        oi_chg = nt.oi / nt.oi.lag(23) - 1.0
        strat = (
            nt.Strategy("oi_smoke")
            .use(adapter)
            .long(enter=oi_chg > 0.10, exit=oi_chg < 0.0)
            .size(pct_equity=0.5)
        )
        res = nt.run(
            strat, symbols=["BTCUSDT"], timeframe="1h", start="2026-01-02", end="2026-01-03"
        )
        assert res.trades().height >= 1

    def test_missing_metrics_archive_yields_nan_oi(self, tmp_path: Path) -> None:
        start_ms = _utc_ms(2026, 1, 2, 0, 0)
        kline_key = "data/futures/um/monthly/klines/SOLUSDT/1h/SOLUSDT-1h-2026-01.zip"
        transport = _mock_transport(
            contents={"data/futures/um/monthly/klines/SOLUSDT/1h/": [kline_key]},
            files={kline_key: _zip_bytes("SOLUSDT-1h-2026-01.csv", _kline_csv(start_ms, 3))},
        )
        adapter = nt.Binance(
            cache_dir=tmp_path,
            include_funding=False,
            include_oi=True,
            transport=transport,
        )
        bundle = adapter.load_bars("SOLUSDT", timeframe="1h", start="2026-01-02", end="2026-01-02")
        df = bundle.bars["SOLUSDT"]["1h"]
        assert "oi" in df.columns
        assert all(math.isnan(v) for v in df["oi"].to_list())

    def test_paper_mode_rejects_binance_oi_without_live_poller(self, tmp_path: Path) -> None:
        adapter = nt.Binance(cache_dir=tmp_path, include_funding=False, include_oi=True)
        strat = (
            nt.Strategy("oi_live_guard")
            .use(adapter)
            .long(enter=nt.oi > 0.0, exit=nt.oi <= 0.0)
            .size(pct_equity=0.5)
        )
        with pytest.raises(nt.CompilationError, match="requires a live 'oi' stream source"):
            nt.paper(strat, symbols=["BTCUSDT"], timeframe="1h")

    def test_load_bars_fetches_earlier_metrics_archives_for_long_oi_lag(
        self, tmp_path: Path
    ) -> None:
        # Request 2026-01-05 with oi_lag="3d" -> needs 2026-01-02 metrics archive (3 days earlier)
        kline_key = "data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01.zip"
        m_key_old = "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-01-02.zip"
        m_key_cur = "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-01-05.zip"
        kline_zip = _zip_bytes(
            "BTCUSDT-1h-2026-01.csv",
            _kline_csv(_utc_ms(2026, 1, 5, 0, 0), 2, step_ms=HOUR_MS),
        )
        m_zip_old = _zip_bytes(
            "BTCUSDT-metrics-2026-01-02.csv",
            _metrics_csv("BTCUSDT", [(_utc_ms(2026, 1, 2, 1, 0), 420.0)]),
        )
        m_zip_cur = _zip_bytes(
            "BTCUSDT-metrics-2026-01-05.csv",
            _metrics_csv("BTCUSDT", [(_utc_ms(2026, 1, 5, 1, 0), 999.0)]),
        )
        transport = _mock_transport(
            contents={
                "data/futures/um/monthly/klines/BTCUSDT/1h/": [kline_key],
                "data/futures/um/daily/metrics/BTCUSDT/": [m_key_old, m_key_cur],
            },
            files={kline_key: kline_zip, m_key_old: m_zip_old, m_key_cur: m_zip_cur},
        )
        adapter = nt.Binance(
            cache_dir=tmp_path,
            include_funding=False,
            include_oi=True,
            oi_lag="3d",
            transport=transport,
        )
        bundle = adapter.load_bars("BTCUSDT", timeframe="1h", start="2026-01-05", end="2026-01-05")
        assert bundle.bars["BTCUSDT"]["1h"]["oi"][0] == pytest.approx(420.0)

    def test_coinm_metrics_uses_sum_open_interest_value_in_base_coin(self, tmp_path: Path) -> None:
        # COIN-M sum_open_interest is contract count (10000); sum_open_interest_value is BTC (12.5)
        start_ms = _utc_ms(2026, 1, 2, 0, 0)
        kline_key = "data/futures/cm/monthly/klines/BTCUSD_PERP/1h/BTCUSD_PERP-1h-2026-01.zip"
        metrics_key = "data/futures/cm/daily/metrics/BTCUSD_PERP/BTCUSD_PERP-metrics-2026-01-02.zip"
        metrics_csv = (
            "create_time,symbol,sum_open_interest,sum_open_interest_value,"
            "count_toptrader_long_short_ratio\n"
            "2026-01-02 00:55:00,BTCUSD_PERP,10000,12.5,1.0\n"
        )
        transport = _mock_transport(
            contents={
                "data/futures/cm/monthly/klines/BTCUSD_PERP/1h/": [kline_key],
                "data/futures/cm/daily/metrics/BTCUSD_PERP/": [metrics_key],
            },
            files={
                kline_key: _zip_bytes("BTCUSD_PERP-1h-2026-01.csv", _kline_csv(start_ms, 2)),
                metrics_key: _zip_bytes("BTCUSD_PERP-metrics-2026-01-02.csv", metrics_csv),
            },
        )
        adapter = nt.Binance(
            market="coinm",
            cache_dir=tmp_path,
            include_funding=False,
            include_oi=True,
            oi_lag="5m",
            transport=transport,
        )
        bundle = adapter.load_bars(
            "BTCUSD_PERP", timeframe="1h", start="2026-01-02", end="2026-01-02"
        )
        assert bundle.bars["BTCUSD_PERP"]["1h"]["oi"][0] == pytest.approx(12.5)


class TestBinanceSymbolFilter:
    def test_usdt_perps_preset_and_market_rules(self) -> None:
        filt = nt.BinanceSymbolFilter.usdt_perps(exclude=("nvdausdt.binance",))

        assert filt.matches("BTCUSDT", market="usdm")
        assert filt.matches("1000PEPEUSDT", market="usdm")
        assert not filt.matches("BTCUSDT_260626", market="usdm")  # quarterly delivery
        assert not filt.matches("BTCUSDC", market="usdm")  # non-USDT quote
        assert not filt.matches("USDCUSDT", market="usdm")  # stablecoin base
        assert not filt.matches("FDUSDUSDT", market="usdm")  # stablecoin base
        assert not filt.matches("USDEUSDT", market="usdm")  # stablecoin base
        assert not filt.matches("NVDAUSDT", market="usdm")  # explicit exclude

        # COINM perpetual_only keeps _PERP and rejects delivery
        cm_filt = nt.BinanceSymbolFilter(perpetual_only=True)
        assert cm_filt.matches("BTCUSD_PERP", market="coinm")
        assert not cm_filt.matches("BTCUSD_260626", market="coinm")
        assert not cm_filt.matches("BTCUSDT", market="spot")

    def test_multi_quote_predicate_and_with_exclude(self) -> None:
        base_filt = nt.BinanceSymbolFilter(
            quote=("USDT", "USDC"),
            perpetual_only=True,
            exclude_stablecoins=True,
            predicate=lambda s: not s.startswith("1000"),
        )
        assert base_filt.matches("BTCUSDT")
        assert base_filt.matches("ETHUSDC")
        assert not base_filt.matches("FDUSDUSDC")
        assert not base_filt.matches("1000PEPEUSDT")

        narrowed = base_filt.with_exclude("ETHUSDC")
        assert base_filt.matches("ETHUSDC")  # immutable
        assert not narrowed.matches("ETHUSDC")

    def test_discover_symbols_filtering_and_cache_isolation(self, tmp_path: Path) -> None:
        raw_prefixes = [
            "data/futures/um/monthly/klines/BTCUSDT/",
            "data/futures/um/monthly/klines/ETHUSDT/",
            "data/futures/um/monthly/klines/BTCUSDT_260626/",
            "data/futures/um/monthly/klines/BTCUSDC/",
            "data/futures/um/monthly/klines/USDCUSDT/",
            "data/futures/um/monthly/klines/NVDAUSDT/",
        ]
        calls: list[str] = []
        transport = _mock_transport(
            common_prefixes={"data/futures/um/monthly/klines/": raw_prefixes},
            calls=calls,
        )

        # Instance A: filtered with usdt_perps + exclude_symbols
        filtered_adapter = nt.Binance(
            cache_dir=tmp_path,
            symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
            exclude_symbols=("NVDAUSDT",),
            transport=transport,
        )
        assert filtered_adapter.discover_symbols() == ("BTCUSDT", "ETHUSDT")
        assert not filtered_adapter.can_provide_symbol("BTCUSDT_260626")
        assert not filtered_adapter.can_provide_symbol("USDCUSDT")
        assert not filtered_adapter.can_provide_symbol("NVDAUSDT")

        # Catalog cache must store raw symbols so an unfiltered adapter sharing cache_dir
        # still sees all raw prefixes without an extra S3 request.
        assert (tmp_path / CATALOG_SYMBOLS_FILE).exists()
        calls_after_first = len(calls)

        raw_adapter = nt.Binance(cache_dir=tmp_path, transport=transport)
        assert raw_adapter.discover_symbols() == (
            "BTCUSDC",
            "BTCUSDT",
            "BTCUSDT_260626",
            "ETHUSDT",
            "NVDAUSDT",
            "USDCUSDT",
        )
        assert len(calls) == calls_after_first  # served from shared raw cache

        # Inline kwargs narrow the adapter's filter
        assert filtered_adapter.discover_symbols(exclude=("ETHUSDT",)) == ("BTCUSDT",)
        assert raw_adapter.discover_symbols(
            quote="USDT", perpetual_only=True, exclude_stablecoins=True
        ) == ("BTCUSDT", "ETHUSDT", "NVDAUSDT")

        # Explicit symbol_filter overrides adapter's filter
        assert filtered_adapter.discover_symbols(
            symbol_filter=nt.BinanceSymbolFilter(quote="USDC")
        ) == ("BTCUSDC",)

        with pytest.raises(ValueError, match="Specify either symbol_filter or individual"):
            raw_adapter.discover_symbols(
                symbol_filter=nt.BinanceSymbolFilter.usdt_perps(), quote="USDT"
            )

    def test_load_backtest_dynamic_universe_applies_symbol_filter(self, tmp_path: Path) -> None:
        start_ms = _utc_ms(2026, 1, 2, 0, 0)
        btc_key = "data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01.zip"
        q_key = "data/futures/um/monthly/klines/BTCUSDT_260626/1h/BTCUSDT_260626-1h-2026-01.zip"
        usdc_key = "data/futures/um/monthly/klines/USDCUSDT/1h/USDCUSDT-1h-2026-01.zip"
        nvda_key = "data/futures/um/monthly/klines/NVDAUSDT/1h/NVDAUSDT-1h-2026-01.zip"
        raw_prefixes = [
            "data/futures/um/monthly/klines/BTCUSDT/",
            "data/futures/um/monthly/klines/BTCUSDT_260626/",
            "data/futures/um/monthly/klines/USDCUSDT/",
            "data/futures/um/monthly/klines/NVDAUSDT/",
        ]
        kline_bytes = _kline_csv(start_ms, 4, step_ms=HOUR_MS)
        transport = _mock_transport(
            common_prefixes={"data/futures/um/monthly/klines/": raw_prefixes},
            contents={
                "data/futures/um/monthly/klines/BTCUSDT/1h/": [btc_key],
                "data/futures/um/monthly/klines/BTCUSDT_260626/1h/": [q_key],
                "data/futures/um/monthly/klines/USDCUSDT/1h/": [usdc_key],
                "data/futures/um/monthly/klines/NVDAUSDT/1h/": [nvda_key],
            },
            files={
                btc_key: _zip_bytes("BTCUSDT-1h-2026-01.csv", kline_bytes),
                q_key: _zip_bytes("BTCUSDT_260626-1h-2026-01.csv", kline_bytes),
                usdc_key: _zip_bytes("USDCUSDT-1h-2026-01.csv", kline_bytes),
                nvda_key: _zip_bytes("NVDAUSDT-1h-2026-01.csv", kline_bytes),
            },
        )
        adapter = nt.Binance(
            cache_dir=tmp_path,
            include_funding=False,
            symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
            exclude_symbols=("NVDAUSDT",),
            transport=transport,
        )
        strat = (
            nt.Strategy("dyn_filter")
            .use(adapter)
            .universe(nt.Universe(where=nt.stream("quote_vol") > 0.0))
            .weights((nt.close / nt.close.lag(1) - 1.0).cs.long_short(top=1, bottom=1), every="1h")
        )
        plan = strat.inspect(timeframe="1h")
        bundle = adapter.load_backtest(plan, timeframe="1h", start="2026-01-02", end="2026-01-02")
        assert bundle is not None
        assert set(bundle.bars) == {"BTCUSDT"}

        # Dynamic universe with traded_symbols inferred from another adapter still discovers
        # eligible Binance symbols when none of the other adapter's symbols match Binance.
        dyn_plan = type(
            "DynPlan",
            (),
            {"traded_symbols": ("BTC",), "uses_portfolio_model": True},
        )()
        dyn_bundle = adapter.load_backtest(
            dyn_plan, timeframe="1h", start="2026-01-02", end="2026-01-02"
        )
        assert dyn_bundle is not None
        assert set(dyn_bundle.bars) == {"BTCUSDT"}

    def test_symbols_allowlist_respects_filter_in_capabilities_and_load_backtest(
        self, tmp_path: Path
    ) -> None:
        adapter = nt.Binance(
            cache_dir=tmp_path,
            include_funding=False,
            symbols=("BTCUSDT", "BTCUSDC", "NVDAUSDT", "BTCUSDT_260626"),
            symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
            exclude_symbols=("NVDAUSDT",),
        )
        assert adapter.capabilities().symbols == frozenset({"BTCUSDT"})
        assert adapter.discover_symbols() == ("BTCUSDT",)
        # Overriding symbol_filter in discover_symbols() can still return allowlisted symbols
        # that match the override rather than the adapter default filter.
        assert adapter.discover_symbols(
            symbol_filter=nt.BinanceSymbolFilter(quote="USDC", perpetual_only=True)
        ) == ("BTCUSDC",)

        # When plan.traded_symbols are all rejected by filter, load_backtest returns None
        # instead of falling back to self._symbols.
        plan = type("FakePlan", (), {"traded_symbols": ("NVDAUSDT",)})()
        assert (
            adapter.load_backtest(plan, timeframe="1h", start="2026-01-02", end="2026-01-02")
            is None
        )
