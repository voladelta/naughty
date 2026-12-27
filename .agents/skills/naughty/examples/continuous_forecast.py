"""Continuous capped multi-speed trend forecast in pure Mode B expressions.

Direct execution inspects offline, runs a synthetic hourly backtest, and evaluates
paired 0x vs 1x cost drag via ``stress_test`` and ``cost_drag``.
"""

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

import naughty as nt
from naughty.ta import close, ema, ret_vol

TIMEFRAME = "1h"
SQRT_PPY = math.sqrt(365.25 * 24.0)
VOL_FLOOR = 1e-4

# Calibrate scalars and FDM on development data only, then freeze as constants.
FAST_SCALAR = 1.6
SLOW_SCALAR = 0.8
FDM = 1.15
TARGET_VOL = 0.15

bar_vol = ret_vol(48, log=True).clip(lower=VOL_FLOOR)
f_fast = (((ema(16) - ema(64)) / (close * bar_vol)) * FAST_SCALAR).clip(-20.0, 20.0)
f_slow = (((ema(32) - ema(128)) / (close * bar_vol)) * SLOW_SCALAR).clip(-20.0, 20.0)
combined = ((0.5 * f_fast + 0.5 * f_slow) * FDM).clip(-20.0, 20.0)
ann_vol = bar_vol * SQRT_PPY
target_weight = ((combined / 10.0) * (TARGET_VOL / ann_vol)).clip(-1.0, 1.0)

forecast_trend = nt.Strategy("continuous_forecast_trend").weights(
    target_weight,
    every="4h",
    drift=0.05,
    rel_drift=0.10,
)


def synthetic_bars(n: int = 400, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    drift = 0.0012 * np.sin(t / 45.0)
    rets = drift + 0.006 * rng.standard_normal(n)
    px = 100.0 * np.exp(np.cumsum(rets))
    dates = [datetime(2025, 1, 1, tzinfo=UTC) + timedelta(hours=int(i)) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": dates,
            "open": np.r_[100.0, px[:-1]],
            "high": px * 1.003,
            "low": px * 0.997,
            "close": px,
            "volume": np.full(n, 1_000.0),
            "spread": px * 0.0004,
        }
    )


if __name__ == "__main__":
    plan = forecast_trend.inspect(
        timeframe=TIMEFRAME,
        instruments={"BTCUSDT": "BTCUSDT.BINANCE"},
    )
    assert plan.traded_symbols == ("BTCUSDT",) and not plan.warnings
    bars = synthetic_bars()
    stress = nt.stress_test(
        forecast_trend,
        data=bars,
        timeframe=TIMEFRAME,
        symbol="BTCUSDT",
        multipliers=(0.0, 1.0, 2.0, 3.0),
        fees=nt.Fees(maker=0.0002, taker=0.0005, include_spread=True, max_spread_bps=10.0),
    )
    drag = stress.cost_drag()
    print(stress.summary())
    print(drag.summary())
