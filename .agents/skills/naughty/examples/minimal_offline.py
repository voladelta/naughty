"""Run with Python. Synthetic hourly closes test mechanics only."""

from datetime import UTC, datetime, timedelta
from typing import Annotated

import numpy as np
import polars as pl

import naughty as nt
from naughty.ta import close, ema

TIMEFRAME = "1h"
SYMBOL = "BTC"
FEES = nt.Fees(
    taker=nt.bps(4.0)
)  # Direct Python / validation.py; CLI reads FEE_MODEL / build_fee_model.


@nt.strategy
def trend(period: Annotated[int, nt.Choice(8, 12, 16)] = 12) -> nt.Strategy:
    average = ema(close, period)
    return (
        nt.Strategy("offline_trend")
        .long(enter=close > average, exit=close < average)
        .size(pct_equity=0.25)
    )


def load_data() -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    prices = 50_000 + 500 * np.cos(np.arange(360) / 7)
    opens = np.r_[prices[0], prices[:-1]]
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(len(prices))],
            "open": opens,
            "high": np.maximum(opens, prices) + 10,
            "low": np.minimum(opens, prices) - 10,
            "close": prices,
            "volume": np.full(len(prices), 100.0),
        }
    )


if __name__ == "__main__":
    strategy = trend()
    plan = strategy.inspect(timeframe=TIMEFRAME, symbol=SYMBOL)
    assert plan.traded_symbols == (SYMBOL,) and not plan.warnings
    result = nt.run(strategy, timeframe=TIMEFRAME, symbol=SYMBOL, fees=FEES, data=load_data())
    print(result.summary())
    print(result.diagnose()["diagnostics"])
