# Backtesting and Results

Use `nt.run()` to backtest a concrete strategy and `nt.sweep()` to compare the variants of a template. Both inspect the strategy, prepare data, bind instruments and run compiled strategies on NautilusTrader's `BacktestEngine`.

## Run a local example

This example generates 320 hourly bars with UTC close timestamps in nanoseconds. It needs no adapter, credentials or market data downloads. The synthetic series demonstrates the API only.

```python
from typing import Annotated

import numpy as np
import polars as pl
import naughty as nt

rng = np.random.default_rng(13)
hours = np.arange(320)
close = 100 * np.exp(np.cumsum(0.003 * np.sin(hours / 18) + rng.normal(0, 0.008, 320)))
opening = np.r_[100.0, close[:-1]]
bars = pl.DataFrame({
    "ts_event": 1_704_067_200_000_000_000 + hours * 3_600_000_000_000,
    "open": opening,
    "high": np.maximum(opening, close) * 1.003,
    "low": np.minimum(opening, close) * 0.997,
    "close": close,
    "volume": np.full(320, 1000.0),
})

@nt.strategy
def crossover(
    fast: Annotated[int, nt.Choice(5, 10)] = 5,
    slow: Annotated[int, nt.Choice(20, 35)] = 20,
) -> nt.Strategy:
    f, s = nt.close.ema(fast), nt.close.ema(slow)
    return (
        nt.Strategy("crossover")
        .long(enter=f.crosses_above(s), exit=f.crosses_below(s))
        .size(pct_equity=0.5)
    )

inputs = dict(data=bars, symbol="BTC", timeframe="1h", venue="BINANCE_PERP")
result = nt.run(crossover(), **inputs)
print(result.summary())

grid = nt.sweep(crossover, **inputs, max_workers=1)
print(grid.to_polars())
```

Calling `crossover()` builds the default 5/20 variant. Passing `crossover` itself expands all four combinations. Both calls use the preset's maker and taker fees. These bars contain no funding observations, so the example incurs no funding cash flows.

## Next steps

- [Data preparation and backtest sessions](6.1-data-preparation-and-backtest-sessions.md) explains timestamp alignment, venue selection, funding and execution settings.
- [Results, metrics and tearsheets](6.2-results-metrics-and-tearsheets.md) shows how to reconcile trades, equity and costs and render a report.
- [Parameter sweeps](6.3-parameter-sweeps.md) covers filtering, worker selection and archiving all candidates.
- [Validation and robustness](7-validation-and-robustness.md) uses these same objects to evaluate selection bias and out-of-sample performance.

See the [runner API](../src/naughty/runner/__init__.py), [execution entry points](../src/naughty/runner/sweep.py) and [end-to-end validation tests](../tests/test_validation.py).
