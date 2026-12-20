# Backtesting and sweeps

Backtesting, fees, tearsheets & sweeps: `docs/6-backtesting-and-results.md` (`6.1`–`6.3`)

## Backtest, Slicing & Fee Contracts

- **`start` / `end` / `duration`:** date-only `"YYYY-MM-DD"` spans the full UTC day when used as a `start=d, end=d` pair (`start` = `00:00:00Z`, `end` = end of UTC day); wall-clock `duration` (`"24h"`, `"7d"`, `"1d12h"`, `timedelta`) rejects bar counts (`"10b"`) and passing all three bounds. Both endpoints are inclusive. With `duration` alone the window ends at the latest local data timestamp or the current UTC time for adapter requests. Explicit `data=` is causally sliced before HTF resampling.
- **Fees & annualization:** `nt.Fees` supports negative maker rebates (down to `-0.0005` / `-5 bps`); for dynamic/tiered fees use `nt.TieredFeeModel` (CLI auto-discovers module-level `FEE_MODEL` or `build_fee_model(strategy, **params)`). Sharpe and Sortino use 252 sessions of 6.5 hours for intraday `AssetClass.EQUITY` bars (`from naughty.runner import AssetClass`) and 252 periods for daily equities. Longer equity bars and crypto use a 365.25-day calendar.

## Run and review

Use [minimal_offline.py](../examples/minimal_offline.py) to verify the environment on synthetic bars. For a measured run keep one configuration for baseline and candidates, including dates, bar stamps, symbols, capital, fees, funding, gap policy and fill model. Preserve the [input audit](data-integrity.md).

```python
res = nt.run(strat, **run_config)
print(res.summary())
diagnostics = res.diagnose()
```

For a parameterized template use `grid = nt.sweep(template, **run_config)`, optionally filtering impossible cells with `where=`. Review all `grid.results`, including inactive cells. Select with the agreed metric and direction, e.g. `grid.best(metric="sharpe", maximize=True)`. [Validate](validation.md) before claiming robustness.

Report revision, reproduction command, actual coverage, trades, exposure, net return, drawdown, turnover, commissions, funding, benchmark and [execution anomalies](diagnostics.md). Separate warmup from scored history. Record missing evidence. A synthetic run tests plumbing only.
