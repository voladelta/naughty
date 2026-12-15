# Adapters, Backtesting & Validation Gotchas

Read canonical docs for full adapter parameters, data preparation, metrics, and validation math:
- Adapters: `docs/5-data-adapters.md` (`5.1` base, `5.2` Hyperliquid, `5.3` Binance, `5.4` OxArchive, `5.5` TradFi)
- Backtesting, fees, tearsheets & sweeps: `docs/6-backtesting-and-results.md` (`6.1`–`6.3`)
- Validation & robustness: `docs/7-validation-and-robustness.md` (`7.1` Layer 1, `7.2` Layer 2)

## Adapter Contracts

- **Auto-loading:** omit `data=` in `nt.run` / `nt.sweep` to load from `.use(...)` adapters automatically.
- **Pool discovery caveat:** omitting `symbol=` / `symbols=` on PIT/CS strategies requests adapter discovery (`nt.Binance().discover_symbols()` or `nt.OxArchive().discover_symbols()`, instance methods). `OxArchive` uses configured symbols or local cache contents and `Binance` can fall back to cached coverage, so always verify historical coverage and pool size rather than assuming survivorship-free data.
- **TradFi reference feeds (`ParquetTradFi`, `YahooTradFi`, `TradFi`):** always `tradeable=False` (`plan.reference_symbols`) and causally backward-aligned (`ref_ts <= bar_ts`). Pass an explicit dict map to `ParquetTradFi` when mixing `1h` futures (`NQ=F`) with `1d` indices (`^VIX`, `^VXN`).
- **Binance 5m Open Interest & symbol filtering:** pass `include_oi=True` (opt-in, non-spot only) with optional `oi_lag="5m"` and `oi_max_age="20m"` to load daily Binance Vision `metrics` archives into the standard `nt.oi` stream (native coin units, strictly causal `oi_ts <= bar_ts - oi_lag`, stale readings emit `NaN`). Use `nt.BinanceSymbolFilter.usdt_perps()` (or `BinanceSymbolFilter(quote=..., perpetual_only=..., exclude_stablecoins=..., exclude=..., predicate=...)`) and/or `exclude_symbols=...` on `nt.Binance(...)` or inline kwargs on `adapter.discover_symbols(...)` to filter out quarterly delivery contracts (`_YYMMDD`), non-USDT quotes, stablecoin bases, and unwanted symbols; `catalog_symbols.json` stays raw so filtered and unfiltered instances share cache safely.
- **Binance live defaults:** `nt.Binance(market="usdm" | "coinm")` defaults to Isolated Margin per tradable symbol in live execution (`margin_type="isolated"`; pass `margin_type="cross"` or `futures_margin_types=...` to override). Mode A enforces directional instrument `PERCENT_PRICE` bounds on limit orders (`multiplierUp` for BUY, `multiplierDown` for SELL), and `Binance.fetch_percent_price_bounds(...)` queries live per-symbol filter bounds.
- **Generic live venues:** `from naughty.adapters import NautilusVenue, list_supported_nautilus_venues` (not top-level `nt.`) supports installed Nautilus venues (`"okx"`, `"bybit"`, `"kraken"`, etc.) alongside `nt.Hyperliquid` and `nt.Binance`.

## Backtest, Slicing & Fee Contracts

- **`start` / `end` / `duration`:** date-only `"YYYY-MM-DD"` spans the full UTC day; wall-clock `duration` (`"24h"`, `"7d"`, `"1d12h"`, `timedelta`) rejects bar counts (`"10b"`) and passing all three bounds. Explicit `data=` is causally sliced before HTF resampling.
- **Fees & annualization:** `nt.Fees` supports negative maker rebates; for dynamic/tiered fees use `nt.TieredFeeModel` (CLI auto-discovers module-level `FEE_MODEL` or `build_fee_model(strategy, **params)`). Sharpe/Sortino auto-annualize `252d x 6.5h` RTH for `AssetClass.EQUITY` (`from naughty.runner import AssetClass`) vs `365.25d` for crypto.

## Validation Workflow

- **Layer 1 (instant, zero re-runs; `.summary()` and JSON-safe `.to_dict()`):**
  - Single run: `res.validate(n_trials=..., seed=42)` (PSR, DSR, block bootstrap, trade MC, LOBO stability).
  - Sweep / multi-sweep campaign: `grid.effective_trials()` (Moskvina-Schmidt `N_eff`, admissible floor `r_min`, and `required_sharpe(years, bound="min"|"alpha"|"nominal")`), `grid.dsr()`, `grid.rademacher()`, `grid.pbo(n_partitions=16)`, `grid.plateau("sharpe")`. Persist and combine separate sweeps (including losers) with `nt.validation.ReturnLedger`.
- **Layer 2 (engine re-simulation):** `nt.mcpt(...)` (Masters OHLCV permutation: fixed, in-sample, or OOS via `oos_start=`), `nt.walk_forward(...)` (rolling/anchored with `embargo_bars` and `warmup_bars`), and `nt.stress_test(...)` (fee/slippage multipliers, `breakeven_multiplier`, `survives_2x`).
