# Adapters, Backtesting, Sweeps & Validation Reference

Read canonical docs for full adapter parameters, data preparation, metrics, and validation math:
- Adapters: `docs/5-data-adapters.md` (`5.1` base, `5.2` Hyperliquid, `5.3` Binance, `5.4` OxArchive, `5.5` TradFi)
- Backtesting, fees, tearsheets & sweeps: `docs/6-backtesting-and-results.md` (`6.1`–`6.3`)
- Validation & robustness: `docs/7-validation-and-robustness.md` (`7.1` Layer 1, `7.2` Layer 2)

## Pluggable Adapters (`nt.*` / `naughty.adapters`)

- **`nt.Hyperliquid(hip3=True, environment="mainnet"|"testnet", fee_preset=...)`:** perps + HIP-3 (`fee_preset`: `"retail_tt"`, `"median_tt"`, `"conserv_tm"`, `"vip_tt"`). Exposes `.discover_universe(...)`, `.fetch_listing_timestamps_ms(...)`, `.fetch_all_asset_ctxs(...)`, and `< 1m` (`5s`) live trade-bar synthesis.
- **`nt.Binance(market="usdm"|"coinm"|"spot", cache_dir=None, fees=None, fee_preset=None, include_funding=True, include_daily=False, symbols=None)`** (alias `nt.BinanceVision`): free `data.binance.vision` klines (bar-close UTC ns, exposes `nt.stream("quote_vol")`) + snapped 4h/8h funding + offline Parquet cache + live/paper Nautilus factories (`BINANCE_FEE_PRESETS` includes `"tradfi_perp"` 0/4 bps).
- **`nt.OxArchive(api_key=None, cache_dir=None, legacy_nq_dir=None, *, bars_dir=None, deriv_dir=None, symbols=None, poll_interval_secs=60.0)`:** microstructure/derivatives streams (`oi`, `premium`, `buy_vol`/`sell_vol`, `bid_sz`/`ask_sz`, `l1_depth_usd`, `liq_*_usd`, `force_cancels`, extended positioning/order-flow), native `1m`/`>=1h` fast paths, live liquidation WS & REST polling.
- **`nt.ParquetTradFi(dir_or_map, *, symbols=None, default_tf="1d")` / `nt.YahooTradFi(...)` / `nt.TradFi(...)`:** always `tradeable=False` (`plan.reference_symbols`), causally backward-aligned (`ref_ts <= bar_ts`). Pass an explicit dict map to mix `1h` futures (`NQ=F`) with `1d` volatility indices (`^VIX`, `^VXN`).
- **Generic live venues:** `NautilusVenue(venue, ...)` / `list_supported_nautilus_venues()` auto-discover installed Nautilus venues (`"okx"`, `"bybit"`, `"kraken"`, etc.).
- **Dynamic pool discovery:** Omit `symbol=`/`symbols=` on PIT/CS strategies so `Binance.discover_symbols()` / `OxArchive.discover_symbols()` load the full historical listed + delisted pool.

## Backtesting, Fees & Sweeps (`nt.run` / `nt.sweep`)

- **`nt.run(strat, *, data=None, timeframe, symbol=None, symbols=None, start=None, end=None, duration=None, missing_bar="ffill", ffill_limit=None, stale_position="flatten", capital=100_000.0, venue=None, fees=None, fee_model=None, observer=None, ...) -> BacktestResult`:** auto-loads from `.use(...)` adapters when `data=` is omitted; accepts Polars/pandas frames, dicts, `AdapterDataBundle`, or Nautilus `ParquetDataCatalog`.
- **Time slicing (`start`/`end`/`duration`):** date-only `"YYYY-MM-DD"` spans full UTC day; wall-clock `duration` (`"24h"`, `"7d"`, `"1d12h"`, `timedelta`) rejects bar units (`"10b"`) and passing all three of `start`+`end`+`duration`. Explicit `data=` is causally sliced before HTF resampling.
- **Fees & venues:** `nt.Fees(maker=..., taker=..., include_spread=False, stop_slip_offset=0.0, max_spread_bps=None)` (negative maker rebates allowed) or `nt.TieredFeeModel(nt.TieredFeeConfig(mode="flat"|"tiered"|"empirical_spread", ...))` (CLI auto-discovers module-level `FEE_MODEL` or `build_fee_model(strategy, **params)`). `VenueSpec` presets: `"HYPERLIQUID_HIP3"`, `"HYPERLIQUID_PERP"`, `"HYPERLIQUID"`, `"BINANCE_PERP"`, `"BINANCE_SPOT"`, `"BINANCE"`, `"BYBIT_PERP"`, `"EQUITY"`, `"NASDAQ"`, `"NYSE"`. Sharpe/Sortino auto-annualize `252d x 6.5h` RTH for `AssetClass.EQUITY` vs `365.25d` for crypto.
- **Diagnostics:** `res.summary()`, `res.diagnose()`, `res.stats()`, `res.monthly()`, `res.trades()`, `res.equity_curve()`, `res.watched()`, `res.drawdowns()`, `res.tearsheet(path=None, *, format="auto", theme="auto")`.
- **Sweeps:** `grid = nt.sweep(template, *, timeframe, where=..., max_workers=..., ...) -> SweepResult` with `.to_polars()`, `.best(metric=...)`, `.dsr()`, `.rademacher()`, `.pbo()`, `.plateau()`, `.to_ledger()`, `.export_returns()`.

## Statistical Validation (`naughty.validation`)

- **Layer 1 (instant, zero re-runs; all results have `.summary()` and JSON-safe `.to_dict()`):**
  - On `BacktestResult`: `res.validate(n_trials=..., n_boot=1000, n_sims=1000, n_blocks=6, seed=42)` (bundles `.psr()`, `.dsr()`, `.bootstrap()`, `.trade_mc()`, `.stability()`).
  - On `SweepResult` / multi-sweep `nt.validation.ReturnLedger`: `grid.dsr()`, `grid.rademacher()`, `grid.pbo(n_partitions=16)`, `grid.plateau("sharpe")`. Use `ReturnLedger.from_runs(...)` / `.save()` / `.load()` to evaluate multi-sweep campaigns jointly (including losers).
- **Layer 2 (engine re-simulation, top-level `nt.*`):**
  - `nt.mcpt(strategy_or_template, *, data=None, timeframe, n_perms=200, oos_start=None, seed=42, ...)` (Masters OHLCV permutation test; `"fixed"`, `"in_sample"`, or `"oos"`).
  - `nt.walk_forward(template, *, data=None, timeframe, n_splits=5, train_ratio=0.7, anchored=False, embargo_bars=0, warmup_bars=0, ...)` (`.oos_equity_curve()`, `.to_polars()`, `.wfe`).
  - `nt.stress_test(strategy, *, data=None, timeframe, multipliers=(1.0, 1.5, 2.0, 3.0), ...)` (`breakeven_multiplier`, `survives_2x`).
