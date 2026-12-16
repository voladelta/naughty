# crypto-sharpe2 research program

## Objective

Find a crypto trading strategy with net-of-fees Sharpe ratio at least 2.0 without violating naughty's causality, validation, or cost-stress gates. Research ends with a report. Do not start paper trading, signal-feed, or live execution.

## Fixed evaluation contract

- Venue/data: Binance Vision USD-M perpetual klines, USDT-quoted perpetuals only, stablecoin bases and quarterly delivery contracts excluded through `nt.BinanceSymbolFilter.usdt_perps()`.
- Adapter: `nt.Binance(market="usdm", include_funding=True, symbol_filter=nt.BinanceSymbolFilter.usdt_perps())`; candidates using open interest may set `include_oi=True`, `oi_lag="5m"`, `oi_max_age="20m"`.
- Timeframe: `4h` unless a documented hypothesis requires `1h`; mixed-timeframe expressions must use causal `.tf(...)` and `.lag(...)`.
- Development window: 2023-01-01 through 2025-12-31 UTC. This is the only optimization/selection window.
- Sealed holdout: 2026-01-01 through 2026-12-01 UTC. Do not evaluate it during research or replication. The lead may evaluate exactly one frozen qualifying candidate once at campaign close.
- Costs: adapter default USD-M maker/taker fees and spread model; report fee drag. Stress must include at least 2x fees/slippage through `nt.stress_test`.
- Annualization: naughty crypto default (`365.25d`).
- Required hygiene: `strat.inspect(...)` passes, nonzero trades, zero OMS anomalies in `res.diagnose()`, no look-ahead or future-data streams.
- Required selection gates for a qualifying candidate: development net Sharpe >= 2.0, sufficient trade count for the mechanism, positive walk-forward aggregate or clearly robust fold profile, `nt.stress_test(...).survives_2x` true or explicitly justified borderline result, and sweep-level multiple-testing evidence when parameters were swept (`effective_trials`, `dsr`, `pbo`, and plateau where applicable). A single unvalidated high Sharpe is not a winner.
- Minimum meaningful improvement: +0.15 net Sharpe over baseline on identical development data and costs, exceeding obvious noise/uncertainty.

## Budget and stop conditions

- Parallel researchers: up to 10 independent hypothesis lanes, each with unique trial prefix.
- Per-researcher budget: at most 6 meaningful candidate iterations/sweeps, prioritizing one mechanism per lane.
- Stop when a candidate clears every gate, when budget is exhausted, or when no credible discriminating test remains.

## Required records

Append every attempt, including failures and individual sweep cells, to a lane-local `results.tsv`. Each researcher reports artifact paths, exact reproduction command, gate outcomes, and branch name. The lead merges results into this campaign directory.
