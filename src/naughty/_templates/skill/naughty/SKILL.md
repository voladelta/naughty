---
name: naughty
description: >-
  Author, validate, backtest, parameter-sweep, tearsheet, and paper/live-deploy
  declarative trading strategies using naughty (Python 3.15 DSL on NautilusTrader v2
  with Hyperliquid, Binance, 0xArchive, and TradFi adapters). Use when writing,
  refactoring, debugging, optimizing, or deploying single-asset, microstructure,
  cross-venue (TradFi -> Hyperliquid), multi-timeframe, point-in-time (PIT) universe /
  cross-sectional, or multi-leg spread strategies with naughty.
---

# `naughty` Agent Skill

`naughty` (`import naughty as nt`) compiles immutable, strictly causal `Expr[float]` / `Expr[bool]` DAGs into native NautilusTrader v2 `Strategy` instances across backtests (`nt.run` / `nt.sweep`), paper (`nt.paper`), signal-feed (`nt.signal_feed`), and live execution (`nt.live`).

## Workflow

1. **Author AST & attach adapters:** Compose OHLCV, aux stream, and reference-symbol expressions on `nt.Strategy` (or `@nt.strategy`) and attach `.use(...)`.
2. **Validate statically before loading data:** Call `plan = strat.inspect(timeframe=...)` (or `naughty run dry`). Check `traded_symbols`, `reference_symbols`, `required_streams`, `min_resolution`, and `warnings`. Uncovered streams or missing `"tick"` capability raise `CompilationError` immediately.
3. **Backtest or sweep:** Call `nt.run(strat, timeframe=...)` or `nt.sweep(template, timeframe=..., where=...)` (or `naughty backtest` / `naughty sweep`).
4. **Gate overfitting:** Inspect `res.summary()` / `res.diagnose()` / `res.tearsheet(...)`, then run Layer-1 (`res.validate(n_trials=...)`, `grid.dsr()`, `grid.rademacher()`, `grid.pbo()`, `grid.plateau()`) and Layer-2 (`nt.mcpt`, `nt.walk_forward`, `nt.stress_test`).
5. **Verify parity & deploy:** Run `nt.verify_parity(...)` for custom UDFs, stateful ops, or multi-sleeve models, then deploy via `nt.paper(...)` / `nt.signal_feed(...)` before `nt.live(..., confirm_live=True)`.

## Non-Negotiable Guardrails

- **No Python booleans or bool arithmetic on `Expr`:** `Expr.__bool__` raises `TypeError`. Never use `and`, `or`, `not`, `if expr:`, `min()`, `max()`, or `+`/`-`/`*`/`/` on `Expr[bool]`. Use `nt.all_of`, `nt.any_of`, `nt.not_`, `nt.when(c, v).otherwise(d)`, and `.as_float()`.
- **Ratio vs price-point vs USD units:** `pct=`, `long_pct=`/`short_pct=`, `Fees(...)`, and `RiskLimits(max_*_pct)` are **decimal ratios** (`0.02` = 2%, `nt.bps(1.0)` = `0.0001`). `offset=`, `be_offset`, `stop_slip_offset`, and `spread` are **quote price points**. `*_usd` fields and `allocated_capital` are **USD**.
- **Explicit price keyword:** `Order.limit()`, `Order.stop()`, `.stop_loss()`, `.take_profit()`, and `.trailing_stop()` require explicit `pct=`, `offset=`, or `at=` (Mode A also accepts directional `long_*`/`short_*` or `long=`/`short=`; never mix shared and directional kwargs).
- **Scoping & causality:** Use `field["SYM"]` on leaf streams only and `.on("SYM")` on compound expressions. Never nest `.tf()`, use sub-base `.tf()`, re-bind `.on()`, or pass `.lag(n)` with `n < 1`. TradFi adapter symbols are always `tradeable=False` (`plan.reference_symbols`).
- **`.tf()` before `.cs.*`:** In Stage 2, always write `expr.tf("1d").cs.rank()`, never `(expr.cs.rank()).tf("1d")` (`InvalidExprError`).
- **Seasoning vs streak:** Use `nt.listing_age()` / `nt.Universe(min_age="30d")` for monotonic listing seasoning (never resets on gaps). `nt.active_age()` resets to `0.0` on any gap; `nt.stale_bars()` counts consecutive forward-filled bars.
- **Mode A vs Mode B:** Mutually exclusive (`.long`/`.short` + `.size` vs `.weights`).

## Router

Load only the reference file needed for the current task. Full architecture, exhaustive signatures, and internals live in `docs/` (read `docs/<file>` directly in the `naughty` repo, or `https://github.com/voladelta/naughty/blob/main/docs/<file>` and `naughty <cmd> --help` in scaffolded projects).

| Task | Skill Reference | Canonical Docs |
| :--- | :--- | :--- |
| Streams, aux units, `.cs.*`, session clocks, TA & custom UDFs | [references/dsl-and-streams.md](references/dsl-and-streams.md) | `docs/2-expression-dsl.md` (`2.1`–`2.5`) |
| Mode A orders/exits/sizing, Mode B weights, PIT `Universe`, multi-sleeve, `@nt.strategy` | [references/strategy-and-pit.md](references/strategy-and-pit.md) | `docs/3-strategy-authoring.md` (`3.1`–`3.4`), `docs/4.2`–`4.3` |
| Adapters (`Hyperliquid`, `Binance`, `OxArchive`, `TradFi`), `nt.run`/`sweep`, fees, tearsheets, validation | [references/adapters-backtest-validation.md](references/adapters-backtest-validation.md) | `docs/5-data-adapters.md`, `docs/6-backtesting-and-results.md`, `docs/7-validation-and-robustness.md` |
| `nt.paper`, `nt.signal_feed`, `nt.live`, `RiskLimits`, `verify_parity`, ledger & CLI | [references/live-and-cli.md](references/live-and-cli.md) | `docs/1.1-getting-started-and-cli.md`, `docs/8-live-and-paper-trading.md` (`8.1`–`8.6`) |
| Copy-pasteable strategy & validation patterns | [references/blueprints.md](references/blueprints.md) | `docs/README.md` |
| Compiler runtime, tapes, checkpointing, risk invariants, glossary | *(go straight to docs)* | `docs/4-compiler-and-execution-engine.md`, `docs/10-glossary.md` |
