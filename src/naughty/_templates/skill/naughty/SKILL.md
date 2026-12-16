---
name: naughty
description: >-
  naughty (Python 3.15 trading DSL on NautilusTrader v2). Use when authoring
  nt.Strategy ASTs, backtesting or sweeping parameters, running validation gates,
  conducting autonomous strategy research (autoresearch), or operating paper/live/signal-feed runs.
---

# `naughty` Agent Skill

`naughty` (`import naughty as nt`) compiles one immutable, strictly causal `nt.Strategy` AST into native NautilusTrader v2 strategies across backtest, sweep, validation, paper, signal-feed, and live runs.

## Workflow

0. **Gate on user intent before writing code:**
   - **Discuss / explore:** stay in conversation; do not write code or files until asked to build.
   - **Build from informal or ambiguous intuition:** translate into quant concepts and concrete mechanics via [references/trader-to-quant.md](references/trader-to-quant.md), then confirm with the user before coding.
   - **Build with exact terms and clear mechanics:** proceed directly to step 1.
   - **Explicit autoresearch request:** after resolving intent above, follow [references/autoresearch.md](references/autoresearch.md). Repeat steps 1–4 within the research budget and stop before deployment.
1. **Author AST & attach adapters:** Build `nt.Strategy` (or `@nt.strategy` template) and attach data feeds with `.use(...)`.
2. **Validate statically first:** Run `plan = strat.inspect(timeframe=...)` (or `naughty run dry`). Done when `plan` succeeds with expected `traded_symbols`, `reference_symbols`, `required_streams`, `min_resolution`, and no unresolved warnings.
3. **Run backtest or sweep:** Execute `nt.run(strat, timeframe=...)` or `nt.sweep(template, timeframe=..., where=...)` (or `naughty backtest` / `naughty sweep`). For sweeps, select `res = grid.best()` or iterate `grid.results`. Done when `res.summary()` and `res.diagnose()` confirm expected trades and zero OMS anomalies.
4. **Gate overfitting:** Run Layer-1 (`res.validate(n_trials=...)`, `grid.dsr()`, `grid.rademacher()`, `grid.pbo()`, `grid.plateau()`) and Layer-2 (`nt.mcpt`, `nt.walk_forward`, `nt.stress_test`). Done when statistical and cost-stress gates hold.
5. **Verify parity & deploy:** For custom UDFs, stateful ops, or multi-sleeve models, require `parity = nt.verify_parity(...)` with `parity.passed and parity.trade_parity_checked` (inspect `parity.warmup_trades_skipped` if skipped). Deploy via `nt.paper(...)` or `nt.signal_feed(...)` before `nt.live(..., confirm_live=True)`.

## Invariants

- **DSL boolean logic:** Combine `Expr[bool]` with `nt.all_of`, `nt.any_of`, `nt.not_`, `nt.when(c, v).otherwise(d)`, and `.as_float()` (`Expr.__bool__` raises `TypeError`; avoid Python `and`/`or`/`not`/`if expr:` and arithmetic on `Expr[bool]`).
- **Explicit units:** `pct=`, `Fees(...)`, and `RiskLimits(max_*_pct)` are **decimal ratios** (`0.02` = 2%, `nt.bps(1.0)` = `0.0001`); `offset=`, `be_offset`, `stop_slip_offset`, and `spread` are **quote price points**; `*_usd` and `allocated_capital` are **USD**.
- **Explicit price keyword:** Pass `pct=`, `offset=`, or `at=` to `Order.limit`, `Order.stop`, and Mode A `.stop_loss`/`.take_profit` (Mode A `.stop_loss`/`.take_profit` also accept directional `long_*`/`short_*` or `long=`/`short=`, separate from shared kwargs). `.trailing_stop` accepts only `pct=` or `offset=`, and Mode B `.stop_loss` rejects `at=`.
- **Scoping & causality:** Subscript leaves with `field["SYM"]` and scope compound exprs with `.on("SYM")`; apply `.tf(...)` once at `tf >= timeframe` and `.lag(n >= 1)`. TradFi adapter symbols are read-only `plan.reference_symbols`.
- **`.tf()` before `.cs.*`:** In Stage 2, write `expr.tf("1d").cs.rank()` so HTF sub-tapes align to the base-TF PIT universe mask.
- **Seasoning vs streak:** Use `nt.listing_age()` / `nt.Universe(min_age=...)` for monotonic listing seasoning (gap-immune); `nt.active_age()` advances across forward-filled bars within `ffill_limit` and resets to `0` once a bar is missing/non-finite; `nt.stale_bars()` counts consecutive forward-fills.
- **One intent mode:** Choose Mode A (`.long`/`.short` + `.size`) or Mode B (`.weights`), mutually exclusive.

## Router

Load only the branch needed for the current task. Full API signatures, internals, and exhaustive flags live in `docs/` (read `docs/<file>` directly in the `naughty` repo, or `https://github.com/voladelta/naughty/blob/main/docs/<file>` using `docs/README.md` to map numbered sub-pages to exact filenames, plus `naughty <cmd> --help` in scaffolded projects).

| Branch | Skill Reference (gotchas & contracts) | Canonical Docs (full spec) |
| :--- | :--- | :--- |
| Autonomous strategy experiments, research handoffs and reviews | [references/autoresearch.md](references/autoresearch.md) | `docs/7-validation-and-robustness.md` |
| Informal / chart / group-chat ideas -> quant concepts & primitives | [references/trader-to-quant.md](references/trader-to-quant.md) | `docs/10-glossary.md` |
| Expressions, aux stream units, `.cs.*`, session clocks, TA & custom UDFs | [references/dsl-and-streams.md](references/dsl-and-streams.md) | `docs/2-expression-dsl.md` (`2.1`–`2.5` via `docs/README.md`) |
| Mode A orders/exits/sizing, Mode B weights, PIT `Universe`, multi-sleeve, `@nt.strategy` | [references/strategy-and-pit.md](references/strategy-and-pit.md) | `docs/3-strategy-authoring.md`, `docs/4.2-order-management-mode-a-executor.md`, `docs/4.3-order-management-mode-b-executor-and-rebalancer.md` |
| Adapters, `nt.run`/`nt.sweep`, fees, tearsheets, Layer-1 & Layer-2 validation | [references/adapters-backtest-validation.md](references/adapters-backtest-validation.md) | `docs/5-data-adapters.md`, `docs/6-backtesting-and-results.md`, `docs/7-validation-and-robustness.md` |
| `nt.paper`, `nt.signal_feed`, `nt.live`, `RiskLimits`, `verify_parity`, ledger & CLI | [references/live-and-cli.md](references/live-and-cli.md) | `docs/1.1-getting-started-and-cli.md`, `docs/8-live-and-paper-trading.md` (`8.1`–`8.6`) |
| Copy-pasteable strategy & validation patterns | [references/blueprints.md](references/blueprints.md) | `docs/README.md` |
| Compiler runtime, tapes, checkpointing, risk invariants, glossary | *(read docs directly)* | `docs/4-compiler-and-execution-engine.md`, `docs/10-glossary.md` |
