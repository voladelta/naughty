---
name: naughty
description: >-
  Use for naughty (`import naughty as nt`, `naughty` CLI; Python 3.15 trading DSL on
  NautilusTrader v2) strategy design, authoring, review, debugging, market data audits,
  backtests, sweeps, validation, autonomous research, parity, paper trading, signal
  feeds and live operations.
---

# Naughty

Use `import naughty as nt`. Follow the requested task through its endpoint. Load only relevant links below.

## Choose the task

- **Discuss** the [mechanism](references/trader-to-quant.md), assumptions and falsifying evidence, using [edge discovery](references/edge-discovery.md) when markets or hypotheses are open. Keep exploration conversational. For builds, clarify material ambiguity that would change the experiment. State reversible defaults and proceed within delegated scope.
- **Discover factors** with [cross-market screening](references/factor-discovery.md). Measure event frequency, independent periods, peer coverage, and predictive power beyond simple controls before execution tuning.
- **Build or review** using [expressions and streams](references/dsl-and-streams.md), [strategy rules](references/strategy-authoring.md) or [point-in-time portfolios](references/pit-and-portfolios.md). Deliver inspected code or specific findings. Start with the [offline example](examples/minimal_offline.py).
- **Debug** by reproducing the symptom, checking [diagnostics](references/diagnostics.md) and [execution timing](references/execution-semantics.md), then verifying the fix against the original case.
- **Backtest or sweep** with [adapters](references/data-and-adapters.md) or explicit data. [Audit inputs](references/data-integrity.md) before scoring. Report [results](references/backtesting.md), assumptions and unexplained diagnostics.
- **Validate or optimize** with [applicable tests](references/validation.md). Count all scored alternatives. Distinguish exploratory winners from verified improvements.
- **Autoresearch** only when requested. Follow the [campaign protocol](references/autoresearch.md) through a reproducible report. Stop before deployment.
- **Prepare or operate** using [parity and operations](references/live-and-cli.md). Check parity for custom indicators, stateful operations and multi-sleeve models. Readiness ends with evidence and blockers. Start paper, signal feed or real execution only within explicit authorization for that mode. Check signal subscribers first. A gateway routing to a real account also requires live authorization.

## Invariants

- Choose Mode A (`.long`/`.short` plus `.size`), Mode B (`.weights`) or [Mode C](references/strategy-authoring.md#mode-c-position-policies) (`.policy`). Combine market expressions with `nt.all_of`, `nt.any_of`, `nt.not_` and `nt.when`. Python truth testing raises. Convert boolean expressions with `.as_float()` before arithmetic.
- Percentages and fee rates are decimal ratios (`0.02` means 2%). Price offsets use quote points. Preserve causality. Explicit bars default to close timestamps. Set `bar_timestamps="open"` for open stamps.
- Review unfamiliar strategy code before importing it. Even `naughty run dry` executes module code. Before loading data, call `strat.inspect(timeframe=tf)`. Bind known symbols with `symbol=` or a full `instruments=` map. For dynamic portfolios, inspect structurally first and repeat after discovery with the whole pool. An unbound dry run skips compilation. Use `--symbol` or `--symbols` to compile. Verify traded and reference symbols, streams, resolution, warmup and warnings against the intended run. Investigate discrepancies before interpreting results.

## Look up details

Prefer installed signatures, `naughty <cmd> --help` and matching source/tests. Search relevant sections via `docs/README.md` in a matching checkout or the [upstream index](https://github.com/voladelta/naughty/blob/main/docs/README.md). Check version differences against `nt.__version__`.
