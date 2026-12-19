# Autonomous strategy research

Use this workflow when the user requests autonomous experiments or asks to resume a campaign. Keep ordinary backtests and sweeps on the standard workflow. Research ends with a report. Never start paper trading, a signal feed or live execution from this loop.

## Set up a reproducible baseline

Reuse project conventions or copy the campaign templates in `assets/research/` into a new `research/<campaign>/` directory. Complete [program.md](../assets/research/program.md) and [manifest.json](../assets/research/manifest.json). The optional [evaluator](../assets/research/evaluate.py) checks a frozen development Parquet snapshot against its digest and holdout boundary, then writes diagnostics and a return ledger per trial. Use trusted single-symbol bar strategies without adapters and UTC close timestamps. Pin a common `score_start` after sufficient warmup. Earlier bars initialize indicators without contributing trades or returns. Independently [audit coverage](data-integrity.md) before scoring. Preserve the baseline and each revision separately from the current best `strategy.py`.

Before scoring, fix the data snapshot, point-in-time universe, timeframe, costs, risk limits, development folds, minimum meaningful improvement and validation gates. Reserve a final chronological holdout outside the search data. Resolve missing material constraints with the user. Keep the evaluator and data boundaries outside the editable strategy.

Run the baseline through the same checks as candidates. On resume, check the saved revision and data against the record, reconcile unfinished trials and restore the remaining budget. A restart never resets the trial count.

## Protect the evidence

- **Carry history forward.** Link related campaigns in `progress.md`, including abandoned branches and previously opened holdouts. Include all scored alternatives that informed selection in multiple-testing checks. Pool only comparable return series and disclose gaps. Never reuse an opened holdout as fresh evidence.
- **Screen cheaply.** An optional vectorized screen may precede step 2 on development data. Match the universe, signal lag, costs and funding rules. Log every screen, including rejects. Confirm each finalist with `nt.run` or `nt.sweep` before promotion or holdout access.
- **Identify duplicates.** Compare aligned signals and net return paths separately under the same protocol. Keep every row in `results.tsv` and link duplicates and replays to the original trial. Report attempts, distinct signals and distinct return paths separately. Identical scores alone cannot establish duplication.
- **Reconcile finalists.** Independently reconstruct equity from fills and market data. Check signal and fill times, signed quantities, funding on positions held at settlement, fees, slippage and terminal holdings or unwind costs. Compare the full equity path with Naughty and any screen using tolerances fixed before scoring. Block promotion and holdout access until material discrepancies are resolved.

For a single linear symbol with unit multiplier, run `uv run python scripts/reconcile_equity.py events.csv --capital 100000 --atol 0.01` from the skill directory using your own initial capital and fixed tolerance. See [event CSV fields](../scripts/reconcile_equity.py). Supply one independent mark for every engine equity sample, verify the timestamps and count, and reconcile terminal quantity. This checks arithmetic on supplied events. Separately verify fill plausibility, missing events and settlement order. Adapt the accounting for inverse contracts, portfolios or external cash flows.

## Run one experiment at a time

1. State a falsifiable hypothesis and the expected change. Save a reproducible candidate based on a known trial. Keep unrelated user edits intact.
2. Follow [backtesting](backtesting.md) and [validation](validation.md). Inspect the plan, run `nt.run` or `nt.sweep` on development data, then check trades and OMS diagnostics. Record broken runs as errors and diagnose them separately from poor performance.
3. Compare against the incumbent on identical folds and costs. Use the agreed statistical checks, walk-forward evaluation and cost stress. Treat every fold used for selection as development data. For noisy differences, compare paired fold outcomes or block-bootstrap the return differences. For stochastic tests use the same prespecified seeds for both candidates. Repeating an identical deterministic backtest adds no evidence.
4. Keep a candidate only if it clears every required gate and the improvement exceeds both the agreed margin and measurement uncertainty. Otherwise retain the incumbent. Mark ambiguous results inconclusive. Never relax a gate to manufacture a winner.
5. Append one [results row](../assets/research/results.tsv) per attempt, including each sweep cell. Record the trial ID, parent, hypothesis, revision or patch, parameters, reproduction command, scores, gate outcomes, decision and evidence path. Save compatible return series across sweeps and researchers with `nt.validation.ReturnLedger`, including losers. Account for the full search in multiple-testing checks. Keep errors in the log even when no returns exist.
6. Update the best strategy and [progress record](../assets/research/progress.md) before continuing or handing off. Record budget use, elapsed time and trial counts. Honor all user limits.

If progress stalls, check execution errors, data alignment, measurement uncertainty and duplicate designs. See [optional coordination](research-coordination.md) for independent design passes, restarts and shared budgets.

## Close the campaign

Stop at the agreed limit, when the goal is met or when no credible test remains within budget. Recheck the selected candidate against the full campaign. If it qualifies, freeze it and evaluate the sealed holdout once. Report failure without tuning or trying another candidate on that holdout. If no candidate qualifies, leave the holdout sealed.

Use the [report template](../assets/research/report.md) to report baseline versus selected results, trial counts, resource use, failed gates, uncertainty, holdout status and reproduction paths. State explicitly when no improvement was verified.

Methodology adapted from [autoresearch](https://github.com/karpathy/autoresearch) and [Scaling Laws for Autoresearch Agents](https://nonlinearity.net/autoresearch-scaling/index.html).
