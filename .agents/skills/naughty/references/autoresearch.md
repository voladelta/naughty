# Autonomous strategy research

Use this workflow when the user requests autonomous experiments or asks to resume a campaign. Keep ordinary backtests and sweeps on the standard workflow. Research ends with a report. Never start paper trading, a signal feed or live execution from this loop.

Follow the user's research direction by default. Keep their thesis and constraints fixed even when execution is autonomous. When the user delegates market or hypothesis selection, use [edge discovery](edge-discovery.md) only for those open choices. For example, “find an edge on BNB” leaves the mechanism open and fixes the instrument. On resume, preserve the recorded mandate and frozen protocol.

## Set up a reproducible baseline

Reuse project conventions or copy the campaign templates in `assets/research/` into a new `research/<campaign>/` directory. Complete [program.md](../assets/research/program.md) and [manifest.json](../assets/research/manifest.json). For a sequential fixed-baseline search, set [gates.json](../assets/research/gates.json) and follow the journal commands in program.md. [campaign.py](../assets/research/campaign.py) reserves attempts, recovers completed runs and exports results.tsv. [compare.py](../assets/research/compare.py) checks matched ledgers, chronological folds and paired uncertainty. Record any additional gates and the final decision in progress.md.

The optional [evaluator](../assets/research/evaluate.py) checks a frozen development Parquet snapshot against its digest and holdout boundary, then writes diagnostics, trades, equity, watched signals and a return ledger per trial. Use trusted single-symbol bar strategies without adapters and UTC close timestamps. Pin a common `score_start` after sufficient warmup. Earlier bars initialize indicators without contributing trades or returns. Independently [audit coverage](data-integrity.md) before scoring. Preserve the baseline and each revision separately from the current best `strategy.py`.

Before scoring, fix the data snapshot, point-in-time universe, timeframe, costs, risk limits, development folds, minimum meaningful improvement and validation gates. Reserve a final chronological holdout outside the search data. Resolve missing material constraints with the user. Keep the evaluator and data boundaries outside the editable strategy.

Run the baseline through the same checks as candidates. On resume, check the saved revision and data against the record, reconcile unfinished trials and restore the remaining budget. Reserve a unique trial ID, hypothesis, parent and immutable source in the checkpoint before launching each attempt. An interrupted attempt consumes budget. Recover completed evidence before advancing and record missing results as errors. A restart never resets the trial count.

## Protect the evidence

- **Carry history forward.** Link related campaigns in `progress.md`, including abandoned branches and previously opened holdouts. Include all scored alternatives that informed selection in multiple-testing checks. Pool only comparable return series and disclose gaps. Never reuse an opened holdout as fresh evidence.
- **Screen cheaply.** An optional vectorized screen may precede step 2 on development data. Match the universe, signal lag, costs and funding rules. Log every screen, including rejects. Confirm each finalist with `nt.run` or `nt.sweep` before promotion or holdout access.
- **Identify duplicates.** Compare aligned signals and net return paths separately under the same protocol. Keep every row in `results.tsv` and link duplicates and replays to the original trial. Report attempts, distinct signals and distinct return paths separately. Use the evaluator’s signals_sha256 and returns_sha256 on matching clocks. Raw rule signals exclude sizing, risk overlays and custom telemetry. Missing hashes mean unknown. Identical scores alone cannot establish duplication.
- **Reconcile finalists.** Independently reconstruct equity from fills and market data. Check signal and fill times, signed quantities, funding on positions held at settlement, fees, slippage and terminal holdings or unwind costs. Compare the full equity path with Naughty and any screen using tolerances fixed before scoring. Block promotion and holdout access until material discrepancies are resolved.

For simple single-symbol market trades, run the [trial checker](../scripts/reconcile_equity.py) from the skill directory with your frozen tolerance.

```sh
uv run python scripts/reconcile_equity.py /path/to/evidence/T001 --bars /path/to/development.parquet --atol 0.01
```

It infers one entry and at most one exit per position, checks close prices at instrument precision and positive volume, recomputes taker fees and matches every equity mark and terminal quantity. Supply UTC close bars with explicit sparse funding_settlement when funding is present. Null and NaN settlement rates represent no payment. Audit expected settlement times separately. Funding uses a finite positive mark_px when supplied and otherwise the closing price. On ordinary bars the engine marks equity, settles funding on carried inventory, then processes fills. The final sample includes terminal cash flows. Inspect the evaluator’s [signal replay](execution-semantics.md#replaying-market-entries) and investigate failed or manual checks. Price agreement alone cannot prove execution at a completed close.

For delayed data, partial fills, custom costs or other execution models, provide independently ordered events for a linear unit contract using `scripts/reconcile_equity.py events.csv --capital 100000 --atol 0.01`. Verify sample coverage, settlement order and final inventory independently. Adapt the accounting for inverse contracts, portfolios or external cash flows.

## Run one experiment at a time

1. When hypothesis selection is delegated, use the evidence so far to weigh the [economic premise](edge-discovery.md), what the next test could teach and which alternative it would displace. State a falsifiable hypothesis and the expected change. Save a reproducible candidate based on a known trial. Keep unrelated user edits intact.
2. Follow [backtesting](backtesting.md) and [validation](validation.md). Run `uv run python evaluate.py candidate.py --check-only` in the copied campaign before spending a slot. Inspect the plan, run `nt.run` or `nt.sweep` on development data, then check trades and OMS diagnostics. Record broken runs as errors and diagnose them separately from poor performance.
3. Compare against the incumbent on identical folds and costs. Use the agreed statistical checks, walk-forward evaluation and cost stress. Treat every fold used for selection as development data. For noisy differences, compare paired fold outcomes or block-bootstrap the return differences. For stochastic tests use the same prespecified seeds for both candidates. Repeating an identical deterministic backtest adds no evidence.
4. Keep a candidate only if it clears every required gate and the improvement exceeds both the agreed margin and measurement uncertainty. Otherwise retain the incumbent. Mark ambiguous results inconclusive. Never relax a gate to manufacture a winner.
5. Use the journal export or append one [results row](../assets/research/results.tsv) per attempt, including each sweep cell. Record the trial ID, parent, hypothesis, revision or patch, parameters, reproduction command, scores, gate outcomes, decision and evidence path. Save compatible return series across sweeps and researchers with `nt.validation.ReturnLedger`, including losers. Account for the full search in multiple-testing checks. Keep errors in the log even when no returns exist.
6. Update the best strategy and [progress record](../assets/research/progress.md) before continuing or handing off. Record budget use, elapsed time and trial counts. Honor all user limits.

If progress stalls, check execution errors, data alignment, measurement uncertainty and duplicate designs. See [optional coordination](research-coordination.md) for independent design passes, restarts and shared budgets.

## Close the campaign

Stop at the agreed limit, when the goal is met or when no credible test remains within budget. Recheck the selected candidate against the full campaign. If it qualifies, freeze it and evaluate the sealed holdout once. Report failure without tuning or trying another candidate on that holdout. If no candidate qualifies, leave the holdout sealed.

Use the [report template](../assets/research/report.md) to report baseline versus selected results, trial counts, resource use, failed gates, uncertainty, holdout status and reproduction paths. State explicitly when no improvement was verified.
