# Autonomous strategy research

Use this workflow when the user requests autonomous experiments or asks to resume a campaign. Keep ordinary backtests and sweeps on the standard workflow. Research ends with a report. Never start paper trading, a signal feed or live execution from this loop.

## Set up a reproducible baseline

The lead agent owns the research record and decides when to change direction. Use the host's existing capabilities for sessions, delegation and accounting. A single agent can perform the entire loop. Do not build a supervisor or change the harness.

Reuse existing project conventions or keep these files under `research/<campaign>/`.

| File | Contents |
| --- | --- |
| `program.md` | Record the objective and metric direction, allowed edits, fixed evaluation rules, budget and stop conditions. |
| `strategy.py` | Keep the best verified strategy here. Preserve the original baseline and reproducible candidate revisions or patches separately. |
| `results.tsv` | Append one row per attempt, including rejected candidates, errors and individual sweep cells. |
| `progress.md` | Record the current best trial ID, evidence paths, remaining budget, unfinished work and holdout status. |

Before scoring, fix the data snapshot, point-in-time universe, timeframe, costs, risk limits, development folds, minimum meaningful improvement and validation gates. Reserve a final chronological holdout outside the search data. Resolve missing material constraints with the user. Keep the evaluator and data boundaries outside the editable strategy.

Run the baseline through the same checks as candidates. On resume, check the saved revision and data against the record, reconcile unfinished trials and restore the remaining budget. A restart never resets the trial count.

## Coordinate the search

- **Carry history forward.** Link related campaigns in `progress.md`, including abandoned branches and previously opened holdouts. Include all scored alternatives that informed selection in multiple-testing checks. Pool only comparable return series and disclose gaps. Never reuse an opened holdout as fresh evidence.
- **Invite independent designs.** When exploring a new architecture, give a fresh researcher the objective, available data, constraints, evaluation rules and remaining budget. Ask for a mechanism and a falsifying test before sharing incumbent code or prior verdicts. Use the full record to check for overlap before running the idea.
- **Screen cheaply.** An optional vectorized screen may precede step 2 on development data. Match the universe, signal lag, costs and funding rules. Log every screen, including rejects. Confirm each finalist with `nt.run` or `nt.sweep` before promotion or holdout access.
- **Identify duplicates.** Compare aligned signals and net return paths separately under the same protocol. Keep every row in `results.tsv` and link duplicates and replays to the original trial. Report attempts, distinct signals and distinct return paths separately. Identical scores alone cannot establish duplication.
- **Reconcile finalists.** Independently reconstruct equity from fills and market data. Check signal and fill times, signed quantities, funding on positions held at settlement, fees, slippage and terminal holdings or unwind costs. Compare the full equity path with Naughty and any screen using tolerances fixed before scoring. Block promotion and holdout access until material discrepancies are resolved.

## Run one experiment at a time per researcher

1. State a falsifiable hypothesis and the expected change. Save a reproducible candidate based on a known trial. Keep unrelated user edits intact.
2. Follow [backtesting and validation](adapters-backtest-validation.md). Inspect the plan, run `nt.run` or `nt.sweep` on development data, then check trades and OMS diagnostics. Record broken runs as errors and diagnose them separately from poor performance.
3. Compare against the incumbent on identical folds and costs. Use the agreed statistical checks, walk-forward evaluation and cost stress. Treat every fold used for selection as development data. For noisy differences, compare paired fold outcomes or block-bootstrap the return differences. For stochastic tests use the same prespecified seeds for both candidates. Repeating an identical deterministic backtest adds no evidence.
4. Keep a candidate only if it clears every required gate and the improvement exceeds both the agreed margin and measurement uncertainty. Otherwise retain the incumbent. Mark ambiguous results inconclusive. Never relax a gate to manufacture a winner.
5. Append the trial ID, parent, hypothesis, revision or patch, parameters, reproduction command, scores, gate outcomes, decision and evidence path. Save compatible return series across sweeps and researchers with `nt.validation.ReturnLedger`, including losers. Account for the full search in multiple-testing checks. Keep errors in the log even when no returns exist.
6. Update the best strategy and progress record before continuing or handing off. Track cumulative generated tokens (reasoning plus output when exposed) separately from cached input and cost. If unavailable, record elapsed time and experiments. Honor all user limits.

## Diagnose a plateau

Choose an intervention from the evidence. There is no fixed turn count for a restart.

- **Repeated variants or recycled conclusions.** Save progress and, when supported, start a fresh researcher with the program, code, trial evidence and remaining budget. Leave out chat history and compressed opinions. Write “trial 42 reduced fold Sharpe from 1.42 to 1.18” instead of “volatility filters never work.” If fresh sessions are unavailable, leave a resumable checkpoint and continue only while useful work remains.
- **Fresh attempts still use the same design.** Ask an independent reviewer for a single read-only assessment of the objective, code and measurements. Request a different mechanism, its failure mode and the cheapest discriminating test. Evaluate the proposal through the same loop. When working solo, do a separate design pass and disclose its lack of independence.
- **Promising ideas fail to execute.** Isolate the failing step, inspect diagnostics and use available tools to reproduce it. Report missing capabilities if blocked.
- **Scores fluctuate more than the gains.** Check data alignment and uncertainty before spending more trials. Leave the incumbent unchanged if the comparison remains unresolved.

When parallel work is available and authorized, give small peer groups distinct hypotheses and isolated workspaces. Split the shared budget, use unique trial IDs and merge every result. Share reproducible improvements after verification without forcing everyone onto one design.

## Close the campaign

Stop at the agreed limit, when the goal is met or when no credible test remains within budget. Recheck the selected candidate against the full campaign. If it qualifies, freeze it and evaluate the sealed holdout once. Report failure without tuning or trying another candidate on that holdout. If no candidate qualifies, leave the holdout sealed.

Report baseline versus selected results, trial counts, resource use, failed gates, uncertainty, holdout status and reproduction paths. State explicitly when no improvement was verified.

Methodology adapted from [autoresearch](https://github.com/karpathy/autoresearch) and [Scaling Laws for Autoresearch Agents](https://nonlinearity.net/autoresearch-scaling/index.html).
