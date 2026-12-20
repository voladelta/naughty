# Optional research coordination

Use existing host capabilities only when authorized. Delegate or start sessions only with explicit authorization. The lead owns the record and budget. A solo researcher can run the full campaign.

For a new architecture, give a fresh researcher the objective, available data, constraints, evaluation rules and remaining budget. Ask for a mechanism and a falsifying test before sharing incumbent code or prior verdicts. Check for overlap against the full record before running the idea.

Track cumulative generated tokens (reasoning plus output when exposed) separately from cached input and cost. If unavailable, record elapsed time and experiments. Honor all user limits.

## Diagnose a plateau

Choose an intervention from the evidence. There is no fixed turn count for a restart.

- **Repeated variants or recycled conclusions.** Save progress and, when supported, start a fresh researcher with the program, code, trial and screen evidence and remaining budget. Leave out chat history and compressed opinions. Write “trial 42 reduced fold Sharpe from 1.42 to 1.18” instead of “volatility filters never work.” If fresh sessions are unavailable, leave a resumable checkpoint and continue only while useful work remains.
- **Fresh attempts still use the same design.** Ask an independent reviewer for a single read-only assessment of the objective, code and measurements. Request a different mechanism, its failure mode and the cheapest discriminating test. Evaluate the proposal through the same loop. When working solo, do a separate design pass and disclose its lack of independence.
- **Promising ideas fail to execute.** Isolate the failing step, inspect diagnostics and use available tools to reproduce it. Report missing capabilities if blocked.
- **Scores fluctuate more than the gains.** Check data alignment, recent-fold decay versus quiet-regime dormancy and uncertainty before spending more trials. Leave the incumbent unchanged if the comparison remains unresolved.

When parallel work is available and authorized, give small peer groups distinct hypotheses and isolated workspaces. Split the shared engine and screen budgets, count all raw-forecast and vectorized screens, use unique trial IDs and merge every result (`campaign.py` is a single-writer SQLite journal whose `run` subcommand reserves and scores synchronously with sequential `T000..Tnnn` IDs—there is no separate `reserve` command—so either let the lead run `campaign.py run` sequentially on worker-authored candidate files, or have the lead pre-record each worker's trial ID, hypothesis and candidate digest before workers run unjournaled `evaluate.py` so crashed or failed worker attempts still consume budget, then recheck with `compare.py --extra-trials` at the combined campaign search count and pool verified completed ledgers at close. Use `campaign.py ledgers` for journaled trials and `compare.load_trial` plus the pre-recorded candidate digest for unjournaled worker outputs). Share reproducible improvements after verification without forcing everyone onto one design.
