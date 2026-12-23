# Optional research coordination

Use existing host capabilities only when authorized. Delegate or start sessions only with explicit authorization. The lead owns the record and budget. A solo researcher can run the full campaign.

For a new architecture, give a fresh researcher the objective, available data, constraints, evaluation rules and remaining budget. Ask for a mechanism and a falsifying test before sharing incumbent code or prior verdicts. Check for overlap against the full record before running the idea.

Track cumulative generated tokens (reasoning plus output when exposed) separately from cached input and cost. If unavailable, record elapsed time and experiments. Honor all user limits.

## Blind discovery and collision recovery

Run hypothesis discovery in two stages so independent proposals do not inherit the incumbent design. Stage one asks `uv run python campaign.py brief --role discovery` for the objective, data boundary, constraints, budget and record summary, then a fresh researcher returns its own mechanism, falsifying control and cheapest discriminating test without seeing incumbent code or prior verdicts. Stage two checks the result against the full record with `uv run python campaign.py collision --mechanism carry --hypothesis "Funding predicts reversal" --control-ref T000`; only when the proposal collides with an existing trial, mechanism or control does the lead send targeted feedback (the exact overlapping mechanism, trial or control) and request a substitute. The first proposal in a clean slate receives no collision feedback. Count every proposal and screen, even abandoned ones, against the shared budget.

## Fixture-only worker staging

Give a worker only the fixture files it needs, not the campaign's live journal or frozen evidence. From the campaign directory, run `uv run python campaign.py fixture ../discovery-fixture --role discovery` with a new or empty output directory. The fixture contains synthetic observations, a role brief, campaign instructions, gates and manifests. Use it to test worker code. Only runs on the frozen development snapshot provide campaign evidence. Workers run tool calls with `workspace={files={...}}`, declare expected outputs in `artifacts={...}`, and declare a finite resource envelope in `allowance={requests, output_tokens, seconds}` (or the host's equivalent). Inspect `result.kind` before trusting output: a missing, malformed or rejected result is not a completed experiment. Whenever `result.usage.complete` is false, retain the full budget reservation for that attempt and record it as an error or incomplete attempt; never recycle a truncated attempt as if it were free. The lead copies verified worker artifacts into the campaign and evaluates them through `campaign.py run`, so worker-side compute cannot bypass the journal.

## Snapshot-bound parallel proposals

When parallel work is authorized, freeze one development snapshot and one record snapshot for the batch. Have workers propose mechanisms or candidate revisions independently against that fixed snapshot, then batch the proposals back to the lead. The lead evaluates them sequentially with `campaign.py run` in a single writer, preserving unique `T000..Tnnn` IDs and counting every proposal, failed candidate and screen. If the snapshot must change, start a new batch and do not mix proposals across snapshots.

## Reviewer routing vocabulary

Use a narrow universal reviewer vocabulary for routing the next test: `possible_duplicate`, `parameter_only`, `missing_control`, `confounded_exposure`, `unclear_execution`, `incomplete_provenance`, `low_independent_sample` and `ok`. A reviewer routes the next test by naming the flagged label and the cheapest discriminating action; the reviewer does not change frozen objectives, gates or protocol, does not promote candidates and does not open or inspect a sealed holdout. Record reviewer flags and responses in `progress.md` alongside the budget consumed, and treat `ok` as routing permission to proceed under the frozen gates rather than as a promotion decision.

## Diagnose a plateau

Choose an intervention from the evidence. There is no fixed turn count for a restart.

- **Repeated variants or recycled conclusions.** Save progress and, when supported, start a fresh researcher with the program, code, trial and screen evidence and remaining budget. Leave out chat history and compressed opinions. Write “trial 42 reduced fold Sharpe from 1.42 to 1.18” instead of “volatility filters never work.” If fresh sessions are unavailable, leave a resumable checkpoint and continue only while useful work remains.
- **Fresh attempts still use the same design.** Ask an independent reviewer for a single read-only assessment of the objective, code and measurements. Request a different mechanism, its failure mode and the cheapest discriminating test. Evaluate the proposal through the same loop. When working solo, do a separate design pass and disclose its lack of independence.
- **Promising ideas fail to execute.** Isolate the failing step, inspect diagnostics and use available tools to reproduce it. Report missing capabilities if blocked.
- **Scores fluctuate more than the gains.** Check data alignment, recent-fold decay versus quiet-regime dormancy and uncertainty before spending more trials. Leave the incumbent unchanged if the comparison remains unresolved.

When parallel work is available and authorized, give small peer groups distinct hypotheses and isolated workspaces. Split the shared engine and screen budgets, count all raw-forecast and vectorized screens, use unique trial IDs and merge every result (`campaign.py` is a single-writer SQLite journal whose `run` subcommand reserves and scores synchronously with sequential `T000..Tnnn` IDs—there is no separate `reserve` command—so either let the lead run `campaign.py run` sequentially on worker-authored candidate files, or have the lead pre-record each worker's trial ID, hypothesis and candidate digest before workers run unjournaled `evaluate.py` so crashed or failed worker attempts still consume budget, then recheck with `compare.py --extra-trials` at the combined campaign search count and pool verified completed ledgers at close. Use `campaign.py ledgers` for journaled trials and `compare.load_trial` plus the pre-recorded candidate digest for unjournaled worker outputs). Share reproducible improvements after verification without forcing everyone onto one design.
