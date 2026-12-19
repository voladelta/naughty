# Campaign mandate

- Objective, primary metric and direction, minimum meaningful change and uncertainty rule
- Baseline revision, editable files, forbidden changes, frozen evaluator and dependency lock
- Development snapshot and provenance, timezone, universe eligibility, gaps and delistings
- Execution timing, fees, slippage, funding, position limits and terminal treatment
- Fold boundaries, warmup, embargo, seeds, validation gates and reconciliation tolerances
- Prior searches, sealed holdout boundary, custodian and one-time release rule
- Budget units, stop conditions and error accounting

## Development harness

For a single symbol with complete UTC close-stamped bars, copy a trusted self-contained
candidate exposing `strategy` into this directory. Keep the holdout in a separate file
outside the search workspace. Set the example values in `manifest.json` before scoring,
including the development file digest from `sha256sum development.parquet`.
Use a bar strategy without attached adapters. The evaluator uses the BINANCE_PERP
preset and manifest fees. It rejects tick plans and observations available at or
after `holdout_start`. Pin `score_start` to the same first available bar for all
candidates, accounting for delayed `ts_init`. Earlier rows initialize indicators
without orders. The account starts flat at the scoring boundary. Reserve enough
history for the longest candidate, including sparse inputs and higher timeframes.
Check indicator readiness separately for sparse or custom calculations. If the
history is insufficient, extend the frozen snapshot and rerun all comparisons.

Run `uv run python evaluate.py strategy.py evidence/T001` here for each new trial.
Preserve each candidate and environment alongside its evidence. This evaluates one
development window. Define separate fixed manifests per fold if needed. Adapt the
harness before baseline for multiple symbols, other timestamps or custom costs.
