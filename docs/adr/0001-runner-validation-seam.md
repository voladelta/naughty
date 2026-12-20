# ADR 0001: The runner/validation boundary

- Status: accepted
- Date: 2026-12-20

## Context

`naughty.runner` executes backtests, sweeps and sessions. `naughty.validation` builds
research workflows on top of that execution layer: walk-forward analysis re-runs
backtests, MCPT re-runs sessions on permuted bars, and stress testing re-runs with scaled
fees. The dependency between the two packages was implicit and bidirectional:

- runner modules imported `naughty.validation.stats` for statistics primitives;
- `runner/results.py` imported `WalkForwardResult` under `TYPE_CHECKING` and then detected
  it at runtime with `hasattr(item, "_oos_eq_ts")` probes when building a `ReturnLedger`;
- `validation/runner.py` imported about a dozen private runner symbols directly from
  five runner modules.

The `hasattr` probe meant a field rename in `WalkForwardResult` silently changed ledger
construction instead of failing at import or type-check time.

## Decision

1. `validation.stats` is a **leaf** statistics core. Runner modules may import it
   directly, and it must never import anything from `naughty.runner` or from the rest of
   `naughty.validation`.
2. The results seam is an explicit type. `runner/results.py` owns
   `LedgerSource` (a runtime-checkable protocol) and `LedgerRunSummary` (a frozen
   record). `ReturnLedger.from_runs` accepts `LedgerSource` and no longer knows about
   `WalkForwardResult`; `WalkForwardResult.ledger_summary()` implements the protocol.
3. The execution helpers that validation needs from runner are re-exported under public
   names by `runner/_validation_api.py`. That module is the single reviewed boundary;
   validation does not import runner internals from anywhere else.
4. Runner modules must not import `validation.runner` or `validation.permute`.

## Consequences

- The module graph is acyclic: `expr <- validation.stats <- {runner, validation.*}`.
  The package-level edge `runner -> validation` exists only through the `stats` leaf.
- A `WalkForwardResult` field rename now breaks `ledger_summary()` at type-check time,
  not `ReturnLedger.from_runs` silently at runtime.
- Importing `naughty.runner.results` no longer loads `naughty.validation.runner`.
- `runner/_validation_api.py` must be updated deliberately when validation starts
  needing another runner internal; it is the place to review that decision.
