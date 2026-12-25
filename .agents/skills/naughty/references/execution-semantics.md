# Trace a signal through execution

1. **Availability.** Trace one entry and one exit by symbol and UTC time. Verify the source observation and publication time, the aligned bar close, indicator warmup and lag. A final high, low or close cannot inform a decision at the start of that bar. Check higher-timeframe closes, reference alignment and stale values separately.
2. **Decision.** Record the signal, eligible universe, account state, sizing and risk checks at evaluation. In Mode A inspect competing entries, re-entry, session flatten and working-order expiry. In Mode B distinguish scheduled rebalances from emergency stops and forced exits.
3. **Submission.** Record order type, submission time, quantity after lot rounding, price after tick rounding, minimum notional, margin and venue bounds. Distinguish wall-clock expiry from bar counts. A submitted limit may never fill.
4. **Fill.** Identify the first executable event under the actual venue and fill model. Compare timestamps, prices, partial fills, cancellation and rejection events. Never infer an automatic next-open fill or reuse an earlier crossing inside the decision bar. Inspect event order when timestamps tie.
5. **Intrabar uncertainty.** OHLC cannot establish which barrier was crossed first. Check `VenueSpec.bar_execution` and `bar_adaptive_high_low_ordering`. Test sensitivity when stop and target both fall within the range. Get finer data if the conclusion depends on the path. At automatic resolution, Mode A post-only limit entries require tick support. Mode B post-only orders do not trigger this requirement. A bar-only parity pass cannot verify tick fills or queue behavior. Exercise tick plans on representative ticks.
6. **Accounting.** Check bracket activation, stop anchor, remaining size after scale-out and reduce-only exits. Distinguish synthetic bar-close stops from resting orders. Reconcile signed fills, fees, funding at settlement and marked terminal holdings. State whether liquidation costs are included. Compare with [diagnostics](diagnostics.md).

Look up the relevant state transition in `docs/4.2-order-management-mode-a-executor.md`, `docs/4.3-order-management-mode-b-executor-and-rebalancer.md` or `docs/4.5-instrument-primitives-and-quantization.md`.

## Replaying market entries

For market exits decided at the bar close, the default `reenter="on_reset"` blocks the closed side until
its entry signal is false on a **later flat bar** or the opposite side enters. A false entry on the exit bar does
not reset the lock. For example, after exiting on Monday, a true entry on
Tuesday is suppressed. A false Wednesday rearms that side for Thursday.
Resting SL or TP orders can fill **before** that bar’s strategy evaluation.
A false entry while already flat then resets the lock on the fill bar itself.
Check callback order when replaying such exits. The simple market replay excludes brackets.
The side lock alone does not block the opposite side. If both sides fire while flat and unlocked, the default `.entry_conflict("skip")` skips both. If one side is locked, the executor masks it before checking for a conflict. With `reenter="immediate"`, the next
eligible bar can enter without a reset. While holding, an exit takes
precedence over a same-side entry.

The [campaign evaluator](autoresearch.md) (`assets/research/evaluate.py`) compares expected entry and exit times and sides
with recorded position legs. Inspect `signal_check` in `result.json`. A failed
check reports the first difference or an invalid clock or signal. Manual
checks are required for weights, explicit risk exits, `on_opposite != "ignore"`,
`long_limit_levels`, `runtime_cls`, non-default `universe_spec`, and other
execution rules beyond simple market entries and exits.
Sizing, margin, or lot skips (`dust_skips`, `order_denials`, `order_rejections`,
or dynamic zero-size expressions) stay on the automatic `signal_check` path
even when skip counters are nonzero. A skip causes `status="failed"` only
if the recorded legs differ from the expected legs (`inconclusive` in
`compare.py`).
Review quantities, execution prices, costs and missing data separately.
