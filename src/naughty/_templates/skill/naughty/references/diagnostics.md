# Investigate unexpected results

Preserve the original inputs, parameters and diagnostics. Reproduce on the smallest window containing the first discrepancy plus warmup. Compare expected and observed events in timestamp order before changing the trading rule.

[diagnose_run.py](../scripts/diagnose_run.py) reads the full JSON object from compiled `res.diagnose()` payloads (native non-compiled dicts omit several checked counters; do not pass the nested `res.diagnose()["diagnostics"]` sub-dict), `naughty backtest --json`, or an autoresearch `evidence/Txxx/result.json`.

```sh
uv run python .agents/skills/naughty/scripts/diagnose_run.py run.json
```

The helper flags zero trades and selected nonzero execution counters for review. An empty list only means those counters raised no questions. Review fills, terminal positions and economics independently (use [reconcile_equity.py](../scripts/reconcile_equity.py) for independent equity and fill reconciliation on simple Mode A or Mode B market runs).

| Symptom | First checks |
| --- | --- |
| No or few trades | Count finite inputs after warmup, eligible symbols, true signals per condition and intersections. Check session timezone, lag, cooldown, re-entry, sizing and expiry. Distinguish unfilled entries from open positions. |
| Empty universe | Trace listing age, freshness, higher-timeframe availability, finite ranks, `where`, `min_size` and rebalance schedule. Reconcile `universe_drop_exits` with expected removals. |
| Rejections or skips | Match the first affected order to capital, risk limits, tick/lot rounding, minimum size, simultaneous signals and available slots. |
| Excess turnover or timeouts | Compare target changes, drift, cadence, fill delays, synchronized bars and outstanding legs. |
| Loss exceeds planned stop | Trace anchor, trigger, activation time, gaps, actual fill, slippage, fees and any denied orders. |
| Implausible performance | Recheck [data integrity](data-integrity.md), causality, stale prices, costs, settlement timing, exposure, terminal valuation and selection history. |
| Paper or replay mismatch | Compare identical timeframes, warmup, state restoration, stream availability and first divergent decision before fills. If `parity.warmup_trades_skipped > 0` caused trade parity to be skipped (`not parity.trade_parity_checked`), choose a representative window with adequate history and no warmup entries and rerun. |

Report the first divergence, supporting counters or events, impact and remaining uncertainty. Verify corrections with the original reproduction and a regression check. Keep valid strategy losses separate from execution failures.
