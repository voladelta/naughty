# crypto-sharpe2 progress

Campaign closed: 2026-12-16 UTC+7.

## Final status

- Best verified development trial: `integrated-funding-dev`.
- Development result, 2023-2025: net Sharpe `2.0848`, total return `129.11%`, max drawdown `7.44%`, 641 trades.
- Required pre-holdout gates: passed on the fixed 20-symbol development universe.
- Sealed holdout status: unsealed once, as permitted, for exactly one frozen candidate.
- Holdout result, 2026-01-01 through 2026-12-01: net Sharpe `0.2940`, total return `2.88%`, max drawdown `15.81%`, 210 trades.
- Decision: **no validated Sharpe-2 crypto strategy was found**. The candidate failed the true forward holdout and must not be tuned using that result.

## Important caveat

The fixed 20-symbol development universe is not survivorship-free. A dynamic monthly top-20 liquidity universe over the broader cached 66-symbol set reduced development Sharpe to about `1.68`, and a static point-in-time Dec-2022 top-20 universe produced Sharpe about `0.15`. This universe sensitivity was already material before the holdout failure. See `local/integrated-funding/sensitivity.txt`.

## Fan-out note

The requested separate-VM subagent fan-out was attempted with 10 lanes and then retried with 3 lanes. Every child-session creation failed with org `out_of_quota`, so the research was continued locally in this session. No shared-VM subagents were authorized.

## Lane checklist

- [x] cs-momentum: best Sharpe `1.034`, rejected below target.
- [x] cs-reversal: best Sharpe `-2.556`, rejected.
- [x] funding-carry: best Sharpe `1.681`, strong component but below target.
- [x] volume-shock: best Sharpe `-2.562`, rejected.
- [x] low-vol: best Sharpe `1.066`, rejected below target.
- [x] ts-momentum: best Sharpe `0.961`, rejected below target.
- [x] integrated-funding: development pass, holdout fail.
- [ ] oi-expansion: not run; Binance OI history requires many daily archives and was not economical in the available budget.
- [ ] vol-breakout: not run after higher-priority lanes and holdout closure.
- [ ] seasonality: not run after higher-priority lanes and holdout closure.
- [ ] lead-lag: not run after higher-priority lanes and holdout closure.
- [x] funding-extreme-reversal: funding change/z-score variants tested inside the funding lane and were much worse than funding level.
- [x] vol-regime: volatility and trend gates tested inside the integrated funding lane; they did not improve the candidate.

## Evidence

- Final report: `research/crypto-sharpe2/report.md`
- Best strategy source: `research/crypto-sharpe2/strategy.py`
- Focused sweep evidence: `research/crypto-sharpe2/local/integrated-funding/sweep_report.txt`
- Development validation: `research/crypto-sharpe2/local/integrated-funding/validation_report.txt`
- Holdout record: `research/crypto-sharpe2/local/integrated-funding/holdout.json`
- Universe sensitivity: `research/crypto-sharpe2/local/integrated-funding/sensitivity.txt`
- Consolidated trial table: `research/crypto-sharpe2/results.tsv`
