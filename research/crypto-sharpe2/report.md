# crypto-sharpe2 final report

## Verdict

**No validated Sharpe-2 crypto strategy was found.**

The campaign did find a fixed-universe development candidate that cleared the pre-holdout gates with net Sharpe `2.085` in 2023-2025. Under the research protocol, that exact frozen candidate was evaluated once on sealed 2026 data. Its true forward result was only **net Sharpe `0.294`**, so the candidate is rejected and was not tuned after the holdout.

No paper trading, signal feed, or live execution was started.

## Baseline versus selected candidate

| trial | development Sharpe | development return | development max DD | holdout Sharpe | decision |
|---|---:|---:|---:|---:|---|
| baseline EMA cross | -1.063 | negative | 24.97% | not evaluated | rejected baseline |
| integrated funding candidate | 2.085 | +129.11% | 7.44% | 0.294 | development pass, holdout fail |

The selected candidate is preserved in `research/crypto-sharpe2/strategy.py`; the original baseline is preserved in `research/crypto-sharpe2/baseline_strategy.py`.

## Final candidate mechanics

Universe: fixed list of 20 major USDT perpetuals, 4h bars, minimum listing age 30d, minimum mean quote volume filter.

Alpha, rebalanced every 4 days:

1. funding carry/sentiment: negative 42-bar mean funding rate,
2. momentum: 96-bar return divided by 24-bar realized volatility, weight `0.5`,
3. low volatility: negative 96-bar realized volatility, weight `0.25`.

Each component is cross-sectionally z-scored, summed, winsorized, then converted into a top-3 versus bottom-3 dollar-neutral portfolio with gross leverage 1.0 and per-position cap 0.10. A 25% emergency stop with next-rebalance cooldown is used. Default Binance USD-M taker/maker fee assumptions are included.

## Development validation evidence

For the exact frozen candidate using `momentum_weight=0.5` and `lowvol_weight=0.25`:

| check | result |
|---|---:|
| net Sharpe | 2.085 |
| total return | +129.11% |
| CAGR | +31.82% |
| max drawdown | 7.44% |
| trades | 641 |
| turnover | 127.95x |
| fee drag | 7.29% of initial capital |
| PSR | 99.98% |
| conservative single-candidate DSR, `n_trials=150` | 83.20% |
| bootstrap 95% Sharpe CI | [1.108, 3.145] |
| stress Sharpe at 2x costs | 1.962 |
| stress survives 2x | yes |
| walk-forward mean OOS Sharpe | 2.228 |
| walk-forward stitched OOS Sharpe | 2.273 |
| positive walk-forward folds | 5/5 |
| block stability | 6/6 positive blocks |

Focused sweep-level evidence over the integrated alpha grid:

| check | result |
|---|---:|
| raw / unique sweep cells | 72 / 36 |
| effective trials | 8.56 |
| sweep DSR | 99.70% |
| Rademacher-adjusted best Sharpe | +1.010 |
| PBO | 62.62% |
| P(OOS loss in CSCV) | 0.00% |
| plateau retention | 80.7% |
| plateau spike warning | no |

The evidence was strong enough to justify the single holdout evaluation, but it was not clean: PBO was elevated, and the trade-level profit distribution was outlier-dependent. The top 5% of trades accounted for about 151% of total trade PnL, meaning profit excluding those tail trades was negative even though every time block was positive.

## Sealed holdout result

The single permitted evaluation of the frozen candidate on 2026-01-01 through 2026-12-01 produced:

| metric | holdout |
|---|---:|
| net Sharpe | 0.294 |
| total return | +2.88% |
| CAGR | +3.15% |
| max drawdown | 15.81% |
| trades | 210 |
| turnover | 41.76x |
| fee drag | 1.74% of initial capital |
| profit factor | 1.009 |

This is a decisive holdout failure relative to the Sharpe-2 objective. No second candidate was evaluated on 2026 data.

## Universe-selection sensitivity

The fixed 20-symbol list is a major caveat. It was manually selected from currently well-known large caps and is not a survivorship-free point-in-time universe.

Sensitivity diagnostics before holdout:

| universe variant | development Sharpe |
|---|---:|
| fixed manual 20 symbols | 2.115 for lowvol weight 0.15; 2.085 for frozen weight 0.25 |
| broad 66 symbols, dynamic monthly top-20 by 42-bar quote volume | 1.678 |
| broad 66 symbols, dynamic monthly top-20 by 168-bar quote volume | 1.602 |
| broad 66 symbols, fixed, 30d minimum age | 0.262 |
| broad pre-2023-listed 50 symbols, fixed | 1.141 |
| static point-in-time Dec-2022 top-20 by quote volume | 0.147 |

Thus the Sharpe-2 development result depended materially on universe construction. Dynamic liquidity selection partially mitigated this but did not reach 2.0. This caveat alone would have required caution even if the holdout had been stronger.

## Lane outcomes

| lane | best development Sharpe | decision |
|---|---:|---|
| funding carry | 1.681 | strong component, below target |
| cross-sectional momentum | 1.034 | below target |
| low volatility | 1.066 | below target |
| time-series momentum | 0.961 | below target |
| cross-sectional reversal | -2.556 | rejected |
| volume shock | -2.562 | rejected |
| integrated funding/momentum/low-vol | 2.085 | development pass, holdout fail |

Useful negative results:

- Funding-level alpha was much better than funding-change or funding-zscore variants.
- Funding carry without funding settlement still had Sharpe about 1.41 versus 1.68 with settlement, so most of the component's development performance was price alpha rather than funding payments.
- Volume-shock continuation was not strong even gross of fees and was catastrophic net of fees.
- Inverse-volatility weighting, volatility targeting, beta neutralization, dispersion scaling, volatility gates, and trend gates did not improve the funding candidate.
- Cross-sectional reversal and faster rebalancing were especially cost-sensitive.

## Search process and resource use

- Separate-VM fan-out was attempted with 10 research lanes, then retried with 3 lanes after the first failure. Every child session failed at creation with org `out_of_quota`; no subagent actually started.
- Research therefore continued locally in one session for about 95 minutes.
- At least 173 formal sweep rows were recorded across the main lanes, including 72 rows in the final integrated sweep (36 unique after irrelevant rank-window duplication), plus targeted follow-up backtests.
- MCPT was not run because the candidate already had material universe sensitivity and the campaign reached the holdout decision point within the local time budget.
- Binance open-interest expansion was not run because three years of Binance Vision metrics are stored as many small daily archives, making the download cost disproportionate for this campaign.

## Reproduction

From the repository root:

```bash
uv run python research/crypto-sharpe2/run_baseline.py
uv run python research/crypto-sharpe2/run_candidate.py
uv run python research/crypto-sharpe2/local/integrated-funding/run_sweep.py
uv run python research/crypto-sharpe2/local/integrated-funding/evaluate_holdout_once.py
```

Key evidence files:

- `research/crypto-sharpe2/results.tsv`
- `research/crypto-sharpe2/progress.md`
- `research/crypto-sharpe2/strategy.py`
- `research/crypto-sharpe2/local/integrated-funding/validation_report.txt`
- `research/crypto-sharpe2/local/integrated-funding/sweep_report.txt`
- `research/crypto-sharpe2/local/integrated-funding/holdout.json`
- `research/crypto-sharpe2/local/integrated-funding/sensitivity.txt`

## Bottom line

The campaign found a real development-period effect worth documenting, especially around funding, momentum, and low-volatility interaction in major perpetuals. It did **not** establish a durable Sharpe-2 crypto strategy. The two independent reasons for rejection are:

1. severe universe-selection sensitivity before holdout, and
2. near-zero Sharpe in the single true 2026 forward evaluation.
