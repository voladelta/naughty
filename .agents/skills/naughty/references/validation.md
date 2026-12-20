# Choose evidence for the claim

Before scoring, record the question, metric and direction, benchmark, sample, minimum useful difference, uncertainty rule, cost assumptions, permitted search, seeds and compute budget. Keep any final holdout sealed. Match the [backtest configuration](backtesting.md) across comparisons. Diagnose inactive runs, invalid data and unresolved fills first.

## Existing returns (Layer 1)

| Question | Method | Interpretation and limits |
| --- | --- | --- |
| Does a fixed rule clear the benchmark? | `res.validate(n_trials=..., seed=42)` | Inspect PSR, block bootstrap intervals, trade Monte Carlo and leave-one-block-out stability (especially on negatively skewed carry/liquidity paths or sparse episodic winners where raw percentile Sharpe bootstrap tails distort). Check enough independent periods and trades exist. Explore dependence-sensitive block lengths. |
| Did searching inflate Sharpe? | `grid.dsr()`, `grid.effective_trials()` | Use the full comparable family including losers. Report nominal and effective trials, correlation assumptions and sensitivity. A handpicked winner alone understates selection. |
| How large is the search penalty? | `grid.rademacher()` | Inspect simultaneous bounds and block-length sensitivity on aligned net returns. Drops incomplete trailing blocks when `block_len > 1` and sets `best_lower_bound=None` if `kappa` is violated. |
| Does selection generalize across splits? | `grid.pbo(n_partitions=...)` | Higher PBO means more frequent poor held-out ranks. Requires at least two variants, eight aligned observations and an even partition count of at least four. These are API minima. Check effective partitions and dependence. |
| Is the optimum isolated? | `grid.plateau("sharpe")` | Compare meaningful neighboring cells on a parameter grid. A boundary peak may have insufficient neighbors. |

Combine comparable sweeps and vectorized strategy screens with `nt.validation.ReturnLedger.from_runs(*runs)`, or pool saved archives (such as `evidence/T*/returns.parquet`, screen ledgers and external sweeps) with `nt.validation.ReturnLedger.load(*paths)` so `dsr()`, `effective_trials()` and `rademacher()` discount cross-screen correlation rather than applying worst-case independent penalties. Single-run archives loaded via `ReturnLedger.load(*paths)` that share `strategy.name` all receive `candidate_id="<name>#0"` and are distinguished by `run_order` and `code_version` (multi-run `from_runs(*runs)` assigns `#0`, `#1`, ... by `run_order`). `ReturnLedger` rejects non-finite returns, duplicate `ts_event` per candidate, null archive columns, incomplete schemas, or conflicting `run_order` metadata, and `best()` raises `InvalidExprError` with `< 2` overlapping observations for Sharpe (`< 1` for total return). Save and reload histories as in [validation.py](../examples/validation.py). Record unpooled raw-forecast checks, incompatible screens, rejected candidates, replays and missing paths separately: pass the full nominal count (pooled runs plus unpooled checks) to `res.validate(n_trials=...)` and disclose whenever `dsr()`, `rademacher()` or `pbo()` covers only the pooled return family. Never pool incompatible clocks, costs or scoring windows to manufacture a larger sample. Report selection bias that cannot be quantified.

## Engine reruns (Layer 2)

Budget for grid size times folds or permutations. Preselect applicable checks. Use the same seeds and input snapshot across candidates.

- **Time stability** — `nt.walk_forward` supports rolling or anchored training. Choose embargo for overlapping targets and warmup for indicator history. Check chronological train/test boundaries and fold results; fold slicing carries forward active `stage1_universe_overrides` cohorts. Folds used for selection become development data.
- **Permutation null** — `nt.mcpt` tests a fixed rule or reoptimizes a template grid per in-sample permutation (`NaN` permutation scores are excluded from rank comparisons and denominator; infinities are kept). With `oos_start=`, the earlier segment stays fixed and only later bars are permuted (only built-in OOS metrics—`sharpe`, `sortino`, `calmar`, `total_return`, `cagr`, `max_drawdown`, `max_drawdown_pct`, `trade_count`, `win_rate`, `expectancy`, `t_stat`, `profit_factor`, `net_pnl`—are supported, and `oos_start` cannot be combined with `start_index > 0`). Check volume and auxiliary-stream permutation choices against the mechanism. Report the null, permutation count and attainable precision.
- **Costs** — `nt.stress_test` requires a concrete strategy. Include baseline and stressed multipliers, verify nonzero intended costs and inspect the actual curve. Report breakeven and `survives_2x` only when defined. It scales declarative fee rates and slippage offsets. Custom `FeeModel` instances including tiered fees require explicit reruns with adjusted models. Verify the 1× result matches the baseline first.

## Decide

For each required check report threshold, observed value, uncertainty, evidence path and pass, fail or inconclusive. Missing samples, unstable estimates or noncomparable runs cannot establish a pass. Keep the baseline on unresolved comparisons. Disclose omitted checks and budget limits. For full assumptions consult `docs/7.1-layer-1-statistical-tests.md` or `docs/7.2-layer-2-engine-validators.md`.
