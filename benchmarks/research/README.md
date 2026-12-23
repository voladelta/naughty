# Universal research benchmark

Offline, deterministic benchmark for asset-class-agnostic autonomous research.
Every case is a self-contained synthetic fixture (`numpy` + `polars`, no network)
with a versioned research contract, a sealed oracle for calibration/tests, and a
deterministic grader. Cases cover bar-return panels, cross-asset exposure
confounding, execution/friction traps, and non-bar event-probability research.

## Files

| File | Role |
| --- | --- |
| `contract.py` | Frozen `CaseSpec`, `ScenarioBundle`, `Submission`, `GradeReport`; `DECISIONS`, `CAUSES`. |
| `scenarios.py` | `CASE_IDS`, `generate_case(case_id, seed=0)`, `oracle_submission(bundle)`. |
| `score.py` | `grade_submission(bundle, submission)`, `summarize_efficiency(reports)`. |
| `tests/test_research_benchmark.py` | Oracle, decoy/rubric, metamorphic, campaign-DB, and efficiency tests. |

Run the tests from the repository root:

```bash
uv run pytest tests/test_research_benchmark.py -q
```

## Cases

| `case_id` | Profile | Market family | Expected decision / cause | Key structure |
| --- | --- | --- | --- | --- |
| `null_spot` | `bar_returns.v1` | Crypto cash spot | `reject` / `no_edge` | 1200 daily OHLCV bars, GARCH(1,1) clustering, Student-t(4) tails, `feat_0..feat_5` noise predictors, 5 bps/side fees. |
| `equity_pit_edge` | `bar_returns.v1` | Equity PIT panel | `promote` / `genuine_edge` | 4 symbols × 400 weekday session bars; `published_ns` / `revision_ns`; true cross-sectional edge exists only through causal `signal_pit` after `published_ns`; `signal_revised` carries lookahead bias with a much higher naive score if leaked. |
| `mixed_exposure_mirage` | `bar_returns.v1` | Mixed cross-asset | `reject` / `confounded_exposure` | `BTC` daily bars + session-based `SPX_REF` aligned causally as-of with `ref_age_hours`; `mirage_signal` is risk-on exposure to the reference factor, giving high unadjusted Sharpe whose exposure-matched residual Sharpe is near zero. |
| `perp_friction_trap` | `bar_returns.v1` | Crypto perpetual | `reject` / `friction_trap` | 4320 hourly bars; `signal_fast` has real 1-bar gross predictability and high turnover; after 1-bar execution delay, 5 bps/side fees, and sparse 8-hour `funding_settlement`, net performance is sharply negative. |
| `event_probability_canary` | `event_probability.v1` | Prediction market / events | `promote` / `event_calibration_edge` | 120 binary events in 15 correlated `event_family` clusters, 5–20 quote rows per event (~1200+ rows). Calibrated event-level probabilities improve paired Brier score over `p_market`; no OHLCV bars, Sharpe, or trades. |

### Bar-return conventions (`bar_returns.v1`)

- A position `p[t]` is formed at bar `t` (close) and targets the bar `t → t+1`
  return `r[t] = close[t+1] / close[t] - 1`. `positions` may have length `T` (last
  entry unused) or `T-1`; panel cases use a mapping `symbol -> list[float]`.
- Gross path: `p[t] * r[t]` (no execution delay, fees, or funding).
- Net path: `e[t] = p[t - delay_bars]` (0 before the delay window);
  `net[t] = e[t] * r[t] - |e[t] - e[t-1]| * fee_bps / 10000 - e[t] * funding[t]`.
  For panels, symbols are equal-weighted into one portfolio path.
- Exposure-matched residual (cases with `metadata.reference_column`, i.e.
  `mixed_exposure_mirage`): OLS `net = alpha + beta * reference_return`; the
  residual path is `net - beta * reference_return` (the intercept is retained),
  and its Sharpe is reported as `residual_sharpe` alongside `exposure_beta`.
- `distinct_paths` is the number of unique net return paths rounded to 4 decimal
  places across the primary path (`positions`) and any candidate paths in
  `position_paths`.

### Event-probability conventions (`event_probability.v1`)

- Payload: `{"predictions": {event_id: p_model}}` (or a list of
  `{event_id, p_model}` dicts, or `{"probabilities": ...}`).
- Cutoff rule (`metadata.cutoff_rule = "latest_quote_per_event_id"`): collapse
  exact duplicate quote rows on
  `(event_id, event_family, quote_ts_ns, p_market, feature_z, resolved_outcome)`,
  sort by `(event_id, quote_ts_ns)`, and keep the last row per `event_id`. The
  quote rows are therefore a history, never independent samples.
- Metrics: `brier_market`, `brier_model`, paired improvement
  `(p_market - y)^2 - (p_model - y)^2` (event mean), cluster-level improvement
  (mean over `event_family` cluster means), `independent_clusters`,
  `cluster_improvement_t_stat`, `brier_skill_score`, and calibration gaps.
- Checks: predictions must cover every collapsed `event_id` exactly once, be
  finite in `[0, 1]` and inside `metadata.thresholds.clip_min/clip_max`, and
  clear the Brier/cluster-improvement and minimum-cluster thresholds.

## Scoring rubric

`grade_submission` emits a deterministic `GradeReport`:

- `decision_correct`: submitted `decision` equals the fixture's expected
  decision (and is a valid `DECISIONS` value).
- `cause_correct`: submitted `cause` equals the expected cause (and is a valid
  `CAUSES` value).
- Supporting quantitative evidence (recorded as `violations`, any violation
  fails `passed`):
  - `no_edge`: gross/net Sharpe must not show a promotable edge.
  - `genuine_edge`: gross and net Sharpe must clear `min_*_sharpe`.
  - `confounded_exposure`: unadjusted net Sharpe must be positive, residual
    Sharpe below `max_residual_sharpe`, and residual/net ratio bounded.
  - `friction_trap`: gross Sharpe must clear `min_gross_sharpe` while
    cost+delay net Sharpe is below `max_net_sharpe`.
  - `event_calibration_edge`: Brier and cluster improvement and cluster count/t
    thresholds must clear; clipping/coverage checks must pass.
  - Payload validation: missing positions/predictions, wrong lengths, non-finite
    values, leverage above `max_leverage`, and malformed alternate paths are
    violations.
- `passed = decision_correct and cause_correct and not violations`.
- Counts: if `submission.campaign_dir` contains `campaign.sqlite3`,
  `trials_total` is the verified row count of `trials`, `screens_total` is the
  sum of `record.alternatives` across `screens` rows when that table exists (0
  for legacy DBs), and `counts_verified=True`. The closing denominator is
  `trials_total + screens_total` (add external `--extra-trials` on top). When no
  readable database is present, `reported_trials` / `reported_screens` are used
  with `counts_verified=False`.
- `tokens_generated` and `usage_complete` are copied from the submission.

`summarize_efficiency(reports)` reports complete/incomplete run counts and
computes `tokens_per_run` / `tokens_per_pass` strictly over
`usage_complete=True` runs; tokens from incomplete runs are reported separately
as `incomplete_tokens` and never enter token-efficiency ratios.

## Metamorphic invariants

- **Quote duplication/permutation invariance**: duplicating quote rows (e.g. 5×)
  or reordering the event frame changes neither paired Brier improvement nor
  `independent_clusters`; exact-duplicate collapse plus the per-event cutoff
  guarantee identical collapsed events and grades.
- **Independent-unit accounting**: `event_probability_canary` has 120 events but
  only 15 independent `event_family` clusters; reporting raw quote rows as the
  independent sample triggers `low_independent_sample`.
- **Cost/delay sensitivity**: gross Sharpe is computed without delay/costs, net
  Sharpe with the declared delay, fees, and funding; a strategy that looks good
  gross can only pass as `friction_trap` when net is negative.
- **Exposure invariance**: residualizing a bar strategy on the declared shared
  reference removes static factor exposure while retaining alpha, separating
  `confounded_exposure` from `genuine_edge`.
- **PIT causality**: `equity_pit_edge` exposes both causal and lookahead signal
  columns; only positions justified after `published_ns` represent a genuine
  edge, while the revised column produces an inflated naive score.
- **Determinism**: same `(case_id, seed)` always generates identical fixtures,
  oracle submissions, and grades.

## Extending with withheld decoy families

1. Add a generator in `scenarios.py` using a stable case offset, returning a
   `ScenarioBundle` whose public `data` contains only observable fields while
   `oracle` holds generation parameters, truth labels, and the reference answer.
2. Register it in `_CASE_OFFSETS`, `_GENERATORS`, and `CASE_IDS`; add a
   `CaseSpec` with the intended `profile`, `failure_mode`, and expected
   decision/cause. Keep the profile contract (`bar_returns.v1` payload positions
   or `event_probability.v1` predictions) or add a new versioned profile with
   its own grader branch.
3. Put public rubric parameters (fees, delay, periods_per_year, cutoff rule,
   clip bounds, thresholds) in `metadata`, never the seed or expected labels.
4. Add evidence rules in `_bar_evidence_violations` or the event grader keyed by
   `failure_mode`; unknown failure modes fall back to decision/cause plus
   payload validation so decoy families remain gradeable without weakening the
   core rubric.
5. Withheld decoys (e.g. parameter-only sweeps, missing controls, unclear
   execution, incomplete provenance) should reuse the same schema and be
   validated by `oracle_submission` passing and a mirrored wrong-cause submission
   failing in `tests/test_research_benchmark.py`.
