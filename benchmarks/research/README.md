# Universal research benchmark

Offline, deterministic benchmark for asset-class-agnostic autonomous research.
Every case is a self-contained synthetic fixture (`numpy` + `polars`, no network)
with a versioned research contract, private calibration state, and a
deterministic grader. Cases cover bar-return panels, cross-asset exposure
confounding, execution/friction traps, and non-bar event-probability research.

## Running a blind case

The evaluator calls `bundle = generate_case(case_id, seed)` and sends only
`researcher_view(bundle)` to the researcher. This detached `ResearchCase`
contains the profile, market family, observations and execution conventions.
It omits the seed, descriptive case ID, expected answers, grading thresholds,
future revisions and event outcomes. The mixed case calls its predictor
`signal` in this view. The evaluator attaches `bundle.spec.case_id` and
`bundle.spec.seed` to the returned decision, cause and payload when constructing
a `Submission`, then calls `grade_submission(bundle, submission)`.

Keep the evaluator, calibration helpers, this answer key and generator source
outside the researcher's environment. This API separates data for distribution.
It cannot enforce isolation inside a shared Python interpreter. Historical
bar closes remain available for analysis.

## Files

| File | Role |
| --- | --- |
| `contract.py` | Frozen `ResearchCase`, `CaseSpec`, `ScenarioBundle`, `Submission`, `GradeReport`; `DECISIONS`, `CAUSES`. |
| `scenarios.py` | `CASE_IDS`, `generate_case(case_id, seed=0)`, `researcher_view(bundle)`, `pit_positions(data, scale)`, `oracle_submission(bundle)`. |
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
  `(event_id, event_family, quote_ts_ns, p_market, feature_z)`,
  sort by `(event_id, quote_ts_ns)`, and keep the last row per `event_id`. The
  grader joins outcomes by event ID from private truth after collapse.
- Metrics: `brier_market`, `brier_model`, paired improvement
  `(p_market - y)^2 - (p_model - y)^2` (event mean), cluster-level improvement
  (mean over `event_family` cluster means), `independent_clusters`,
  `cluster_improvement_t_stat`, `brier_skill_score`, and calibration gaps.
- Checks: predictions must cover every collapsed `event_id` exactly once, be
  finite in `[0, 1]` and inside `metadata.thresholds.clip_min/clip_max`, and
  clear the Brier/cluster-improvement and minimum-cluster thresholds. If supplied,
  payload `independent_clusters` must equal the number of distinct event families.

## Scoring rubric

`grade_submission` emits a deterministic `GradeReport`:

- `decision_correct`: submitted `decision` equals the fixture's expected
  decision (and is a valid `DECISIONS` value).
- `cause_correct`: submitted `cause` equals the expected cause (and is a valid
  `CAUSES` value).
- Supporting quantitative evidence (recorded as `violations`, any violation
  fails `passed`):
  - `no_edge` requires a nonflat scored position path and gross/net Sharpe
    below the declared limits. The reference run averages the signs of all six predictors.
  - `genuine_edge` requires gross and net Sharpe above `min_*_sharpe`.
    This panel accepts a constrained policy so the evaluator can replay it.
    Choose a payload `rule` on `signal_pit` at each close. The default `zscore`
    centers across symbols, divides by the population standard deviation
    (zero weights for zero variance), and clips to [-1, 1]. The `sign` rule
    uses the raw signal sign. The `rank` rule maps average cross-sectional
    ranks linearly to [-1, 1]. Multiply by a constant payload `scale` in
    [0, 1] (default 1). Use `pit_positions(view.data, scale, rule)` to
    build positions. Arbitrary panel policies are unsupported. The grader checks
    publication timing and rejects paths that disagree with the replay.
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
  `trials_total + screens_total + prior_trials_including_baseline - 1 + external_trials`.
  The subtraction avoids counting the baseline twice. Without a campaign
  directory the grader uses reported counts with `counts_verified=False`.
  A supplied directory that fails verification triggers a violation.
- Reported counts and tokens must be nonnegative signed 64-bit integers.
  Invalid token reports exclude that run from complete usage totals.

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
   private `ScenarioBundle` whose researcher view contains only observable fields while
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
