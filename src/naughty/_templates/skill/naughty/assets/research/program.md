# Campaign mandate

- User-specified research direction and choices delegated to the agent
- Objective, primary metric and direction, exposure-matched drift benchmark, minimum meaningful change and uncertainty rule
- Baseline revision, editable files, forbidden changes, frozen evaluator and dependency lock
- Development snapshot and provenance, pretraining-cutoff overlap, timezone, universe eligibility, gaps and delistings
- Execution timing, fees, slippage, funding, position limits and terminal treatment
- Fold boundaries, warmup, embargo, seeds, validation gates, deterministic `review` finalist tie-breaker and reconciliation tolerances
- Prior searches, sealed holdout boundary, custodian, pre-committed holdout acceptance criteria (calibrated to holdout duration) and one-time release rule
- Engine and screen/forecast/sweep budget caps, single-factor revision rule, stop conditions and error accounting

## Research contract

Declare the research contract in `manifest.json` before initialization. The block is versioned and profile-based so one protocol can cover crypto spot and perpetuals, TradFi equities, futures and FX, point-in-time panels, mixed cross-asset work and non-bar event or prediction-market boundaries.

```json
"research": {
  "version": 2,
  "profile": "bar_returns.v1",
  "claim": "net_performance",
  "observation_unit": "portfolio_mark",
  "independence_unit": "time_block",
  "benchmark": "T000",
  "screen_budget": 0
}
```

- `version` identifies the contract revision. Manifests without a `research` block remain valid and are treated as version `1`, profile `bar_returns.v1`.
- `profile` names the evaluation boundary. The universal fields (`claim`, `observation_unit`, `independence_unit`, `benchmark`, `screen_budget`) describe the question, sample unit, dependence unit, reference and search cap independently of the asset class. Profile-specific behavior belongs to the named profile; `bar_returns.v1` supplies the default bar-return ledger, clock-hash similarity and annualization assumptions.
- Version `2` with profile `bar_returns.v1` requires an explicit non-empty `venue` in the manifest (for example `BINANCE_PERP`). Do not rely on a default venue for versioned campaigns.
- Use an explicit `research.context` when the profile needs market, universe or mandate scoping beyond `venue` and symbols; otherwise the registry derives context from profile, venue and universe.
- `screen_budget` is the pre-registered cap on cheap screens. Zero disables screening for version 2. Legacy manifests without a contract have no journal cap. Journaled screens are recorded through `campaign.py screen reserve`, `campaign.py screen finish` and inspected with `campaign.py screens`; `sum(alternatives)` over `screens` is added automatically to closing `rank`, `recheck` and `holdout` denominators. Pass `--extra-trials` only for external or unjournaled trials; legacy journals without a `screens` table contribute zero.
- The universal protocol separates **discovery, screening, falsification, refinement, validation and promotion** as soft evidence gates. `bar_returns.v1` specifics below—bar closes, return ledgers, `price_precision`, funding columns and the default Sharpe/CAGR comparisons—apply only when that profile is selected. The campaign runner accepts only `bar_returns.v1`. The registry also accepts `event_probability.v1` journals without return ledgers or bar clocks. `similarities()` compares only trials with the same profile and exact clock/annualization.

## Development harness

Set `price_precision` to the instrument’s fixed number of decimal places (0–8) before initialization. The default 8 is a template value. Use positive finite capital and a JSON boolean for `settle_funding`. Use numeric OHLCV values whose prices remain positive at the selected precision. Store enabled cost columns in lowercase numeric form. With `include_spread=true`, every scored bar needs a finite nonnegative spread. Resolve gaps causally under the frozen protocol before creating either snapshot. Supply holdout warmup covering the required history and matching the development tail wherever they overlap. By default both the finalist and T000 must pass preflight on identical bytes before sealing. Freeze `compare_baseline` as false only if the mandate excludes the holdout baseline. That also disables the subsequent T000 run.

For complete UTC close-stamped bars, copy a trusted self-contained
candidate exposing a concrete `nt.Strategy` as `strategy` into this directory (`evaluate.py`
performs best-effort static checks—not a security sandbox—against relative, local sibling, and
dynamic imports so `candidate_sha256` covers candidate logic). Keep the holdout in a separate file outside the search workspace and never pass it
to `--check-only`.
Set the example values in `manifest.json` before scoring (the 28-day window is a schema
placeholder—use multi-regime spans on historical data), including `sha256` from the
`audit_data.py --bar-timestamps close` JSON report (convert any open-stamped feed to UTC
close timestamps first), `venue` (default `BINANCE_PERP`), and `fees` (including any
optional `Fees` spread or stop-slip fields). On perp snapshots with `settle_funding: true`,
supply a numeric sparse `funding_settlement` column. Verify the scored schedule independently.
A finite zero is an observed rate. Null and NaN mark gaps. Infinite rates block scoring.
If a scored window has no scheduled events, freeze its name in `no_funding_events`
(for example `["holdout"]`) and leave its settlement column entirely null or NaN.
A declaration conflicts with any observed rate. For synthetic runs without funding,
set `settle_funding` to false explicitly. Use explicit reconciliation events for Mode A files
containing `ts_init`. You may also set optional `min_holdout_bars`
(integer >= 2) to enforce a minimum scored holdout length in both `campaign.py holdout` and
standalone `evaluate.py --holdout`. Journaled campaigns require at least
`max(min_holdout_bars, max(block_bars) + 1)` scored bars (49 by default), in addition
to warmup. Plan for sufficient independent blocks beyond that minimum. Use a bar strategy without attached adapters.
It rejects tick plans and development observations available at or after `holdout_start`. Pin `score_start` to the same first available bar for all
candidates, preserving delayed `ts_init`. Scored holdout event times must follow all development events. Overlapping warmup must match on event time and availability. Earlier rows initialize indicators
without orders. The account starts flat at both `score_start` and `holdout_start` (check holding horizon against window length so dropped prior crossover positions or immediate bar-1 level fills do not dominate short windows). Reserve enough
history for the longest candidate, including sparse inputs and higher timeframes.
Check indicator readiness separately for sparse or custom calculations. If the
history is insufficient, extend the frozen snapshot and rerun all comparisons.

## Reference data and point-in-time portfolios

Keep `"symbol": "HYPE"` and add `"reference_symbols": ["BTC"]` to use
`nt.close["BTC"]` as a data-only input. To actually trade the hedge, replace
`symbol` with `"symbols": ["HYPE", "BTC"]`, remove BTC from `reference_symbols`
and use Mode B weights. The two lists must be disjoint. A baseline can ignore a
declared reference, so all trials can share identical snapshots.

For more than one input, use one long-format Parquet file per window with a string
`symbol` column and strictly increasing UTC timestamps **within each symbol**.
Supply every declared traded and reference name, including warmup. Align availability
clocks before freezing using only observations known by each decision time.
Use one integer `price_precision` or a map covering all names. Costs apply only
to traded names. Verify settlement coverage per traded name. A no-events declaration
applies to every traded name in the window. Audit the full file with
`audit_data.py development.parquet --panel --timeframe 1h --bar-timestamps close`.
Copy its top-level SHA-256. Fold and holdout lengths count decision times once.

For the hourly example, replace the manifest's `symbol` with
`"symbols": ["BTC", "ETH", "SOL", "DOGE"]` and set the snapshot, dates, costs
and precisions. Review [pit_strategy.py](pit_strategy.py) before running it.
The example ranks trailing quote turnover and recomputes membership daily.
Freeze the historical candidate pool and use contemporaneous eligibility in
`where=`. Do not backfill pre-listing data or select today's survivors.
The template expects aligned bars. Adapt it before initialization for sparse
listing histories or asynchronous sessions.

```sh
uv run python evaluate_pit.py --check-only
uv run python campaign.py init pit_strategy.py
```

[evaluate_pit.py](evaluate_pit.py) runs the same evaluator on that candidate.
Use `evaluate.py candidate.py --check-only` and the normal journal commands
for subsequent revisions. Avoid rescoring outside the journal.

## Journal a fixed-baseline campaign

Copy this entire directory into a new campaign folder. Set the mandate above,
manifest.json and gates.json (by default including `min_sharpe`, default `0.0` or `null` for
loss-reduction mandates; `max_drawdown_increase`, default `0.0`; and `min_trades`,
default `0`—set positive on historical data to block low-sample filter stacking) before scoring.
Choose block lengths for the dependence horizon. Count all pre-campaign alternatives—including the
baseline, raw-forecast checks, external screens and sweeps—in `prior_trials_including_baseline`, and cap mid-campaign screens in the mandate above.
The example uses four chronological slices of similar length. To use calendar or regime folds
(for example so episodic catalyst rules span active periods), supply `fold_starts` as the first
scored UTC timestamps of folds 2 onward. Positions continue across folds. These comparisons do not refit a model.

From the copied folder, after auditing the data and inspecting each strategy, run

```sh
uv run python evaluate.py strategy.py --check-only
uv run python campaign.py init strategy.py
uv run python evaluate.py candidate.py --check-only
uv run python campaign.py run candidate.py "Require trend confirmation to reduce false entries"
uv run python campaign.py status
```

Use --check-only before each reservation to verify bindings, data, warmup
and required streams without scoring. It reports finite rows in the scored
window. A numeric stream with some gaps still needs a coverage audit.
A supplied funding column resolves the missing-adapter advisory. Settlement
events are separate. Verify their expected schedule including zero rates.

T000 is the fixed benchmark (`decision="baseline"`), costs no candidate slot, and cannot open
the sealed holdout first—never spend a primary greenfield hypothesis as `T000` if that untuned
rule itself might be the finalist. `campaign.py init` checks manifest
digests and fold cuts before creating `campaign.sqlite3`. Paired Sharpe requires
defined benchmark Sharpe overall and on at least `min_fold_wins` folds.
CAGR and constrained screens accept a flat cash benchmark. Candidate trade,
fold and standalone requirements still apply. Each `run` reserves one slot before
evaluation; change one causal component per attempt relative to `--parent` (`--parent T001`
for lineage). Selection comparisons stay relative
to `T000`; to compare a child against a passing parent (`T001`), run
`uv run python compare.py evidence/T001 evidence/T002` explicitly and disclose selection
effects. Use one writer. Preserve `campaign.sqlite3`, `revisions/`, `evidence/` and `screen_evidence/` together.
The journal regenerates results.tsv, so never hand-edit results.tsv: record research
notes, raw-forecast checks, external screens, `nt.sweep` cells and final decisions in separate logs
(such as `screens.tsv`, `progress.md` and `report.md`), and save compatible vectorized screen net
returns into a `ReturnLedger` archive so correlation can be discounted. Because `gates.json` is frozen at
`init`, carry any mid-campaign screens or sweep cells into close-of-campaign `n_trials`,
`uv run python compare.py evidence/T000 evidence/Txxx --extra-trials <count>` and
full-family validation. Resolve pending records and run `uv run python campaign.py ledgers`.
Use the JSON `paths` values in trial order with `nt.validation.ReturnLedger.load(*paths)`
alongside comparable screen ledgers. Include completed losers and duplicates. Avoid
directory globs because interrupted writes can leave partial results. Report the
`excluded` entries and count them in nominal attempts.

Keep the original scripts and Naughty version for each frozen campaign.
Version drift blocks new reservations before spending budget. Trials from
older evaluators without file checksums require their original tools.

On restart, run status. For a pending T001 (or pending holdout) with result.json, run
`uv run python campaign.py finish T001` to record existing evidence once.
If the evaluator stopped without result.json, preserve partial files and use
`uv run python campaign.py error T001 "interrupted before completion"`.
If finish detects incompatible or damaged evidence, first try to restore the
original files. Otherwise use the same error command with the actual reason.
It revalidates completed evidence, refuses to discard a valid result and
records an invalid trial while preserving its files. Failed and invalid
attempts consume budget. Restore altered frozen files from the original
copies. If the baseline failed, keep the record and start a separate campaign.

### Choosing a development objective

The default is `maximize_sharpe`. For a growth mandate, replace both
`min_sharpe` and `min_sharpe_gain` in `gates.json` before initialization
with the following fields, retaining the budget, folds, relative drawdown
limit, trade count and bootstrap settings. These numbers are examples.

```json
{
  "objective": "maximize_cagr",
  "min_cagr": 0.1639,
  "min_cagr_gain": 0.01,
  "constraints": {
    "max_drawdown": 0.20,
    "max_annualized_volatility": 0.14
  }
}
```

This is a paired superiority test. Choose a credible, active benchmark
within the risk budget before searching. If the incumbent is too risky,
also report it separately. A lower-growth candidate cannot beat it on
CAGR just by meeting the risk limits. Freeze a ranking rule among
`review` candidates, for example highest CAGR then lowest Ulcer Index.
Paired mode leaves the choice among review candidates to the frozen ranking rule.

The objective determines point margin, fold wins, paired bounds and
standalone bounds. The example requires more than one percentage point
of observed growth improvement, positive corrected improvement bounds,
and both observed CAGR and every standalone lower bound strictly above
16.39%. The floor defaults to zero. Use `null` only for a purely relative
test. CAGR compounds net returns over elapsed calendar years including
the first bar. Each paired draw spans the original duration. A loss of
100% or more invalidates log compounding. For a zero-yield cash reference on
positive-priced data, use a no-entry rule such as
`nt.Strategy("cash").long(enter=nt.close < 0).size(qty=1)` and verify flat
equity on the same scoring clock. Benchmark Sharpe remains undefined.

Unknown top-level keys in `gates.json` fail validation. Every comparison
includes the effective policy, normal and stress limits and minimum trades.
Optional constraints are inclusive point limits on candidate diagnostics.
In paired mode both absolute and relative drawdown limits apply.

### Falsification against a control

Each journaled candidate tests a directional prediction against `--control-ref`,
which defaults to its lineage parent. Use `--control-rival` to name the
competing explanation. The journal resolves `--control-metric` and
`--control-direction` before reservation and rejects conflicts with
`--prediction`. Drawdown, volatility and ulcer index default to minimization.
Choose a control that omits
the proposed mechanism. Set `--prediction minimize_max_drawdown`, for
example, if the change should reduce drawdown. Other choices are
`maximize_cagr`, `maximize_sharpe`, `minimize_volatility` and
`minimize_ulcer_index`. The default is the frozen statistical objective.
The comparison records both observations in `falsification`. The candidate
must strictly improve on the control. Set `--control-min-effect` to a finite,
nonnegative threshold in the metric’s own units to require at least that
much improvement. A tie, worse result or smaller gain falsifies the prediction.
An undefined candidate result leaves it unresolved. When the selected control
has an undefined metric (such as Sharpe on a
zero-yield cash benchmark), pass an explicit defined `--prediction`
(for example `--prediction maximize_cagr`). This is a descriptive control
experiment, separate from the
selection gates. Explain any disagreement before claiming an edge.

### Constrained selection

Use this mode when the mandate defines acceptable outcomes independently
of T000. To adapt the default `gates.json`, remove `min_sharpe`,
`min_sharpe_gain` and `max_drawdown_increase`, then merge these fields.

```json
{
  "selection": "constrained",
  "objective": "maximize_cagr",
  "min_cagr": 0.0,
  "constraints": {
    "min_cagr": 0.1639,
    "max_drawdown": 0.20,
    "max_annualized_volatility": 0.14
  },
  "objective_tie_tolerance": 0.005,
  "secondary_objectives": [
    "minimize_ulcer_index",
    "minimize_downside_deviation",
    "minimize_time_underwater"
  ]
}
```

Here `constraints.min_cagr` sets the inclusive observed growth requirement.
The top-level `min_cagr` sets a statistical hurdle. The point estimate, at least `min_fold_wins` fold scores and all
multiplicity-corrected standalone lower bounds must exceed it.
Set it to 0.1639 to require evidence above 16.39% too. For
`maximize_sharpe`, use a numeric `min_sharpe` instead. A baseline is
still required as a reference. Paired bounds are descriptive in this
mode. Passing provides no evidence by itself of beating T000.

At close run `uv run python campaign.py rank --extra-trials E` with the
cumulative unjournaled count E, including zero. The journal
remembers the highest declared count. Rank rechecks provisional review
candidates against the full count. Freeze `objective_tie_tolerance` in
`gates.json` before starting. It defaults to zero (exact ties). A positive
value requires constrained selection and at least one secondary objective.
Use primary score units, e.g. 0.005 for 50 basis points of CAGR or 0.05
for 0.05 Sharpe.

Candidates within the tolerance of the best eligible score, including
the boundary, rank first (`in_top_band`). Within that band, secondary metrics win in declared order,
then the primary score. Outside the band, the primary score comes first,
then the secondary metrics. Each metric follows its named direction. Remaining ties go to the earliest trial. Other tie-breakers include `minimize_max_drawdown`
and `minimize_volatility`. Only the first eligible trial can open holdout.
If none qualify or a manual check fails, leave it sealed.

Set `ranking_objective` to rank constrained survivors by a path metric.
Without it, ranking follows `objective`. The statistical tests still use
Sharpe or CAGR. Tolerance uses the ranking metric's units. All secondary
metrics also work as primary ranking choices. Additional choices include

- `minimize_time_underwater` for the fraction of submerged bars
- `minimize_worst_6m_loss` for the largest rolling six-month loss, floored at zero
- `minimize_return_concentration` for the best ten days' share of net profit
- `maximize_positive_12m_frequency` for the fraction of trailing calendar years with positive returns, sampled on observed UTC days
- `minimize_start_cagr_std` for population standard deviation across starts
- `maximize_start_cagr_p10` for the linearly interpolated tenth percentile across starts

Start metrics require the original run and at least one later start at
1× cost. Fee shocks never add observations. Overlapping windows share
data. These statistics describe sensitivity and give no independent
replication. Missing or undefined ranking values stop ranking.

### Stress runs and P&L quality

For either selection mode, optionally add these fields to `manifest.json`
before initialization. Replace the dates with actual development closes
after the common warmup and before the holdout.

```json
{
  "mechanism": "inventory rebalancing",
  "parent_campaign": "rotation-v1",
  "robustness": {
    "start_dates": ["2026-01-08T00:00:00Z", "2026-01-12T00:00:00Z"],
    "zero_cash_yield": true,
    "cost_multipliers": [1, 2, 3]
  }
}
```

The evaluator crosses the original and additional starts with all cost
multipliers, always including 1. Each cell reruns the same strategy from
flat with warmup. This example costs nine runs per revision. Free cash
earns zero throughout. Reserve assets still earn their own returns.
Multipliers scale commissions and stop-slip offsets and divide maker
rebates. Observed spreads and funding remain unchanged. Audit liquidity
and market impact separately.

Additional cells inherit explicit `constraints` by default. To replace
them with survival limits, merge this example into `gates.json` before
initialization and configure at least one additional development cell.

```json
{
  "stress_constraints": {
    "min_cagr": 0.10,
    "max_drawdown": 0.20,
    "max_cagr_degradation": 0.30
  }
}
```

The last limit requires each stressed CAGR to retain at least 70% of
the candidate's positive original CAGR. A nonpositive reference makes
relative degradation undefined. Set `min_trades` for both paths.
Without explicit limits, or with an empty `stress_constraints`, stress
is `diagnostic_only`. Manual signal verification is `pending`. Neither
can pass stress or qualify a finalist. Failed replay makes comparison
inconclusive. Inspect the checksummed summaries in `result.json`. Only the primary
path has full sidecars, fold and bootstrap tests. Count the grid as one
fixed conjunction per revision only when all cells must pass. Count any
separately selected variants as additional trials. Holdout runs never
repeat the development grid.

`path_metrics` uses the final mark of each observed UTC day for daily
P&L, including the first change from initial capital. Positive-day
fraction includes flat days. The best ten days' share of total net profit
can exceed one and is null for nonpositive profit. Trailing three- and
six-calendar-month returns use the last mark on or before the cutoff
and are null without enough history. Check gaps and UTC alignment to
the trading session. Longest completed trough-to-recovery time excludes
open drawdowns. `unrecovered_bars` counts consecutive bars below peak at
the end. Inspect individual episodes with `result.drawdowns()`.

### Edge persistence

Inspect `comparison.edge_persistence` for each development candidate,
including losers. The frozen comparison code fixes these diagnostics at
initialization. They never change ranking, gates or holdout eligibility.
Prespecify how to interpret deterioration in the research plan. Count any
new searches prompted by these diagnostics.

- Effect size is the per-bar mean of candidate minus T000 simple net returns.
  Compare the first floor(n/2) bars with the remainder. Positive
  `recent_minus_historical` means improvement. The Bartlett HAC standard
  error uses the longest tested block span, including covariance across
  the midpoint. Report `blocks_per_half` as the number of HAC spans each
  half contains. Overlap and serial dependence prevent interpreting that
  ratio as a count of independent observations. Fewer than five spans in
  either half, detected or declared dependence, or zero estimated variance
  flags uncertainty as unreliable. Five spans is a warning threshold only.
- Never use a fixed 1.96 multiplier to assert that the edge deteriorated.
  `significance_test_supported` is always false. Read `uncertainty_status`
  and `uncertainty_risks` together with the observed change. Without an
  applicable study, `reference_calibration` remains null. When a CAGR
  calibration is configured, the same stationary paths also measure how
  often the two-sided 1.96 × HAC interval for the simple-return midpoint
  change covers zero against flat cash. The reference replays the longest
  tested span on each path, including the automatic rule when enabled.
  Its 95% Wilson upper limit below 95% flags unreliable uncertainty.
  This diagnostic cannot establish coverage for the selected strategy,
  alter its qualification or validate a rejection threshold.
- Rolling windows span floor(n/4) bars at up to 13 evenly spaced endpoints.
  End indices are exclusive. Windows overlap. The peak absolute cumulative
  sum of demeaned excess returns locates a possible shift with at least a
  quarter on each side. The peak is data-selected and has no p-value.
- For a single traded instrument the evaluator saves aligned close and
  volume in the checksummed equity file. Within each window, `next_bar_ic`
  correlates signed entry flags (long minus short) or raw target weights
  with next-bar close-to-close log returns. Null indicates unavailable,
  constant, incomplete or too few paired observations.
- Absolute log moves and volume proxy for volatility and trading activity.
  Volume alone cannot establish liquidity or fill capacity. Each regime
  compares values above the full-sample median with the rest, starting on
  bar two. `without_regime` averages the complementary bars without rerunning
  strategy state. These retrospective partitions must never drive trades.
  Multi-asset runs omit market regimes and IC.

### Default Sharpe screen

The statistical screen requires Sharpe above `min_sharpe` (unless `null`) and `T000 + min_sharpe_gain`,
maximum drawdown within `max_drawdown_increase` of baseline, at least `min_trades` trades,
enough improved folds, positive paired lower bounds at every block length, and—whenever `min_sharpe` is not `null`—candidate standalone lower bounds above `min_sharpe` (set `min_sharpe` to `null` only for purely relative mandates such as defensive/loss-reduction rules or execution refinements of an already-vetted live incumbent). The paired bootstrap uses shared draws and divides alpha by prior trials plus budget.
Freeze `bootstrap_method` as `circular` (default), `moving` (nonwrapping)
or `stationary` (geometric runs, expected block count reported).
Set `dependence_block` to true to require an additional length estimated
from the baseline, candidate and spread. This preserves every configured
`block_bars` gate. Inspect `dependence_block_length` even when disabled.
Set `known_lags` to distinct positive bar counts for material holding,
rebalance and seasonal periods, for example `[5, 10, 15]`. The heuristic
checks every lag through the ceiling of the square root of sample size,
plus declared lags, on returns and absolute deviations. The separate warning
scan extends to twice this horizon and includes declared lags. Inspect
`dependence_profiles` for the baseline, candidate and spread.
For CAGR it uses log returns. Treat `nominal_confidence` as a target.
At 256 observations with lag-five AR coefficient 0.8, automatic circular
lengths covered zero in only 79.5% of 1,000 marginal 95% reference checks.
Treat `inference_status` of `undercoverage_risk` as a warning before
interpreting bounds. `unknown` gives no assurance. Synthetic reference
coverage cannot be assigned to an arbitrary campaign. Its
`calibration_coverage` remains null. Review serial dependence, the adjusted
tail, sample size and applicability of calibration before promotion.

Use `calibration` in `gates.json` for a CAGR campaign when a stationary
seasonal Gaussian log-return process against flat cash is a defensible null.
Describe why this approximates the claim in the research plan before init.
For example, freeze the following field alongside the other policy fields.

```json
"calibration": {"lag": 21, "rho": 0.8, "seed": 91200, "replications": 1000}
```

Preflight prints a calibration plan before evaluating the baseline.
For adjusted tail q, let f = 1 − q − min(0.02, q). Even perfect coverage
requires ceil(1.96² × f / (1 − f)) replications to clear the Wilson floor.
Initialization rejects counts below this minimum or 1,000, whichever is
higher. Budget 64 with one baseline and alpha 0.05 requires 2,494 paths.
The recommended 16,955 paths give about 83% probability of clearing the
floor **if true coverage equals nominal**. The planner starts with a normal
approximation and checks the binomial probability at the recommended count,
increasing by 5% until it reaches 80%. Discrete power can vary between
adjacent counts. This measures calibration precision, separate from power
to detect an edge. More simulations cannot repair a biased interval.

Inspect `power_at_configured_replications` and `power_warning` in the plan.
The 2,494-path minimum above gives only 14.67% power under nominal coverage.
The warning threshold is 80%. The initialization report extrapolates
`estimated_uncached_seconds` from three paths on the current machine using
the actual scored clock, bootstrap policy and draws. Timing is approximate
and excluded from the journal comparison. The pilot contributes no hits
to the final counts.

The first comparison stores both coverage counts in
`.naughty-calibration.sqlite3` in the working directory. Subsequent CLI
processes reuse the row only for a matching manifest digest, policy
(including both seeds), sample length, duration, tail, runtime versions,
evaluator digest and implementation fingerprints. A transaction serializes
writers. A failed simulation publishes no partial result. The comparison
includes the design and artifact hashes and remains reproducible without
the cache. Use only a trusted local cache. Checksums detect accidental
changes and cannot authenticate a writer. On checksum failure, stop
writers and move only `.naughty-calibration.sqlite3` and its SQLite side
files to a quarantine directory. Preserve the journal and frozen evidence.

If calibration fails after evaluation, `campaign.py status` reports
`calibration_pending`. The attempt still counts. The journal pins the saved
artifacts and calibration design and blocks further selection and new runs.
Restore the original runtime, resolve the cache or simulation failure and
run `uv run python campaign.py finish T001` with the affected trial ID.
This replays the comparison from verified files without executing strategy
code. Repeated failures leave the same attempt open. For a failure during
a read-only comparison or ranking, retry the original command after repair.

If extra trials tighten the tail after initialization, the frozen rule raises
replications only as needed to preserve feasibility, alongside the existing
draw correction. The comparison records actual counts and the revised plan.
Estimate the computational cost before declaring the initial search budget.

The null starts independent seasonal chains in stationarity at zero mean
and 1% marginal per-bar log standard deviation. Choose a positive lag
shorter than the sample, 0 ≤ rho < 1, a nonnegative seed and at least
1,000 paths. Set rho to zero for IID. Set `known_lags` separately to test
the rule with explicit knowledge of the seasonal period. The evaluator
replays the actual duration, block rules, method, draw count, bootstrap
seed and adjusted tail. Runtime scales with replications and draws.
Each path counts once. The smallest lower bound must cover zero because
a positive claim requires every length to clear zero. The comparison
stores the specification, hits, coverage, 95% Wilson interval and design
digest in the campaign journal. This is a marginal check of a zero-growth
bound. Selection, nonzero hurdles, risky benchmarks and actual strategy
returns require separate evidence. Leave calibration unset for unsupported
claims including Sharpe. Empirical coverage then stays null.

The coverage floor is nominal confidence less the smaller of two percentage
points and the adjusted tail probability. This operational tolerance limits
the allowed excess error to at most one additional nominal tail. An interval
entirely below the floor yields `insufficient_evidence`, blocks qualification
before holdout access and cannot be overridden. An interval crossing the floor
is inconclusive. Even an interval entirely above the floor cannot establish
that the null represents the strategy. Record selection risk separately.

Increase draws for small tails. Inspect `blocks_per_draw` and `warnings` for every
block length. Fewer than five blocks triggers a warning because draws may vary too
little. Assess sample adequacy before freezing the protocol. A failed `signal_check` always marks the comparison
`inconclusive` (never `reject`) and is recorded in `results.tsv`. A `review` result still
needs the other mandate checks, including recent-fold (`folds[-1]`) decay, exposure-matched
passive drift, payoff skewness and leave-one-block-out stability (as unstudentized percentile Sharpe bounds distort under strong skew),
stress, OMS, signal timing, accounting, pre-registered tie-breaking and full-family validation. `campaign.py` never
promotes a strategy automatically.

At close, run `uv run python compare.py evidence/T000 evidence/Txxx --extra-trials M --validate N`.
M is the sum of journaled alternatives and unjournaled trials E, including
mid-campaign screens and sweep cells. Standalone `compare.py` cannot read
the journal. Use 0 if none. For journal commands, pass only E. Its declared
value cannot decrease as new screens are added.
N counts all alternatives including prior trials, T000, attempts and unpooled checks.
Save the JSON. Check its decision even if the command succeeds. The validation bundle
uses the scored ledger and closed trades without another engine run. Use the pooled
matrix separately for the selected revision's correlation-adjusted DSR.

For a dependence sensitivity check, add the verified development ledger paths
to the comparison. The pool must include both compared revisions, cover the
full comparison clock and use compatible annualization. Include comparable
screens and losers exactly once, including genuine duplicate attempts.

```sh
uv run python compare.py evidence/T000 evidence/T001 --extra-trials 0 --effective-trials evidence/T000/returns.parquet evidence/T001/returns.parquet
```

The top-level bounds and decision still use raw Bonferroni. The nested
`effective_trials` report uses the same draws and recomputes paired and
standalone bounds at `alpha / (nominal - pooled + n_effective)`.
Both reports apply identical qualification rules at their respective tails.
A veto blocks either report even when its numerical gates clear. The nested
result remains `sensitivity_only` and cannot authorize promotion.
Constant paths, unpooled attempts and unused budget retain nominal weight.
The estimate uses the ledger's return correlations under a Gaussian dependence
model at confidence `1 - alpha`. This sensitivity analysis does not establish
equivalent family-wise error control or change holdout eligibility.

To evaluate the selected finalist once on the sealed holdout, run
`uv run python campaign.py holdout Txxx /path/to/sealed_holdout.parquet --extra-trials E`
using only the unjournaled count. Resolve every pending screen first.
A completed screen requires a summary or ledger. The journal archives
specifications and evidence in `screen_evidence/` and checks their digests
on subsequent reads. A rejected or failed screen still consumes its budget.
Use optional `--signals-sha256` and `--returns-sha256` on `screen finish`
to record comparable path fingerprints for collision checks. The journal checks the corrected decision before reading the holdout and again at reservation, blocks any result other
than `review`, and records `final_comparison` in holdout status. Omit `--extra-trials`
for the subsequent T000 run. The command preflights holdout schema, UTC timestamps, warmup and streams before committing the seal,
locks the campaign against further development `run`s or second-candidate retries,
writes `holdout_eval/Txxx`, and permits at most `T000` on that exact holdout file for
baseline comparison once the finalist's holdout run finishes with `decision="evaluated"`. Use
`uv run python evaluate.py <frozen_candidate.py> <eval_dir> --holdout /path/to/sealed_holdout.parquet`
only for unjournaled runs. Include warmup bars before `holdout_start` in both workflows.

For a single development window without journaling, run
`uv run python evaluate.py strategy.py evidence/example`. Adapt the harness
before baseline for other timestamps or custom costs.

Read signal_check for both baseline and candidate. For simple market rules,
the evaluator replays watched signals against the side and timestamp of
every trade leg. With `on_reset`, the closed side stays locked until its
entry signal is false on a later flat bar or the opposite side enters.
Dynamic `.size(...)` expressions on simple market rules stay on
automatic `signal_check` (`--check-only` does not simulate fills): put zero-size entry gates in
`enter=` rather than `.size(...)`, and keep active sizes above venue minimum lot/notional and margin
limits so `dust_skips` or `order_denials` do not fail the replay. A mismatch blocks review. For manual results,
reconstruct the relevant order lifecycle before promoting a strategy.

Each completed trial contains result.json, returns.parquet, equity.parquet,
trades.parquet and signals.parquet. The last file includes user watches and
automatic research_ fields for directional rules or a scalar weight. For
other weight models instrument your own decision series. Mode B also records
checksummed `fills.parquet` and per-symbol `terminal_positions`. The checker
replays the fills in event order, settles funding on carried inventory and checks
fees, close prices, equity, returns and final inventory. Independently verify
target weights, eligibility and order timing even when the accounting matches.
Legacy position summaries cannot recover individual fills. Run
`uv run python .agents/skills/naughty/scripts/reconcile_equity.py` from the project root
with the trial directory (development or holdout), `--bars <snapshot.parquet> --atol <absolute_tolerance> --strict` before promoting a simple
Mode A or Mode B market candidate. Preserve partial output on errors.

## Evidence and promotion

Use a fresh campaign directory with the complete template, including
`integrity.py`. Finish older campaigns with their original frozen files.
Before initialization, freeze the economic mechanism and holdout limits in
`manifest.json`. The following fragment illustrates one possible design.
Replace the thresholds, parameter mapping and data fields with the actual
protocol. Set explicit stress criteria in `gates.json` too.

```json
{
  "mechanism": "Forced sales temporarily depress prices, followed by inventory replenishment.",
  "holdout_constraints": {"max_drawdown": 0.20, "min_cagr": 0.05},
  "point_in_time": ["published_ns", "revision_ns", "membership_known_ns"],
  "robustness": {"cost_multipliers": [2], "execution_models": ["no_touch", "partial"]},
  "parameter_grid": {
    "parameter": "entry_distance",
    "values": {"T001": 0.8, "T002": 1.0, "T003": 1.2},
    "max_drop": 0.02
  }
}
```

- Supply each required knowledge clock on all rows including warmup, references and holdout. The evaluator checks these columns and `action_known_ns` whenever present. Use exact Int64 UTC nanoseconds for the latest publication, vintage, membership or corporate action used. Revision time must be at least publication time. Each clock must be at or before bar availability. Audit missing constituents, delistings, true vendor vintages, transformations and publication latency independently. A timestamp alone cannot prove provenance.
- The two optional execution models rerun the strategy at the original start and fees with seed 42. `no_touch` sets the engine's probability of filling on a limit touch to zero. `partial` uses its LimitOrderPartialFillModel. Check whether the relevant orders were actually affected. Neither model estimates queue depth or latency. Start windows share one end date. `sample_diversity` reports one disjoint sample and the fraction of repeated bar observations. Fee and execution scenarios never add independent windows.
- The optional one-dimensional grid compares the finalist to its immediate neighbors using the statistical objective in native units. Audit that revisions actually differ only by the declared parameter. A boundary winner, missing neighbor or duplicate revision leaves the test pending. The largest observed drop must be at most `max_drop`. Without a grid, supply independent perturbation evidence in the human review.
- Holdout constraints use the same inclusive point limits as development. The global trade minimum also applies. Freeze separate power, uncertainty and relative benchmark tests in the mandate and document the results in the unseen evidence review.

### Review and recheck

A human reviewer must inspect every manual decision replay, including
all stress runs covered by the result. Record the verdict against the
trial's result checksum. Never issue an attestation on a human's behalf
without their actual decision and supporting evidence.

```sh
uv run python campaign.py attest T001 signals accept replay.md --reviewer "Reviewer name"
uv run python campaign.py recheck T001 --extra-trials 7
```

Use `reject` for failed human review. Supply a separate review for T000
when required. An immutable review cannot override an automated failure.
Raw evidence retains `manual`. Journal rechecks show `attested` separately
from automated matches. Use `eligibility` for qualification. Standalone
`compare.py` has no journal approvals. Constrained ranking still determines
the one permitted finalist. Recheck, rank and holdout inspection counts
cannot decrease. Resolve development reviews before opening.

Recheck reports the selected trial's nominal Deflated Sharpe Ratio using
the engine's default variance estimate and the actual count including
errors and external screens. Inspect `benchmark_T000` for the finalist’s
development beta, annualized arithmetic intercept, residual volatility and
R² against aligned baseline net returns. The intercept is descriptive and
does not establish alpha. CSCV PBO uses distinct nonconstant aligned
development paths including losers. Inspect exclusions, metric, partition
count and unpooled trials. Total return approximates growth selection over
equal durations. PBO does not reproduce constrained selection, risk gates
or adaptive generation. Sharpe diagnostics do not test a CAGR target.
Check dependence, regime coverage and sample size. Neither diagnostic
relaxes the original multiplicity correction.

### Five promotion questions

After the finalist and any required baseline have been evaluated, record
`holdout_signals` reviews on each manual holdout result. Use the same
attestation command with the finalist ID for the five topics below.
Provide a separate evidence file for each topic.

| Topic | Required evidence |
| --- | --- |
| `rationale` | Economic mechanism, counterparties, time horizon and conditions for decay |
| `control` | Prespecified competing explanation, control revision, directional prediction, effect and uncertainty. A falsified control prediction blocks promotion. |
| `search` | Reconciled prior trials, engine attempts, journaled screen alternatives and unjournaled trials including losers and errors. Explain the statistical diagnostics. |
| `robustness` | JSON with four nonempty text fields named `parameters`, `alternative_samples`, `execution`, `point_in_time` and the structured `inference` object below. Cite evidence and results for each. A passing fee shock above 1× is required. |
| `unseen` | Independent custody, dates, prior access, overlapping samples, power and prespecified holdout results including the benchmark when required |

For the robustness attestation, copy the finalist's `inference_record`
from `campaign.py status` after holdout evaluation into the `inference`
object. Add exactly `decision` and `justification`. Explain sample size,
dependence, null applicability and selection effects. Both attestation and
audit verify the fields and SHA-256 against the immutable final comparison.
The journal is the evidence artifact. External coverage estimates can be
discussed in the justification but cannot replace the recorded estimate.

- Use `accept` only for a reference within tolerance without risk warnings.
- Unknown or inconclusive calibration and outstanding warnings require
  `override` to proceed. Document independent support and the limitations
  of the claim. The audit retains the override and original warning.
- Use `insufficient_evidence` to stop promotion even if other checks pass.
  When the computed interval fails the floor this is the only outcome.

For alternative samples use independent market or regime tests with
frozen boundaries and the same revision. Include poor outcomes. Check
common factors and overlapping dates. Review the registry's other uses of
that revision. Never count overlapping start windows as independent tests.

Refresh the shared registry with `research_registry.py` at the common
campaign root. Then run from the campaign directory

```sh
uv run python campaign.py audit --registry /path/to/root/registry.sqlite3
```

Save the JSON with the report. Only `promotion="eligible"` clears these
research checks. Missing evidence stays pending. A failed check blocks
promotion. Eligibility never authorizes trading. Without a registry, the
unseen question stays pending. Exact snapshot reuse by another indexed
campaign blocks promotion. Check reformatted data, partially overlapping
intervals, outside inspections and stale registry coverage manually.

Journal protections prevent ordinary updates, replacement and deletion
of completed records. The registry checks prior protocol, reviews,
inspections and openings on refresh, including failed preflights that
reached structural validation. Retain independent backups of both
databases, frozen code, dependency lock and sidecars. Local SQLite
protections cannot prevent an administrator from replacing both copies.
Reviewer names are recorded declarations without identity authentication.

### Holdout exposure

After eligibility checks and hashing, the journal records an inspection
before structural preflight. The campaign enters `exposed` until the
reservation transaction seals that inspection. A failed preflight, changed
file or interrupted process leaves the exposure open. Check
`uv run python campaign.py status` for the inspection ID and snapshot hash.
Development, ranking, rechecks and another inspection are blocked.

A human reviewer must assess which data, errors, logs or performance
information became visible and whether they could influence the search.
If only structural checks were visible and the reviewer explicitly
authorizes resumption, record that decision and their written assessment.

```sh
uv run python campaign.py adjudicate 1 resume assessment.md --reviewer "Reviewer name"
```

Use `retire` instead of `resume` when contamination occurred or cannot be
ruled out. Retirement permanently blocks further research and promotion in
this campaign. Decisions are append-only and apply to one inspection.
An adjudication never reopens a sealed campaign. Refresh the shared
registry after each decision and include the inspection history in the audit.

### Stress evidence

Every fee or execution shock is compared to the normal return hash for
the same start date. Inspect the effective maker, taker and stop-slip
rates and the engine fill model, alongside the survival gates.

- `applied` means the adverse setting and net return path both changed.
- `insensitive` means the setting changed but the return path was identical.
  Check whether the relevant orders actually occurred.
- `ineffective` means the changed assumption or comparison path could
  not be established. Multiplying all-zero fees and slippage is one example.
  Such a run cannot pass robustness or qualify a finalist.

Only a verified cost change can satisfy the fee-shock requirement. A
different execution model alone cannot supply cost evidence. Reducing a
maker rebate counts as an adverse change.
