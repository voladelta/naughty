# Autonomous strategy research

Use this workflow when the user requests autonomous experiments or asks to resume a campaign. Keep ordinary backtests and sweeps on the standard workflow. Research ends with a report. Never start paper trading, a signal feed or live execution from this loop.

Follow the user's research direction by default. Keep their thesis and constraints fixed even when execution is autonomous. When the user delegates market or hypothesis selection, use [edge discovery](edge-discovery.md) only for those open choices. For example, “find an edge on BNB” leaves the mechanism open and fixes the instrument. On resume, preserve the recorded mandate and frozen protocol.

## Before `init`

Copy the templates in `assets/research/` into a new `research/<campaign>/` directory and complete [program.md](../assets/research/program.md), [manifest.json](../assets/research/manifest.json) and [gates.json](../assets/research/gates.json). [campaign.py](../assets/research/campaign.py) reserves attempts, recovers completed runs, enforces one-time sealed holdout opening and exports `results.tsv`. [compare.py](../assets/research/compare.py) checks matched ledgers, chronological folds and paired/standalone bootstrap bounds.

- **Declare the [research contract](../assets/research/program.md#research-contract).** Complete the `research` block in `manifest.json` with `version`, `profile`, `claim`, `observation_unit`, `independence_unit`, `benchmark` and `screen_budget`. Legacy manifests without `research` remain valid as version `1` with profile `bar_returns.v1`. Version `2` with profile `bar_returns.v1` requires an explicit non-empty `venue`. The campaign runner accepts only `bar_returns.v1`. The registry can also index `event_probability.v1` journals from other evaluators. Set `screen_budget` before initialization. It counts alternatives across screens, and the template default of zero disables screening.
- **Choose the [development objective](../assets/research/program.md#choosing-a-development-objective).** Choose paired improvement or [constrained selection](../assets/research/program.md#constrained-selection) before seeing results. Either supports Sharpe or CAGR, absolute limits and [development stress runs](../assets/research/program.md#stress-runs-and-pl-quality). Review both paths in `path_metrics` before tie-breaking.
- **Freeze the protocol first.** Include the [promotion evidence design](../assets/research/program.md#evidence-and-promotion) before scoring. Fix the data snapshot, point-in-time universe, timeframe, venue (`BINANCE_PERP` in the template), `fees` (including any `Fees` spread or stop-slip fields), risk limits, exposure-matched drift benchmark, development folds, minimum meaningful improvement, validation gates, total screen/forecast/sweep cap alongside engine `budget`, deterministic tie-break rule among `"review"` finalists, and pre-committed holdout acceptance criteria calibrated to holdout duration and statistical power. Resolve missing material constraints with the user; in explicitly delegated discovery, record reversible defaults and ask only when a missing constraint or authorization blocks valid scoring. Keep the evaluator and data boundaries outside the editable strategy.
- **Replace schema placeholders.** The 28-day window in `manifest.json` and `min_trades: 0` in `gates.json` are placeholders only: use multi-regime spans and a positive `min_trades` on historical data to block low-sample filter stacking, set optional `min_holdout_bars` (integer >= 2) in `manifest.json` if you want a hard minimum scored holdout length (enforced by both `campaign.py holdout` and standalone `evaluate.py --holdout`), allow at least `max(min_holdout_bars, max(block_bars) + 1)` scored bars for journaled release (49 with the defaults), set `fold_starts` or `min_fold_wins` before `init` so episodic strategies span active regimes, and set `min_sharpe` to `null` only for purely relative mandates (defensive/loss-reduction rules or execution refinements of an already-vetted live incumbent).
- **Pin market metadata.** Set `price_precision` in the manifest to the instrument’s decimal precision (integer 0–8, template default 8) before scoring. Use the same precision in both windows. Inferring precision from future prices can change earlier trades. All prices must remain positive after rounding. With `include_spread=true`, supply finite nonnegative spreads on every scored bar. Freeze any causal gap handling before preparing snapshots. Use positive finite capital and JSON booleans for `settle_funding` and `compare_baseline`. Both finalist and baseline must pass preflight on identical holdout bytes by default. Set `compare_baseline` to false before initialization only if the mandate excludes a holdout baseline. This also disables its later holdout run.
- **Choose `T000` carefully.** The fixed benchmark cannot open the sealed holdout first. Reserve `T001` for the first mechanism that could become a finalist and count earlier screens in `prior_trials_including_baseline`. Choose passive buy-and-hold when testing against underlying exposure. For a cash mandate, CAGR and constrained screens accept a flat benchmark on the same clock. Paired Sharpe requires defined benchmark Sharpe overall and on at least `min_fold_wins` folds. If a trial reaches `calibration_pending`, follow the [recovery procedure](calibration.md#recovery-and-cache) and use `finish` on that same trial.
- **Fit or adapt the [evaluator](../assets/research/evaluate.py).** The default harness expects trusted, self-contained bar strategies without attached adapters, relative imports or local sibling imports (`evaluate.py` performs best-effort static checks—not a security sandbox—so `candidate_sha256` covers candidate logic), UTC closes in `timestamp` and preserved publication delays in optional `ts_init` (it rejects `ts_event` columns, fails on any `plan.warnings_for_streams(...)`, and constructs `nt.Fees(**config["fees"])` directly with no `TieredFeeModel`). For [aligned panels](../assets/research/program.md#reference-data-and-point-in-time-portfolios), declare data-only `reference_symbols` and use `symbols` instead of `symbol` for Mode B portfolios. Adapt before `init` for tick data, sparse panels or custom fee models.
- **Pin `score_start` and audit inputs.** Independently [audit coverage](data-integrity.md) before scoring and pin a common `score_start` after sufficient warmup. Slice on availability. Scored holdout events must be strictly newer than every development event, even if a different publication delay moves them across the split. Match both clocks in overlapping warmup. Earlier bars initialize indicators without contributing trades or returns, and the engine starts flat at both `score_start` and `holdout_start` (check holding horizon against window length so dropped prior crossover positions or immediate bar-1 level entries do not dominate short windows). Disclose whether `score_start` or `holdout_start` falls inside model pretraining history. Reserve a final chronological holdout outside the search data and never inspect it with `--check-only`.
- **Keep automatic `signal_check` clean.** Simple Mode A market rules stay on automatic `signal_check` even with dynamic `.size(...)` (`--check-only` does not simulate fills): put zero-size entry gates in `enter=` rather than `.size(...)`, and verify active sizes clear venue minimum lot/notional and margin limits so `dust_skips` or `order_denials` do not mark trials `inconclusive`.
- **Run and preserve the baseline.** Run `T000` through the same checks as candidates and preserve the baseline and each revision separately from the current best `strategy.py`. Record any additional gates and the final decision in [progress.md](../assets/research/progress.md). On resume, verify saved revisions and data against the record, reconcile unfinished trials and restore the remaining budget. Each reserved attempt consumes budget even if interrupted; recover completed evidence before advancing and record missing results as errors. A restart never resets the trial count.
- **Attach trial metadata.** When recording a journaled trial, label its `--mechanism`, `--kind` (`baseline`, `discovery`, `refinement`, `control` or `replication`), and optional control specification (`--control-ref`, `--control-rival`, `--control-metric`, `--control-direction`, `--control-min-effect`). Attach a domain-agnostic evidence summary so later review can distinguish `not_applicable` checks from `inconclusive` ones without reading the candidate. `results.tsv` columns remain unchanged.

## Research memory

From the project root, refresh the [registry](../scripts/research_registry.py) before a new campaign, on resume, at checkpoints and after any holdout opening.

```sh
uv run python .agents/skills/naughty/scripts/research_registry.py research
```

The command indexes campaign journals below the given root into `registry.sqlite3`. Keep campaign folder names stable and unique. Archived entries persist. Label the mechanism and parent campaign in the manifest. Record a reviewed conclusion with `--exhausted "mechanism name"` only after documenting the reason in progress notes. Rejected hypotheses alone do not establish exhaustion. Use `--context <name>` (default `"default"`) to scope exhausted mechanisms to a market, profile or mandate context while keeping legacy invocations compatible. The index stores each campaign's `profile`, `screen_alternatives` and derived `research_context`; `similarities()` compares only trials sharing a profile and exact clock/annualization. Non-bar profiles without return ledgers index cleanly with no similarity vector.

Check earlier holdout starts, final scored timestamps (nanoseconds when available) and hashes for overlap. Also record any inspections outside the journal manually. Refresh rejects decreases in prior or extra counts and changes to completed trial records. Restore the latest journal and evidence if this happens. The index reads journal metadata and development ledgers only. It does not enforce cross-campaign isolation. Reconcile engine attempts with declared extra trials and unjournaled screens. Avoid adding overlapping prior counts twice. Exact path hashes and nearest Pearson correlations on matching clocks and annualizations flag potential duplication. Confirm comparability of costs, universe and protocol before pooling. Constant paths have no correlation estimate.

## Protect the evidence

- **Carry history forward.** Link related campaigns in `progress.md`, including abandoned branches and previously opened holdouts. Include all scored alternatives that informed selection in multiple-testing checks. Pool only comparable return series and disclose gaps. Never reuse an opened holdout as fresh evidence.
- **Screen cheaply.** Use the [factor discovery workflow](factor-discovery.md) for panel hypotheses. Optional raw-forecast horizon checks or vectorized strategy screens may precede full engine evaluation on development data within the pre-registered screen cap. Match the universe, signal lag, costs and funding rules, and use overlap-safe uncertainty plus a round-trip friction hurdle on multi-bar horizons. Log every check and screen (including rejects) in a separate file such as `screens.tsv` and `progress.md`—never hand-edit a `campaign.py`-managed `results.tsv`—and save compatible vectorized screen net returns into a `ReturnLedger` archive so correlation can be discounted via `effective_trials()`. Put pre-init screens into `prior_trials_including_baseline`; because `gates.json` is frozen at `init`, carry mid-campaign screens and `nt.sweep` cells into total `n_trials` and `compare.py --extra-trials` at close (and disclose unpooled screen counts when `ReturnLedger`-based checks cover only pooled return series). Confirm screened finalists through the frozen evaluator before promotion or holdout access.
- **Identify duplicates.** Compare aligned signals and net return paths separately under the same protocol. Keep every row in `results.tsv` and link duplicates and replays to the original trial. Report attempts, distinct signals and distinct return paths separately using `signals_sha256` and `returns_sha256` on matching clocks. Raw rule signals exclude sizing, risk overlays and custom telemetry; missing hashes mean unknown, and identical scores alone cannot establish duplication.
- **Journal screens directly.** In a journaled campaign, record every screen—including rejects and parameter-only variants—through first-class screen accounting: reserve alternatives before scoring and close each reservation as `completed`, `rejected` or `error`. For example, with a budget of at least three and a saved specification, run `uv run python campaign.py screen reserve carry forecast spec.json --alternatives 3`. After scoring, use the returned ID and saved evidence in `uv run python campaign.py screen finish S001 --status completed --summary summary.json`. Inspect the ledger with `uv run python campaign.py screens`. Each screen records its `alternatives` count and evidence; `rank`, `recheck` and `holdout` automatically add `sum(alternatives)` across all `screens` rows to the closing denominator. Pass `--extra-trials` only for external or unjournaled trials; legacy journals without `screens` contribute zero.
- **Check [edge persistence](../assets/research/program.md#edge-persistence).** Report both halves, block spans and uncertainty warnings. A weak recent half or a large change relative to a descriptive HAC standard error cannot by itself establish a break. Keep these diagnostics out of ranking and promotion.
- **Reconcile finalists.** Independently reconstruct equity from fills and market data before promotion or holdout access. Check signal and fill times, signed quantities, funding on carried positions at settlement, fees, slippage and terminal holdings or unwind costs against frozen tolerances, and block promotion until material discrepancies are resolved.

For simple Mode A or Mode B market trades at bar closes, run the [trial checker](../scripts/reconcile_equity.py) from the project root with your frozen tolerance:

```sh
uv run python .agents/skills/naughty/scripts/reconcile_equity.py research/<campaign>/evidence/T001 \
  --bars research/<campaign>/development.parquet --atol 0.01 --strict
```

Mode B uses checksummed `fills.parquet` in callback order and checks terminal inventory per symbol. For adapted staggered panels, equity marks must match the union of traded bar availability times. A symbol may lack a bar only while flat and without a fill at that time. The default evaluator still requires aligned panels. Its `signal_check` remains manual because accounting cannot validate target weights. Mode A infers one entry and at most one exit per position. The checker verifies close prices at instrument precision and positive volume, recomputes taker fees (using quote-currency precision, venue-aware funding settlement rounded to quote currency that skips non-perp venues, and observed spread when `Fees.include_spread` is enabled) and matches every equity mark and terminal quantity. For enabled perp settlement, supply UTC close bars with explicit sparse `funding_settlement` (null/NaN means no payment; audit expected settlement times separately; funding uses a finite positive `mark_px` when supplied and otherwise the raw, unrounded bar close). On ordinary bars the engine marks equity, settles funding on carried inventory, then processes fills; the final sample includes terminal cash flows. Inspect the evaluator's [signal replay](execution-semantics.md#replaying-market-entries) and investigate failed or manual checks—price agreement alone cannot prove execution at a completed close.

For Mode A snapshots containing `ts_init` or partial fills, and for non-close or slipped fills and custom costs, provide independently ordered events for a single linear unit contract using `uv run python .agents/skills/naughty/scripts/reconcile_equity.py events.csv --capital 100000 --atol 0.01`. Verify sample coverage, settlement order and final inventory independently, and adapt the accounting for inverse contracts, portfolios or external cash flows.

## Evidence-gated phase progression

Research proceeds through soft evidence gates rather than a fixed slot count: **Discovery -> Screening -> Falsification -> Refinement -> Validation -> Promotion**. It is valid to carry an `unresolved` empirical edge forward when the evidence is incomplete but the next test is discriminating; record the unresolved status and the missing check rather than inflating the claim. Do not spend refinement budget on entry, exit or sizing polish before a discriminating control has ruled out the leading competing explanation. Promotion still requires the frozen gates, full-family search accounting, promotion evidence and holdout discipline; phase labels never relax them.

Use `campaign.py brief` to frame a hypothesis, `campaign.py collision` to check a proposal against the existing record, and `campaign.py fixture` to stage isolated worker files before the lead evaluates them through the journal. See [optional coordination](research-coordination.md) for blind discovery, fixture staging and reviewer routing.

## Run one experiment at a time

1. **Formulate one falsifiable change.** Run a [mandatory control experiment](edge-discovery.md#what-would-falsify-this-edge) per proposed edge. When hypothesis selection is delegated, weigh the [economic premise](edge-discovery.md), parsimony (change one causal component per trial relative to `--parent` rather than bundling edits or stacking conjunctive thresholds), what the next test could teach and which alternative it would displace. When diagnosing development losses or binding drawdowns, verify the revision targets a repeatable mechanism failure and helps outside the single worst episode rather than tailoring rules to specific `trades.parquet` timestamps or visible fold cuts. Save a reproducible candidate based on a known trial and keep unrelated user edits intact.
2. **Preflight and score.** Follow [backtesting](backtesting.md) and [validation](validation.md). Run `uv run python evaluate.py candidate.py --check-only` in the copied campaign before spending a slot. Resolve any `blocked` result before reserving. For enabled perp settlement, verify scored `funding_finite_rows` and the settlement schedule. Use the [campaign manifest rules](../assets/research/program.md#development-harness) for windows with no scheduled events. Inspect the plan. In a journaled campaign, use `uv run python campaign.py run candidate.py "hypothesis" --parent T000` as the sole scoring step. For an unjournaled trial use `uv run python evaluate.py candidate.py evidence/example`. Check trades and OMS diagnostics. Running `nt.run` on the full file permits warmup trades and slicing first loses history. Record broken runs as errors and diagnose them separately from poor performance.
3. **Evaluate gates and diagnostics.**
   - With the default paired Sharpe screen, `campaign.py` screens every trial against fixed baseline `T000` using `gates.json`: point `floor` (`> min_sharpe` unless `null`), point `margin` (`> T000 + min_sharpe_gain`), `max_drawdown_increase`, `min_trades` (candidate trade count includes positions still open at the end), `min_fold_wins` (folds where the baseline Sharpe is undefined/`None` count toward neither `wins` nor `defined_folds`), Bonferroni circular block-bootstrap `paired` lower bound above zero (testing `> 0`; `min_sharpe_gain` is enforced on the point estimate only), and—whenever `min_sharpe` is not `null`—the candidate's `standalone` lower bound above `min_sharpe`.
   - Children of a passing parent (`--parent T001`) can inherit `T001`'s fold noise against `T000`. Compare directly against the current incumbent with `compare.py` (risk or turnover refinements without another `+min_sharpe_gain` jump require prespecified mandate criteria) or pick among all `review` candidates at close via the pre-registered tie-breaker and full-family validation.
   - Because unstudentized percentile Sharpe bootstrap can understate jump risk on negatively skewed carry/liquidity rules and over-penalize positively skewed episodic winners, inspect payoff skewness, leave-one-block-out stability (saved validation report), exposure-matched drift (e.g., average net exposure times asset return or long/short attribution) and recent-fold behavior (`folds[-1]`) during `review`.
   - When comparing candidates across different exposure budgets, overlapping-tranche holds or event sparsity, rank on scale-invariant risk-adjusted metrics (such as Sharpe, robust/smooth Calmar or a constrained `ranking_objective`) rather than raw unscaled dollar P&L, which systematically penalizes sparse or fractional-slot rules.
   - **Single-mechanism purity:** never bundle an unrelated `else` fallback rule on inactive bars of a sparse primary signal to boost Sharpe or calendar consistency; evaluate orthogonal sleeves as separate trials and combine them only at the portfolio layer.
   - **Dimensionless invariance & plateau gate:** express thresholds in dimensionless units (rolling volatility, volume share, lagged long-window RMS/median or causal rank). Reject raw two-sided interior bands `(a, b]` and cliff thresholds whose `±15%` neighbors lose more than 35% of risk-adjusted quality.
   - **Search-adjusted hurdles:** never gate multi-variant searches on an unadjusted single-path p-value; check catalog max-null quantiles and cumulative `n_trials`.
   - Treat every fold used for selection as development data, use identical prespecified seeds for stochastic tests, and never treat a repeated deterministic backtest as new evidence.
4. **Decide conservatively.** Apply the frozen gates. Paired selection requires the point margin and corrected improvement bounds. Constrained selection requires absolute limits and corrected standalone bounds. Report any underperformance against T000. Mark ambiguous results or failed signal replays `inconclusive`. Never relax a gate to manufacture a winner.
5. **Log cleanly.** In a journaled campaign, let `campaign.py` regenerate [results.tsv](../assets/research/results.tsv) (never hand-edit it); log raw-forecast checks, vectorized screens and `nt.sweep` cells separately and include them in the search count. Outside `campaign.py`, append one row per attempt (including each sweep cell) with trial ID, parent, hypothesis, revision or patch, parameters, reproduction command, scores, signal check, gate outcomes, decision and evidence path. Save compatible return series across sweeps, screens and researchers with `nt.validation.ReturnLedger` (including losers) and use `uv run python campaign.py ledgers` to obtain verified development paths. Resolve pending trials first. Pool the JSON `paths` values and comparable external ledgers via `nt.validation.ReturnLedger.load(*paths)` (trials sharing `strategy.name` receive `candidate_id="<name>#0"` and are distinguished by `run_order` and `code_version`). Keep errors in the log even when no returns exist.
6. **Checkpoint.** Update the best strategy and [progress record](../assets/research/progress.md) with engine/screen budget use, elapsed time, single-factor lineage notes and trial counts before continuing or handing off. Honor all user limits.

If progress stalls, check execution errors, data alignment, recent-fold decay versus quiet-regime dormancy, measurement uncertainty and duplicate designs. See [optional coordination](research-coordination.md) for independent design passes, restarts and shared budgets.

## Close the campaign

Stop at the agreed limit, when the goal is met or when no credible test remains within budget.

- **Resolve manual checks.** Follow [review and recheck](../assets/research/program.md#review-and-recheck). Human decisions must be backed by written evidence. Leave missing reviews pending.
- **Pick at most one finalist.** For constrained selection run `uv run python campaign.py rank --extra-trials E` and consider only its finalist. For paired selection use the pre-registered tie-breaker among `review` candidates. Pass only external or unjournaled screens in `E`. Journaled `screens` rows contribute `sum(alternatives)` to the closing denominator automatically.
- **Recheck against the full search.** Without modifying frozen `gates.json`, run `uv run python compare.py evidence/T000 evidence/Txxx --extra-trials M --validate N` and save the JSON. For standalone `compare.py`, M includes every mid-campaign screen alternative and sweep cell, journaled or external. For `campaign.py` commands, E counts only external trials. The journal adds its own alternatives automatically. Use zero for an empty count. N is `prior_trials_including_baseline` plus actual post-baseline attempts (including errors) plus the total extra count including screen alternatives. Count T000 once and include unpooled checks in the appropriate term. The comparison uses the frozen budget plus prior trials and M. The validation bundle uses N and the saved returns and closed trades without rescoring. For journaled evidence also run `uv run python campaign.py recheck Txxx --extra-trials E` and require `eligibility="review"` there. Standalone comparisons cannot see journal attestations. Inspect block counts and warnings, then compute [deflated Sharpe for the selected revision](validation.md) with the pooled return matrix. The default `ReturnLedger.dsr()` scores the highest Sharpe, which may be a different revision.
- **Optional sensitivity check.** Add `--effective-trials <ledger1> <ledger2> ...` to compare both bootstrap tails on the same draws. Keep the raw decision for release. See [validation](validation.md).
- **Open the sealed holdout once (or leave it sealed).** If no candidate qualifies, leave the holdout sealed. If one qualifies, freeze it and evaluate the sealed holdout once without modifying any frozen campaign files:
  - In a journaled campaign, run `uv run python campaign.py holdout Txxx /path/to/sealed_holdout.parquet --extra-trials E` after resolving every pending screen, explicitly passing zero if applicable. `E` counts external/unjournaled trials only; the journal adds journaled `screens` alternatives automatically. The journal repeats the comparison and saves `final_comparison` with the seal. It preflights holdout schema, UTC timestamps, warmup and streams before committing the one-time seal in `campaign.sqlite3`, locks out further development `run`s, and permits at most one `T000` run on that exact holdout file for baseline comparison once the finalist's holdout run finishes with `decision="evaluated"`. Omit `--extra-trials` for T000.
  - Use `uv run python evaluate.py <frozen_candidate.py> <eval_dir> --holdout /path/to/sealed_holdout.parquet` only for unjournaled runs.
  - If preflight fails, check the [holdout exposure state](../assets/research/program.md#holdout-exposure). Leave the campaign paused for documented human adjudication. Never substitute snapshots or resume development while exposed.
  - Reconcile `holdout_eval/Txxx` with `reconcile_equity.py`, judge against pre-committed acceptance criteria and holdout-duration power limits, and report failure without retuning or trying another candidate on that holdout.
- **Audit promotion.** Require the [five promotion questions](../assets/research/program.md#five-promotion-questions) for every campaign. Only a journaled, eligible result can be promoted. Report unjournaled results as exploratory.
- **Write the final report.** Use the [report template](../assets/research/report.md) to report baseline versus selected results, recent-fold, skewness and exposure-matched drift checks, finalist tie-break rule, nominal and pooled trial counts (including screen alternatives and external trials separately), pretraining-cutoff overlap, resource use, failed gates, uncertainty, holdout status and reproduction paths. State explicitly when no improvement was verified.

## Fixed-order execution diagnostics

Run `uv run python scripts/execution_stress.py intents.parquet cases.json`
from the skill directory on development data only. Use one cash asset or linear
perpetual contract with strictly increasing Int64 UTC nanosecond `ts_event`,
`open`, `high`, `low`, `close`, signed unit `qty` decided at that close
(zero for none), and nullable `limit` (null for market). Supply intended
orders including unfilled attempts. Never infer order intent from fills.
For example, save the following as `cases.json`.

```json
{
  "normal": {"capital": 100000, "fee": 0.0005, "cash_yield": 0.04},
  "zero": {"capital": 100000, "fee": 0.0005},
  "friction": {"capital": 100000, "fee": 0.0005, "penetration": 0.02,
    "miss_probability": 0.1, "seed": 42, "fill_fraction": 0.5,
    "opening_gap": -0.03, "delay_bars": 1}
}
```

Compare one change at a time as well as joint shocks. Annual cash yield
compounds on prior free cash over elapsed close-to-close time. Market
orders execute at the next open plus any delay in bars. The signed gap
shifts that open only. Limits use the shifted open and observed extremes. Better opening prices
apply. Specify either `penetration` in quote points or `penetration_rate`
as a fraction of the limit price (0.005 requires 50 bps through the
limit on either side). Both default to zero.
Seeded misses and fractional fills apply to both sides. In default `mode="cash"`,
buys are capped by cash including fees and sells by inventory.
Inspect terminal inventory and close-mark drawdown.

For a perp grid, use signed base-unit changes (including reversals).
Supply sparse decimal `funding_settlement` rates. Null and NaN skip a
bar. Audit the schedule separately. Never forward-fill settlements.
Positive rates debit longs and credit shorts using positive finite
`mark_px` or the close. Default `funding_timing="before_fills"` uses the
carried position, matching the engine's pre-settlement snapshot. Use
`"after_fills"` when modeling settlement at the close after that bar's
open and intrabar executions. This assumes every matched limit filled
before settlement, which OHLC alone cannot establish. A nonnegative
`funding_multiplier` scales both credits and debits (default 1, zero
disables settlement and permits omitting the column). Try this grid.

```json
{
  "base": {"mode": "perp", "capital": 100000, "fee": 0.0002, "taker_fee": 0.0005},
  "depth_50bps": {"mode": "perp", "capital": 100000, "fee": 0.0002,
    "taker_fee": 0.0005, "penetration_rate": 0.005},
  "close_settlement": {"mode": "perp", "capital": 100000, "fee": 0.0002,
    "taker_fee": 0.0005, "funding_timing": "after_fills"},
  "double_funding": {"mode": "perp", "capital": 100000, "fee": 0.0002,
    "taker_fee": 0.0005, "funding_multiplier": 2},
  "partial": {"mode": "perp", "capital": 100000, "fee": 0.0002,
    "taker_fee": 0.0005, "fill_fraction": 0.5},
  "fallback": {"mode": "perp", "capital": 100000, "fee": 0.0002,
    "taker_fee": 0.0005, "fill_fraction": 0.5, "taker_fallback": true,
    "taker_slippage": 0.0003}
}
```

In either mode, remainders expire after one bar by default. With
`taker_fallback=true`, an untouched, missed or partially filled limit
sends its remainder once at the following shifted open before new orders.
This fallback skips the miss and fraction shocks and respects cash caps.
A final-bar remainder stays in `pending_fallback_qty`. Limits use `fee`.
Markets and fallbacks use `taker_fee` (defaults to `fee`) and adverse
fractional `taker_slippage` (default zero). Inspect fill kinds, total
`fees` and signed `funding_pnl` in quote currency.

Compare `maker_fills` (modeled limit fills), `market_fills` and
`fallback_fills` as execution counts. Only nonzero orders reaching their
execution bar count toward `attempted_intents`. An intent with any fill,
including fallback, counts once toward `fill_rate`. The rest count as
`missed_intents`. Compare `qty_fill_rate` for the fraction of absolute
requested units filled. Both rates are null without attempts.

`sharpe` uses simple close-to-close equity returns, zero risk-free rate,
sample standard deviation and average intervals per 365.25-day year
over the observed span. Compare like clocks. It is null with fewer than
two returns, zero volatility or a wipeout. `wiped_out` stays true after
any nonpositive close equity, even if later marks recover. Drawdown
can exceed 100%.

Perp `terminal_cash` includes P&L marked through the last close. There
is no cash yield, notional cap, margin check, liquidation, venue rounding
or forced unwind. Check collateral feasibility separately.

This diagnostic holds future intents fixed. It cannot establish robustness
for strategies that resize, cancel or change signals after a fill. For
those, rerun the strategy with a frozen execution model and verify the
order sequence before making a survival claim.
