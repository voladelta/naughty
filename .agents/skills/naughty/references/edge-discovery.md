# Choosing what to research

Follow the user's thesis and constraints. Explore only the choices they delegate. A fixed market can leave the mechanism open. Permission to optimize an exit keeps the entry thesis fixed.

Start with **game selection**. Favor opportunities where you can explain why this account could earn a positive expected return after costs, why competitors might leave it available, why it should still persist in current market structure and what evidence would change your mind.

## Where might others be looking past an opportunity?

When the thesis is open, use these prompts to generate candidates. For each, explain what others might miss and predict when the effect should weaken.

- **Research barriers.** What gets skipped because the data are hard to acquire or the trade is hard to backtest? Identify what this account can reconstruct reliably. If the missing history also prevents a credible test, specify what to collect prospectively.
- **Transformation and granularity.** Can a costly calculation on familiar inputs reveal something a simpler measure misses? A bar total can hide the order of events, while aggregating across venues can reveal persistent demand. Compare against the simplest available measure at the same decision time.
- **Transfer.** Where else might a mechanism from another market, horizon or field apply? Name the shared constraint and a case where it is absent. Predict how the effect should change with the local trading or decision cycle.
- **Information across markets.** Does a liquid market incorporate news before a thinner peer? Check whether the peer's executable quotes still lag after observation and routing delays. A stale last trade can mimic a lead.
- **Excess liquidity.** Where might competition to provide liquidity leave quotes unusually cheap to trade against? Identify what sustains that supply, such as a quoting incentive, and check whether the depth remains available when the signal fires.

## Where does small size help?

What keeps the best-equipped competitor from taking this trade? Check whether the same limits apply to this account.

- **Competition.** Estimate the annual dollar profit available. Would it cover a firm's fixed costs? Mandates, inventory limits and fragmented liquidity can also restrict arbitrage.
- **Account costs.** Price the intended order at this account's taker fee tier. Apply minimum notional, lot and tick rounding, and check how borrow and funding costs differ by side.
- **Historical conditions.** Compare gross edge per trade with the spread and executable depth at the time, especially during spikes. Separate periods with different fees, rebates or zero-fee promotions that may have inflated volume.
- **Persistence.** Does the opportunity survive today's fees, liquidity and participation? Check whether competition eroded the edge as the market matured.

**Capacity** is the size at which scaling up erodes the required net return. Compare intended orders with executable depth and volume over the signal's lifetime. A neglected market offers little advantage if the account's own impact consumes the edge.

## What generates the expected return?

Start from the expectation already embedded in price. Even a high hit rate can lose money when the payoff is asymmetric or the forecast is already priced in. Look for a reason the available price compensates this trader.

- **Risk premium.** Who values transferring the risk? Identify the adverse state in which the position loses and capital is scarce. Attribute returns to systematic exposures—including passive asset drift or market beta on a single instrument—before calling the residual alpha.
- **Liquidity provision.** Who needs immediacy, in which direction and under what constraint? Urgent flow can move prices temporarily when it overwhelms available liquidity. Inventory risk, adverse selection and negatively skewed jump losses are the cost of absorbing it; quiet-window hit rates can overstate Sharpe before a tail event arrives. Informed flow can produce a lasting repricing.
- **Forced or mechanical flow.** Identify non-economic schedules or rules that compel trading regardless of fair value, such as index or ETF rebalances, funding resets, option expiries, margin liquidations or mandate-driven sales. Account for contract mechanics—such as perpetual funding clamps, dynamic settlement intervals and mark-to-last divergence during cascades—and check whether predictable flow is already front-run before execution.
- **Behavioral demand.** Trace a belief or habit to an observable decision, then to signed order flow. Ask what those participants would do differently without that belief. If the thesis depends on a particular group, measure its participation independently and predict how flow changes when it is less active. Small orders alone do not establish inexperience.

## What observation would separate the explanations?

Separate the **mechanism** that could generate returns, the **proxy** you can observe and the **rule** that trades it. High volume can accompany urgent liquidation or informed repricing. A profitable volume filter alone cannot identify either process.

### What could the account observe at decision time?

Match the thesis to available [streams](dsl-and-streams.md) and [adapters](data-and-adapters.md). Check fields such as `oi`, `funding`, `l1_depth_usd`, `liq_*_usd` and `spread`. If the thesis requires missing depth, funding, borrow or point-in-time constituents, acquire the data or choose an observable mechanism within scope. A weak price-only proxy leaves the thesis untested.

Use the [historical data preflight](data-integrity.md) to check what the account could have known and traded.

- **Revisions.** Reconstruct each signal from the version published by decision time. If only restated history survives, flag which predictions you cannot verify.
- **Timing.** Compare exchange event times with local receipt times. Investigate clock drift and feed delays before inferring that one market leads another. Check whether the effect still covers costs after observation age, publication and routing delays. At an hourly close, the last book snapshot may be fresh while a liquidation sum includes events nearly an hour old. If timing is unresolved, seek finer data or a slower observable state.
- **Instrument changes.** Reconcile prices and quantities across splits and token redenominations so a change of units cannot create a signal or profit. For positions held through delisting, verify the settlement terms, price and timing before counting the return.

When development or holdout dates fall inside model pretraining history on a named instrument, treat historical asset drift, macro regimes, crash dates and published anomalies as prior exposure even when the holdout file is sealed on disk. Refuse date-, window- or regime-shaped conditions that encode remembered events, and favor mechanisms whose predictions hold across regimes or peer instruments.

### What would distinguish the proposed driver?

Before tuning, predict how the explanations differ in sign, horizon or conditional loss distribution. What should change when the suspected driver is weak? Match controls on relevant pre-existing conditions. A rebound after an extreme observation may reflect regression to the mean. Compare equally extreme cases without the proposed catalyst. Consider whether price moves themselves caused the proxy to change.

### Does the raw forecast hold?

Test the raw forecast before tuning entries, exits or sizing. Two rules can both trail the benchmark while their underlying prediction holds, and exit tuning should not rescue a dead forecast.

This split is universal across asset classes. On crypto spot and perpetual venues, check spot borrow/rebate and perpetual funding, mark and liquidation mechanics; on TradFi equities, futures and FX, check point-in-time constituents, corporate actions, roll schedules, session breaks and borrow; in mixed cross-asset work, align clocks, calendars and currency legs; in event and prediction markets, separate forecast quality (calibration, discrimination, resolution timing) from trading profitability after spread, fees, capital lockup and resolution risk. A well-calibrated probability forecast can still lose money at the available quote, and a profitable trade can exploit a forecast that is worse than the market.

1. **Choose the horizon** implied by the mechanism before scoring. Record every tested `(proxy, horizon, conditioning)` combination against the search budget, including rejected screens.
2. **Account for overlap.** Adjacent multi-bar forward returns share observations. Use non-overlapping samples or a block bootstrap to avoid overstating precision.
3. **Check the economics.** Compare the predicted gross move with round-trip fees and spread on the same notional basis, accounting for turnover.
4. **Keep net return series** for compatible strategy screens in `nt.validation.ReturnLedger` so multiple-testing checks can account for correlation across trials. Use `grid.to_ledger()`, `wf.to_ledger()` or `ReturnLedger.from_runs(res)`. For vectorized screens, use `ReturnLedger.from_matrix(...)` or `ReturnLedger.from_frame(...)`. For event and prediction-market research, keep a separate forecast-calibration record and a tradable P&L record; only the latter pays fees, spread and resolution lag, and only independent event families or non-overlapping time blocks count as distinct observations.

### Which controls fit the hypothesis?

For a **cross-sectional** hypothesis, compare subsequent relative returns among peers eligible at each decision time, including assets that later disappeared. Common market moves can obscure the effect. Equal long and short dollars can still leave substantial market or sector beta. Estimate those exposures and check whether the return spread survives adjustment.

For a **single asset**, compare historical states matched on relevant conditions such as volatility and liquidity. Use only information available at the decision time to select controls, and check whether directional bias merely captures unconditional drift. When single-name flow is confounded by market-wide moves, condition on or hedge against a market-leader reference stream (use [reference_symbols](../assets/research/program.md#reference-data-and-point-in-time-portfolios) for conditioning or a traded Mode B leg for an executable hedge).

If rival explanations remain observationally equivalent, describe the empirical regularity and leave the mechanism unresolved.

## What would falsify this edge?

For every proposed edge, run at least one controlled development experiment.
Before scoring, record the mechanism, competing explanation, matched
control, directional prediction and rejection criterion. Freeze costs,
data, exposure matching and any random seeds. Use the [campaign parent
comparison](../assets/research/program.md#falsification-against-a-control)
and retain the control revision, observed effect and uncertainty. Count
all variants and seeds. If the prediction fails, withdraw the mechanism
claim. If evidence is incomplete, label the edge unverified.

For an ATR dip grid, randomize entry timing at matched exposure to test
timing skill, or replace asymmetric exits with symmetric ATR exits to
isolate exit design. A volatility-matched passive position, the reserve
alone and a simple SPY trend filter without the grid test different
explanations. Match risk using only information available at each decision.

The falsification design follows the mechanism, not the venue: crypto
spot/perp tests control for funding, basis and liquidation cascades;
TradFi equity, futures and FX tests use point-in-time peers, roll and
session controls and the relevant financing leg; mixed cross-asset tests
match currency and macro exposure; event and prediction-market tests
separate forecast skill from executable profitability and resolve
outcomes on the contract's settlement rule. State the **independence
unit** explicitly and match it to the mechanism—time blocks for
serially dependent bar or quote data, event families or disjoint
resolution windows for event/prediction markets—never raw quote rows
that share one event. Count every contract, family and overlapping quote
variant in the search denominator, and label a mechanism `unresolved`
when competing explanations remain observationally equivalent.

## How much edge survives execution?

Measure **signal decay** from information availability through the first realistic fill. A weaker, slower signal may retain more value after latency and turnover. Compare expected gross profit per unit of traded notional with fees, spread and market impact on the same basis. Include funding and borrow over the holding period where applicable.

For passive orders, a bar touching the limit says little about queue priority; fills often concentrate when prices are moving against the order. Stop and breakout orders face the mirror problem, with slippage clustering in fast moves and thin books when triggered. If plausible fill assumptions reverse the result, capture remains unverified.

## Does this idea add a different exposure?

Compare the proposed source of return, information set and holding horizon with earlier trials. Different rules can load on the same latent factor. Check position overlap, return covariance and joint losses under stress. Low correlation alone can reflect sparse trading.

At comparable ex ante risk, does the gain survive matching market exposure or accounting for the incumbent's returns? On positively drifting assets, test against an exposure-matched passive benchmark—such as average net exposure times asset return, long/short leg attribution or regression alpha after market beta—so disguised long bias cannot clear raw-Sharpe gates as timing skill. Do not discard a weaker standalone signal if combining it with the incumbent improves the portfolio under the user's objective, and note that a correlated refinement can still earn its place through lower turnover, better execution or smaller tail losses. For portfolios, assess marginal risk contribution and incremental net benefit.

### Scale-invariant feature construction & structural parsimony

To discover mechanisms that generalize across assets and regimes instead of overfitting one sample:

- **Two-stage dimensionless scaling:** First divide raw magnitudes by a contemporaneous same-instrument scale (`flow_notional / bar_traded_notional`, `top_participant_notional / total_flow_notional`, `return / (local_vol * sqrt(h))`). Then divide positive intensity or microstructure-cost ratios (`spread_bps`, `slippage_bps`) by their own strictly lagged long-window (`>=20-30x` horizon) RMS or median. Reject raw currency caps, raw participant counts, raw bps cutoffs and contract-margin-tier bands.
- **Zero-inflated & clamped denominator floors:** On sparse series (`>40%` zeros), floor rolling `std`/`RMS`/`MAD` denominators at a long-window non-zero event scale (or trade multi-bar differences) so quiet windows cannot collapse the denominator. On protocol-clamped or pegged rates, subtract cross-instrument reference rates, floor `std` above clamp jitter, or apply smooth clamp-robust scaling (`asinh((x - mu) / max(rms, floor))`) instead of MAD or hard-clipped z-scores.
- **Zero-threshold & unit-weight formula craft:** Prefer 1-parameter scale-free ratios with cutoff `0` (e.g., `log(up_impact / down_impact)`) or unit-weight directional agreement (`sign(leg_a) + sign(leg_b)`) over large Cartesian threshold sweeps; keep follow-up pivot screens disciplined (`<= ~2,000` variants) rather than brute-forcing tens of thousands of parameter tuples.
- **Quadrant & financing attribution on interactions:** For any product or gated interaction `A * B`, inspect the four `(sign(A), sign(B))` quadrant P&L shares and separate price P&L from financing/carry P&L so a single mis-signed quadrant cannot impersonate the stated mechanism.
- **Active-rate-matched single-factor controls:** When stripping a gate or testing bare `A` against `A * B`, match the parent's active participation rate (`±20%`) on a monotone one-sided cutoff rather than reusing an unmatched product-scale threshold.
- **Monotone one-sided gates & clock-phase invariance:** Require one-sided thresholds with `±15-20%` neighbor stability; reject two-sided raw interior bands `(a, b]`. Verify coarse-clock signals across sub-bar hourly phase offsets or condition on intrabar event recency (`t_event / T_bar >= 0.5`).
- **Single-mechanism purity & self-excluded references:** Never bolt an unrelated `else` fallback rule onto flat bars of a sparse catalyst to raise single-instrument Sharpe. When residualizing asset `i` against a reference leader basket `L`, compute over `L \ {i}` strictly on warmup history `<= start_ts` so prefix and full passes never diverge and evaluating on a leader never collapses to `r_i - beta * r_i = 0`.
- **Post-residualization RMS scaling (correlation invariance):** Price-level invariance (`price * k`) does not prevent cross-asset trigger collapse when subtracting or combining correlated streams whose residual variance scales as `1 - rho^2` (or differs in autocorrelation after smoothing). Re-normalize every residual, spread, or multi-leg difference—and its smoothed state—by its own strictly lagged trailing RMS before applying a fixed dimensionless cutoff.
- **Canonical bar-start `ffill` alignment & aggregation-identity clock checks:** Align completed bar-start tables from their completion timestamp (`t_complete = t_start + bar_width`) via causal forward-fill (`df.loc[df.index <= end_ts - bar_sec].reindex(idx - bar_sec, method="ffill")`)—never exact `.reindex()` (which silently zeroes shifted sub-bar phases) and never `.bfill()`. Verify every bar clock with exact aggregation identities (e.g., fine-bar OHLCV rolled into coarse-bar OHLCV) plus value-equality lag tables on mark/reference columns rather than return correlation alone.

## What is the next trial worth?

Weigh **expected information gain** against the remaining budget. Which plausible result would change the decision? Favor inexpensive tests that separate competing explanations. A decisive rejection can save more trials than a small Sharpe gain.

Start simple and protect **structural parsimony**. Prefer scale-free normalizations (recent volatility or volume) over conjunctive stacks of raw thresholds or narrow clock filters: a single nominal trial with many conditions or bundled functional transforms can manufacture high Sharpe by isolating a handful of lucky trades. Change one causal component per trial relative to its parent so score movements isolate what changed. Require enough independent trades and episodes to support the claim. When a constraint blocks promotion, check whether the proposed change addresses a repeatable mechanism failure and still helps outside the single worst peak-to-trough loss rather than surgically excising one historical episode. Compare the case for refining with the strongest alternative in scope.

Distinguish **structural obsolescence** (fee or rebate changes, funding-schedule shifts or crowding) from **cyclical dormancy** (a crisis or catalyst rule sitting flat during quiet regimes without bleeding when active). A losing latest fold warrants investigation. Check for independent evidence of a regime or mechanism change before declaring the edge obsolete. Discount the best observed gain for selection bias, especially after many noisy comparisons. If improvements hinge on one episode, fragile thresholds or repeated variations of the same exposure, consider a different mechanism with a distinct prediction when scope permits.

Count every scored alternative against the search budget and record it, including raw-forecast checks and rejected screens. Keep selection on development data and any final holdout sealed during exploration. Stop when no credible test remains within scope. Finding no verified edge is a valid result.
