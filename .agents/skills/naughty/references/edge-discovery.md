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

Consider the best-equipped competitor for this particular trade. What limits their willingness or ability to take the other side? A small annual dollar profit pool may barely cover a firm's fixed costs. Mandates, inventory limits and fragmented liquidity can also restrict arbitrage. Check which constraints apply to this account, whether small-account frictions—retail taker fee tiers, minimum notional, lot or tick rounding and borrow or funding asymmetries—offset the nimble-size advantage, and whether the opportunity still exists under current fees, liquidity and participation rather than fading as the market matured or reflecting a historical fee, rebate or promotional zero-fee volume regime. Compare expected gross edge per trade with contemporaneous spread and depth rather than assuming today's tight friction held across historical spikes.

**Capacity** is the size at which scaling up erodes the required net return. Compare intended orders with executable depth and volume over the signal's lifetime. A neglected market offers little advantage if the account's own impact consumes the edge.

## What generates the expected return?

Start from the expectation already embedded in price. Even a high hit rate can lose money when the payoff is asymmetric or the forecast is already priced in. Look for a reason the available price compensates this trader.

- **Risk premium.** Who values transferring the risk? Identify the adverse state in which the position loses and capital is scarce. Attribute returns to systematic exposures—including passive asset drift or market beta on a single instrument—before calling the residual alpha.
- **Liquidity provision.** Who needs immediacy, in which direction and under what constraint? Urgent flow can move prices temporarily when it overwhelms available liquidity. Inventory risk, adverse selection and negatively skewed jump losses are the cost of absorbing it; quiet-window hit rates can overstate Sharpe before a tail event arrives. Informed flow can produce a lasting repricing.
- **Forced or mechanical flow.** Identify non-economic schedules or rules that compel trading regardless of fair value, such as index or ETF rebalances, funding resets, option expiries, margin liquidations or mandate-driven sales. Account for contract mechanics—such as perpetual funding clamps, dynamic settlement intervals and mark-to-last divergence during cascades—and check whether predictable flow is already front-run before execution.
- **Behavioral demand.** Trace a belief or habit to an observable decision, then to signed order flow. Ask what those participants would do differently without that belief. If the thesis depends on a particular group, measure its participation independently and predict how flow changes when it is less active. Small orders alone do not establish inexperience.

## What observation would separate the explanations?

Separate the **mechanism** that could generate returns, the **proxy** you can observe and the **rule** that trades it. Match the thesis to data you actually have (see [streams](dsl-and-streams.md) and [adapters](data-and-adapters.md) for available fields such as `oi`, `funding`, `l1_depth_usd`, `liq_*_usd` and `spread`). If the feed lacks the stream that observes the mechanism—such as depth, funding, borrow or point-in-time constituents—acquire it or pick a mechanism observable in the available data instead of substituting a weak price-only proxy. Compare decay with observation age, publication and routing delays. A last book snapshot can be fresh at an hourly close while a liquidation sum includes events nearly an hour old. Test whether the remaining forward effect covers costs. If timing is unresolved, seek finer data or a slower observable state. High volume can accompany urgent liquidation or informed repricing; a profitable volume filter alone cannot identify either process.

When development or holdout dates fall inside model pretraining history on a named instrument, treat historical asset drift, macro regimes, crash dates and published anomalies as prior exposure even when the holdout file is sealed on disk. Refuse date-, window- or regime-shaped conditions that encode remembered events, and favor mechanisms whose predictions hold across regimes or peer instruments.

Before tuning, predict how the explanations differ in sign, horizon or conditional loss distribution. What should change when the suspected driver is weak? Match controls on relevant pre-existing conditions. A rebound after an extreme observation may reflect regression to the mean. Compare equally extreme cases without the proposed catalyst. Consider whether price moves themselves caused the proxy to change.

Test the raw forecast before tuning entries, exits or sizing. Two rules can both trail the benchmark while their underlying prediction holds, and exit tuning should not rescue a dead forecast. Pre-commit the mechanism's natural horizon, account for serial overlap across multi-bar forward horizons (using non-overlapping samples or block-bootstrapped uncertainty rather than 1-bar t-statistics that inflate under overlap), compare predicted gross move per unit turnover against round-trip fees and spread, and log every tested `(proxy, horizon, conditioning)` check against the search budget rather than mining development bars uncounted. Save compatible vectorized strategy-screen net returns in `nt.validation.ReturnLedger` (via `grid.to_ledger()`, `wf.to_ledger()`, `ReturnLedger.from_runs(res)`, or `ReturnLedger.from_matrix(...)` / `from_frame(...)` for vectorized screens) so multiple-testing checks can discount cross-screen correlation.

For a **cross-sectional** hypothesis, compare subsequent relative returns among peers eligible at each decision time, including assets that later disappeared. Common market moves can obscure the effect. Equal long and short dollars can still leave substantial market or sector beta. Estimate those exposures and check whether the return spread survives adjustment.

For a **single asset**, compare historical states matched on relevant conditions such as volatility and liquidity. Use only information available at the decision time to select controls, and check whether directional bias merely captures unconditional drift. When single-name flow is confounded by market-wide moves, condition on or hedge against a market-leader reference stream (use [reference_symbols](../assets/research/program.md#reference-data-and-point-in-time-portfolios) for conditioning or a traded Mode B leg for an executable hedge). If rival explanations remain observationally equivalent, describe the empirical regularity and leave the mechanism unresolved.

## How much edge survives execution?

Measure **signal decay** from information availability through the first realistic fill. A weaker, slower signal may retain more value after latency and turnover. Compare expected gross profit per unit of traded notional with fees, spread and market impact on the same basis. Include funding and borrow over the holding period where applicable.

For passive orders, a bar touching the limit says little about queue priority; fills often concentrate when prices are moving against the order. Stop and breakout orders face the mirror problem, with slippage clustering in fast moves and thin books when triggered. If plausible fill assumptions reverse the result, capture remains unverified.

## Does this idea add a different exposure?

Compare the proposed source of return, information set and holding horizon with earlier trials. Different rules can load on the same latent factor. Check position overlap, return covariance and joint losses under stress. Low correlation alone can reflect sparse trading.

At comparable ex ante risk, does the gain survive matching market exposure or accounting for the incumbent's returns? On positively drifting assets, test against an exposure-matched passive benchmark—such as average net exposure times asset return, long/short leg attribution or regression alpha after market beta—so disguised long bias cannot clear raw-Sharpe gates as timing skill. Do not discard a weaker standalone signal if combining it with the incumbent improves the portfolio under the user's objective, and note that a correlated refinement can still earn its place through lower turnover, better execution or smaller tail losses. For portfolios, assess marginal risk contribution and incremental net benefit.

## What is the next trial worth?

Weigh **expected information gain** against the remaining budget. Which plausible result would change the decision? Favor inexpensive tests that separate competing explanations. A decisive rejection can save more trials than a small Sharpe gain.

Start simple and protect **structural parsimony**. Prefer scale-free normalizations (recent volatility or volume) over conjunctive stacks of raw thresholds or narrow clock filters: a single nominal trial with many conditions or bundled functional transforms can manufacture high Sharpe by isolating a handful of lucky trades. Change one causal component per trial relative to its parent so score movements isolate what changed. Require enough independent trades and episodes to support the claim. When a constraint blocks promotion, check whether the proposed change addresses a repeatable mechanism failure and still helps outside the single worst peak-to-trough loss rather than surgically excising one historical episode. Compare the case for refining with the strongest alternative in scope.

Distinguish **structural obsolescence** (fee or rebate changes, funding-schedule shifts or crowding) from **cyclical dormancy** (a crisis or catalyst rule sitting flat during quiet regimes without bleeding when active). A losing latest fold warrants investigation. Check for independent evidence of a regime or mechanism change before declaring the edge obsolete. Discount the best observed gain for selection bias, especially after many noisy comparisons. If improvements hinge on one episode, fragile thresholds or repeated variations of the same exposure, consider a different mechanism with a distinct prediction when scope permits.

Count every scored alternative against the search budget and record it, including raw-forecast checks and rejected screens. Keep selection on development data and any final holdout sealed during exploration. Stop when no credible test remains within scope. Finding no verified edge is a valid result.
