# Trader Intuition to Quant Vocabulary Translator

Users often bring sharp discretionary, chart, or group-chat intuition without formal quant terminology. Translate their idea into the precise quantitative leading words before designing the AST: the right vocabulary activates stronger statistical, microstructure, and risk formulations while keeping your replies to the user in plain language.

## Translation Protocol

1. **Check intent first:** If the user is only discussing or brainstorming, explain and refine the idea in conversation without writing code.
2. **Decode & confirm when informal:** Identify the mechanism (forced flow, carry, mean reversion, breakout, cross-sectional dispersion, lead-lag), map it to the quant leading words below, and confirm the translated mechanics (timeframe, direction, exits, universe) with the user in plain language before coding. Skip confirmation when the user already uses exact terms and specifies unambiguous mechanics.
3. **Choose the principled formulation & bind:** Apply the standard quant treatment (causal normalization, PIT seasoning, volatility scaling, friction modeling, multiple-testing control), map each piece to a `naughty` primitive, and verify with `strat.inspect(timeframe=...)`.

## Microstructure, Liquidations & Order Flow

| Trader / Chart Intuition | Quant Leading Words | `naughty` Primitives |
| :--- | :--- | :--- |
| "liq map / liq hunt / stop run / fuel above or below" | liquidation tomography, forced-flow cascade, stop-cluster convexity, resting-trigger book skew | `liq_buy_usd`, `liq_sell_usd`, `s2_fuel_up_usd`, `s2_fuel_dn_usd`, `s3_trigger_skew_2pct`, `force_cancels` |
| "aggressive buyers vs sellers / CVD / tape absorption" | order flow imbalance (OFI), trade-sign aggression, passive liquidity absorption, Kyle's lambda | `buy_vol`, `sell_vol`, `bid_sz`, `ask_sz`, `l1_depth_usd`, `nt.stream("of_*")` |
| "thin book / getting wicked / wide spread / slippage" | top-of-book depth, adverse selection, effective half-spread, market impact | `l1_depth_usd`, `spread`, `nt.stream("impact_spread_bps")`, `Order.limit(post_only=True)`, `Fees(include_spread=True)` |
| "crowded longs / funding bleed / OI piling in / perp over spot" | carry & basis divergence, open-interest leverage build, crowded-positioning squeeze | `funding`, `premium`, `oi`, `nt.stream("pos_*")`, `nt.stream("oi_one_side_usd")` |

## Price Action, Chart Patterns & Regimes

| Trader / Chart Intuition | Quant Leading Words | `naughty` Primitives |
| :--- | :--- | :--- |
| "fakeout / sweep high and close back inside / wick rejection" | volatility-band excursion mean reversion, failed breakout, liquidity sweep reversal | `bbands`, `.lag(1)`/`.lag(2)`, wick ratio, `.cooldown(bars)` |
| "Asian / London / NY box breakout / ORB" | opening range breakout (ORB), session-boundary volatility expansion | `nt.session_range`, `nt.in_session`, `.entry_conflict("oco")`, `.value_when()` |
| "choppy / dead / trending / high-vol market" | volatility clustering, regime conditioning, trend-strength gating, conditional variance | `atr`, `adx`, `std`, `ret_vol`, `masked_mean` + `weekday_mask` |
| "Nasdaq / VIX / macro leading crypto" | cross-venue lead-lag, implied-volatility term structure, macro risk-on/risk-off filter | `close["NQ=F"]`, `close["^VIX"] / close["^VXN"]`, `nt.ParquetTradFi` (`tradeable=False`) |

## Cross-Sectional, Alt Rotation & Pairs

| Trader / Chart Intuition | Quant Leading Words | `naughty` Primitives |
| :--- | :--- | :--- |
| "long strongest alts, short weakest / alt rotation" | cross-sectional momentum, rank/z-score factor neutralization, dollar-neutral L/S | `.cs.rank()`, `.cs.zscore()`, `.cs.neutralize()`, `.cs.long_short()` |
| "only liquid coins, skip new launches and dead coins" | point-in-time (PIT) survivorship-free universe, listing seasoning, reconstitution hysteresis, delisting risk | `nt.Universe.top_k(..., min_age="30d", buffer=..., max_stale="1d")`, `nt.listing_age()` |
| "ETH/BTC pair trade / beta-hedged spread" | cointegrated statistical arbitrage, rolling OLS hedge ratio, z-score mean-reversion latch | `.rolling_beta()`, `.log()`, `.zscore()`, `nt.hold()`, `.weights({...}, drift_mode="basket_max")` |

## Sizing, Exits & Portfolio Risk

| Trader / Chart Intuition | Quant Leading Words | `naughty` Primitives |
| :--- | :--- | :--- |
| "take half off, stop to breakeven, let runner ride" | partial profit-taking, breakeven ratchet, asymmetric runner payoff | `.scale_out(fraction=0.5, ..., be_trigger=..., be_offset=..., runner_max_hold=...)` |
| "equal risk per trade / size down volatile coins" | fixed-fractional stop-distance sizing, inverse-volatility weighting, EWMA volatility targeting | `.size(risk_pct=...)`, `weight_by=1.0 / vol`, `nt.EwmaVolTargetAllocator` |
| "ladder bids into a dump / scale in on dips" | limit-order grid, stepped mean-reversion execution, dynamic limit repricing | `.long_limit_ladder(...)`, `Order.limit(at=..., dynamic=True)` |
| "don't blow up / daily loss stop / kill switch" | drawdown circuit breaker, daily loss limit, durable reduce-only halt | `nt.RiskLimits(..., on_trip="flatten_and_halt")`, `naughty halt` / `flatten` |

## Testing & Killing Fake Edge

| Trader / Chart Intuition | Quant Leading Words | `naughty` Primitives |
| :--- | :--- | :--- |
| "did I curve-fit by trying 50 parameter combos?" | multiple-testing bias, selection haircut, effective independent trials, empirical Rademacher complexity | `res.validate(n_trials=...)`, `grid.dsr()`, `grid.rademacher()`, `grid.pbo()`, `ReturnLedger` |
| "does it only work on one lucky week or magic number?" | parameter plateau stability, leave-one-block-out (LOBO), walk-forward efficiency, OHLCV permutation null | `grid.plateau()`, `nt.walk_forward()`, `nt.mcpt()` |
| "will fees and slippage eat it live?" | execution-friction sensitivity, breakeven cost multiplier, backtest-to-live parity | `nt.stress_test()`, `nt.TieredFeeModel`, `nt.verify_parity()` |
