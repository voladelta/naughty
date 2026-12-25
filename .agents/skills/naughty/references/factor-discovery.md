# Cross-market factor discovery

Use this reference when exploring whether a behavioral or market-structure signal predicts relative strength across a point-in-time panel of instruments before building a full strategy.

## Panel contract

Supply one long-format Parquet file (`panel.parquet`) with unique `(t, coin)` keys ordered by `(t, coin)` on an evenly spaced UTC bar-start grid (default `4h`, configurable with `--step-hours`):

- `t`: UTC bar-start timestamp (`Datetime[ns, UTC]`).
- `coin`: instrument symbol string.
- `px`: bar close price used to form causal lagged returns and features (finite, `> 0`).
- `entry`: execution price used for forward labels (strictly after decision availability).
- `usd`: bar traded notional in quote units (finite, `> 0`).
- `forced_sell`: net forced liquidation notional (`sell - buy`, `0` when none).
- `last_trade`: UTC timestamp of the last trade inside the bar (for freshness gating).

Optional auxiliary Parquet files joined via `--extra` on `(t, coin)` can supply:
- `oi`, `funding`, `funding_first`, `basis` (positioning and carry family).
- `imbalance`, `wallet` (participant flow and reputation family; compute reputation leave-one-market-out).
- `depth_refill`, `impact_depth` (book resilience and depth-scaled impact family).

When a venue overlay skill is installed (for example, a perpetual-venue research skill), follow its venue-specific raw data queries, settlement conventions, and clamp rules to build `panel.parquet`.

## Eight factor families in `factor_screen.py`

| Family | Positive score predicts relative strength | Competing explanation or check |
| --- | --- | --- |
| Participant toxicity | Net aggressive notional weighted by lagged directional accuracy, divided by total notional | Exclude the scored instrument from historical labels (leave-one-market-out); compare ordinary imbalance |
| Liquidation exhaustion | Forced sales less forced buys divided by traded notional | Compare against equally large ordinary declines and check protocol backstop transfers |
| Book resilience | Bid refill exceeds ask refill after top-of-book depth shocks | Distinguish moving top-of-book recovery from fixed-level replenishment |
| Open interest | Fade a move in proportion to percentage contraction in open interest | Compare with simple reversal; OI alone cannot identify forced exits |
| Funding and basis | Fade expensive longs using negative settled funding or negative mark premium | Separate price prediction from realized carry; watch protocol rate clamps and leave missing rates missing |
| Cross-market lead-lag | Trailing leader beta times current leader move less peer move | Dynamically exclude `instrument == leader`; control for reversal and asynchronous last trades |
| Liquidity-adjusted momentum | Return scaled by typical over current notional turnover, or return divided by depth | Test continuation against transient impact and volatility |
| Trade flow divergence | Price return rank exceeds signed aggressive flow rank | Selling without downward progress can mean absorption; compare with bare flow and price |

## Read the evidence

Run the [screen](../scripts/factor_screen.py):

```sh
uv run python .agents/skills/naughty/scripts/factor_screen.py panel.parquet out_dir \
  --bps 5 --step-hours 4
```

Key flags:
- `--leader SYMBOL`: explicit leader symbol for `leader_gap` (defaults causally to the highest warmup trailing-ADV instrument; self-excluded so `leader_gap` is `NaN` on the leader itself).
- `--step-hours H`: bucket spacing in hours (default `4.0`).
- `--pool-size N`: liquidity-eligible universe size per timestamp (default `min(72, n_coins)`).
- `--tail-z Z`: optional sparse cross-sectional tail summary (`|z| >= Z` event count and mean forward return in bps) alongside dense centered ranks.
- `--fixed NAME --start YYYY-MM-DD`: single-factor follow-up comparison against momentum.

Outputs:
- `universe.csv`, `factors.csv` and `monthly.csv` show membership, Spearman IC, quintile spread, `positive_coin_fraction`, `lobo_net_bps` (net bps excluding the best single instrument), coverage and monthly persistence.
- `features.parquet` stores predictors keyed by bucket start and instrument without forward labels.
- `adjusted_ic.csv` partials out ranked reversal, volatility, momentum and turnover (plus aggressive flow for participant scores). Intervals use 2,000 circular resamples of seven-day time blocks and are uncorrected for search.
- `factor_returns.csv` and `turnover.csv` use centered ranks scaled to unit gross, dollar-neutral, from flat.
- `training.csv` and `training.parquet` select the best training-Sharpe overlay on the first two thirds, purge one boundary observation and compare once on the remaining third in `evaluation.csv`.

Record every selection screen in the campaign journal via `campaign.py screen reserve` / `screen finish` (see [autoresearch](autoresearch.md)). Pool compatible paths with [ReturnLedger](validation.md). These screens cannot promote a strategy or open a campaign holdout.
