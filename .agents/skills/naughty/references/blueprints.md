# Canonical Strategy & Validation Blueprints

Copy-pasteable templates covering the core `naughty` archetypes. Always call `strat.inspect(timeframe=...)` before loading data.

## 1. Mode A: Microstructure + Derivatives + TradFi Guard + Directional Scale-Out

```python
import naughty as nt
from naughty.streams import ask_sz, bid_sz, buy_vol, l1_depth_usd, oi, premium, sell_vol
from naughty.ta import bbands, close, high, low

bb = bbands(close, 20, 3.0, ddof=0)
mean, upper, lower = bb.middle, bb.upper, bb.lower
sd = (upper - mean) / 3.0

st_up = high > upper
st_dn = nt.all_of(low < lower, nt.not_(st_up))
poke_up = nt.all_of(st_up.lag(1), nt.not_(st_up.lag(2)), nt.not_(st_up))
poke_dn = nt.all_of(st_dn.lag(1), nt.not_(st_dn.lag(2)), nt.not_(st_dn))

span_prev = (high.lag(1) - low.lag(1)).clip(lower=1e-9)
vol_prev = (buy_vol.lag(1) + sell_vol.lag(1)).clip(lower=1e-9)
tot_book = (bid_sz + ask_sz).clip(lower=1e-9)

common = nt.all_of(
    (oi - oi.lag(2)) / oi.lag(2).clip(lower=1e-9) >= 0.0,
    l1_depth_usd.median(20) >= 100_000.0,
    (close["^VIX"] / close["^VXN"]) <= 0.78,
    nt.in_session(
        tz="America/New_York",
        start="17:00",
        end="09:24",
        exclude=["02:00-05:00"],
        sunday_start="18:00",
        skip_half_hour=True,
    ),
)
enter_short = nt.all_of(
    poke_up,
    (high.lag(1) - close.lag(1)) / span_prev > 0.40,
    (buy_vol.lag(1) - sell_vol.lag(1)) / vol_prev > 0.0,
    (ask_sz - bid_sz) / tot_book >= -0.35,
    premium > 0.0,
    common,
)
enter_long = nt.all_of(
    poke_dn,
    (close.lag(1) - low.lag(1)) / span_prev > 0.40,
    (sell_vol.lag(1) - buy_vol.lag(1)) / vol_prev > 0.0,
    (bid_sz - ask_sz) / tot_book >= -0.35,
    premium < 0.0,
    common,
)

strat = (
    nt.Strategy("xyz100_fade")
    .use(
        nt.Hyperliquid(hip3=True, fee_preset="retail_tt"),
        nt.OxArchive(cache_dir="./data"),
        nt.ParquetTradFi("./data/tradfi"),
    )
    .short(enter=enter_short)
    .long(enter=enter_long)
    .size(qty=20.0)
    .stop_loss(offset=60.0)
    .scale_out(
        fraction=0.5,
        long_target=mean + 0.25 * sd,
        short_target=mean - 0.25 * sd,
        be_trigger=mean,
        be_offset=2.0,
        long_runner_target=mean + 1.0 * sd,
        short_runner_target=mean - 1.0 * sd,
        runner_max_hold="50b",
    )
    .max_hold("30b")
    .session_flatten("09:30", tz="America/New_York")
)

plan = strat.inspect(timeframe="3m")
res = nt.run(strat, timeframe="3m", symbol="xyz:XYZ100")
print(res.summary())
```

## 2. Cross-Venue `TradFi -> Hyperliquid` `@nt.strategy` Template & Sweep

```python
from typing import Annotated
import naughty as nt
from naughty.streams import oi, premium
from naughty.ta import close, ema


@nt.strategy
def cme_lead_hl(
    lookback: Annotated[int, nt.Range(5, 15, 5)] = 10,
    vix_cap: Annotated[float, nt.Choice(0.78, 0.85)] = 0.85,
) -> nt.Strategy:
    nq_up = close["NQ=F"] > ema(close["NQ=F"], lookback)
    calm = (close["^VIX"] / close["^VXN"]) <= vix_cap
    hl_ok = nt.all_of(oi > oi.lag(1), premium < 0.002)
    return (
        nt.Strategy("cme_lead_hl")
        .use(
            nt.Hyperliquid(hip3=True, fee_preset="retail_tt"),
            nt.OxArchive(cache_dir="./data"),
            nt.ParquetTradFi("./data/tradfi"),
        )
        .long(enter=nt.all_of(nq_up, calm, hl_ok), exit=nt.not_(nq_up))
        .size(qty=5.0)
        .stop_loss(pct=0.01)
        .max_hold("20b")
    )


plan = cme_lead_hl().inspect(timeframe="3m")
grid = nt.sweep(
    cme_lead_hl, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-15"
)
best = grid.best(metric="sharpe")
```

## 3. Tick-Resolution `post_only` Limit & Live Paper Smoke

```python
import naughty as nt
from naughty.ta import atr, close, sma

limit_strat = (
    nt.Strategy("hl_post_only_pullback")
    .use(nt.Hyperliquid(hip3=True, fee_preset="conserv_tm"), nt.OxArchive(cache_dir="./data"))
    .long(
        enter=close > sma(20),
        exit=close < sma(20),
        order=nt.Order.limit(at=close - 0.25 * atr(14, method="sma"), post_only=True, expire="3b"),
    )
    .size(qty=1.0)
    .stop_loss(offset=40.0)
)
assert limit_strat.inspect(timeframe="3m").min_resolution == "tick"
res = nt.run(limit_strat, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-05")
live_res = nt.paper(
    limit_strat, timeframe="1m", symbol="xyz:XYZ100", state_dir="/tmp/paper", max_seconds=6
)
```

## 4. Mode B: PIT `nt.Universe` + `.cs.long_short` & Multi-Leg Stat-Arb

```python
import naughty as nt
from naughty.ta import close

dvol_7d = nt.stream("quote_vol").sma(7).tf("1d")  # .tf() BEFORE any .cs.*
pit_universe = nt.Universe.top_k(
    20,
    where=dvol_7d >= 5_000_000.0,
    by=dvol_7d,
    every="7d",
    buffer=5,
    min_age="30d",
    min_size=10,
    max_stale="1d",
    exclude=("BTC",),
)

ret_7d = close.ret(42)
vol_7d = close.ret_vol(42).clip(lower=1e-4)
weights = ret_7d.cs.zscore().cs.long_short(
    top=5, bottom=5, gross=1.0, max_abs=0.12, weight_by=1.0 / vol_7d
)

pit_strat = (
    nt.Strategy("pit_cs_momentum")
    .use(nt.Hyperliquid(hip3=False, fee_preset="retail_tt"), nt.OxArchive(cache_dir="./hl_cache"))
    .universe(pit_universe)
    .weights(weights, every="24h", drift=0.02)
    .stop_loss(pct=0.10, ref="rebalance_px", cooldown="next_rebalance")
)
# Omit symbol=/symbols= to request adapter/cache discovery (verify pool coverage):
# res = nt.run(pit_strat, timeframe="4h", start="2025-01-01", end="2025-12-31")

# Multi-leg stat-arb
beta = close["ETHUSDT"].ret(1).rolling_beta(close["BTCUSDT"].ret(1), 60)
z = (close["ETHUSDT"].log() - beta * close["BTCUSDT"].log()).zscore(60)
side = (
    nt.when(nt.hold(z < -2.0, z > -0.2), 1.0).when(nt.hold(z > 2.0, z < 0.2), -1.0).otherwise(0.0)
)
pair_arb = nt.Strategy("eth_btc_statarb").weights(
    {"ETHUSDT": 0.5 * side, "BTCUSDT": -0.5 * beta * side}, drift=0.03, drift_mode="basket_max"
)
```

## 5. Binance ORB Straddle (`session_range` + OCO + `masked_mean`)

```python
import naughty as nt

box = nt.session_range("UTC", "00:01", "06:00")
trigger = nt.in_session("UTC", "06:00", "06:00", exclude_month_days=("12-25", "01-01"))
wk_atr = nt.masked_mean(nt.high - nt.low, nt.weekday_mask(), 10).tf("1d")
armed_width = box.width.value_when(trigger)

orb = (
    nt.Strategy("xau_asian_orb_oco")
    .use(nt.Binance(market="usdm", fee_preset="tradfi_perp", include_funding=True))
    .long(
        enter=nt.all_of(trigger, box.width <= wk_atr), order=nt.Order.stop(at=box.high, expire="3h")
    )
    .short(
        enter=nt.all_of(trigger, box.width <= wk_atr), order=nt.Order.stop(at=box.low, expire="3h")
    )
    .entry_conflict("oco")
    .size(risk_pct=0.01)
    .stop_loss(at=box.mid)
    .take_profit(offset=2.0 * armed_width)
    .session_flatten("20:00", tz="UTC")
)
```

## 6. Custom `@nt.indicator`, `.cooldown()`, Parity & Statistical Validation

```python
import numpy as np
import naughty as nt
from naughty.streams import liq_buy_usd
from naughty.ta import indicator


@indicator(window=96, min_periods=16)
def exhaustion_score(liq_arr: np.ndarray) -> float:
    return float(liq_arr[-1]) / max(float(np.mean(liq_arr)), 1.0)


squeeze = (
    nt.Strategy("squeeze_fade")
    .use(nt.Hyperliquid(hip3=False), nt.OxArchive())
    .short(enter=(exhaustion_score(liq_buy_usd) > 4.0).cooldown(24))
    .size(pct_equity=0.10)
    .max_hold("6b")
)
# Fragment: assumes bars_by_sym, res, grid, template, tapes, strat from prior runs
parity = nt.verify_parity(squeeze, data=bars_by_sym, timeframe="1h", warmup_bars=24)
assert parity.passed and parity.trade_parity_checked, (
    parity.mismatches,
    parity.warmup_trades_skipped,
)

# Layer-1 & Layer-2 overfitting gates
report = res.validate(n_trials=20, seed=42)
dsr, rad, pbo, plat = (
    grid.dsr(),
    grid.rademacher(),
    grid.pbo(n_partitions=16),
    grid.plateau("sharpe"),
)
mcpt_res = nt.mcpt(template, data=tapes, timeframe="15m", oos_start="2026-10-01", n_perms=200)
wf = nt.walk_forward(
    template, data=tapes, timeframe="15m", n_splits=5, embargo_bars=4, warmup_bars=60
)
stress = nt.stress_test(strat, data=tapes, timeframe="15m", multipliers=(1.0, 1.5, 2.0, 3.0))
```
