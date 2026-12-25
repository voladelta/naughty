"""Fade with directional scale-out. Research needs OxArchive and VIX/VXN parquet.

Direct execution inspects offline.
"""

import naughty as nt
from naughty.streams import ask_sz, bid_sz, buy_vol, l1_depth_usd, oi, premium, sell_vol
from naughty.ta import bbands, close, high, low

TIMEFRAME = "3m"

bb = bbands(close, 20, 3.0, ddof=0)
mean, upper, lower = bb.mid, bb.upper, bb.lower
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

if __name__ == "__main__":
    plan = strat.inspect(timeframe=TIMEFRAME, symbol="xyz:XYZ100")
    print(plan)
