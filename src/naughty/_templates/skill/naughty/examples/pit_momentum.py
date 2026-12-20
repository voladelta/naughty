"""PIT universe. Verify historical coverage and re-inspect with the discovered pool.

Direct execution inspects offline.
"""

import naughty as nt
from naughty.ta import close

TIMEFRAME = "4h"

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
weights = ret_7d.cs.long_short(top=5, bottom=5, gross=1.0, max_abs=0.12, weight_by=1.0 / vol_7d)

pit_strat = (
    nt.Strategy("pit_cs_momentum")
    .use(nt.Hyperliquid(hip3=False, fee_preset="retail_tt"), nt.OxArchive(cache_dir="./hl_cache"))
    .universe(pit_universe)
    .weights(weights, every="24h", drift=0.02)
    .stop_loss(pct=0.10, ref="rebalance_px", cooldown="next_rebalance")
)

if __name__ == "__main__":
    plan = pit_strat.inspect(timeframe=TIMEFRAME)  # Structural only until discovery.
    print(plan)
