"""Post-only pullback. Provide ticks and keep the same timeframe for paper.

Direct execution inspects offline.
"""

import naughty as nt
from naughty.ta import atr, close, sma

TIMEFRAME = "3m"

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

if __name__ == "__main__":
    plan = limit_strat.inspect(timeframe=TIMEFRAME, symbol="xyz:XYZ100")
    assert plan.min_resolution == "tick"
    print(plan)
