"""Sweep template. Requires NQ and VIX/VXN parquet plus OxArchive for research.

Direct execution inspects offline.
"""

from typing import Annotated

import naughty as nt
from naughty.streams import oi, premium
from naughty.ta import close, ema

TIMEFRAME = "3m"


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


if __name__ == "__main__":
    plan = cme_lead_hl().inspect(timeframe=TIMEFRAME, symbol="xyz:XYZ100")
    print(plan)
