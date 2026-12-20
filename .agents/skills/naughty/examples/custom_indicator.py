"""UDF requiring liquidation data. Check trade parity before deployment.

Direct execution inspects offline.
"""

import numpy as np

import naughty as nt
from naughty.streams import liq_buy_usd
from naughty.ta import indicator

TIMEFRAME = "1h"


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

if __name__ == "__main__":
    plan = squeeze.inspect(timeframe=TIMEFRAME, symbol="ETH")
    print(plan)
