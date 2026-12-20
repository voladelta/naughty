"""Illustrative pairs strategy. Supply aligned hourly bars for both legs to backtest.

Direct execution inspects offline.
"""

import naughty as nt
from naughty.ta import close

TIMEFRAME = "1h"

beta = close["ETHUSDT"].ret(1).rolling_beta(close["BTCUSDT"].ret(1), 60).clip(0.25, 4.0)
# Center each log series before applying a time-varying hedge ratio.
eth = close["ETHUSDT"].log()
btc = close["BTCUSDT"].log()
z = ((eth - eth.sma(60)) - beta * (btc - btc.sma(60))).zscore(60)
side = (
    nt.when(nt.hold(z < -2.0, z > -0.2), 1.0).when(nt.hold(z > 2.0, z < 0.2), -1.0).otherwise(0.0)
)
pair_arb = nt.Strategy("eth_btc_statarb").weights(
    # Beta-hedged leg; with beta clipped to [0.25, 4.0], gross leverage varies from 0.625x to 2.5x.
    {"ETHUSDT": 0.5 * side, "BTCUSDT": -0.5 * beta * side},
    drift=0.03,
    drift_mode="basket_max",
)

if __name__ == "__main__":
    plan = pair_arb.inspect(
        timeframe=TIMEFRAME,
        instruments={"ETHUSDT": "ETHUSDT.BINANCE", "BTCUSDT": "BTCUSDT.BINANCE"},
    )
    print(plan)
