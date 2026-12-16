from typing import Annotated

import naughty as nt
from naughty.ta import close

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "DOGEUSDT", "SOLUSDT", "DOTUSDT", "LTCUSDT", "TRXUSDT",
    "AVAXUSDT", "LINKUSDT", "ATOMUSDT", "ETCUSDT", "XLMUSDT",
    "UNIUSDT", "ALGOUSDT", "VETUSDT", "FILUSDT", "ICPUSDT",
]


def adapter() -> nt.Binance:
    return nt.Binance(
        market="usdm",
        include_funding=True,
        symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
    )


@nt.strategy
def cs_reversal(
    lookback: Annotated[int, nt.Choice(1, 2, 3, 6, 12)] = 3,
    vol_lookback: Annotated[int, nt.Choice(12, 24, 48)] = 24,
    gross: Annotated[float, nt.Choice(0.5, 1.0)] = 1.0,
    max_abs: Annotated[float, nt.Choice(0.10, 0.20)] = 0.10,
    rebalance: Annotated[str, nt.Choice("4h", "8h", "12h")] = "8h",
) -> nt.Strategy:
    liquidity = nt.stream("quote_vol").sma(24) >= 1_000_000.0
    alpha = -(close.ret(lookback) / close.ret_vol(vol_lookback).clip(lower=1e-5))
    weights = (
        alpha.cs.winsorize(0.05)
        .cs.zscore()
        .cs.demean()
        .cs.scale(gross=gross, max_abs=max_abs)
    )
    return (
        nt.Strategy("cs_reversal")
        .use(adapter())
        .universe(where=liquidity, min_age="30d", max_stale="1d")
        .weights(weights, every=rebalance, drift=0.03)
        .stop_loss(pct=0.12, ref="rebalance_px", cooldown="next_rebalance")
    )


strategy = cs_reversal()
