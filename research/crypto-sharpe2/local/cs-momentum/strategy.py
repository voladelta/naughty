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
def cs_momentum(
    lookback: Annotated[int, nt.Choice(12, 24, 42, 96)] = 42,
    skip: Annotated[int, nt.Choice(0, 2, 6)] = 2,
    vol_lookback: Annotated[int, nt.Choice(24, 48)] = 24,
    construction: Annotated[str, nt.Choice("zscore", "topbottom")] = "zscore",
    top_n: Annotated[int, nt.Choice(3, 5)] = 3,
    gross: Annotated[float, nt.Choice(0.5, 1.0)] = 1.0,
    max_abs: Annotated[float, nt.Choice(0.10, 0.20)] = 0.10,
    rebalance: Annotated[str, nt.Choice("12h", "1d", "2d", "4d")] = "1d",
    drift: Annotated[float, nt.Choice(0.03, 0.06)] = 0.03,
) -> nt.Strategy:
    liquidity = nt.stream("quote_vol").sma(24) >= 1_000_000.0
    momentum = close.ret(lookback) if skip == 0 else close.lag(skip).ret(lookback)
    alpha = momentum / close.ret_vol(vol_lookback).clip(lower=1e-5)
    base = alpha.cs.winsorize(0.05)
    if construction == "topbottom":
        weights = base.cs.long_short(
            top=top_n, bottom=top_n, gross=gross, max_abs=max_abs
        )
    else:
        weights = base.cs.zscore().cs.demean().cs.scale(gross=gross, max_abs=max_abs)
    return (
        nt.Strategy("cs_momentum")
        .use(adapter())
        .universe(where=liquidity, min_age="30d", max_stale="1d")
        .weights(weights, every=rebalance, drift=drift)
        .stop_loss(pct=0.12, ref="rebalance_px", cooldown="next_rebalance")
    )


strategy = cs_momentum()
