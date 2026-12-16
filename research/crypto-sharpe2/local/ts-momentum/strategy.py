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
def ts_momentum(
    lookback: Annotated[int, nt.Choice(24, 42, 96, 168)] = 96,
    vol_lookback: Annotated[int, nt.Choice(24, 96)] = 24,
    gross: Annotated[float, nt.Choice(1.0)] = 1.0,
    max_abs: Annotated[float, nt.Choice(0.10)] = 0.10,
    rebalance: Annotated[str, nt.Choice("1d", "2d", "4d")] = "2d",
) -> nt.Strategy:
    liquidity = nt.stream("quote_vol").sma(24) >= 1_000_000.0
    alpha = (close.ret(lookback) / close.ret_vol(vol_lookback).clip(lower=1e-5)).clip(
        lower=-2.0, upper=2.0
    )
    weights = alpha.cs.scale(gross=gross, max_abs=max_abs)
    return (
        nt.Strategy("ts_momentum")
        .use(adapter())
        .universe(where=liquidity, min_age="30d", max_stale="1d")
        .weights(weights, every=rebalance, drift=0.05)
        .stop_loss(pct=0.25, ref="rebalance_px", cooldown="next_rebalance")
    )


strategy = ts_momentum()
