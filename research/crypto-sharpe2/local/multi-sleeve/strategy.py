from typing import Annotated

import naughty as nt
from naughty.streams import funding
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
def multi_sleeve(
    funding_weight: Annotated[float, nt.Choice(0.55)] = 0.55,
    momentum_weight: Annotated[float, nt.Choice(0.15)] = 0.15,
    low_vol_weight: Annotated[float, nt.Choice(0.20)] = 0.20,
    ts_momentum_weight: Annotated[float, nt.Choice(0.10)] = 0.10,
    rebalance: Annotated[str, nt.Choice("2d", "4d")] = "4d",
    gross: Annotated[float, nt.Choice(1.0)] = 1.0,
    max_abs: Annotated[float, nt.Choice(0.10)] = 0.10,
) -> nt.Strategy:
    liquidity = nt.stream("quote_vol").sma(24) >= 1_000_000.0

    funding_alpha = -funding.sma(42)
    funding_w = funding_alpha.cs.winsorize(0.05).cs.long_short(
        top=3, bottom=3, gross=gross, max_abs=max_abs
    )

    momentum_alpha = close.ret(96) / close.ret_vol(24).clip(lower=1e-5)
    momentum_w = (
        momentum_alpha.cs.winsorize(0.05)
        .cs.zscore()
        .cs.demean()
        .cs.scale(gross=gross, max_abs=max_abs)
    )

    low_vol_alpha = -close.ret_vol(168)
    low_vol_w = low_vol_alpha.cs.winsorize(0.05).cs.long_short(
        top=3, bottom=3, gross=gross, max_abs=max_abs
    )

    ts_alpha = (close.ret(96) / close.ret_vol(24).clip(lower=1e-5)).clip(
        lower=-2.0, upper=2.0
    )
    ts_w = ts_alpha.cs.scale(gross=gross, max_abs=max_abs)

    weights = (
        funding_w * funding_weight
        + momentum_w * momentum_weight
        + low_vol_w * low_vol_weight
        + ts_w * ts_momentum_weight
    )
    return (
        nt.Strategy("multi_sleeve")
        .use(adapter())
        .universe(where=liquidity, min_age="30d", max_stale="1d")
        .weights(weights, every=rebalance, drift=0.05)
        .stop_loss(pct=0.25, ref="rebalance_px", cooldown="next_rebalance")
    )


strategy = multi_sleeve()
