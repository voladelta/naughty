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
def volume_shock(
    lookback: Annotated[int, nt.Choice(1, 3, 6)] = 1,
    vol_window: Annotated[int, nt.Choice(24, 48)] = 24,
    direction: Annotated[float, nt.Choice(-1.0, 1.0)] = -1.0,
    gross: Annotated[float, nt.Choice(1.0)] = 1.0,
    max_abs: Annotated[float, nt.Choice(0.10)] = 0.10,
    rebalance: Annotated[str, nt.Choice("4h", "8h")] = "4h",
) -> nt.Strategy:
    liquidity = nt.stream("quote_vol").sma(24) >= 1_000_000.0
    qv = nt.stream("quote_vol")
    shock = (qv / qv.sma(vol_window).clip(lower=1.0)).log().clip(lower=-2.0, upper=2.0)
    alpha = direction * close.ret(lookback) * shock / close.ret_vol(24).clip(lower=1e-5)
    weights = (
        alpha.cs.winsorize(0.05)
        .cs.zscore()
        .cs.demean()
        .cs.scale(gross=gross, max_abs=max_abs)
    )
    return (
        nt.Strategy("volume_shock")
        .use(adapter())
        .universe(where=liquidity, min_age="30d", max_stale="1d")
        .weights(weights, every=rebalance, drift=0.03)
        .stop_loss(pct=0.10, ref="rebalance_px", cooldown="next_rebalance")
    )


strategy = volume_shock()
