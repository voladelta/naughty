from typing import Annotated

import naughty as nt

close = nt.close
funding = nt.funding

SYMBOLS = (
    "BTCUSDT ETHUSDT BNBUSDT XRPUSDT ADAUSDT DOGEUSDT SOLUSDT DOTUSDT LTCUSDT TRXUSDT "
    "AVAXUSDT LINKUSDT ATOMUSDT ETCUSDT XLMUSDT UNIUSDT ALGOUSDT VETUSDT FILUSDT ICPUSDT"
).split()


def adapter() -> nt.Binance:
    return nt.Binance(
        market="usdm",
        include_funding=True,
        symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
    )


@nt.strategy
def integrated_funding(
    smooth: Annotated[int, nt.Choice(42, 84)] = 42,
    momentum_weight: Annotated[float, nt.Choice(0.25, 0.5, 0.75)] = 0.5,
    lowvol_weight: Annotated[float, nt.Choice(0.15, 0.25, 0.35)] = 0.25,
    top_n: Annotated[int, nt.Choice(3, 5)] = 3,
    rebalance: Annotated[str, nt.Choice("2d", "4d")] = "4d",
    universe_top: Annotated[int, nt.Choice(0, 20)] = 0,
    rank_window: Annotated[int, nt.Choice(42, 168)] = 42,
) -> nt.Strategy:
    quote_vol = nt.stream("quote_vol")
    liquidity = quote_vol.sma(24) >= 1_000_000.0

    carry_alpha = -funding.sma(smooth)
    momentum_alpha = close.ret(96) / close.ret_vol(24).clip(lower=1e-5)
    lowvol_alpha = -close.ret_vol(96)
    alpha = (
        carry_alpha.cs.zscore()
        + momentum_weight * momentum_alpha.cs.zscore()
        + lowvol_weight * lowvol_alpha.cs.zscore()
    )
    weights = alpha.cs.winsorize(0.05).cs.long_short(
        top=top_n,
        bottom=top_n,
        gross=1.0,
        max_abs=0.10,
    )

    strategy = nt.Strategy("integrated_funding").use(adapter())
    if universe_top > 0:
        strategy = strategy.universe(
            where=liquidity,
            by=quote_vol.sma(rank_window),
            top=universe_top,
            every="30d",
            min_age="30d",
            max_stale="1d",
        )
    else:
        strategy = strategy.universe(where=liquidity, min_age="30d", max_stale="1d")
    return strategy.weights(weights, every=rebalance, drift=0.05).stop_loss(
        pct=0.25, ref="rebalance_px", cooldown="next_rebalance"
    )


strategy = integrated_funding()
