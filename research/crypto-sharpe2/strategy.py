import naughty as nt

close = nt.close
funding = nt.funding

SYMBOLS = (
    "BTCUSDT ETHUSDT BNBUSDT XRPUSDT ADAUSDT DOGEUSDT SOLUSDT DOTUSDT LTCUSDT TRXUSDT "
    "AVAXUSDT LINKUSDT ATOMUSDT ETCUSDT XLMUSDT UNIUSDT ALGOUSDT VETUSDT FILUSDT ICPUSDT"
).split()


def build_strategy() -> nt.Strategy:
    quote_vol = nt.stream("quote_vol")
    liquidity = quote_vol.sma(24) >= 1_000_000.0

    carry_alpha = -funding.sma(42)
    momentum_alpha = close.ret(96) / close.ret_vol(24).clip(lower=1e-5)
    lowvol_alpha = -close.ret_vol(96)
    alpha = (
        carry_alpha.cs.zscore()
        + 0.5 * momentum_alpha.cs.zscore()
        + 0.25 * lowvol_alpha.cs.zscore()
    )
    weights = alpha.cs.winsorize(0.05).cs.long_short(
        top=3,
        bottom=3,
        gross=1.0,
        max_abs=0.10,
    )

    return (
        nt.Strategy("integrated_funding_sharpe2")
        .use(
            nt.Binance(
                market="usdm",
                include_funding=True,
                symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
            )
        )
        .universe(where=liquidity, min_age="30d", max_stale="1d")
        .weights(weights, every="4d", drift=0.05)
        .stop_loss(pct=0.25, ref="rebalance_px", cooldown="next_rebalance")
    )


strategy = build_strategy()
