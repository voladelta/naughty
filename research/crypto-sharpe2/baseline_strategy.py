import naughty as nt
from naughty.ta import close, ema


def build_strategy() -> nt.Strategy:
    fast, slow = ema(close, 12), ema(close, 26)
    cross_up = nt.all_of(fast.lag(1) <= slow.lag(1), fast > slow)
    cross_down = nt.all_of(fast.lag(1) >= slow.lag(1), fast < slow)
    return (
        nt.Strategy("baseline_ema_cross_btc")
        .use(
            nt.Binance(
                market="usdm",
                include_funding=True,
                symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
            )
        )
        .long(enter=cross_up, exit=cross_down)
        .short(enter=cross_down, exit=cross_up)
        .size(pct_equity=0.25)
        .stop_loss(pct=0.03)
    )


strategy = build_strategy()
