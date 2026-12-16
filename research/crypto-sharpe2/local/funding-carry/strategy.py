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
def funding_carry(
    smooth: Annotated[int, nt.Choice(1, 3, 6, 12, 42, 84, 168, 336)] = 3,
    signal: Annotated[str, nt.Choice("level", "change", "zscore")] = "level",
    momentum_weight: Annotated[float, nt.Choice(0.0, 0.25, 0.5, 1.0)] = 0.0,
    lowvol_weight: Annotated[float, nt.Choice(0.0, 0.25, 0.5)] = 0.0,
    construction: Annotated[str, nt.Choice("zscore", "topbottom")] = "zscore",
    top_n: Annotated[int, nt.Choice(3, 5)] = 5,
    gross: Annotated[float, nt.Choice(0.5, 1.0)] = 1.0,
    max_abs: Annotated[float, nt.Choice(0.10, 0.20)] = 0.10,
    rebalance: Annotated[str, nt.Choice("8h", "12h", "1d", "2d", "4d")] = "12h",
    drift: Annotated[float, nt.Choice(0.02, 0.05, 0.08)] = 0.02,
    stop_pct: Annotated[float, nt.Choice(0.10, 0.15, 0.25)] = 0.10,
    weighting: Annotated[str, nt.Choice("equal", "invvol", "abssignal")] = "equal",
    risk_lookback: Annotated[int, nt.Choice(24, 42)] = 42,
    neutralize_vol: Annotated[bool, nt.Choice(False, True)] = False,
    beta_neutral: Annotated[bool, nt.Choice(False, True)] = False,
    beta_lookback: Annotated[int, nt.Choice(96, 168)] = 96,
    vol_target: Annotated[float, nt.Choice(0.0, 0.004, 0.006, 0.008)] = 0.0,
    vol_gate: Annotated[float, nt.Choice(0.0, 0.004, 0.005, 0.006, 0.007, 0.008)] = 0.0,
    vol_gate_lookback: Annotated[int, nt.Choice(24, 42)] = 42,
    trend_gate: Annotated[str, nt.Choice("none", "down", "up")] = "none",
    trend_lookback: Annotated[int, nt.Choice(24, 42, 96)] = 42,
    max_vol_scale: Annotated[float, nt.Choice(1.5, 2.5)] = 1.5,
    dispersion_target: Annotated[float, nt.Choice(0.0, 0.00003, 0.00004, 0.00005)] = 0.0,
    min_dispersion: Annotated[float, nt.Choice(0.0, 0.00002, 0.00003, 0.00004)] = 0.0,
    min_quote_vol: Annotated[float, nt.Choice(1_000_000.0, 10_000_000.0)] = 1_000_000.0,
    min_age: Annotated[str, nt.Choice("30d", "180d", "365d")] = "30d",
    universe_top: Annotated[int, nt.Choice(0, 20, 30)] = 0,
    rank_window: Annotated[int, nt.Choice(42, 168)] = 168,
    reconstitute: Annotated[str, nt.Choice("7d", "30d")] = "30d",
) -> nt.Strategy:
    quote_vol = nt.stream("quote_vol")
    liquidity = quote_vol.sma(24) >= min_quote_vol
    if signal == "change":
        alpha = -(funding.sma(6) - funding.sma(smooth))
    elif signal == "zscore":
        alpha = -funding.zscore(smooth)
    else:
        alpha = -funding.sma(smooth)
    if momentum_weight > 0.0 or lowvol_weight > 0.0:
        alpha = alpha.cs.zscore()
    if momentum_weight > 0.0:
        momentum_alpha = close.ret(96) / close.ret_vol(24).clip(lower=1e-5)
        alpha = alpha + momentum_weight * momentum_alpha.cs.zscore()
    if lowvol_weight > 0.0:
        lowvol_alpha = -close.ret_vol(96)
        alpha = alpha + lowvol_weight * lowvol_alpha.cs.zscore()
    base = alpha.cs.winsorize(0.05)
    inv_vol = 1.0 / close.ret_vol(risk_lookback).clip(lower=1e-5)
    if weighting == "invvol":
        weight_by = inv_vol
    elif weighting == "abssignal":
        weight_by = base.abs().clip(lower=1e-8)
    else:
        weight_by = None
    if construction == "topbottom":
        weights = base.cs.long_short(
            top=top_n,
            bottom=top_n,
            gross=gross,
            max_abs=max_abs,
            weight_by=weight_by,
        )
    else:
        weights = base.cs.zscore().cs.demean().cs.scale(gross=gross, max_abs=max_abs)
    if beta_neutral:
        asset_ret = close.ret(1)
        market_ret = asset_ret.cs.mean()
        beta = asset_ret.rolling_beta(market_ret, beta_lookback)
        weights = weights.cs.neutralize(beta, gross=gross, max_abs=max_abs)
    elif neutralize_vol:
        weights = weights.cs.neutralize(inv_vol, gross=gross, max_abs=max_abs)
    dispersion = (alpha - alpha.cs.mean()).abs().cs.mean()
    if dispersion_target > 0.0:
        weights = weights * (dispersion / dispersion_target).clip(lower=0.0, upper=1.0)
    if min_dispersion > 0.0:
        weights = weights * (dispersion >= min_dispersion).as_float()
    if vol_target > 0.0:
        market_vol = close.ret_vol(risk_lookback).cs.mean()
        vol_scale = (vol_target / market_vol.clip(lower=1e-5)).clip(
            lower=0.0, upper=max_vol_scale
        )
        weights = weights * vol_scale
    if vol_gate > 0.0:
        gate_vol = close.ret_vol(vol_gate_lookback).cs.mean()
        weights = weights * (gate_vol >= vol_gate).as_float()
    if trend_gate != "none":
        market_trend = close.ret(1).cs.mean().sma(trend_lookback)
        trending = market_trend < 0.0 if trend_gate == "down" else market_trend > 0.0
        weights = weights * trending.as_float()
    strategy = nt.Strategy("funding_carry").use(adapter())
    if universe_top > 0:
        strategy = strategy.universe(
            where=liquidity,
            by=quote_vol.sma(rank_window),
            top=universe_top,
            every=reconstitute,
            min_age=min_age,
            max_stale="1d",
        )
    else:
        strategy = strategy.universe(where=liquidity, min_age=min_age, max_stale="1d")
    return strategy.weights(weights, every=rebalance, drift=drift).stop_loss(
        pct=stop_pct, ref="rebalance_px", cooldown="next_rebalance"
    )


strategy = funding_carry()
