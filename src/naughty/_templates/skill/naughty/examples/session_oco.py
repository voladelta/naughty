"""Binance straddle. Supply minute bars for the exact UTC trigger.

Direct execution inspects offline.
"""

import naughty as nt

TIMEFRAME = "1m"

box = nt.session_range("UTC", "00:01", "06:00")
trigger = nt.in_session("UTC", "06:00", "06:00", exclude_month_days=("12-25", "01-01"))
wk_atr = nt.masked_mean(nt.high - nt.low, nt.weekday_mask(), 10).tf("1d")
armed_width = box.width.value_when(trigger)

orb = (
    nt.Strategy("xau_asian_orb_oco")
    .use(nt.Binance(market="usdm", fee_preset="tradfi_perp", include_funding=True))
    .long(
        enter=nt.all_of(trigger, box.width <= wk_atr), order=nt.Order.stop(at=box.high, expire="3h")
    )
    .short(
        enter=nt.all_of(trigger, box.width <= wk_atr), order=nt.Order.stop(at=box.low, expire="3h")
    )
    .entry_conflict("oco")
    .size(risk_pct=0.01)
    .stop_loss(at=box.mid)
    .take_profit(offset=2.0 * armed_width)
    .session_flatten("20:00", tz="UTC")
)

if __name__ == "__main__":
    plan = orb.inspect(timeframe=TIMEFRAME, symbol="XAUUSDT")
    print(plan)
