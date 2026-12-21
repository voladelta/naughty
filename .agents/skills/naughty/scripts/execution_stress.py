"""Diagnostic replay of fixed close-time intents on single-asset cash or linear perp bars."""

import argparse
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import TypeIs

import polars as pl


def _is_finite_num(value: object) -> TypeIs[int | float]:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def replay(
    bars: pl.DataFrame,
    *,
    capital: float,
    fee: float,
    mode: str = "cash",
    funding_multiplier: float = 1,
    funding_timing: str = "before_fills",
    taker_fallback: bool = False,
    taker_fee: float | None = None,
    taker_slippage: float = 0,
    cash_yield: float = 0,
    penetration: float = 0,
    penetration_rate: float = 0,
    miss_probability: float = 0,
    fill_fraction: float = 1,
    opening_gap: float = 0,
    delay_bars: int = 0,
    seed: int = 42,
) -> dict:
    """Replay signed one-bar orders with optional next-open fallback."""
    perp = mode == "perp"
    if taker_fee is None:
        taker_fee = fee
    params = (
        capital,
        taker_fee,
        taker_slippage,
        funding_multiplier,
        fee,
        cash_yield,
        penetration,
        penetration_rate,
        miss_probability,
        fill_fraction,
        opening_gap,
    )
    if (
        any(not _is_finite_num(x) for x in params)
        or mode not in ("cash", "perp")
        or type(taker_fallback) is not bool
        or not 0 <= taker_fee < 1
        or not 0 <= taker_slippage < 1
        or funding_multiplier < 0
        or funding_timing not in ("before_fills", "after_fills")
        or (not perp and (funding_multiplier != 1 or funding_timing != "before_fills"))
        or (perp and cash_yield != 0)
        or capital <= 0
        or not 0 <= fee < 1
        or cash_yield <= -1
        or penetration < 0
        or not 0 <= penetration_rate < 1
        or (penetration > 0 and penetration_rate > 0)
        or not 0 <= miss_probability <= 1
        or not 0 < fill_fraction <= 1
        or opening_gap <= -1
        or type(delay_bars) is not int
        or delay_bars < 0
        or type(seed) is not int
    ):
        raise ValueError("Invalid execution stress parameters")
    clock = bars["ts_event"]
    if (
        len(clock) < 2
        or clock.dtype != pl.Int64
        or clock.null_count()
        or not clock.is_sorted()
        or clock.n_unique() != len(clock)
    ):
        raise ValueError("Expected strictly increasing Int64 nanosecond timestamps")
    rates = marks = None
    if perp and funding_multiplier:
        if "funding_settlement" not in bars.columns:
            raise ValueError("Supply sparse funding_settlement or set funding_multiplier=0")
        rates = bars["funding_settlement"].to_list()
        if "mark_px" in bars.columns:
            marks = bars["mark_px"].to_list()
    rng = random.Random(seed)
    cash = peak = equity = capital
    shares = drawdown = 0.0
    fills = []
    attempted = 0
    requested_qty = 0.0
    returns = []
    wiped_out = False
    qtys, limits = bars["qty"].to_list(), bars["limit"].to_list()
    clocks = clock.to_list()
    prior = clocks[0]
    funding_pnl = fees = 0.0
    previous_close = 0.0
    pending = None

    def fill(intent, ts, quantity, price, kind, close):
        nonlocal cash, shares, fees
        taker = kind != "limit"
        rate = taker_fee if taker else fee
        if taker:
            price *= 1 + (taker_slippage if quantity > 0 else -taker_slippage)
        if not perp:
            quantity = (
                min(quantity, cash / (price * (1 + rate)))
                if quantity > 0
                else max(quantity, -shares)
            )
        if quantity:
            cost = abs(quantity) * price * rate
            fees += cost
            if perp:
                # Carried inventory is already marked to this close.
                cash += quantity * (close - price) - cost
            else:
                cash = max(0.0, cash - quantity * price - cost)
            shares += quantity
            fills.append(
                {
                    "intent_ns": clocks[intent],
                    "bar_ns": ts,
                    "qty": quantity,
                    "price": price,
                    "kind": kind,
                    "fee": cost,
                }
            )
        return quantity

    for i, (ts, op, hi, lo, close) in enumerate(
        bars.select("ts_event", "open", "high", "low", "close").iter_rows()
    ):
        if (
            any(not _is_finite_num(x) for x in (op, hi, lo, close, qtys[i]))
            or not 0 < lo <= min(op, close) <= max(op, close) <= hi
            or (limits[i] is not None and (not _is_finite_num(limits[i]) or limits[i] <= 0))
        ):
            raise ValueError(f"Invalid bar or intent at {ts}")
        if perp:
            if i:
                cash += shares * (close - previous_close)
            previous_close = close
            carried = shares
        else:
            cash *= (1 + cash_yield) ** ((ts - prior) / (365.25 * 86400e9))
        prior = ts
        shifted_open = op * (1 + opening_gap)
        if pending is not None:
            intent, remainder = pending
            fill(intent, ts, remainder, shifted_open, "fallback", close)
            pending = None
        j = i - 1 - delay_bars
        if j >= 0 and qtys[j]:
            attempted += 1
            requested_qty += abs(qtys[j])
            buy = qtys[j] > 0
            price = shifted_open
            limit = limits[j]
            touched = True
            if limit is not None:
                depth = penetration + limit * penetration_rate
                if buy:
                    touched = min(price, lo) <= limit - depth
                    price = min(price, limit)
                else:
                    touched = max(price, hi) >= limit + depth
                    price = max(price, limit)
            # Draw once per intent to keep missed fills paired across scenarios.
            filled = 0.0
            if rng.random() >= miss_probability and touched:
                kind = "market" if limit is None else "limit"
                filled = fill(j, ts, qtys[j] * fill_fraction, price, kind, close)
            if taker_fallback and limit is not None and filled != qtys[j]:
                pending = (j, qtys[j] - filled)
        if perp:
            rate = rates[i] if rates is not None else None
            if rate is not None and not (isinstance(rate, float) and math.isnan(rate)):
                if not _is_finite_num(rate):
                    raise ValueError(f"Invalid funding_settlement at {ts}")
                mark = marks[i] if marks is not None else None
                if not _is_finite_num(mark) or mark <= 0:
                    mark = close
                funded_qty = carried if funding_timing == "before_fills" else shares
                payment = -funded_qty * mark * rate * funding_multiplier
                funding_pnl += payment
                cash += payment
        previous_equity = equity
        equity = cash if perp else cash + shares * close
        wiped_out |= equity <= 0
        if i and not wiped_out:
            returns.append(equity / previous_equity - 1)
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
    sharpe = None
    if not wiped_out and len(returns) >= 2:
        volatility = statistics.stdev(returns)
        if volatility:
            annual = len(returns) * (365.25 * 86400e9) / (clocks[-1] - clocks[0])
            sharpe = statistics.fmean(returns) * math.sqrt(annual) / volatility
    counts = Counter(f["kind"] for f in fills)
    filled_qty = math.fsum(abs(f["qty"]) for f in fills)
    filled_intents = len({f["intent_ns"] for f in fills})
    return {
        "status": "diagnostic_only",
        "attempted_intents": attempted,
        "missed_intents": attempted - filled_intents,
        "fill_rate": filled_intents / attempted if attempted else None,
        "qty_fill_rate": filled_qty / requested_qty if attempted else None,
        "maker_fills": counts["limit"],
        "market_fills": counts["market"],
        "fallback_fills": counts["fallback"],
        "sharpe": sharpe,
        "wiped_out": wiped_out,
        "fills": fills,
        "terminal_qty": shares,
        "terminal_cash": cash,
        "fees": fees,
        "funding_pnl": funding_pnl,
        "pending_fallback_qty": pending[1] if pending else 0.0,
        "net_return": equity / capital - 1,
        "max_drawdown": drawdown,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intents", type=Path)
    parser.add_argument("scenarios", type=Path)
    args = parser.parse_args()
    data = pl.read_parquet(args.intents)
    cases = json.loads(args.scenarios.read_text())
    if not isinstance(cases, dict) or not cases:
        parser.error("Supply named execution scenarios")
    print(
        json.dumps(
            {name: {"settings": case, **replay(data, **case)} for name, case in cases.items()},
            indent=2,
            allow_nan=False,
        )
    )
