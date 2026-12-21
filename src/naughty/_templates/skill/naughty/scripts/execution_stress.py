"""Diagnostic replay of fixed close-time intents on single-asset, long-only cash bars."""

import argparse
import json
import math
import random
from pathlib import Path

import polars as pl


def replay(
    bars: pl.DataFrame,
    *,
    capital: float,
    fee: float,
    cash_yield: float = 0,
    penetration: float = 0,
    miss_probability: float = 0,
    fill_fraction: float = 1,
    opening_gap: float = 0,
    delay_bars: int = 0,
    seed: int = 42,
) -> dict:
    """One-bar orders, signed fractional quantities. Unfilled remainders expire."""
    params = (capital, fee, cash_yield, penetration, miss_probability, fill_fraction, opening_gap)
    if (
        any(type(x) not in (int, float) or not math.isfinite(x) for x in params)
        or capital <= 0
        or not 0 <= fee < 1
        or cash_yield <= -1
        or penetration < 0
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
    rng = random.Random(seed)
    cash = peak = capital
    shares = drawdown = 0.0
    fills = []
    qtys, limits = bars["qty"].to_list(), bars["limit"].to_list()
    prior = clock[0]
    for i, (ts, op, hi, lo, close) in enumerate(
        bars.select("ts_event", "open", "high", "low", "close").iter_rows()
    ):
        if (
            any(
                type(x) not in (int, float) or not math.isfinite(x)
                for x in (op, hi, lo, close, qtys[i])
            )
            or not 0 < lo <= min(op, close) <= max(op, close) <= hi
            or (
                limits[i] is not None
                and (
                    type(limits[i]) not in (int, float)
                    or not math.isfinite(limits[i])
                    or limits[i] <= 0
                )
            )
        ):
            raise ValueError(f"Invalid bar or intent at {ts}")
        # Approximate close-to-close carry using prior free cash.
        cash *= (1 + cash_yield) ** ((ts - prior) / (365.25 * 86400e9))
        prior = ts
        j = i - 1 - delay_bars
        if j >= 0 and qtys[j]:
            buy = qtys[j] > 0
            price = op * (1 + opening_gap)
            limit = limits[j]
            touched = True
            if limit is not None:
                if buy:
                    touched = min(price, lo) <= limit - penetration
                    price = min(price, limit)
                else:
                    touched = max(price, hi) >= limit + penetration
                    price = max(price, limit)
            # Draw once per intent to keep missed fills paired across scenarios.
            if rng.random() >= miss_probability and touched:
                quantity = qtys[j] * fill_fraction
                quantity = (
                    min(quantity, cash / (price * (1 + fee))) if buy else max(quantity, -shares)
                )
                if quantity:
                    cash = max(0.0, cash - quantity * price - abs(quantity) * price * fee)
                    shares += quantity
                    fills.append(
                        {"intent_ns": clock[j], "bar_ns": ts, "qty": quantity, "price": price}
                    )
        equity = cash + shares * close
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
    return {
        "status": "diagnostic_only",
        "fills": fills,
        "terminal_qty": shares,
        "terminal_cash": cash,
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
