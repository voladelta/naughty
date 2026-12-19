"""Check linear, unit-multiplier single-symbol equity from ordered CSV events.

Columns: ts_ns,event,qty,price,fee,rate,equity. Leave unused fields empty.
fill: signed quantity, execution price and quote fee (negative rebate).
funding: independent settlement price and decimal rate, positive longs pay.
mark: independent price and engine equity. End with a mark.
Input order breaks timestamp ties. Start flat. No external cash flows.
"""

import argparse
import csv
from decimal import Decimal
from pathlib import Path
lazy from collections.abc import Iterable


def number(value: str) -> Decimal:
    parsed = Decimal(value)
    if not parsed.is_finite():
        raise ValueError("Nonfinite event value")
    return parsed


def reconcile(rows: Iterable[dict[str, str]], capital: str, atol: str) -> tuple[int, Decimal]:
    cash, tolerance = number(capital), number(atol)
    if cash <= 0 or tolerance < 0:
        raise ValueError("Invalid capital or absolute tolerance")
    position = Decimal(0)
    previous, count, event = -1, 0, ""
    for row in rows:
        timestamp, event, price = int(row["ts_ns"]), row["event"], number(row["price"])
        if timestamp < previous or price <= 0:
            raise ValueError(f"Invalid event time or price at {timestamp}")
        previous = timestamp
        if event == "fill":
            quantity = number(row["qty"])
            cash -= quantity * price + number(row["fee"])
            position += quantity
        elif event == "funding":
            cash -= position * price * number(row["rate"])
        elif event == "mark":
            difference = cash + position * price - number(row["equity"])
            if abs(difference) > tolerance:
                raise ValueError(f"Equity discrepancy at {timestamp}: {difference}")
            count += 1
        else:
            raise ValueError(f"Unknown event {event!r}")
    if event != "mark":
        raise ValueError("Final mark required")
    return count, position


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--capital", required=True)
    parser.add_argument("--atol", required=True)
    args = parser.parse_args()
    with args.events.open(newline="") as stream:
        marks, terminal = reconcile(csv.DictReader(stream), args.capital, args.atol)
    print(f"Matched {marks} marks, terminal quantity {terminal}")
