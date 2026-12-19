"""Check linear, unit-multiplier single-symbol equity from a trial or ordered CSV events.

Columns: ts_ns,event,qty,price,fee,rate,equity. Leave unused fields empty.
fill: signed quantity, execution price and quote fee (negative rebate).
funding: independent settlement price and decimal rate, positive longs pay.
mark: independent price and engine equity. End with a mark.
Input order breaks timestamp ties. Start flat. No external cash flows.
"""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from decimal import Decimal
from pathlib import Path
lazy from collections.abc import Iterable

lazy import polars as pl
lazy from nautilus_trader.model import Price

lazy from naughty.runner.data import infer_price_precision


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


def check_trial(trial: Path, snapshot: Path, atol: str) -> tuple[int, Decimal]:
    """Infer market legs from simple round trips and verify every scored close."""
    evidence = json.loads((trial / "result.json").read_text())
    config = evidence["manifest"]
    if evidence["terminal_qty"] is None:
        raise ValueError("Need individual fills for weights, ladders or scale-outs")
    is_holdout = "holdout_sha256" in evidence
    expected_sha = evidence["holdout_sha256"] if is_holdout else config["sha256"]
    start_iso = config["holdout_start"] if is_holdout else config["score_start"]
    with snapshot.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError(
                "Holdout snapshot changed" if is_holdout else "Development snapshot changed"
            )
        stream.seek(0)
        bars = pl.read_parquet(stream)
    lower = {name.lower(): name for name in bars.columns}
    if "ts_init" in lower:
        raise ValueError("Supply explicit events for delayed availability")
    open_col, high_col, low_col, close_col, vol_col = (
        lower[k] for k in ("open", "high", "low", "close", "volume")
    )
    precision = evidence.get("price_precision")
    if precision is None:  # Earlier evaluator output did not store the instrument precision.
        precision = infer_price_precision(
            *(bars[k].to_numpy() for k in (open_col, high_col, low_col, close_col))
        )
    bars = bars.filter(pl.col("timestamp") >= datetime.fromisoformat(start_iso))
    marks = pl.read_parquet(trial / "equity.parquet")
    if bars.height != evidence["scored_bars"] or not bars["timestamp"].dt.epoch("ns").equals(
        marks["ts_event"]
    ):
        raise ValueError("Equity marks do not match the scored snapshot")
    if config["settle_funding"] and "funding" in bars and "funding_settlement" not in bars:
        raise ValueError("Need explicit sparse funding_settlement rates")
    trades = pl.read_parquet(trial / "trades.parquet")
    fills: dict[int, list[tuple[Decimal, Decimal]]] = {}
    taker = number(str(config["fees"]["taker"]))
    tolerance = number(atol)
    fees = Decimal(0)
    for trade in trades.iter_rows(named=True):
        qty = number(str(trade["qty"]))
        if qty <= 0:
            raise ValueError("Invalid trade quantity")
        qty *= {"BUY": 1, "SELL": -1}[trade["side"]]
        legs = [(trade["ts_opened"], qty, trade["avg_px_open"])]
        if trade["is_closed"]:
            legs.append((trade["ts_closed"], -qty, trade["avg_px_close"]))
        commission = Decimal(0)
        for ts, signed, raw_price in legs:
            price = number(str(raw_price))
            fills.setdefault(ts, []).append((signed, price))
            commission += abs(signed) * price * taker
        if abs(commission - number(str(trade["commission"]))) > tolerance:
            raise ValueError(f"Commission mismatch at {trade['ts_opened']}")
        fees += commission

    def events() -> Iterable[dict[str, str]]:
        for i, (bar, mark) in enumerate(
            zip(bars.iter_rows(named=True), marks.iter_rows(named=True), strict=True)
        ):
            ts = mark["ts_event"]
            price = str(Price(float(bar[close_col]), precision))
            common = {"ts_ns": str(ts), "price": price}
            sample = dict(common, event="mark", equity=str(mark["equity"]))
            # Intermediate marks precede settlement and fills. The final sample is refreshed.
            final = i == bars.height - 1
            if not final:
                yield sample
            rate = bar.get("funding_settlement")
            if config["settle_funding"] and rate is not None and math.isfinite(rate) and rate:
                mark_px = bar.get("mark_px")
                if mark_px is None or not math.isfinite(mark_px) or mark_px <= 0:
                    mark_px = bar[close_col]
                yield dict(common, event="funding", price=str(mark_px), rate=str(rate))
            for signed, execution in fills.pop(ts, []):
                if number(str(bar[vol_col])) <= 0:
                    raise ValueError(f"Zero-volume fill at {ts}")
                if execution != number(price):
                    raise ValueError(f"Fill differs from close at {ts}")
                yield dict(
                    common, event="fill", qty=str(signed), fee=str(abs(signed) * execution * taker)
                )
            if final:
                yield sample

    count, terminal = reconcile(events(), str(config["capital"]), atol)
    ledger = pl.read_parquet(trial / "returns.parquet", columns=["ts_event", "net_return"])
    if not ledger["ts_event"].equals(marks["ts_event"]):
        raise ValueError("Return timestamps do not match equity marks")
    reconstructed = (ledger["net_return"] + 1).cum_prod() * config["capital"]
    errors = (reconstructed - marks["equity"]).abs()
    if errors.null_count() or not errors.is_finite().all() or (errors > float(tolerance)).any():
        raise ValueError("Return ledger does not reproduce equity")
    if fills or terminal != number(str(evidence["terminal_qty"])):
        raise ValueError("Unmatched fills or terminal quantity")
    diagnostics = evidence["diagnostics"]
    if abs(fees - number(str(diagnostics["total_commissions"]))) > tolerance:
        raise ValueError("Total commissions mismatch")
    if abs(number(str(marks["equity"][-1])) - number(str(diagnostics["final_equity"]))) > tolerance:
        raise ValueError("Final equity mismatch")
    if "metadata_sha256" in evidence:
        meta = {k: v for k, v in evidence.items() if k != "metadata_sha256"}
        digest_str = hashlib.sha256(
            json.dumps(meta, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if digest_str != evidence["metadata_sha256"]:
            raise ValueError(f"Invalid result metadata in {trial}")
    for name, expected in evidence.get("artifacts", {}).items():
        with (trial / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Invalid evidence files in {trial}: {name}")
    return count, terminal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--capital")
    parser.add_argument(
        "--bars", type=Path, help="Frozen development Parquet for a trial directory"
    )
    parser.add_argument("--atol", required=True)
    args = parser.parse_args()
    if args.bars and args.capital is None:
        marks, terminal = check_trial(args.events, args.bars, args.atol)
    elif args.capital and args.bars is None:
        with args.events.open(newline="") as stream:
            marks, terminal = reconcile(csv.DictReader(stream), args.capital, args.atol)
    else:
        parser.error("Use --bars with a trial directory or --capital with an events CSV")
    print(f"Matched {marks} marks, terminal quantity {terminal}")
