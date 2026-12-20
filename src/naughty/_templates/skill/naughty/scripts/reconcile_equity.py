"""Check linear unit-multiplier trial equity or single-symbol ordered CSV events.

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
from decimal import Decimal, InvalidOperation
from pathlib import Path
lazy from collections.abc import Callable, Iterable
lazy from datetime import datetime

lazy import polars as pl
lazy from nautilus_trader.model import Currency, Money, Price, Quantity

lazy import naughty as nt
lazy from naughty.runner.data import (
    _extract_timestamps_ns,
    _parse_time_bound_ns,
    _snapshot_funding_coverage,
    _validate_scored_spread,
    _validate_snapshot_costs,
    infer_price_precision,
)
lazy from naughty.runner.venues import AssetClass, resolve_venue_spec

SIDECARS = ("signals.parquet", "trades.parquet", "equity.parquet", "returns.parquet")


def number(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"Invalid numeric value: {value!r}") from None
    if not parsed.is_finite():
        raise ValueError("Nonfinite event value")
    return parsed


def reconcile(
    rows: Iterable[dict[str, str]],
    capital: str,
    atol: str,
    *,
    quantize_funding: Callable[[Decimal], Decimal] | None = None,
) -> tuple[int, Decimal]:
    cash, tolerance = number(capital), number(atol)
    if cash <= 0 or tolerance < 0:
        raise ValueError("Invalid capital or absolute tolerance")
    position = Decimal(0)
    previous = None
    count, event = 0, ""
    for row in rows:
        if None in row:
            raise ValueError("Unexpected extra CSV column(s)")
        if None in row.values():
            raise ValueError("Missing CSV field(s)")
        timestamp, event, price = int(row["ts_ns"]), row["event"], number(row["price"])
        if (previous is not None and timestamp < previous) or price <= 0:
            raise ValueError(f"Invalid event time or price at {timestamp}")
        previous = timestamp
        if event == "fill":
            quantity = number(row["qty"])
            if quantity == 0:
                raise ValueError(f"Zero-quantity fill at {timestamp}")
            cash -= quantity * price + number(row["fee"])
            position += quantity
        elif event == "funding":
            cashflow = -position * price * number(row["rate"])
            cash += quantize_funding(cashflow) if quantize_funding is not None else cashflow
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


def _fill_fee(
    qty: Decimal, price: Decimal, fees, quote_ccy, spread: Decimal = Decimal(0)
) -> Decimal:
    fee = abs(qty) * price * number(str(fees.taker))
    if fees.include_spread:
        if fees.max_spread_bps is not None:
            spread = min(spread, price * number(str(fees.max_spread_bps)) * Decimal("1e-4"))
        fee += abs(qty) * spread / 2
    return Money(float(fee), quote_ccy).as_decimal()


def _portfolio(
    trial: Path,
    bars: pl.DataFrame,
    marks: pl.DataFrame,
    evidence: dict,
    tolerance: Decimal,
    venue_spec,
    start_ns: int,
) -> tuple[dict[str, Decimal], Decimal, Decimal]:
    """Replay ordered Mode B market fills against the scored panel and independent marks."""
    config = evidence["manifest"]
    names = config.get("symbols", [config.get("symbol")])
    positions = dict.fromkeys(names, Decimal(0))
    if set(evidence["terminal_positions"]) != set(names):
        raise ValueError("Invalid terminal position pool")
    if "fills.parquet" not in evidence["artifacts"]:
        raise ValueError("Missing fills checksum")
    fills = pl.read_parquet(trial / "fills.parquet")
    if (
        fills.height != evidence["fill_count"]
        or not fills["ts_event"].is_sorted()
        or fills.select("symbol", "trade_id").is_duplicated().any()
    ):
        raise ValueError("Invalid fill count, order or duplicate trade ID")
    by_time: dict[int, list[dict]] = {}
    for fill in fills.iter_rows(named=True):
        if fill["symbol"] not in positions:
            raise ValueError("Fill outside traded pool")
        by_time.setdefault(fill["ts_event"], []).append(fill)
    lower = {c.lower(): c for c in bars.columns}
    window = "holdout" if "holdout_sha256" in evidence else "development"
    settle = config["settle_funding"] and venue_spec.asset_class is AssetClass.CRYPTO_PERP
    ccy = Currency.from_str(venue_spec.base_currency)
    size_precision = 0 if venue_spec.asset_class is AssetClass.EQUITY else 6
    clock = marks["ts_event"]
    if clock.null_count() or not clock.is_sorted() or clock.n_unique() != len(clock):
        raise ValueError("Equity clock mismatch: expected strictly increasing marks")
    frames = {}
    for name in names:
        frame = bars.filter(pl.col(lower["symbol"]) == name) if "symbol" in lower else bars
        available = _extract_timestamps_ns(frame)
        frame = (
            frame.with_columns(pl.Series("__available", available))
            .filter(pl.col("__available") >= start_ns)
            .sort("__available")
        )
        if frame.is_empty():
            continue
        if frame["__available"].n_unique() != frame.height:
            raise ValueError(f"Equity clock mismatch for {name}")
        _validate_snapshot_costs(frame, funding=settle, spread=venue_spec.fees.include_spread)
        if venue_spec.fees.include_spread:
            _validate_scored_spread(frame)
        if settle:
            empty = window in config.get("no_funding_events", [])
            counts = _snapshot_funding_coverage(frame, no_events=empty)
            if not empty and not counts["funding_settlement"]:
                raise ValueError(f"Missing funding_settlement for {name}")
        frames[name] = frame.iter_rows(named=True)
    # Merge sorted availability clocks with one pending row per symbol.
    pending: dict[str, dict | None] = {name: next(it) for name, it in frames.items()}
    cash = number(str(config["capital"]))
    fees = funding = Decimal(0)
    for i, (ts, equity) in enumerate(marks.select("ts_event", "equity").iter_rows()):
        rows = {}
        for name, qty in positions.items():
            row = pending.get(name)
            if row is not None and row["__available"] < ts:
                raise ValueError(f"Equity clock mismatch for {name} at {row['__available']}")
            if row is not None and row["__available"] == ts:
                rows[name] = row
                pending[name] = next(frames[name], None)
            elif qty:
                raise ValueError(f"Open position without a bar for {name} at {ts}")
        if not rows:
            raise ValueError(f"Equity clock mismatch: no traded bars at {ts}")
        prices = {
            name: number(str(Price(float(row[lower["close"]]), evidence["price_precisions"][name])))
            for name, row in rows.items()
        }
        # The last equity sample replaces the pre-settlement mark.
        final = i == marks.height - 1
        if not final:
            _check_mark(cash, positions, prices, ts, equity, tolerance)
        if settle:
            for name, row in rows.items():
                rate = row.get("funding_settlement")
                if rate is None or not math.isfinite(rate) or rate == 0:
                    continue
                px = row.get("mark_px")
                if px is None or not math.isfinite(px) or px <= 0:
                    px = row[lower["close"]]
                flow = Money(
                    float(-positions[name] * number(str(px)) * number(str(rate))), ccy
                ).as_decimal()
                cash += flow
                funding += flow
        for fill in by_time.pop(ts, []):
            name = fill["symbol"]
            if name not in rows:
                raise ValueError(f"Fill without a bar for {name} at {ts}")
            row = rows[name]
            qty = number(fill["qty"])
            price = number(fill["price"])
            if qty <= 0 or fill["currency"] != str(ccy) or fill["side"] not in ("BUY", "SELL"):
                raise ValueError(f"Invalid fill at {ts}")
            if (
                float(row[lower["volume"]]) <= 0
                or not Quantity(float(row[lower["volume"]]), size_precision).raw
            ):
                raise ValueError(f"Zero-volume fill at {ts}")
            if price != prices[name]:
                raise ValueError(f"Fill differs from close for {name} at {ts}")
            spread = number(str(row["spread"])) if venue_spec.fees.include_spread else Decimal(0)
            expected = _fill_fee(qty, price, venue_spec.fees, ccy, spread)
            fee = number(fill["commission"])
            if abs(expected - fee) > tolerance:
                raise ValueError(f"Commission mismatch at {ts}")
            signed = qty if fill["side"] == "BUY" else -qty
            positions[name] += signed
            cash -= signed * price + fee
            fees += fee
        if final:
            _check_mark(cash, positions, prices, ts, equity, tolerance)
    if any(row is not None for row in pending.values()):
        raise ValueError("Equity clock mismatch: bars after final mark")
    if by_time or any(
        abs(q - number(str(evidence["terminal_positions"][n]))) > Decimal("1e-9")
        for n, q in positions.items()
    ):
        raise ValueError("Unmatched fills or terminal positions")
    return positions, fees, funding


def _check_mark(cash, positions, prices, ts, equity, tolerance):
    difference = (
        cash + sum(positions[n] * price for n, price in prices.items()) - number(str(equity))
    )
    if abs(difference) > tolerance:
        raise ValueError(f"Equity discrepancy at {ts}: {difference}")


def check_trial(
    trial: Path, snapshot: Path, atol: str, *, strict: bool = False
) -> tuple[int, Decimal | dict[str, Decimal]]:
    """Replay portfolio fills or simple round trips and verify every scored close."""
    evidence = json.loads((trial / "result.json").read_text())
    config = evidence["manifest"]
    portfolio = evidence.get("terminal_positions") is not None
    if not portfolio and evidence["terminal_qty"] is None:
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
    if datetime.fromisoformat(start_iso).tzinfo is None:
        raise ValueError("Use timezone-aware scoring and holdout boundaries")
    start_ns = _parse_time_bound_ns(start_iso, bound="start")
    marks = pl.read_parquet(trial / "equity.parquet")
    venue_spec = resolve_venue_spec(
        config.get("venue", "BINANCE_PERP"), fees=nt.Fees(**config["fees"])
    )
    tolerance = number(atol)
    if tolerance < 0 or not marks.height or marks.height != evidence["scored_bars"]:
        raise ValueError("Invalid tolerance or scored mark count")
    if portfolio:
        positions, fees, funding_total = _portfolio(
            trial, bars, marks, evidence, tolerance, venue_spec, start_ns
        )
        _verify_totals(trial, marks, evidence, fees, funding_total, tolerance, strict)
        return marks.height, positions
    if config.get("reference_symbols"):
        traded = config["symbol"] if "symbol" in config else config["symbols"][0]
        bars = bars.filter(pl.col(lower["symbol"]) == traded)
    if "ts_init" in lower:
        raise ValueError("Supply explicit events for delayed availability")
    ts_col, open_col, high_col, low_col, close_col, vol_col = (
        lower[k] for k in ("timestamp", "open", "high", "low", "close", "volume")
    )
    precision = evidence.get("price_precision")
    if precision is None:  # Earlier evaluator output did not store the instrument precision.
        precision = infer_price_precision(
            *(bars[k].to_numpy() for k in (open_col, high_col, low_col, close_col))
        )
    bars = bars.filter(pl.col(ts_col).dt.epoch("ns") >= start_ns)
    if bars.height != evidence["scored_bars"] or not bars[ts_col].dt.epoch("ns").equals(
        marks["ts_event"]
    ):
        raise ValueError("Equity marks do not match the scored snapshot")
    size_precision = 0 if venue_spec.asset_class is AssetClass.EQUITY else 6
    fee_spec = venue_spec.fees
    quote_ccy = Currency.from_str(venue_spec.base_currency)
    settle_funding = (
        bool(config["settle_funding"]) and venue_spec.asset_class is AssetClass.CRYPTO_PERP
    )
    _validate_snapshot_costs(bars, funding=settle_funding, spread=fee_spec.include_spread)
    if settle_funding:
        window = "holdout" if is_holdout else "development"
        no_events = window in config.get("no_funding_events", [])
        counts = _snapshot_funding_coverage(bars, no_events=no_events)
        if not no_events and not counts["funding_settlement"]:
            raise ValueError("Need finite funding_settlement evidence on scored bars")
    mark_col = (
        "mark_px" if "mark_px" in bars.columns and bars["mark_px"].dtype.is_numeric() else None
    )
    spread_by_ts: dict[int, Decimal] = {}
    if fee_spec.include_spread:
        _validate_scored_spread(bars)
        for ts_val, raw_sp in zip(marks["ts_event"], bars["spread"], strict=True):
            spread_by_ts[int(ts_val)] = number(str(raw_sp))
    trades = pl.read_parquet(trial / "trades.parquet")
    fills: dict[int, list[tuple[Decimal, Decimal]]] = {}

    def leg_fee(signed: Decimal, price: Decimal, ts: int) -> Decimal:
        return _fill_fee(signed, price, fee_spec, quote_ccy, spread_by_ts.get(ts, Decimal(0)))

    fees = Decimal(0)
    for trade in trades.iter_rows(named=True):
        qty = number(str(trade["qty"]))
        if qty <= 0:
            raise ValueError("Invalid trade quantity")
        qty *= {"BUY": 1, "SELL": -1}[trade["side"]]
        legs = [(trade["ts_opened"], qty, trade["avg_px_open"])]
        if trade["is_closed"]:
            if trade["ts_closed"] is None or trade["ts_closed"] < trade["ts_opened"]:
                raise ValueError(f"Invalid trade chronology at {trade['ts_opened']}")
            legs.append((trade["ts_closed"], -qty, trade["avg_px_close"]))
        commission = Decimal(0)
        for ts, signed, raw_price in legs:
            price = number(str(raw_price))
            fills.setdefault(ts, []).append((signed, price))
            commission += leg_fee(signed, price, ts)
        if abs(commission - number(str(trade["commission"]))) > tolerance:
            reasons = ["maker/limit or non-close fills"]
            if fee_spec.stop_slip_offset > 0:
                reasons.insert(0, "stop_slip_offset fills")
            hint = f" (supply explicit events for {', '.join(reasons)})"
            raise ValueError(f"Commission mismatch at {trade['ts_opened']}{hint}")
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
            if settle_funding and rate is not None and math.isfinite(rate) and rate:
                mark_px = bar.get(mark_col) if mark_col else None
                funding_px = (
                    str(mark_px)
                    if mark_px is not None and math.isfinite(mark_px) and mark_px > 0
                    else str(bar[close_col])
                )
                yield dict(common, event="funding", price=funding_px, rate=str(rate))
            for signed, execution in fills.pop(ts, []):
                if (
                    float(bar[vol_col]) <= 0
                    or not Quantity(float(bar[vol_col]), size_precision).raw
                ):
                    raise ValueError(f"Zero-volume fill at {ts}")
                if execution != number(price):
                    raise ValueError(
                        f"Fill differs from close at {ts}"
                        " (supply explicit events for non-close or slipped fills)"
                    )
                yield dict(
                    common,
                    event="fill",
                    qty=str(signed),
                    fee=str(leg_fee(signed, execution, ts)),
                )
            if final:
                yield sample

    funding_total = Decimal(0)

    def quantize_funding(raw: Decimal) -> Decimal:
        nonlocal funding_total
        q = Money(float(raw), quote_ccy).as_decimal()
        funding_total += q
        return q

    count, terminal = reconcile(
        events(),
        str(config["capital"]),
        atol,
        quantize_funding=quantize_funding,
    )
    if fills or abs(terminal - number(str(evidence["terminal_qty"]))) > Decimal("1e-9"):
        raise ValueError("Unmatched fills or terminal quantity")
    _verify_totals(trial, marks, evidence, fees, funding_total, tolerance, strict)
    return count, terminal


def _verify_totals(trial, marks, evidence, fees, funding_total, tolerance, strict):
    config = evidence["manifest"]
    ledger = pl.read_parquet(trial / "returns.parquet", columns=["ts_event", "net_return"])
    if not ledger["ts_event"].equals(marks["ts_event"]):
        raise ValueError("Return timestamps do not match equity marks")
    reconstructed = (ledger["net_return"] + 1).cum_prod() * config["capital"]
    errors = (reconstructed - marks["equity"]).abs()
    raw_scale = marks["equity"].abs().max()
    scale = (
        float(raw_scale)
        if isinstance(raw_scale, int | float | Decimal) and math.isfinite(float(raw_scale))
        else 1.0
    )
    ledger_tol = max(float(tolerance), 64.0 * math.ulp(max(1.0, scale)))
    if errors.null_count() or not errors.is_finite().all() or (errors > ledger_tol).any():
        raise ValueError("Return ledger does not reproduce equity")
    diagnostics = evidence["diagnostics"]
    if abs(fees - number(str(diagnostics["total_commissions"]))) > tolerance:
        raise ValueError("Total commissions mismatch")
    raw_funding = diagnostics.get("total_funding_pnl")
    if (
        raw_funding is None
        or isinstance(raw_funding, bool)
        or not math.isfinite(float(raw_funding))
    ):
        raise ValueError("Missing or invalid total_funding_pnl")
    if abs(funding_total - number(str(raw_funding))) > tolerance:
        raise ValueError("Total funding PnL mismatch")
    if abs(number(str(marks["equity"][-1])) - number(str(diagnostics["final_equity"]))) > tolerance:
        raise ValueError("Final equity mismatch")
    if strict and "metadata_sha256" not in evidence:
        raise ValueError(f"Missing metadata_sha256 in {trial}")
    if "metadata_sha256" in evidence:
        meta = {k: v for k, v in evidence.items() if k != "metadata_sha256"}
        digest_str = hashlib.sha256(
            json.dumps(meta, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if digest_str != evidence["metadata_sha256"]:
            raise ValueError(f"Invalid result metadata in {trial}")
    artifacts = evidence.get("artifacts", {})
    if strict and set(SIDECARS) - set(artifacts):
        missing = sorted(set(SIDECARS) - set(artifacts))
        raise ValueError(f"Missing artifact checksums in {trial}: {missing}")
    trial_root = trial.resolve()
    for name, expected in artifacts.items():
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError(f"Invalid artifact path in {trial}: {name!r}")
        artifact_path = (trial_root / name).resolve()
        if not artifact_path.is_relative_to(trial_root) or artifact_path == trial_root:
            raise ValueError(f"Artifact path escapes trial directory in {trial}: {name!r}")
        with artifact_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Invalid evidence files in {trial}: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--capital")
    parser.add_argument(
        "--bars", type=Path, help="Frozen development or holdout Parquet for a trial directory"
    )
    parser.add_argument("--atol", required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require metadata_sha256 and all sidecar artifact checksums in trial mode",
    )
    args = parser.parse_args()
    try:
        if args.bars is not None and args.capital is None:
            marks, terminal = check_trial(args.events, args.bars, args.atol, strict=args.strict)
        elif args.capital is not None and args.bars is None:
            if args.strict:
                parser.error("--strict is only supported with --bars")
            with args.events.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream, strict=True)
                fields = reader.fieldnames or []
                required = {"ts_ns", "event", "qty", "price", "fee", "rate", "equity"}
                if len(fields) != len(set(fields)) or set(fields) != required:
                    parser.error("Expected unique headers: ts_ns,event,qty,price,fee,rate,equity")
                marks, terminal = reconcile(reader, args.capital, args.atol)
        else:
            parser.error("Use --bars with a trial directory or --capital with an events CSV")
    except (
        csv.Error,
        nt.CompilationError,
        nt.InvalidExprError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        pl.exceptions.PolarsError,
    ) as e:
        parser.error(str(e))
    print(f"Matched {marks} marks, terminal quantity {terminal}")
