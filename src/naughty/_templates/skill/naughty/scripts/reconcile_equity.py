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
from decimal import Decimal, InvalidOperation
from pathlib import Path
lazy from collections.abc import Callable, Iterable

lazy import polars as pl
lazy from nautilus_trader.model import Currency, Money, Price, Quantity

lazy import naughty as nt
lazy from naughty.runner.data import (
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


def check_trial(
    trial: Path, snapshot: Path, atol: str, *, strict: bool = False
) -> tuple[int, Decimal]:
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
    ts_col, open_col, high_col, low_col, close_col, vol_col = (
        lower[k] for k in ("timestamp", "open", "high", "low", "close", "volume")
    )
    precision = evidence.get("price_precision")
    if precision is None:  # Earlier evaluator output did not store the instrument precision.
        precision = infer_price_precision(
            *(bars[k].to_numpy() for k in (open_col, high_col, low_col, close_col))
        )
    start_ns = _parse_time_bound_ns(start_iso, bound="start")
    bars = bars.filter(pl.col(ts_col).dt.epoch("ns") >= start_ns)
    marks = pl.read_parquet(trial / "equity.parquet")
    if bars.height != evidence["scored_bars"] or not bars[ts_col].dt.epoch("ns").equals(
        marks["ts_event"]
    ):
        raise ValueError("Equity marks do not match the scored snapshot")
    venue_spec = resolve_venue_spec(
        config.get("venue", "BINANCE_PERP"), fees=nt.Fees(**config["fees"])
    )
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
    taker = number(str(fee_spec.taker))
    max_spread_bps = (
        number(str(fee_spec.max_spread_bps)) if fee_spec.max_spread_bps is not None else None
    )

    def leg_fee(signed: Decimal, price: Decimal, ts: int) -> Decimal:
        fee = abs(signed) * price * taker
        if fee_spec.include_spread:
            sp = spread_by_ts.get(ts)
            if sp is not None and sp > 0:
                if max_spread_bps is not None:
                    sp = min(sp, price * max_spread_bps * Decimal("1e-4"))
                fee += Decimal("0.5") * sp * abs(signed)
        return Money(float(fee), quote_ccy).as_decimal()

    tolerance = number(atol)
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
    if fills or abs(terminal - number(str(evidence["terminal_qty"]))) > Decimal("1e-9"):
        raise ValueError("Unmatched fills or terminal quantity")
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
    return count, terminal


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
