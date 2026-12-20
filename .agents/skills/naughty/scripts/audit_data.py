"""Audit a single-symbol CSV or Parquet snapshot using Naughty's own timestamp rules."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

import naughty as nt
from naughty.expr.validation import parse_timeframe_ns, parse_timeframe_spec
from naughty.runner.data import (
    _MONDAY_EPOCH_OFFSET_NS,
    _TIMESTAMP_CANDIDATES,
    _check_timestamp_range,
    _extract_col_timestamps_ns,
    _format_ns_utc_iso,
    _read_ohlcv_csv,
    _validate_snapshot_costs,
    _validate_snapshot_prices,
    normalize_ohlcv_frame,
)

if TYPE_CHECKING:
    from naughty.runner import BarTimestampAlignment


def audit(
    path: Path,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    required: tuple[str, ...] = (),
    *,
    panel: bool = False,
) -> dict[str, object]:
    is_csv = path.suffix.lower() == ".csv"
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        frame = _read_ohlcv_csv(source) if is_csv else pl.read_parquet(source)
    if panel:
        col = next((c for c in frame.columns if c.lower() == "symbol"), None)
        if col is None or frame[col].dtype != pl.String or frame[col].null_count():
            raise ValueError("Panel requires a non-null string symbol column")
        reports = {
            key[0]: _audit_frame(part, timeframe, bar_timestamps, required)
            for key, part in frame.partition_by(col, as_dict=True).items()
        }
        if not reports:
            raise ValueError("Empty panel")
        return {"file": str(path), "sha256": digest, "symbols": reports}
    return {
        "file": str(path),
        "sha256": digest,
        **_audit_frame(frame, timeframe, bar_timestamps, required),
    }


def _audit_frame(
    frame: pl.DataFrame,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    required: tuple[str, ...],
) -> dict[str, object]:
    lower_map = {c.lower(): c for c in frame.columns}
    if len(lower_map) != frame.width:
        raise ValueError("Duplicate case-insensitive column names.")
    ts_col = next((lower_map[c] for c in _TIMESTAMP_CANDIDATES if c in lower_map), None)
    ts_dtype = frame[ts_col].dtype if ts_col is not None else None
    ts_init_col = lower_map.get("ts_init")
    ts_init_present = ts_init_col is not None
    ts_init_dtype = str(frame[ts_init_col].dtype) if ts_init_col is not None else None
    for name in frame.columns:
        if name.lower() == "symbol":
            symbols = frame[name]
            if symbols.dtype != pl.String or symbols.null_count() or symbols.n_unique() != 1:
                raise ValueError("Expected one non-null string symbol per file.")
            if not symbols[0].strip():
                raise ValueError("Symbol column cannot be blank or whitespace.")
    _, unit = parse_timeframe_spec(timeframe)
    step = parse_timeframe_ns(timeframe)
    shift_open_ns = step if bar_timestamps == "open" else 0
    warnings: list[str] = []
    delayed_bars = 0
    input_sorted = True
    if frame.height > 0 and ts_col is not None:
        raw_ts = _extract_col_timestamps_ns(frame[ts_col], ts_col)
        if shift_open_ns and raw_ts.size:
            _check_timestamp_range(
                int(raw_ts.min()) + shift_open_ns,
                int(raw_ts.max()) + shift_open_ns,
                "Bar close timestamp",
            )
            raw_ts = raw_ts + shift_open_ns
        avail_ts = raw_ts
        if ts_init_col is not None and ts_init_col != ts_col:
            raw_ts_init = _extract_col_timestamps_ns(frame[ts_init_col], ts_init_col)
            delayed_bars = int((raw_ts_init > raw_ts).sum())
            avail_ts = np.maximum(raw_ts, raw_ts_init)
            # Delays can mask repeated or reordered event times on the runner clock.
            if delayed_bars and np.any(raw_ts[1:] <= raw_ts[:-1]):
                if np.unique(raw_ts).size != raw_ts.size:
                    warnings.append("Duplicate event timestamps before applying ts_init.")
                if np.any(raw_ts[1:] < raw_ts[:-1]):
                    warnings.append("Event timestamps are out of order before applying ts_init.")
        input_sorted = bool(avail_ts.size <= 1 or np.all(avail_ts[1:] >= avail_ts[:-1]))
    bars = normalize_ohlcv_frame(frame, timeframe=timeframe, bar_timestamps=bar_timestamps)
    ts = bars.ts_event
    origin_ns = _MONDAY_EPOCH_OFFSET_NS if unit == "w" else 0
    # Sorted int64 endpoints can span more than INT64_MAX nanoseconds.
    spacing = np.diff(ts.astype(np.uint64))
    _validate_snapshot_prices(bars)
    _validate_snapshot_costs(frame, funding=True, spread=True)
    finite = {key: int(np.isfinite(values).sum()) for key, values in bars.aux.items()}
    non_finite = {
        key: {
            "null": int(frame[key].null_count()),
            "nan_or_inf": int(len(bars) - finite[key] - frame[key].null_count()),
        }
        for key in bars.aux
    }
    missing = [key for key in required if not finite.get(key)]
    if missing:
        raise ValueError(f"Required streams missing or entirely non-finite: {missing}")
    if not input_sorted:
        warnings.append("Input rows are not sorted by availability timestamp.")
    if delayed_bars:
        warnings.append(f"{delayed_bars} bars delayed by ts_init after base timestamp.")
    warnings.extend(
        f"Infinite {field} rates are invalid for campaign funding costs."
        for field in ("funding", "funding_settlement")
        if field in bars.aux and np.isinf(bars.aux[field]).any()
    )
    if "spread" in bars.aux:
        if np.isinf(bars.aux["spread"]).any():
            warnings.append("Infinite spread is invalid for campaign spread costs on scored rows.")
        if np.any(bars.aux["spread"] < 0):
            warnings.append("Negative spread is invalid for campaign spread costs on scored rows.")
    has_num_funding = "funding" in frame.columns and frame["funding"].dtype.is_numeric()
    has_num_settlement = (
        "funding_settlement" in frame.columns and frame["funding_settlement"].dtype.is_numeric()
    )
    if has_num_funding and not has_num_settlement:
        warnings.append(
            "Numeric funding column present without numeric funding_settlement; "
            "reconcile_equity.py --bars requires sparse funding_settlement."
        )
    return {
        "timeframe": timeframe,
        "bar_timestamps": bar_timestamps,
        "timestamp_dtype": str(ts_dtype) if ts_dtype is not None else None,
        "timestamp_tz": getattr(ts_dtype, "time_zone", None) if ts_dtype is not None else None,
        "ts_init_present": ts_init_present,
        "ts_init_dtype": ts_init_dtype,
        "delayed_bars": delayed_bars,
        "input_sorted": input_sorted,
        "rows": len(bars),
        "first_available_utc": _format_ns_utc_iso(int(ts[0])),
        "last_available_utc": _format_ns_utc_iso(int(ts[-1])),
        "intervals_longer_than_step": int((spacing > step).sum()),
        "intervals_off_cadence": int((spacing % step != 0).sum()),
        "timestamps_off_grid": int((ts % step != origin_ns % step).sum()),
        "largest_interval_ns": int(spacing.max()) if spacing.size else None,
        "zero_volume_bars": int((bars.volume == 0).sum()),
        "finite_aux_rows": finite,
        "non_finite_aux_rows": non_finite,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--timeframe", required=True)
    parser.add_argument("--bar-timestamps", choices=("open", "close"), required=True)
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        help="Case-sensitive auxiliary numeric column (excludes OHLCV)",
    )
    parser.add_argument(
        "--panel", action="store_true", help="Audit each symbol and hash the complete snapshot"
    )
    args = parser.parse_args()
    try:
        report = audit(
            args.file, args.timeframe, args.bar_timestamps, tuple(args.require), panel=args.panel
        )
    except (
        nt.CompilationError,
        nt.InvalidExprError,
        ValueError,
        OSError,
        csv.Error,
        OverflowError,
        pl.exceptions.PolarsError,
    ) as e:
        parser.error(str(e))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
