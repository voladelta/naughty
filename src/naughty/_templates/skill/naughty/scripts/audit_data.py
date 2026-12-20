"""Audit a single-symbol CSV or Parquet snapshot using Naughty's own timestamp rules."""

import argparse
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
    _format_ns_utc_iso,
    _to_polars_frame,
    normalize_ohlcv_frame,
)

if TYPE_CHECKING:
    from naughty.runner import BarTimestampAlignment


def audit(
    path: Path,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    required: tuple[str, ...] = (),
) -> dict[str, object]:
    frame = _to_polars_frame(path)
    lower_map = {c.lower(): c for c in frame.columns}
    if len(lower_map) != frame.width:
        raise ValueError("Duplicate case-insensitive column names.")
    ts_col = next((lower_map[c] for c in _TIMESTAMP_CANDIDATES if c in lower_map), None)
    ts_dtype = frame[ts_col].dtype if ts_col is not None else None
    for name in frame.columns:
        if name.lower() == "symbol":
            symbols = frame[name]
            if symbols.null_count() or symbols.n_unique() != 1:
                raise ValueError("Expected one non-null symbol per file.")
    bars = normalize_ohlcv_frame(frame, timeframe=timeframe, bar_timestamps=bar_timestamps)
    ts = bars.ts_event
    _, unit = parse_timeframe_spec(timeframe)
    step = parse_timeframe_ns(timeframe)
    origin_ns = _MONDAY_EPOCH_OFFSET_NS if unit == "w" else 0
    spacing = np.diff(ts)
    invalid_range = (bars.high < np.maximum(bars.open, bars.close)) | (
        bars.low > np.minimum(bars.open, bars.close)
    )
    if invalid_range.any():
        raise ValueError(f"Inconsistent OHLC range on {invalid_range.sum()} bars.")
    non_positive = (bars.open <= 0) | (bars.high <= 0) | (bars.low <= 0) | (bars.close <= 0)
    if non_positive.any():
        raise ValueError(f"Non-positive OHLC prices on {non_positive.sum()} bars.")
    finite = {key: int(np.isfinite(values).sum()) for key, values in bars.aux.items()}
    missing = [key for key in required if not finite.get(key)]
    if missing:
        raise ValueError(f"Required streams missing or entirely non-finite: {missing}")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "file": str(path),
        "sha256": digest,
        "timeframe": timeframe,
        "bar_timestamps": bar_timestamps,
        "timestamp_dtype": str(ts_dtype) if ts_dtype is not None else None,
        "timestamp_tz": getattr(ts_dtype, "time_zone", None) if ts_dtype is not None else None,
        "rows": len(bars),
        "first_available_utc": _format_ns_utc_iso(int(ts[0])),
        "last_available_utc": _format_ns_utc_iso(int(ts[-1])),
        "intervals_longer_than_step": int((spacing > step).sum()),
        "intervals_off_cadence": int((spacing % step != 0).sum()),
        "timestamps_off_grid": int(((ts - origin_ns) % step != 0).sum()),
        "largest_interval_ns": int(spacing.max()) if spacing.size else None,
        "zero_volume_bars": int((bars.volume == 0).sum()),
        "finite_aux_rows": finite,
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
    args = parser.parse_args()
    try:
        report = audit(args.file, args.timeframe, args.bar_timestamps, tuple(args.require))
    except (
        nt.CompilationError,
        nt.InvalidExprError,
        ValueError,
        OSError,
        pl.exceptions.PolarsError,
    ) as e:
        parser.error(str(e))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
