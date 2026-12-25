"""Frozen bar development evaluator. Run only trusted strategy modules."""

import argparse
import ast
import hashlib
import json
import math
import runpy
import sys
import sysconfig
from datetime import datetime
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path
from typing import Any, NamedTuple, TypeIs

import numpy as np
import polars as pl
from nautilus_trader.execution import DefaultFillModel, LimitOrderPartialFillModel
from nautilus_trader.model import Currency, Money, Price, Quantity

import naughty as nt
from naughty.expr.ast import StreamField
from naughty.live.parity import _required_checkpoint_warmup_bars, _slice_prepared_dataset
from naughty.runner.data import (
    _extract_col_timestamps_ns,
    _extract_timestamps_ns,
    _parse_time_bound_ns,
    _prepare_dataset,
    _quantize_fixed_f64,
    _snapshot_funding_coverage,
    _validate_scored_spread,
    _validate_snapshot_costs,
    _validate_snapshot_prices,
)
from naughty.runner.session import execute_nautilus_backtest
from naughty.runner.venues import AssetClass, resolve_venue_spec

SIDECARS = ("signals.parquet", "trades.parquet", "equity.parquet", "returns.parquet")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata_digest(meta: Any) -> str:
    content = json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def boundary_ns(value: str) -> int:
    boundary = datetime.fromisoformat(value)
    if boundary.tzinfo is None:
        raise ValueError("Use timezone-aware scoring and holdout boundaries")
    return _parse_time_bound_ns(value, bound="start")


def instrument(strategy: nt.Strategy) -> tuple[nt.Strategy, list[str]]:
    """Observe raw decision inputs separately from user telemetry and executed trades."""
    fields = {}
    for side, rule in (("long", strategy.long_rule), ("short", strategy.short_rule)):
        if rule is not None:
            fields[f"research_{side}_enter"] = rule.enter.as_float()
            fields[f"research_{side}_exit"] = rule.exit.as_float()
    weights = strategy.weights_spec
    if weights is not None and weights.expr is not None:
        fields["research_weight"] = weights.expr
    if fields.keys() & dict(strategy.watched).keys():
        raise ValueError("Reserved research signal name in strategy.watch()")
    return (strategy.watch(**fields) if fields else strategy), list(fields)


def fingerprint(frame: pl.DataFrame, fields: list[str]) -> str:
    """Hash ordered names, nanosecond timestamps and numeric values without file metadata."""
    digest = hashlib.sha256(json.dumps(fields).encode())
    if "symbol" in frame.columns and frame["symbol"].n_unique() > 1:
        digest.update(json.dumps(frame["symbol"].to_list()).encode())
    digest.update(frame["ts_event"].to_numpy().astype("<i8").tobytes())
    for field in fields:
        values = frame[field].to_numpy().astype("<f8", copy=True)
        values[values == 0.0] = 0.0
        values[np.isnan(values)] = np.nan
        digest.update(values.tobytes())
    return digest.hexdigest()


def signal_clock_matches(signals: pl.DataFrame, clock: pl.Series, traded: list[str]) -> bool:
    if len(traded) == 1:
        return signals["ts_event"].equals(clock)
    return (
        signals.height == len(clock) * len(traded)
        and set(signals["symbol"].unique()) == set(traded)
        and not signals.select("symbol", "ts_event").is_duplicated().any()
        and signals["ts_event"].unique().sort().equals(clock)
    )


def verify_signals(
    strategy: nt.Strategy, signals: pl.DataFrame, trades: pl.DataFrame, clock: pl.Series
) -> dict:
    """Replay simple Mode A decisions independently of the engine's position state."""
    if strategy.weights_spec is not None:
        return {
            "status": "manual",
            "reason": "Verify weight decisions separately from fill reconciliation",
        }
    sides = {
        name: rule
        for name, rule in (("long", strategy.long_rule), ("short", strategy.short_rule))
        if rule is not None
    }
    overlays = (
        strategy.stop_loss_spec,
        strategy.long_stop_loss_spec,
        strategy.short_stop_loss_spec,
        strategy.take_profit_rule,
        strategy.long_take_profit_rule,
        strategy.short_take_profit_rule,
        strategy.trailing_stop_rule,
        strategy.max_hold_spec,
        strategy.long_max_hold_spec,
        strategy.short_max_hold_spec,
        strategy.session_flatten_spec,
        strategy.scale_out_spec,
        strategy.runtime_cls,
    )
    if (
        not sides
        or any(x is not None for x in overlays)
        or strategy.long_limit_levels
        or strategy.universe_spec != nt.Universe()
        or any(r.order.kind != "market" or r.on_opposite != "ignore" for r in sides.values())
    ):
        return {"status": "manual", "reason": "Requires execution-specific replay"}
    if not signals["ts_event"].equals(clock):
        return {"status": "failed", "reason": "Signal clock differs from return clock"}

    expected = []
    held = locked = None
    suppressed = 0
    for row in signals.iter_rows(named=True):
        ts = row["ts_event"]
        if any(
            row[f"research_{side}_{action}"] not in (0, 1)
            for side in sides
            for action in ("enter", "exit")
        ):
            return {"status": "failed", "reason": "Invalid watched decision", "ts_event": ts}
        if held is not None:
            if row[f"research_{held}_exit"]:
                expected.append((ts, held, "exit"))
                locked = held if sides[held].reenter == "on_reset" else None
                held = None
            continue
        # ON_RESET needs a false entry on a later flat bar, not on the exit bar.
        entries = [side for side in sides if row[f"research_{side}_enter"]]
        if locked in entries:
            entries.remove(locked)
            suppressed += 1
        else:
            locked = None
        if len(entries) == 1:
            held = entries[0]
            locked = None
            expected.append((ts, held, "enter"))

    actual = []
    for trade in trades.sort("ts_opened").iter_rows(named=True):
        side = {"BUY": "long", "SELL": "short"}[trade["side"]]
        actual.append((trade["ts_opened"], side, "enter"))
        if trade["is_closed"]:
            actual.append((trade["ts_closed"], side, "exit"))
    report = {"expected_legs": len(expected), "actual_legs": len(actual), "locked_bars": suppressed}
    for wanted, observed in zip_longest(expected, actual):
        if wanted != observed:
            return dict(report, status="failed", expected=wanted, observed=observed)
    return dict(report, status="matched")


_DYNAMIC_CALLS = {
    ("importlib", "import_module"),
    ("importlib.util", "spec_from_file_location"),
    ("importlib.util", "module_from_spec"),
    ("importlib.machinery", "SourceFileLoader"),
    ("importlib.machinery", "SourcelessFileLoader"),
    ("importlib.machinery", "ExtensionFileLoader"),
    ("runpy", "run_path"),
    ("runpy", "run_module"),
    ("builtins", "__import__"),
    ("builtins", "exec"),
    ("builtins", "eval"),
    ("builtins", "compile"),
}


def _collect_import_aliases(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    mod_aliases: dict[str, str] = {}
    func_aliases: dict[str, str] = {}
    watched_mods = {
        "importlib",
        "importlib.util",
        "importlib.machinery",
        "runpy",
        "builtins",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name
                if alias.name in watched_mods:
                    mod_aliases[name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name == "*" and (
                    node.module in watched_mods or node.module.startswith("importlib.")
                ):
                    raise ValueError(
                        "Candidate strategy must use static imports "
                        f"(disallowed 'from {node.module} import *') "
                        "so candidate_sha256 hashes all logic"
                    )
                qualified = f"{node.module}.{alias.name}"
                if qualified in watched_mods:
                    mod_aliases[alias.asname or alias.name] = qualified
                if (node.module, alias.name) in _DYNAMIC_CALLS:
                    func_aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return mod_aliases, func_aliases


def _dynamic_import_name(
    node: ast.Call, mod_aliases: dict[str, str], func_aliases: dict[str, str]
) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        if func.id in {"__import__", "exec", "eval", "compile"}:
            return func.id
        if func.id in func_aliases:
            return func_aliases[func.id]
    if isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name):
            mod = mod_aliases.get(func.value.id, func.value.id)
            pair = (mod, func.attr)
            if pair in _DYNAMIC_CALLS:
                return f"{pair[0]}.{pair[1]}"
        elif isinstance(func.value, ast.Attribute) and isinstance(func.value.value, ast.Name):
            root_mod = mod_aliases.get(func.value.value.id, func.value.value.id)
            pair = (f"{root_mod}.{func.value.attr}", func.attr)
            if pair in _DYNAMIC_CALLS:
                return f"{pair[0]}.{pair[1]}"
    return None


def load_candidate(candidate: Path, root: Path) -> tuple[str, nt.Strategy]:
    """Require a self-contained module exposing an nt.Strategy so candidate_sha256 is complete."""
    source_bytes = candidate.read_bytes()
    revision = hashlib.sha256(source_bytes).hexdigest()
    tree = ast.parse(source_bytes, filename=str(candidate))
    pkg_root = Path(nt.__file__).resolve().parents[1]
    sys_paths = sysconfig.get_paths()
    excluded_roots = {
        Path(sys_paths[k]).resolve()
        for k in ("stdlib", "platstdlib", "purelib", "platlib")
        if sys_paths.get(k)
    }
    anchors = {candidate.resolve().parent, root.resolve(), Path.cwd().resolve()}
    local_dirs = set(anchors)
    for entry in sys.path:
        if not entry:
            continue
        try:
            resolved = Path(entry).resolve()
        except OSError:
            continue
        if (
            not resolved.is_dir()
            or resolved.suffix.lower() in {".zip", ".egg"}
            or resolved == pkg_root
            or "site-packages" in resolved.parts
            or "dist-packages" in resolved.parts
            or any(resolved == ex or resolved.is_relative_to(ex) for ex in excluded_roots)
        ):
            continue
        local_dirs.add(resolved)
    mod_aliases, func_aliases = _collect_import_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            raise ValueError("Candidate strategy must be self-contained without relative imports")
        if isinstance(node, ast.Call):
            dyn = _dynamic_import_name(node, mod_aliases, func_aliases)
            if dyn is not None:
                raise ValueError(
                    f"Candidate strategy must use static imports (disallowed {dyn}) "
                    "so candidate_sha256 hashes all logic"
                )
        names = (
            [alias.name.split(".")[0] for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module.split(".")[0]]
            if isinstance(node, ast.ImportFrom) and node.module
            else []
        )
        for top in names:
            if top in sys.builtin_module_names:
                continue
            if any((d / f"{top}.py").exists() or (d / top).is_dir() for d in local_dirs):
                raise ValueError(
                    f"Inline local module {top!r} so candidate_sha256 hashes all logic"
                )
    strategy = runpy.run_path(str(candidate)).get("strategy")
    if digest(candidate) != revision:
        raise ValueError("Candidate changed while loading")
    if not isinstance(strategy, nt.Strategy):
        raise TypeError("Candidate module must expose a concrete nt.Strategy as 'strategy'")
    return revision, strategy


class _PreparedInputs(NamedTuple):
    config: dict[str, Any]
    revision: str
    strategy: nt.Strategy
    traded: list[str]
    references: list[str]
    timeframe: str
    fields: list[str]
    source_sha: str
    histories: dict[str, pl.DataFrame]
    warmup_bars: int
    scored_bars: int
    venue_spec: Any
    dataset: Any
    scored: Any
    coverage: dict[str, int]
    funding_counts: dict[str, int]
    missing_funding_symbols: tuple[str, ...]


def bindings(config: dict) -> tuple[list[str], list[str]]:
    if ("symbol" in config) == ("symbols" in config):
        raise ValueError("Declare either symbol or symbols")
    traded = config.get("symbols", [config.get("symbol")])
    references = config.get("reference_symbols", [])
    if not isinstance(traded, list) or not traded or not isinstance(references, list):
        raise ValueError("Expected a nonempty traded pool and a reference_symbols list")
    names = traded + references
    if any(not isinstance(n, str) or not n.strip() or n.strip() != n for n in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("Traded and reference symbols must be distinct nonempty strings")
    return traded, references


def split_snapshot(bars: pl.DataFrame, names: list[str], label: str) -> dict[str, pl.DataFrame]:
    if len(names) == 1:
        return {names[0]: bars}
    col = next((c for c in bars.columns if c.lower() == "symbol"), None)
    if col is None or bars[col].null_count() or set(bars[col].unique()) != set(names):
        raise ValueError(f"Expected symbol column matching traded and reference pool in {label}")
    return {key[0]: frame for key, frame in bars.partition_by(col, as_dict=True).items()}


def _history(
    bars: pl.DataFrame,
    symbol: str,
    development: dict[str, pl.DataFrame] | None,
    start_ns: int,
    holdout_start: int,
    min_ho: int,
    plan: Any,
) -> tuple[pl.DataFrame, np.ndarray]:
    lower = {col.lower(): col for col in bars.columns}
    if len(lower) != bars.width:
        raise ValueError("Ambiguous column names")
    if "timestamp" not in lower:
        raise ValueError("Missing timestamp column")
    for col in ("open", "high", "low", "close", "volume"):
        if col not in lower:
            raise nt.CompilationError(f"Missing OHLCV column {col!r}")
        dtype = bars.schema[lower[col]]
        if not dtype.is_numeric():
            raise nt.CompilationError(f"Expected numeric OHLCV column {col!r}, got {dtype}")
    data_label = "holdout" if development is not None else "development"
    for col in bars.columns:
        if col.lower() == "ts_event":
            raise ValueError("Use timestamp as the sole event clock")
        if col.lower() == "symbol" and (bars[col].null_count() or not (bars[col] == symbol).all()):
            raise ValueError(f"Unexpected symbol in {data_label} data")
    times = bars[lower["timestamp"]]
    if getattr(times.dtype, "time_zone", None) != "UTC":
        raise ValueError("Expected UTC datetimes")
    if (
        not len(times)
        or times.null_count()
        or not times.is_sorted()
        or times.n_unique() != len(times)
    ):
        raise ValueError("Expected strictly increasing timestamps")
    # Split on availability, including delayed ts_init, just as the runner does.
    available = _extract_timestamps_ns(bars)
    if development is None and available.max() >= holdout_start:
        raise ValueError("Development snapshot overlaps holdout")
    if start_ns not in available:
        if development is not None:
            raise ValueError("holdout_start must match an available holdout bar")
        raise ValueError("score_start must match an available development bar")
    history = bars.filter(available < start_ns)
    scored_bars = bars.height - history.height
    if development is not None:
        if scored_bars < min_ho:
            raise ValueError(f"Holdout requires at least {min_ho} scored bars (got {scored_bars})")
        dev_bars = development[symbol]
        dev_avail = _extract_timestamps_ns(dev_bars)
        if dev_avail.max() >= holdout_start:
            raise ValueError("Development snapshot overlaps holdout")
        if len(np.unique(dev_avail)) != len(dev_avail):
            raise ValueError("Development snapshot contains duplicate timestamps")
        if int(available.max()) <= int(dev_avail.max()):
            raise ValueError("Holdout snapshot must extend beyond development snapshot")
        dev_lower = {c.lower(): c for c in dev_bars.columns}
        # Publication delays must never turn development events into new observations.
        events = _extract_col_timestamps_ns(times, lower["timestamp"])
        dev_events = _extract_col_timestamps_ns(
            dev_bars[dev_lower["timestamp"]], dev_lower["timestamp"]
        )
        if events[available >= start_ns].min() <= dev_events.max():
            raise ValueError("Scored holdout event times overlap development")
        dev_min, dev_max = int(dev_avail.min()), int(dev_avail.max())
        hist_avail = available[available < start_ns]
        overlap_mask = (hist_avail >= dev_min) & (hist_avail <= dev_max)
        hist_events = events[available < start_ns]
        event_overlap = (hist_events >= dev_events.min()) & (hist_events <= dev_events.max())
        if not np.array_equal(event_overlap, overlap_mask):
            raise ValueError("Holdout warmup prefix event times do not match development snapshot")
        # A prefix entirely before development cannot substitute for its known tail.
        if np.any(hist_avail < dev_min) and not np.isin(dev_avail, hist_avail).all():
            raise ValueError("Holdout warmup prefix does not match development snapshot")
        if overlap_mask.any():
            ov_hist = history.filter(pl.Series(overlap_mask))
            ov_ts = hist_avail[overlap_mask]
            dev_span_ts = dev_avail[(dev_avail >= int(ov_ts.min())) & (dev_avail <= dev_max)]
            if not np.array_equal(np.sort(ov_ts), np.sort(dev_span_ts)):
                raise ValueError("Holdout warmup prefix does not match development snapshot")
            dev_map = {int(t): i for i, t in enumerate(dev_avail)}
            dev_idx = np.array([dev_map[int(t)] for t in ov_ts], dtype=np.int64)
            if not np.array_equal(hist_events[overlap_mask], dev_events[dev_idx]):
                raise ValueError(
                    "Holdout warmup prefix event times do not match development snapshot"
                )
            for col in ("open", "high", "low", "close", "volume"):
                h_vals = ov_hist[lower[col]].cast(pl.Float64).to_numpy()
                d_vals = dev_bars[dev_lower[col]].cast(pl.Float64).to_numpy()[dev_idx]
                if not np.array_equal(h_vals, d_vals, equal_nan=True):
                    raise ValueError("Holdout warmup prefix does not match development snapshot")
            aux_cols = sorted(
                {"funding", "funding_settlement", "mark_px", "spread", *plan.required_streams}
            )
            for col in aux_cols:
                in_h = col in ov_hist.columns
                in_d = col in dev_bars.columns
                if not in_h and not in_d:
                    continue
                if in_h != in_d:
                    raise ValueError(
                        f"Holdout warmup prefix stream {col!r} does not match development snapshot"
                    )
                if ov_hist[col].dtype.is_numeric() and dev_bars[col].dtype.is_numeric():
                    h_vals = ov_hist[col].cast(pl.Float64).to_numpy()
                    d_vals = dev_bars[col].cast(pl.Float64).to_numpy()[dev_idx]
                    if not np.array_equal(h_vals, d_vals, equal_nan=True):
                        raise ValueError(
                            f"Holdout warmup prefix stream {col!r} does not match "
                            "development snapshot"
                        )
                elif not ov_hist[col].equals(dev_bars[col].gather(dev_idx)):
                    raise ValueError(
                        f"Holdout warmup prefix stream {col!r} does not match development snapshot"
                    )
    return history, available


def path_quality(equity: pl.DataFrame, capital: float) -> dict:
    """UTC close-to-close P&L. Use the last available close at each calendar cutoff."""
    ts = equity["ts_event"].cast(pl.Datetime("ns"))
    marks = equity["equity"].to_numpy()
    dates = ts.dt.date()
    last = np.r_[np.flatnonzero(np.diff(dates.to_numpy())), len(marks) - 1]
    daily = marks[last]
    changes = np.diff(daily, prepend=capital)
    profit = float(daily[-1] - capital)
    quality = {
        "best_10_days_profit_share": float(np.sort(changes)[-10:].sum() / profit)
        if profit > 0
        else None,
        "positive_day_fraction": float(np.mean(changes > 0)),
    }
    days = dates.gather(last)
    for months in (3, 6, 12):
        cutoff = days.dt.offset_by(f"-{months}mo")
        prior = np.searchsorted(days.to_numpy(), cutoff.to_numpy(), side="right") - 1
        valid = (prior >= 0) & (daily[prior] > 0)
        rolling = daily[valid] / daily[prior[valid]] - 1
        if months == 12:
            quality["positive_12m_frequency"] = (
                float(np.mean(rolling > 0)) if rolling.size else None
            )
        else:
            quality[f"worst_{months}m_return"] = float(rolling.min()) if rolling.size else None
            if months == 6:
                quality["worst_6m_loss"] = max(0.0, -float(rolling.min())) if rolling.size else None
    # Measure trough-to-recovery separately from peak-to-recovery, including initial capital.
    underwater = marks < np.maximum.accumulate(np.r_[capital, marks])[1:]
    changes_at = np.flatnonzero(np.diff(np.r_[False, underwater, False]))
    recoveries = [
        int(end - start - np.argmin(marks[start:end]))
        for start, end in changes_at.reshape(-1, 2)
        if end < len(marks)
    ]
    quality["longest_recovery_bars"] = max(recoveries, default=None)
    quality["unrecovered_bars"] = int(len(marks) - changes_at[-2]) if underwater[-1] else 0
    return quality


def is_finite_number(value: object) -> TypeIs[int | float | np.integer | np.floating]:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float | np.integer | np.floating)
        and math.isfinite(float(value))
    )


def finite_or_none(value: object) -> float | int | None:
    if not is_finite_number(value):
        return None
    if isinstance(value, int | np.integer):
        return int(value)
    return float(value)


def require_finite(
    value: object,
    message: str,
    *,
    ge: float | None = None,
    gt: float | None = None,
    lt: float | None = None,
) -> float:
    if not is_finite_number(value):
        raise ValueError(message)
    num = float(value)
    if (
        (ge is not None and num < ge)
        or (gt is not None and num <= gt)
        or (lt is not None and num >= lt)
    ):
        raise ValueError(message)
    return num


def require_int(value: object, message: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(message)
    return value


def require_trade_count(value: object) -> int:
    if not is_finite_number(value):
        raise ValueError("Undefined trade_count")
    num = float(value)
    if num < 0 or not num.is_integer():
        raise ValueError("Undefined trade_count")
    return int(num)


class Scenario(NamedTuple):
    score_start: str
    cost_multiplier: float = 1.0
    execution: str | None = None


def scenarios(config: dict) -> list[Scenario]:
    """Additional development cells only. Cash earns zero in this evaluator."""
    spec = config.get("robustness", {})
    if not isinstance(spec, dict) or spec.keys() - {
        "start_dates",
        "cost_multipliers",
        "execution_models",
        "zero_cash_yield",
    }:
        raise ValueError("Unknown robustness settings")
    if spec.get("zero_cash_yield", True) is not True:
        raise ValueError("Only zero cash yield is supported")
    dates, costs = spec.get("start_dates", []), spec.get("cost_multipliers", [])
    if not isinstance(dates, list) or not isinstance(costs, list):
        raise TypeError("Expected lists of start_dates and cost_multipliers")
    models = spec.get("execution_models", [])
    if (
        not isinstance(models, list)
        or any(m not in ("no_touch", "partial") for m in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError("Invalid execution_models")
    start = config["score_start"]
    if any(
        not isinstance(d, str)
        or not boundary_ns(start) <= boundary_ns(d) < boundary_ns(config["holdout_start"])
        for d in dates
    ):
        raise ValueError("Stress starts must be within development")
    if any(not is_finite_number(c) or float(c) < 1 for c in costs):
        raise ValueError("Invalid cost multiplier")
    starts = {boundary_ns(d): d for d in [*dates, start]}
    cells: list[Scenario] = [
        Scenario(d, c)
        for _, d in sorted(starts.items())
        for c in sorted({1, *costs})
        if (d, c) != (start, 1)
    ]
    cells.extend(Scenario(start, 1, model) for model in models)
    return cells


def stress_config(config: dict, scenario: Scenario) -> dict:
    start, multiplier = scenario.score_start, scenario.cost_multiplier
    fees = config["fees"].copy()
    for key in ("maker", "taker", "stop_slip_offset"):
        if key in fees:
            # A larger rebate would make the stress more favorable.
            fees[key] = fees[key] * multiplier if fees[key] >= 0 else fees[key] / multiplier
    return dict(config, score_start=start, fees=fees)


def validate_availability(frame: pl.DataFrame, required: list[str]) -> None:
    # Each supplied clock is the latest information used to construct this row.
    clocks = {"published_ns", "revision_ns", "membership_known_ns", "action_known_ns"}
    if missing := set(required) - set(frame.columns):
        raise ValueError(f"Missing point-in-time clocks: {sorted(missing)}")
    present = clocks.intersection(frame.columns)
    if present:
        timestamps = _extract_timestamps_ns(frame)
        for name in present:
            values = frame[name]
            if values.dtype != pl.Int64 or values.null_count():
                raise ValueError(f"Expected complete Int64 nanoseconds for {name}")
            if np.any(values.to_numpy() > timestamps):
                raise ValueError(f"Future information in {name}")
    if {"published_ns", "revision_ns"} <= set(frame.columns) and (
        frame["revision_ns"] < frame["published_ns"]
    ).any():
        raise ValueError("Revision before publication")


def _prepare_inputs(
    candidate: Path,
    *,
    holdout: Path | None = None,
    expected_holdout_sha256: str | None = None,
    scenario: Scenario | None = None,
) -> _PreparedInputs:
    root = Path(__file__).parent
    config = json.loads((root / "manifest.json").read_text())
    if scenario is not None:
        if holdout is not None:
            raise ValueError("Scenarios are development only")
        config = stress_config(config, scenario)
    capital = config.get("capital")
    if (
        isinstance(capital, bool)
        or not isinstance(capital, int | float)
        or not math.isfinite(capital)
        or capital <= 0
    ):
        raise ValueError("capital must be positive and finite")
    if type(config.get("compare_baseline", True)) is not bool:
        raise ValueError("compare_baseline must be a JSON boolean")
    if type(config.get("settle_funding")) is not bool:
        raise ValueError("settle_funding must be a JSON boolean")
    empty_windows = config.get("no_funding_events", [])
    if not isinstance(empty_windows, list) or any(
        label not in ("development", "holdout") for label in empty_windows
    ):
        raise ValueError("no_funding_events must list development or holdout windows")
    min_ho = config.get("min_holdout_bars", 2)
    if type(min_ho) is not int or min_ho < 2:
        raise ValueError("Invalid min_holdout_bars in manifest.json")
    if "score_start" not in config:
        raise ValueError("Set a common score_start in manifest.json and rerun all candidates")
    score_start = boundary_ns(config["score_start"])
    holdout_start = boundary_ns(config["holdout_start"])
    if score_start >= holdout_start:
        raise ValueError("score_start must precede holdout_start")
    revision, strategy = load_candidate(candidate, root)
    if strategy.adapters:
        raise ValueError("Frozen evaluation forbids attached adapters")
    traded, references = bindings(config)
    names = traded + references
    timeframe = config["timeframe"]
    strategy, fields = instrument(strategy)
    if len(traded) > 1 and strategy.weights_spec is None:
        raise ValueError("Multi-symbol campaigns require Mode B weights")
    venue_spec = resolve_venue_spec(
        config.get("venue", "BINANCE_PERP"), fees=nt.Fees(**config["fees"])
    )
    instruments = {
        name: (
            f"{name}.TRADFI"
            if name in references
            else f"{name}{venue_spec.symbol_suffix}.{venue_spec.name}"
        )
        for name in names
    }
    plan = strategy.inspect(instruments=instruments, reference_only=references, timeframe=timeframe)
    if plan.min_resolution != "bar":
        raise ValueError("Frozen bars cannot score a strategy requiring tick data")
    if set(plan.traded_symbols) != set(traded) or not set(plan.reference_symbols) <= set(
        references
    ):
        raise ValueError(f"Review bindings and warnings before scoring: {plan}")
    source = holdout if holdout is not None else root / config["development"]
    with source.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if holdout is None and source_sha != config["sha256"]:
            raise ValueError("Development snapshot changed")
        if holdout is not None:
            if source_sha == config["sha256"]:
                raise ValueError("Holdout snapshot matches development snapshot")
            if expected_holdout_sha256 is not None and source_sha != expected_holdout_sha256:
                raise ValueError("Holdout snapshot changed since preflight")
        stream.seek(0)
        bars = pl.read_parquet(stream)
    frames = split_snapshot(bars, names, "snapshot")
    required_clocks = config.get("point_in_time", [])
    if not isinstance(required_clocks, list) or any(
        key not in ("published_ns", "revision_ns", "membership_known_ns", "action_known_ns")
        for key in required_clocks
    ):
        raise ValueError("Invalid point_in_time clocks")
    for frame in frames.values():
        validate_availability(frame, required_clocks)
    development = None
    if holdout is not None:
        dev_path = root / config["development"]
        if not dev_path.is_file():
            raise ValueError(f"Development snapshot not found: {dev_path}")
        with dev_path.open("rb") as dev_stream:
            if hashlib.file_digest(dev_stream, "sha256").hexdigest() != config["sha256"]:
                raise ValueError("Development snapshot changed")
            dev_stream.seek(0)
            dev_bars = pl.read_parquet(dev_stream)
        development = split_snapshot(dev_bars, names, "development")
    start_ns = holdout_start if holdout is not None else score_start
    data_label = "holdout" if holdout is not None else "development"
    required = _required_checkpoint_warmup_bars(plan, strategy, base_timeframe=timeframe)
    if not Money(float(capital), Currency.from_str(venue_spec.base_currency)).raw:
        raise ValueError("capital rounds to zero in venue currency")
    settlement = config["settle_funding"] and venue_spec.asset_class is AssetClass.CRYPTO_PERP
    histories = {}
    funding_counts = {}
    missing_funding_symbols: list[str] = []
    clocks = {}
    for name in names:
        frame = frames[name]
        history, available = _history(
            frame, name, development, start_ns, holdout_start, min_ho, plan
        )
        clocks[name] = np.sort(available)
        if not np.array_equal(clocks[name], clocks[traded[0]]):
            raise ValueError(f"Expected aligned availability clocks for {name}")
        if history.height < required:
            label = "holdout_start" if holdout is not None else "score_start"
            raise ValueError(f"Insufficient warmup before {label}: need {required} bars for {name}")
        histories[name] = history
        if name in references:
            continue
        _validate_snapshot_costs(frame, funding=settlement, spread=venue_spec.fees.include_spread)
        window = frame.filter(available >= start_ns)
        if venue_spec.fees.include_spread:
            _validate_scored_spread(window)
        if settlement:
            _snapshot_funding_coverage(history)
            no_events = data_label in empty_windows
            counts = _snapshot_funding_coverage(window, no_events=no_events)
            if not no_events and not counts["funding_settlement"]:
                if holdout is not None:
                    raise ValueError(
                        f"Need finite funding_settlement evidence on scored {data_label} bars "
                        f"for {name}"
                    )
                missing_funding_symbols.append(name)
            for key, value in counts.items():
                funding_counts[key] = funding_counts.get(key, 0) + value
    precision = config.get("price_precision", 8)
    precisions = precision if isinstance(precision, dict) else dict.fromkeys(names, precision)
    if set(precisions) != set(names):
        raise ValueError("price_precision must cover every traded and reference symbol")
    dataset = _prepare_dataset(
        frames,
        symbols=traded,
        referenced_symbols=frozenset(references),
        reference_symbols=frozenset(references),
        timeframe=timeframe,
        required_timeframes=plan.timeframes,
        venue_spec=venue_spec,
        price_precisions=precisions,
    )
    scored = _slice_prepared_dataset(dataset, ts_min=start_ns)
    size_precision = 0 if venue_spec.asset_class is AssetClass.EQUITY else 6
    coverage = {}
    for name in names:
        _validate_snapshot_prices(
            dataset.bars_by_symbol_tf[name][timeframe], price_precision=precisions[name]
        )
        for series in scored.bars_by_symbol_tf[name].values():
            if len(series):
                Price(float(series.high.max()), precisions[name])
                Quantity(float(series.volume.max()), 0 if name in references else size_precision)
    for stream_name in sorted(plan.required_streams):
        scopes = {
            slot.expr.symbol or slot.symbol_scope
            for slot in plan.slots
            if isinstance(slot.expr, StreamField) and slot.expr.name == stream_name
        }
        targets = {x for x in scopes if x is not None}
        if not scopes or None in scopes:
            targets.update(traded)
        for name in sorted(targets):
            aux = scored.bars_by_symbol_tf[name][timeframe].aux
            key = f"{name}:{stream_name}" if len(names) > 1 else stream_name
            coverage[key] = int(np.isfinite(aux[stream_name]).sum()) if stream_name in aux else 0
    missing = [key for key, count in coverage.items() if not count]
    if missing:
        raise ValueError(
            f"Required streams missing, nonnumeric or entirely nonfinite during scoring: {missing}"
        )
    warnings = plan.warnings_for_streams(plan.required_streams)
    if warnings:
        raise ValueError(f"Review warnings before scoring: {warnings}")
    warmup_bars = histories[traded[0]].height
    return _PreparedInputs(
        config=config,
        revision=revision,
        strategy=strategy,
        traded=traded,
        references=references,
        timeframe=timeframe,
        fields=fields,
        source_sha=source_sha,
        histories=histories,
        warmup_bars=warmup_bars,
        scored_bars=frames[traded[0]].height - warmup_bars,
        venue_spec=venue_spec,
        dataset=dataset,
        scored=scored,
        coverage=coverage,
        funding_counts=funding_counts,
        missing_funding_symbols=tuple(missing_funding_symbols),
    )


def preflight_holdout(candidate: Path, holdout: Path, *, policy: dict | None = None) -> str:
    """Validate holdout schema, warmup, length, and bindings before committing a one-time seal."""
    prepared = _prepare_inputs(candidate, holdout=holdout)
    scored_bars = prepared.scored_bars
    if policy is not None and scored_bars <= max(policy["block_bars"]):
        raise ValueError(
            f"Holdout requires more than {max(policy['block_bars'])} scored bars "
            f"(got {scored_bars})"
        )
    return prepared.source_sha


class FillRecorder:
    """Capture engine events in callback order, independently of position summaries."""

    def __init__(self, instruments: dict[str, str], traded: list[str]) -> None:
        self.aliases = {instruments[name]: name for name in traded}
        self.positions = dict.fromkeys(traded, "0")
        self.rows: list[tuple] = []

    def on_order_filled(self, event: Any, *, strategy: Any) -> None:
        fee = event.commission
        self.rows.append(
            (
                int(event.ts_event),
                self.aliases[str(event.instrument_id)],
                str(event.client_order_id),
                str(event.trade_id),
                event.order_side.name,
                str(event.last_qty),
                str(event.last_px),
                str(fee.as_decimal()) if fee is not None else "0",
                str(fee.currency if fee is not None else event.currency),
            )
        )

    def on_position_opened(self, event: Any, *, strategy: Any) -> None:
        self.positions[self.aliases[str(event.instrument_id)]] = str(event.signed_qty)

    on_position_changed = on_position_opened

    def on_position_closed(self, event: Any, *, strategy: Any) -> None:
        self.positions[self.aliases[str(event.instrument_id)]] = "0"

    def frame(self) -> pl.DataFrame:
        schema = {
            "ts_event": pl.Int64,
            **dict.fromkeys(
                (
                    "symbol",
                    "client_order_id",
                    "trade_id",
                    "side",
                    "qty",
                    "price",
                    "commission",
                    "currency",
                ),
                pl.String,
            ),
        }
        return pl.DataFrame(self.rows, schema=schema, orient="row")


def evaluate(
    candidate: Path,
    output: Path | None,
    *,
    holdout: Path | None = None,
    expected_holdout_sha256: str | None = None,
    quiet: bool = False,
    _scenario: Scenario | None = None,
) -> dict[str, object] | None:
    if output is None and holdout is not None:
        raise ValueError("Do not inspect a sealed holdout with check-only")
    (
        config,
        revision,
        strategy,
        traded,
        references,
        timeframe,
        fields,
        source_sha,
        histories,
        warmup_bars,
        scored_bars,
        venue_spec,
        dataset,
        scored,
        coverage,
        funding_counts,
        missing_funding_symbols,
    ) = _prepare_inputs(
        candidate,
        holdout=holdout,
        expected_holdout_sha256=expected_holdout_sha256,
        scenario=_scenario,
    )
    grid = scenarios(config) if holdout is None and _scenario is None else []
    missing_funding = holdout is None and bool(missing_funding_symbols)
    if output is None:
        summary: dict[str, object] = {
            "stress_runs": len(grid),
            "required_stream_finite_rows": coverage,
            "warmup_bars": warmup_bars,
            "scored_bars": scored_bars,
        }
        if funding_counts:
            summary["funding_finite_rows"] = funding_counts
        if missing_funding:
            joined = ", ".join(missing_funding_symbols)
            summary["warnings"] = [
                f"Need finite funding_settlement evidence on scored bars for {joined} "
                "before scoring"
            ]
            summary["blocked"] = True
        for cell in grid:
            check = evaluate(candidate, None, quiet=True, _scenario=cell)
            if check and check.get("blocked"):
                raise ValueError(f"Blocked stress preflight: {cell}")
        if not quiet:
            print(json.dumps(summary))
        return summary
    if missing_funding:
        joined = ", ".join(missing_funding_symbols)
        raise ValueError(f"Need finite funding_settlement evidence on scored bars for {joined}")
    for symbol, history in histories.items():
        lower = {c.lower(): c for c in history.columns}
        p_prec = dataset.price_precisions[symbol]
        # Session registers data-only references as synthetic equities.
        s_prec = 0 if symbol in references or venue_spec.asset_class is AssetClass.EQUITY else 6
        op = history[lower["open"]].to_numpy().astype(np.float64)
        cl = history[lower["close"]].to_numpy().astype(np.float64)
        hi = np.maximum(history[lower["high"]].to_numpy().astype(np.float64), np.maximum(op, cl))
        lo = np.minimum(history[lower["low"]].to_numpy().astype(np.float64), np.minimum(op, cl))
        vol = history[lower["volume"]].to_numpy().astype(np.float64)
        histories[symbol] = history.with_columns(
            pl.Series(lower["open"], _quantize_fixed_f64(op, p_prec)),
            pl.Series(lower["high"], _quantize_fixed_f64(hi, p_prec)),
            pl.Series(lower["low"], _quantize_fixed_f64(lo, p_prec)),
            pl.Series(lower["close"], _quantize_fixed_f64(cl, p_prec)),
            pl.Series(lower["volume"], _quantize_fixed_f64(vol, s_prec)),
        )
    compiled = strategy.compile(
        instruments=dataset.instrument_id_strs, timeframe=timeframe, reference_only=references
    )
    compiled.naughty_hydrate_warmup_frames(histories, base_timeframe=timeframe)
    recorder = None
    if strategy.weights_spec is not None:
        recorder = FillRecorder(dataset.instrument_id_strs, traded)
        compiled.naughty_set_observer(recorder)
    if _scenario is None:
        output.mkdir(parents=True, exist_ok=False)
    execution = _scenario.execution if _scenario is not None else None
    fill_model = None
    if execution == "no_touch":
        fill_model = DefaultFillModel(0.0, 0.0, 42)
    elif execution == "partial":
        fill_model = LimitOrderPartialFillModel(1.0, 0.0, 42)
    result = execute_nautilus_backtest(
        compiled,
        fill_model=fill_model,
        strategy_name=strategy.name,
        dataset=scored,
        capital=config["capital"],
        settle_funding=config["settle_funding"],
    )
    ledger = nt.validation.ReturnLedger.from_runs(result, code_version=revision)

    trades, equity, signals = result.trades(), result.equity_curve(), result.watched()
    returns = ledger.to_polars()
    replay = verify_signals(strategy, signals, trades, returns["ts_event"])
    diagnostics = result.diagnose()
    rets = returns["net_return"].to_numpy()
    if len(rets) == 0 or rets.max() == rets.min():
        diagnostics["sharpe"] = None
    if _scenario is not None:
        return {
            "score_start": _scenario.score_start,
            "cost_multiplier": _scenario.cost_multiplier,
            "execution": execution,
            "fill_model": type(fill_model).__name__ if fill_model is not None else None,
            "effective_fees": {
                k: getattr(venue_spec.fees, k) for k in ("maker", "taker", "stop_slip_offset")
            },
            "signal_check": replay,
            "scored_bars": scored_bars,
            "candidate_sha256": revision,
            "returns_sha256": fingerprint(returns, ["net_return"]),
            "diagnostics": {
                key: diagnostics[key]
                for key in ("cagr", "sharpe", "volatility", "max_drawdown", "trade_count")
            },
        }
    stresses = []
    for cell in grid:
        run = evaluate(candidate, output, _scenario=cell)
        if not run or run["candidate_sha256"] != revision:
            raise ValueError("Candidate changed during stress evaluation")
        stresses.append(run)
    ledger.save(output / "returns.parquet")
    trades.write_parquet(output / "trades.parquet")
    if len(traded) == 1:
        bars = scored.bars_by_symbol_tf[traded[0]][timeframe]
        if not np.array_equal(equity["ts_event"].to_numpy(), bars.ts_event):
            raise ValueError("Market and equity clocks differ")
        equity = equity.with_columns(
            pl.Series("market_close", bars.close), pl.Series("market_volume", bars.volume)
        )
    equity.write_parquet(output / "equity.parquet")
    signals.write_parquet(output / "signals.parquet")
    aligned = bool(fields) and signal_clock_matches(signals, returns["ts_event"], traded)
    simple = (
        strategy.weights_spec is None
        and strategy.scale_out_spec is None
        and strategy.runtime_cls is None
        and not strategy.long_limit_levels
    )
    terminal = (
        float(
            sum(
                (
                    Decimal(str(trade["qty"])) * {"BUY": 1, "SELL": -1}[trade["side"]]
                    for trade in trades.iter_rows(named=True)
                    if not trade["is_closed"]
                ),
                Decimal(0),
            )
        )
        if simple
        else None
    )
    artifacts = {name: digest(output / name) for name in SIDECARS}
    if recorder is not None:
        recorder.frame().write_parquet(output / "fills.parquet")
        artifacts["fills.parquet"] = digest(output / "fills.parquet")
    evidence = {
        "artifacts": artifacts,
        "terminal_positions": recorder.positions if recorder is not None else None,
        "fill_count": len(recorder.rows) if recorder is not None else None,
        "price_precision": dataset.price_precisions[traded[0]],
        "price_precisions": dataset.price_precisions,
        "signal_fields": fields,
        "funding_finite_rows": funding_counts,
        "required_stream_finite_rows": coverage,
        "signal_check": replay,
        "signals_sha256": fingerprint(signals, fields) if aligned else None,
        "returns_sha256": fingerprint(returns, ["net_return"]),
        "terminal_qty": terminal,
        "open_trades": trades.filter(~pl.col("is_closed")).height,
        "candidate_sha256": revision,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "naughty": nt.__version__,
        "manifest": config,
        "warmup_bars": warmup_bars,
        "scored_bars": scored_bars,
        "diagnostics": diagnostics,
        "quality": path_quality(equity, config["capital"]),
        "scenarios": stresses,
    }
    if holdout is not None:
        evidence["holdout_sha256"] = source_sha
    # Preserve undefined metrics as named strings so evidence remains valid JSON.
    evidence = json.loads(json.dumps(evidence), parse_constant=str)
    evidence["metadata_sha256"] = metadata_digest(evidence)
    # Publish the completion marker only after all evidence files are closed.
    marker = output / "result.json.tmp"
    marker.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    marker.replace(output / "result.json")
    return None


def main(*, candidate: Path | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if candidate is None:
        parser.add_argument("candidate", type=Path)
    else:
        parser.set_defaults(candidate=candidate)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without scoring")
    parser.add_argument(
        "--holdout",
        type=Path,
        help="One-time sealed holdout Parquet scored from holdout_start with prior warmup",
    )
    args = parser.parse_args()
    if args.check_only and args.holdout is not None:
        parser.error("--check-only cannot inspect a sealed holdout")
    if args.check_only != (args.output is None):
        parser.error("Provide an output directory or --check-only")
    report = evaluate(args.candidate, args.output, holdout=args.holdout)
    if report and report.get("blocked"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
