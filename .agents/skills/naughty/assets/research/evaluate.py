"""Single-symbol development evaluator. Run only trusted strategy modules."""

import argparse
import ast
import hashlib
import json
import runpy
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl

import naughty as nt
from naughty.live.parity import _required_checkpoint_warmup_bars, _slice_prepared_dataset
from naughty.runner.data import (
    _extract_timestamps_ns,
    _parse_time_bound_ns,
    _prepare_dataset,
    _quantize_fixed_f64,
)
from naughty.runner.session import execute_nautilus_backtest
from naughty.runner.venues import AssetClass, resolve_venue_spec

SIDECARS = ("signals.parquet", "trades.parquet", "equity.parquet", "returns.parquet")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata_digest(meta: dict) -> str:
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
    digest.update(frame["ts_event"].to_numpy().astype("<i8").tobytes())
    for field in fields:
        values = frame[field].to_numpy().astype("<f8", copy=True)
        values[values == 0.0] = 0.0
        values[np.isnan(values)] = np.nan
        digest.update(values.tobytes())
    return digest.hexdigest()


def verify_signals(
    strategy: nt.Strategy, signals: pl.DataFrame, trades: pl.DataFrame, clock: pl.Series
) -> dict:
    """Replay simple Mode A decisions independently of the engine's position state."""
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


def load_candidate(candidate: Path, root: Path) -> tuple[str, nt.Strategy]:
    """Require a self-contained module exposing an nt.Strategy so candidate_sha256 is complete."""
    source_bytes = candidate.read_bytes()
    revision = hashlib.sha256(source_bytes).hexdigest()
    tree = ast.parse(source_bytes, filename=str(candidate))
    local_dirs = {candidate.resolve().parent, root.resolve()}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            raise ValueError("Candidate strategy must be self-contained without relative imports")
        names = (
            [alias.name.split(".")[0] for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module.split(".")[0]]
            if isinstance(node, ast.ImportFrom) and node.module
            else []
        )
        for top in names:
            if any(
                (d / f"{top}.py").exists() or (d / top / "__init__.py").exists() for d in local_dirs
            ):
                raise ValueError(
                    f"Inline local module {top!r} so candidate_sha256 hashes all logic"
                )
    strategy = runpy.run_path(str(candidate)).get("strategy")
    if not isinstance(strategy, nt.Strategy):
        raise TypeError("Candidate module must expose a concrete nt.Strategy as 'strategy'")
    return revision, strategy


class _PreparedInputs(NamedTuple):
    config: dict[str, Any]
    revision: str
    strategy: nt.Strategy
    symbol: str
    timeframe: str
    fields: list[str]
    source_sha: str
    bars: pl.DataFrame
    lower: dict[str, str]
    history: pl.DataFrame
    venue_spec: Any
    dataset: Any
    scored: Any
    coverage: dict[str, int]


def _prepare_inputs(candidate: Path, *, holdout: Path | None = None) -> _PreparedInputs:
    root = Path(__file__).parent
    config = json.loads((root / "manifest.json").read_text())
    if "score_start" not in config:
        raise ValueError("Set a common score_start in manifest.json and rerun all candidates")
    score_start = boundary_ns(config["score_start"])
    holdout_start = boundary_ns(config["holdout_start"])
    if score_start >= holdout_start:
        raise ValueError("score_start must precede holdout_start")
    revision, strategy = load_candidate(candidate, root)
    if strategy.adapters:
        raise ValueError("Frozen evaluation forbids attached adapters")
    symbol, timeframe = config["symbol"], config["timeframe"]
    strategy, fields = instrument(strategy)
    plan = strategy.inspect(symbol=symbol, timeframe=timeframe)
    if plan.min_resolution != "bar":
        raise ValueError("Frozen bars cannot score a strategy requiring tick data")
    if plan.traded_symbols != (symbol,) or plan.reference_symbols:
        raise ValueError(f"Review bindings and warnings before scoring: {plan}")
    source = holdout if holdout is not None else root / config["development"]
    with source.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if holdout is None and source_sha != config["sha256"]:
            raise ValueError("Development snapshot changed")
        if holdout is not None and source_sha == config["sha256"]:
            raise ValueError("Holdout snapshot matches development snapshot")
        stream.seek(0)
        bars = pl.read_parquet(stream)
    lower = {col.lower(): col for col in bars.columns}
    if len(lower) != bars.width:
        raise ValueError("Ambiguous column names")
    if "timestamp" not in lower:
        raise ValueError("Missing timestamp column")
    data_label = "holdout" if holdout is not None else "development"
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
    start_ns = holdout_start if holdout is not None else score_start
    if holdout is None and available.max() >= holdout_start:
        raise ValueError("Development snapshot overlaps holdout")
    if start_ns not in available:
        if holdout is not None:
            raise ValueError("holdout_start must match an available holdout bar")
        raise ValueError("score_start must match an available development bar")
    history = bars.filter(available < start_ns)
    required = _required_checkpoint_warmup_bars(plan, strategy, base_timeframe=timeframe)
    if history.height < required:
        label = "holdout_start" if holdout is not None else "score_start"
        raise ValueError(f"Insufficient warmup before {label}: need {required} bars")

    # Preserve higher-timeframe rollups across the split. Hydrate only the tape,
    # then start the engine flat with fresh capital on the first scored bar.
    venue = config.get("venue", "BINANCE_PERP")
    venue_spec = resolve_venue_spec(venue, fees=nt.Fees(**config["fees"]))
    dataset = _prepare_dataset(
        bars,
        symbol=symbol,
        timeframe=timeframe,
        required_timeframes=plan.timeframes,
        venue_spec=venue_spec,
    )
    scored = _slice_prepared_dataset(dataset, ts_min=start_ns)
    aux = scored.bars_by_symbol_tf[symbol][timeframe].aux
    coverage = {
        name: int(pl.Series(aux[name]).is_finite().sum()) if name in aux else 0
        for name in sorted(plan.required_streams)
    }
    missing = [name for name, count in coverage.items() if not count]
    if missing:
        raise ValueError(
            f"Required streams missing, nonnumeric or entirely nonfinite during scoring: {missing}"
        )
    warnings = plan.warnings_for_streams(frozenset(coverage))
    if warnings:
        raise ValueError(f"Review warnings before scoring: {warnings}")
    return _PreparedInputs(
        config=config,
        revision=revision,
        strategy=strategy,
        symbol=symbol,
        timeframe=timeframe,
        fields=fields,
        source_sha=source_sha,
        bars=bars,
        lower=lower,
        history=history,
        venue_spec=venue_spec,
        dataset=dataset,
        scored=scored,
        coverage=coverage,
    )


def preflight_holdout(candidate: Path, holdout: Path) -> None:
    """Validate holdout schema, warmup, and bindings before committing a one-time seal."""
    _prepare_inputs(candidate, holdout=holdout)


def evaluate(
    candidate: Path, output: Path | None, *, holdout: Path | None = None, quiet: bool = False
) -> dict[str, object] | None:
    if output is None and holdout is not None:
        raise ValueError("Do not inspect a sealed holdout with check-only")
    (
        config,
        revision,
        strategy,
        symbol,
        timeframe,
        fields,
        source_sha,
        bars,
        lower,
        history,
        venue_spec,
        dataset,
        scored,
        coverage,
    ) = _prepare_inputs(candidate, holdout=holdout)
    if output is None:
        check_warnings: list[str] = []
        if (
            config["settle_funding"]
            and venue_spec.asset_class is AssetClass.CRYPTO_PERP
            and "funding" in lower
            and "funding_settlement" not in lower
        ):
            check_warnings.append(
                "funding column present without sparse funding_settlement; "
                "reconcile_equity.py --bars requires funding_settlement"
            )
        summary: dict[str, object] = {
            "required_stream_finite_rows": coverage,
            "warmup_bars": history.height,
            "scored_bars": bars.height - history.height,
        }
        if check_warnings:
            summary["warnings"] = check_warnings
        if not quiet:
            print(json.dumps(summary))
        return summary
    if history.height:
        p_prec = dataset.price_precisions[symbol]
        s_prec = 0 if venue_spec.asset_class is AssetClass.EQUITY else 6
        history = history.with_columns(
            *(
                pl.Series(
                    lower[k],
                    _quantize_fixed_f64(
                        history[lower[k]].to_numpy().astype(np.float64),
                        s_prec if k == "volume" else p_prec,
                    ),
                )
                for k in ("open", "high", "low", "close", "volume")
            )
        )
    compiled = strategy.compile(instruments=dataset.instrument_id_strs, timeframe=timeframe)
    compiled.naughty_hydrate_warmup_frames({symbol: history}, base_timeframe=timeframe)
    output.mkdir(parents=True, exist_ok=False)
    result = execute_nautilus_backtest(
        compiled,
        strategy_name=strategy.name,
        dataset=scored,
        capital=config["capital"],
        settle_funding=config["settle_funding"],
    )
    ledger = nt.validation.ReturnLedger.from_runs(result, code_version=revision)
    ledger.save(output / "returns.parquet")
    trades, equity, signals = result.trades(), result.equity_curve(), result.watched()
    trades.write_parquet(output / "trades.parquet")
    equity.write_parquet(output / "equity.parquet")
    signals.write_parquet(output / "signals.parquet")
    returns = ledger.to_polars()
    aligned = fields and signals["ts_event"].equals(returns["ts_event"])
    simple = (
        strategy.weights_spec is None
        and strategy.scale_out_spec is None
        and strategy.runtime_cls is None
        and not strategy.long_limit_levels
    )
    terminal = (
        sum(
            trade["qty"] * {"BUY": 1, "SELL": -1}[trade["side"]]
            for trade in trades.iter_rows(named=True)
            if not trade["is_closed"]
        )
        if simple
        else None
    )
    evidence = {
        "artifacts": {name: digest(output / name) for name in SIDECARS},
        "price_precision": dataset.price_precisions[symbol],
        "signal_fields": fields,
        "required_stream_finite_rows": coverage,
        "signal_check": verify_signals(strategy, signals, trades, returns["ts_event"]),
        "signals_sha256": fingerprint(signals, fields) if aligned else None,
        "returns_sha256": fingerprint(returns, ["net_return"]),
        "terminal_qty": terminal,
        "open_trades": trades.filter(~pl.col("is_closed")).height,
        "candidate_sha256": revision,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "naughty": nt.__version__,
        "manifest": config,
        "warmup_bars": history.height,
        "scored_bars": bars.height - history.height,
        "diagnostics": result.diagnose(),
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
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
    evaluate(args.candidate, args.output, holdout=args.holdout)
