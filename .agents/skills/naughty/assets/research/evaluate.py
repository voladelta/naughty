"""Single-symbol development evaluator. Run only trusted strategy modules."""

import argparse
import hashlib
import json
import runpy
from datetime import datetime
from pathlib import Path

import polars as pl

import naughty as nt
from naughty.live.parity import _required_checkpoint_warmup_bars, _slice_prepared_dataset
from naughty.runner.data import _extract_timestamps_ns, _parse_time_bound_ns, _prepare_dataset
from naughty.runner.session import execute_nautilus_backtest
from naughty.runner.venues import resolve_venue_spec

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
        digest.update(frame[field].to_numpy().astype("<f8").tobytes())
    return digest.hexdigest()


def evaluate(candidate: Path, output: Path) -> None:
    root = Path(__file__).parent
    config = json.loads((root / "manifest.json").read_text())
    if "score_start" not in config:
        raise ValueError("Set a common score_start in manifest.json and rerun all candidates")
    score_start = boundary_ns(config["score_start"])
    holdout_start = boundary_ns(config["holdout_start"])
    if score_start >= holdout_start:
        raise ValueError("score_start must precede holdout_start")
    revision = hashlib.sha256(candidate.read_bytes()).hexdigest()
    strategy = runpy.run_path(str(candidate))["strategy"]
    if strategy.adapters:
        raise ValueError("Frozen evaluation forbids attached adapters")
    symbol, timeframe = config["symbol"], config["timeframe"]
    strategy, fields = instrument(strategy)
    plan = strategy.inspect(symbol=symbol, timeframe=timeframe)
    if plan.min_resolution != "bar":
        raise ValueError("Frozen bars cannot score a strategy requiring tick data")
    if plan.traded_symbols != (symbol,) or plan.reference_symbols or plan.warnings:
        raise ValueError(f"Review bindings and warnings before scoring: {plan}")
    source = root / config["development"]
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != config["sha256"]:
            raise ValueError("Development snapshot changed")
        stream.seek(0)
        bars = pl.read_parquet(stream)
    if len({col.lower() for col in bars.columns}) != bars.width:
        raise ValueError("Ambiguous column names")
    for col in bars.columns:
        if col.lower() == "ts_event":
            raise ValueError("Use timestamp as the sole event clock")
        if col.lower() == "symbol" and (bars[col].null_count() or not (bars[col] == symbol).all()):
            raise ValueError("Unexpected symbol in development data")
    times = bars["timestamp"]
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
    if available.max() >= holdout_start:
        raise ValueError("Development snapshot overlaps holdout")
    if score_start not in available:
        raise ValueError("score_start must match an available development bar")
    history = bars.filter(available < score_start)
    required = _required_checkpoint_warmup_bars(plan, strategy, base_timeframe=timeframe)
    if history.height < required:
        raise ValueError(f"Insufficient warmup before score_start: need {required} bars")

    # Preserve higher-timeframe rollups across the split. Hydrate only the tape,
    # then start the engine flat with fresh capital on the first scored bar.
    dataset = _prepare_dataset(
        bars,
        symbol=symbol,
        timeframe=timeframe,
        required_timeframes=plan.timeframes,
        venue_spec=resolve_venue_spec("BINANCE_PERP", fees=nt.Fees(**config["fees"])),
    )
    compiled = strategy.compile(instruments=dataset.instrument_id_strs, timeframe=timeframe)
    compiled.naughty_hydrate_warmup_frames({symbol: history}, base_timeframe=timeframe)
    output.mkdir(parents=True, exist_ok=False)
    result = execute_nautilus_backtest(
        compiled,
        strategy_name=strategy.name,
        dataset=_slice_prepared_dataset(dataset, ts_min=score_start),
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
    # Preserve undefined metrics as named strings so evidence remains valid JSON.
    evidence = json.loads(json.dumps(evidence), parse_constant=str)
    evidence["metadata_sha256"] = metadata_digest(evidence)
    # Publish the completion marker only after all evidence files are closed.
    marker = output / "result.json.tmp"
    marker.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    marker.replace(output / "result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.candidate, args.output)
