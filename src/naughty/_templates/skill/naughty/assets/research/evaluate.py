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


def boundary_ns(value: str) -> int:
    boundary = datetime.fromisoformat(value)
    if boundary.tzinfo is None:
        raise ValueError("Use timezone-aware scoring and holdout boundaries")
    return _parse_time_bound_ns(value, bound="start")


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
    evidence = {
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
    (output / "result.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.candidate, args.output)
