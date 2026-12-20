"""Compare two frozen development trials using a prespecified paired Sharpe test."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from evaluate import (
    SIDECARS,
    bindings,
    boundary_ns,
    digest,
    fingerprint,
    metadata_digest,
    signal_clock_matches,
)

import naughty as nt

MIN_TAIL_SAMPLES = 50


def validate(policy: dict) -> None:
    blocks = policy["block_bars"]
    starts = policy["fold_starts"]
    if not isinstance(starts, list) or not all(isinstance(s, str) for s in starts):
        raise ValueError("Invalid fold_starts")
    folds = len(starts) + 1 if starts else 4
    for key in ("budget", "prior_trials_including_baseline", "min_fold_wins", "draws", "seed"):
        if type(policy[key]) is not int or policy[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    if not blocks or any(type(b) is not int or b < 1 for b in blocks):
        raise ValueError("Choose positive block lengths")
    if not 0 < policy["alpha"] < 1 or policy["min_fold_wins"] > folds:
        raise ValueError("Invalid alpha or fold requirement")
    gain = policy["min_sharpe_gain"]
    if (
        isinstance(gain, bool)
        or not isinstance(gain, int | float)
        or not math.isfinite(gain)
        or gain < 0
    ):
        raise ValueError("Invalid Sharpe margin")
    min_sr = policy.get("min_sharpe", 0.0)
    if min_sr is not None and (
        isinstance(min_sr, bool) or not isinstance(min_sr, int | float) or not math.isfinite(min_sr)
    ):
        raise ValueError("Invalid minimum Sharpe")
    min_trades = policy.get("min_trades", 0)
    if type(min_trades) is not int or min_trades < 0:
        raise ValueError("Invalid minimum trade count")
    dd_slack = policy.get("max_drawdown_increase", 0.0)
    if (
        isinstance(dd_slack, bool)
        or not isinstance(dd_slack, int | float)
        or not math.isfinite(dd_slack)
        or dd_slack < 0
    ):
        raise ValueError("Invalid drawdown tolerance")
    if policy["draws"] * tail(policy) < MIN_TAIL_SAMPLES:
        raise ValueError(
            f"Increase draws for at least {MIN_TAIL_SAMPLES} expected samples in the corrected tail"
        )


def tail(policy: dict) -> float:
    return policy["alpha"] / (policy["prior_trials_including_baseline"] + policy["budget"])


def load_trial(path: Path) -> tuple[dict, pl.DataFrame]:
    meta = json.loads((path / "result.json").read_text())
    if not isinstance(meta, dict) or "metadata_sha256" not in meta:
        raise ValueError(f"Missing result checksum in {path}. Use matching evaluator scripts.")
    expected = meta.pop("metadata_sha256")
    if expected != metadata_digest(meta):
        raise ValueError(f"Invalid result metadata in {path}")
    files = (*SIDECARS, "fills.parquet") if meta.get("terminal_positions") is not None else SIDECARS
    if meta.get("artifacts") != {name: digest(path / name) for name in files}:
        raise ValueError(f"Invalid evidence files in {path}")
    frame = pl.read_parquet(path / "returns.parquet")
    ts = frame["ts_event"]
    if (
        len(ts) != meta["scored_bars"]
        or ts.null_count()
        or not ts.is_sorted()
        or ts.n_unique() != len(ts)
        or frame["net_return"].null_count()
        or not frame["net_return"].is_finite().all()
        or frame["code_version"].unique().to_list() != [meta["candidate_sha256"]]
        or fingerprint(frame, ["net_return"]) != meta["returns_sha256"]
    ):
        raise ValueError(f"Invalid return evidence in {path}")
    if meta["signals_sha256"]:
        signals = pl.read_parquet(path / "signals.parquet")
        if (
            not signal_clock_matches(signals, ts, bindings(meta["manifest"])[0])
            or fingerprint(signals, meta["signal_fields"]) != meta["signals_sha256"]
        ):
            raise ValueError(f"Invalid signal evidence in {path}")
    return meta, frame


def _rescale(x: np.ndarray) -> np.ndarray:
    # Sharpe is scale invariant. Exact binary shifts keep squared returns in range.
    _, exponent = np.frexp(np.max(np.abs(x), axis=0))
    return np.ldexp(x, -exponent)


def sharpe(x: np.ndarray, annual: float) -> float | None:
    if len(x) == 0 or x.max() == x.min():
        return None
    x = _rescale(x)
    sd = x.std(ddof=1)
    return float(x.mean() * math.sqrt(annual) / sd) if sd > 0 else None


def bootstrap_bounds(
    pair: np.ndarray, block: int, annual: float, policy: dict, *, quantile: float | None = None
) -> tuple[float | None, float | None]:
    """Circular paired samples, truncated to original length. Batch to bound memory."""
    n = len(pair)
    sizes = np.full((n + block - 1) // block, block)
    sizes[-1] = n - (len(sizes) - 1) * block
    rng = np.random.default_rng(policy["seed"])
    pair = _rescale(pair)
    center = pair.mean(axis=0)
    shifted = pair - center
    raw_ext = np.concatenate((pair, pair[:block]))
    extended = np.concatenate((shifted, shifted[:block]))
    moments = np.column_stack((extended, extended**2, (raw_ext != 0.0).astype(np.float64)))
    prefix = np.vstack((np.zeros(6), moments.cumsum(axis=0)))
    batch = max(1, 200_000 // len(sizes))
    draws = policy["draws"]
    gains = np.empty(draws, dtype=np.float64)
    cand_scores = np.empty(draws, dtype=np.float64)
    bad_base = False
    bad_cand = False
    sqrt_annual = math.sqrt(annual)
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        idx = rng.integers(n, size=(count, len(sizes)))
        sums = (prefix[idx + sizes] - prefix[idx]).sum(axis=1)
        dmeans = sums[:, :2] / n
        means = dmeans + center
        ss = sums[:, 2:4] - n * dmeans**2
        var = np.where(ss <= 1e-12 * sums[:, 2:4], 0.0, ss / (n - 1))
        flat = sums[:, 4:] == 0
        safe_var = np.where(flat, 1.0, var)
        bad = safe_var <= 0
        safe_den = np.where(bad, 1.0, safe_var)
        scores = np.where(flat, 0.0, means * sqrt_annual / np.sqrt(safe_den))
        # A draw missing a large outlier can lose all variance to cancellation.
        # Recheck the original sampled values before declaring it degenerate.
        for col, invalid in enumerate((bad_base, bad_cand)):
            if invalid:
                continue
            for row in np.flatnonzero(bad[:, col]):
                indices = (idx[row, :, None] + np.arange(block)).ravel()[:n] % n
                score = sharpe(pair[indices, col], annual)
                if score is None:
                    scores[row, col] = np.nan
                    break
                scores[row, col] = score
        if not np.isfinite(scores[:, 0]).all():
            bad_base = True
        if not np.isfinite(scores[:, 1]).all():
            bad_cand = True
        if bad_base and bad_cand:
            return None, None
        gains[start : start + count] = scores[:, 1] - scores[:, 0]
        cand_scores[start : start + count] = scores[:, 1]
    q = tail(policy) if quantile is None else quantile
    paired_q = None if (bad_base or bad_cand) else float(np.quantile(gains, q))
    cand_q = None if bad_cand else float(np.quantile(cand_scores, q))
    return paired_q, cand_q


def lower_bound(pair: np.ndarray, block: int, annual: float, policy: dict) -> float | None:
    return bootstrap_bounds(pair, block, annual, policy)[0]


def apply_cli_overrides(policy: dict, *, extra_trials: int = 0, draws: int | None = None) -> dict:
    if type(extra_trials) is not int or extra_trials < 0:
        raise ValueError("Invalid extra_trials")
    updated = dict(policy)
    if extra_trials:
        updated["prior_trials_including_baseline"] = (
            updated["prior_trials_including_baseline"] + extra_trials
        )
        updated["extra_trials"] = int(updated.get("extra_trials", 0)) + extra_trials
    if draws is not None:
        updated["draws"] = draws
    elif extra_trials:
        min_draws = math.ceil(MIN_TAIL_SAMPLES / tail(updated))
        if min_draws * tail(updated) < MIN_TAIL_SAMPLES:
            min_draws += 1
        updated["draws"] = max(updated["draws"], min_draws)
    return updated


def fold_cuts(ts: np.ndarray, policy: dict) -> int | np.ndarray:
    if max(policy["block_bars"]) >= len(ts):
        raise ValueError("Block length must be shorter than the sample")
    starts = [boundary_ns(t) for t in policy["fold_starts"]]
    if starts and (starts != sorted(set(starts)) or not np.isin(starts, ts).all()):
        raise ValueError("Use increasing fold starts on scored timestamps")
    cuts = np.searchsorted(ts, starts) if starts else 4
    if min(map(len, np.array_split(ts, cuts))) < 2:
        raise ValueError("Each fold needs at least two observations")
    return cuts


def compare(
    base: tuple[dict, pl.DataFrame], trial: tuple[dict, pl.DataFrame], policy: dict
) -> dict:
    return _compare(base, trial, policy)


def _compare(
    base: tuple[dict, pl.DataFrame],
    trial: tuple[dict, pl.DataFrame],
    policy: dict,
    *,
    quantile: float | None = None,
) -> dict:
    validate(policy)
    if quantile is None:
        quantile = tail(policy)
    old, a = base
    new, b = trial
    if any(old[k] != new[k] for k in ("manifest", "evaluator_sha256", "naughty")) or old.get(
        "holdout_sha256"
    ) != new.get("holdout_sha256"):
        raise ValueError("Different manifest, holdout, evaluator or engine")
    if not a["ts_event"].equals(b["ts_event"]):
        raise ValueError("Different scoring clocks")
    annual = float(a["periods_per_year"][0])
    if (
        not math.isfinite(annual)
        or annual <= 0
        or any(f["periods_per_year"].unique().to_list() != [annual] for f in (a, b))
    ):
        raise ValueError("Different or invalid annualization")
    cuts = fold_cuts(a["ts_event"].to_numpy(), policy)
    pair = np.column_stack([f["net_return"].to_numpy() for f in (a, b)])
    folds = np.array_split(pair, cuts)
    scores = [sharpe(x, annual) for x in pair.T]
    splits = [[sharpe(x, annual) for x in fold.T] for fold in folds]
    drawdowns = [float(m["diagnostics"]["max_drawdown"]) for m in (old, new)]
    if not all(math.isfinite(x) for x in drawdowns):
        raise ValueError("Undefined drawdown")
    checks = [(m.get("signal_check") or {}).get("status", "manual") for m in (old, new)]
    blocks = {str(b): math.ceil(len(pair) / b) for b in policy["block_bars"]}
    result = {
        "blocks_per_draw": blocks,
        "warnings": [
            f"Only {count} blocks per draw at length {b}. Check dependence and sample size."
            for b, count in blocks.items()
            if count < 5
        ],
        "signal_checks": checks,
        "sharpe": scores,
        "folds": splits,
        "drawdown": drawdowns,
        "tail": quantile,
        "total_trials": policy["prior_trials_including_baseline"] + policy["budget"],
        "extra_trials": int(policy.get("extra_trials", 0)),
        "draws": policy["draws"],
    }
    if "failed" in checks:
        return dict(result, decision="inconclusive", reason="Signal replay mismatch")
    min_trades = policy.get("min_trades", 0)
    trades_ok = True
    if min_trades > 0:
        raw_trades = new["diagnostics"].get("trade_count")
        if (
            isinstance(raw_trades, bool)
            or not isinstance(raw_trades, int | float)
            or not math.isfinite(raw_trades)
            or raw_trades < 0
            or not float(raw_trades).is_integer()
        ):
            raise ValueError("Undefined trade_count")
        trades_ok = int(raw_trades) >= min_trades
    base_sharpe, cand_sharpe = scores
    if cand_sharpe is None and not trades_ok:
        return dict(
            result,
            gates={"trades": False},
            decision="reject",
            reason="Insufficient trades",
        )
    if base_sharpe is None or cand_sharpe is None:
        return dict(result, decision="inconclusive", reason="Undefined Sharpe")
    defined_folds = sum(left is not None for left, _ in splits)
    wins = sum(right is not None and left is not None and right > left for left, right in splits)
    sampled = {
        str(b): bootstrap_bounds(pair, b, annual, policy, quantile=quantile)
        for b in policy["block_bars"]
    }
    bounds = {k: v[0] for k, v in sampled.items()}
    cand_bounds = {k: v[1] for k, v in sampled.items()}
    dd_slack = float(policy.get("max_drawdown_increase", 0.0))
    min_sr = policy.get("min_sharpe", 0.0)
    floor_sr = None if min_sr is None else float(min_sr)
    gates = {
        "floor": True if floor_sr is None else cand_sharpe > floor_sr,
        "margin": cand_sharpe > base_sharpe + policy["min_sharpe_gain"],
        "drawdown": drawdowns[1] <= drawdowns[0] + dd_slack,
        "trades": trades_ok,
        "folds": wins >= policy["min_fold_wins"],
    }
    gates["paired"] = all(v is not None and v > 0 for v in bounds.values())
    if floor_sr is not None:
        gates["standalone"] = all(v is not None and v > floor_sr for v in cand_bounds.values())
    reason: str | None = None
    if not (gates["floor"] and gates["margin"] and gates["drawdown"] and gates["trades"]):
        decision = "reject"
    elif not gates["folds"]:
        if defined_folds < policy["min_fold_wins"]:
            decision = "inconclusive"
            reason = "Insufficient active folds"
        else:
            decision = "reject"
    elif not gates["paired"]:
        decision = "inconclusive"
        reason = (
            "Zero-variance bootstrap draw"
            if any(v is None for v in bounds.values())
            else "Paired uncertainty overlaps zero"
        )
    elif floor_sr is not None and not gates["standalone"]:
        decision = "inconclusive"
        reason = (
            "Zero-variance bootstrap draw"
            if any(v is None for v in cand_bounds.values())
            else "Standalone uncertainty overlaps min_sharpe"
        )
    else:
        decision = "review"
    out = dict(
        result,
        wins=wins,
        lower=bounds,
        cand_lower=cand_bounds,
        gates=gates,
        decision=decision,
    )
    return dict(out, reason=reason) if reason else out


def compare_pooled(
    base: tuple[dict, pl.DataFrame],
    trial: tuple[dict, pl.DataFrame],
    policy: dict,
    paths: list[Path],
) -> dict:
    """Add a dependence sensitivity analysis without changing the frozen decision."""
    report = compare(base, trial, policy)
    if "holdout_sha256" in base[0]:
        raise ValueError("Effective trials require development evidence")
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply each pooled development ledger once")
    ledger_hashes = {str(p): digest(p) for p in paths}
    ledger = nt.validation.ReturnLedger.load(*paths)
    if any(digest(p) != ledger_hashes[str(p)] for p in paths):
        raise ValueError("Pooled ledger changed while loading")
    total = report["total_trials"]
    if len(ledger) > total:
        raise ValueError("Pooled candidates exceed nominal trials including budget")
    # Verify the compared pair are present as distinct records, even for duplicates.
    remaining = list(ledger.records)
    for meta, frame in (base, trial):
        for i, record in enumerate(remaining):
            if (
                record.code_version == meta["candidate_sha256"]
                and np.array_equal(record.ts_event, frame["ts_event"].to_numpy())
                and np.array_equal(record.net_returns, frame["net_return"].to_numpy())
            ):
                remaining.pop(i)
                break
        else:
            raise ValueError("Pool must include both compared development ledgers")
    clock, matrix, annual = ledger.aligned_return_matrix()
    if not np.array_equal(clock, base[1]["ts_event"].to_numpy()) or annual != float(
        base[1]["periods_per_year"][0]
    ):
        raise ValueError("Pool must align to the full comparison clock and annualization")
    # Constant paths have no identifiable correlation. Count them at nominal weight.
    variable = matrix.max(axis=0) != matrix.min(axis=0)
    count = int(variable.sum())
    estimate = (
        nt.validation.effective_trials(
            matrix[:, variable], confidence=1 - policy["alpha"], seed=policy["seed"]
        )
        if count
        else None
    )
    effective = estimate.n_effective if estimate is not None else 0.0
    adjusted = total - count + effective
    if not math.isfinite(adjusted) or not 1 <= adjusted <= total:
        raise ValueError("Invalid effective trial count")
    sensitivity = _compare(base, trial, policy, quantile=policy["alpha"] / adjusted)
    report["effective_trials"] = {
        **sensitivity,
        "sensitivity_only": True,
        "pooled": len(ledger),
        "unpooled_including_unused_budget": total - len(ledger),
        "constant_paths": len(ledger) - count,
        "n_effective": effective + len(ledger) - count,
        "adjusted_denominator": adjusted,
        "ledger_sha256": ledger_hashes,
    }
    return report


def validate_saved(path: Path, *, n_trials: int, seed: int) -> dict:
    """Run the same Layer 1 bundle as BacktestResult.validate on verified evidence."""
    meta, frame = load_trial(path)
    if meta["naughty"] != nt.__version__:
        raise ValueError("Restore the original engine version before validation")
    closed = pl.read_parquet(path / "trades.parquet").filter(pl.col("is_closed"))
    return nt.validation.ValidationReport.from_returns(
        frame["net_return"].to_numpy(),
        ppy=float(frame["periods_per_year"][0]),
        pnls=closed["realized_pnl"].to_numpy(),
        sides=closed["side"].to_list(),
        initial_capital=meta["manifest"]["capital"],
        n_trials=n_trials,
        seed=seed,
    ).to_dict()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--policy", type=Path, default=Path("gates.json"))
    parser.add_argument(
        "--extra-trials",
        type=int,
        default=0,
        help="Mid-campaign screens or sweep cells added to the Bonferroni denominator",
    )
    parser.add_argument("--draws", type=int, help="Override bootstrap draw count")
    parser.add_argument(
        "--validate",
        type=int,
        metavar="N_TRIALS",
        help="Validate the saved candidate using the full nominal count including unpooled trials",
    )
    parser.add_argument(
        "--effective-trials",
        nargs="+",
        type=Path,
        metavar="LEDGER",
        help="Report additional correlation-adjusted bounds using pooled development ledgers",
    )
    args = parser.parse_args()
    policy = apply_cli_overrides(
        json.loads(args.policy.read_text()),
        extra_trials=args.extra_trials,
        draws=args.draws,
    )
    baseline, candidate = load_trial(args.baseline), load_trial(args.candidate)
    report = (
        compare_pooled(baseline, candidate, policy, args.effective_trials)
        if args.effective_trials
        else compare(baseline, candidate, policy)
    )
    if args.validate is not None:
        if args.validate < max(
            policy["prior_trials_including_baseline"] + 1,
            report.get("effective_trials", {}).get("pooled", 0),
        ):
            parser.error("Include prior and extra trials, the baseline and the candidate")
        report["validation_trials"] = args.validate
        report["validation"] = validate_saved(
            args.candidate, n_trials=args.validate, seed=policy["seed"]
        )
    print(json.dumps(report, indent=2, allow_nan=False))
