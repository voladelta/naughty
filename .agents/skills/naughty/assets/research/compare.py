"""Compare two frozen development trials using a prespecified paired Sharpe or CAGR test."""

import argparse
import json
import math
import platform
import sqlite3
import time
from contextlib import closing
from enum import StrEnum
from pathlib import Path

import numpy as np
import polars as pl
from evaluate import (
    SIDECARS,
    Scenario,
    bindings,
    boundary_ns,
    digest,
    fingerprint,
    finite_or_none,
    is_finite_number,
    metadata_digest,
    require_finite,
    require_int,
    require_trade_count,
    scenarios,
    signal_clock_matches,
    stress_config,
)
from integrity import diversity

import naughty as nt
from naughty.expr import parse_timeframe_ns
from naughty.validation import stats

IMPLEMENTATION = {
    "compare": digest(Path(__file__)),
    "evaluate": digest(Path(__file__).with_name("evaluate.py")),
    "stats": digest(Path(stats.__file__)),
}


class Decision(StrEnum):
    PENDING = "pending"
    CALIBRATION_PENDING = "calibration_pending"
    BASELINE = "baseline"
    REVIEW = "review"
    REJECT = "reject"
    INCONCLUSIVE = "inconclusive"
    EVALUATED = "evaluated"
    ERROR = "error"
    INVALID = "invalid"


class Eligibility(StrEnum):
    REVIEW = "review"
    PENDING_VERIFICATION = "pending_verification"
    BLOCKED = "blocked"


SCORE_KEYS = ("sharpe", "cagr", "volatility", "max_drawdown", "trade_count")
MIN_TAIL_SAMPLES = 50
SECONDARY = {
    "minimize_ulcer_index": "ulcer_index",
    "minimize_downside_deviation": "downside_volatility",
    "minimize_time_underwater": "time_underwater_pct",
    "minimize_max_drawdown": "max_drawdown",
    "minimize_volatility": "volatility",
    "minimize_worst_6m_loss": "worst_6m_loss",
    "minimize_return_concentration": "best_10_days_profit_share",
    "maximize_positive_12m_frequency": "positive_12m_frequency",
    "maximize_start_cagr_p10": "start_cagr_p10",
    "minimize_start_cagr_std": "start_cagr_std",
}
LIMITS = {
    "max_drawdown": "max_drawdown",
    "max_annualized_volatility": "volatility",
    "min_cagr": "cagr",
}


def meets_limits(diagnostics: dict, policy: dict) -> dict:
    checks = {}
    for name, limit in policy.get("constraints", {}).items():
        key = LIMITS[name]
        value = require_finite(
            diagnostics.get(key),
            f"Undefined {key}",
            ge=0.0 if name.startswith("max_") else None,
        )
        checks[name] = value >= limit if name.startswith("min_") else value <= limit
    return checks


def ranking_value(meta: dict, key: str) -> float:
    field = SECONDARY[key]
    if field in ("start_cagr_p10", "start_cagr_std"):
        # Count the original start once and never mix fee shocks into start sensitivity.
        sample = [meta["diagnostics"].get("cagr")] + [
            r["diagnostics"].get("cagr")
            for r in meta.get("scenarios", [])
            if r["cost_multiplier"] == 1 and not r.get("execution")
        ]
        if len(sample) < 2 or any(not is_finite_number(x) for x in sample):
            raise ValueError(f"Need multiple finite normal-cost starts for {key}")
        value = float(np.quantile(sample, 0.1) if field == "start_cagr_p10" else np.std(sample))
    else:
        value = meta["diagnostics"].get(field, meta.get("quality", {}).get(field))
    return require_finite(value, f"Missing ranking metric {key}")


def stress_limits(policy: dict) -> dict:
    return policy.get("stress_constraints", policy.get("constraints", {}))


def stress_effect(manifest, run, reference):
    """Compare assumptions and net paths at the same start, never across windows."""
    start = run["score_start"]
    multiplier = run["cost_multiplier"]
    execution = run.get("execution")
    if multiplier > 1:
        baseline = manifest.get("fees", {})
        actual = run.get("effective_fees", {})
        expected = stress_config(manifest, Scenario(start, multiplier))["fees"] if baseline else {}
        keys = ("maker", "taker", "stop_slip_offset")
        changed = all(actual.get(k) == expected.get(k, 0) for k in keys) and any(
            actual[k] > baseline.get(k, 0) for k in keys
        )
    elif execution:
        models = {"no_touch": "DefaultFillModel", "partial": "LimitOrderPartialFillModel"}
        changed = execution in models and run.get("fill_model") == models[execution]
    else:
        return {}
    digest = run.get("returns_sha256")
    if not changed or not reference or not digest:
        effect = "ineffective"
    else:
        effect = "insensitive" if digest == reference else "applied"
    return {"effect": effect, "reference_returns_sha256": reference}


def stress_checks(meta: dict, policy: dict) -> list[dict]:
    runs = meta.get("scenarios", [])
    if "holdout_sha256" in meta:
        if runs:
            raise ValueError("Unexpected scenarios")
        return []
    expected = scenarios(meta["manifest"]) if "robustness" in meta["manifest"] else []
    observed = [Scenario(r["score_start"], r["cost_multiplier"], r.get("execution")) for r in runs]
    if observed != expected:
        raise ValueError("Incomplete robustness grid")
    if policy.get("stress_constraints") and not runs:
        raise ValueError("Stress constraints require development scenarios")
    references = {meta["manifest"].get("score_start"): meta.get("returns_sha256")}
    references.update(
        {
            r["score_start"]: r.get("returns_sha256")
            for r in runs
            if r["cost_multiplier"] == 1 and not r.get("execution")
        }
    )
    criteria = stress_limits(policy)
    limits = criteria.copy()
    degradation = limits.pop("max_cagr_degradation", None)
    checks = []
    for run in runs:
        if run["candidate_sha256"] != meta["candidate_sha256"]:
            raise ValueError("Different stress candidate")
        diag = run["diagnostics"]
        gates = meets_limits(diag, {"constraints": limits})
        details = stress_effect(meta["manifest"], run, references.get(run["score_start"]))
        if degradation is not None:
            normal = require_finite(
                meta["diagnostics"].get("cagr"),
                "CAGR degradation requires positive normal and finite stress CAGR",
                gt=0.0,
            )
            stressed = require_finite(
                diag.get("cagr"),
                "CAGR degradation requires positive normal and finite stress CAGR",
            )
            details["cagr_degradation"] = (normal - stressed) / normal
            gates["max_cagr_degradation"] = stressed >= normal * (1 - degradation)
        trades = require_trade_count(diag.get("trade_count"))
        gates["trades"] = trades >= policy.get("min_trades", 0)
        signal = (run.get("signal_check") or {}).get("status", "manual")
        if signal not in ("matched", "attested", "manual", "failed"):
            raise ValueError("Unknown stress signal status")
        if not all(gates.values()) or signal == "failed":
            status = "failed"
        elif not criteria:
            status = "diagnostic_only"
        elif details.get("effect") == "ineffective":
            status = "ineffective"
        elif signal == "manual":
            status = "pending"
        else:
            status = "passed"
        gates["signals"] = signal in ("matched", "attested")
        checks.append(
            {
                **run,
                **details,
                "gates": gates,
                "status": status,
                "verification": "pending" if signal == "manual" else signal,
                "passed": status == "passed",
            }
        )
    return checks


POLICY_KEYS = {
    "budget",
    "prior_trials_including_baseline",
    "min_fold_wins",
    "draws",
    "seed",
    "block_bars",
    "bootstrap_method",
    "dependence_block",
    "known_lags",
    "calibration",
    "fold_starts",
    "alpha",
    "objective",
    "selection",
    "secondary_objectives",
    "objective_tie_tolerance",
    "constraints",
    "stress_constraints",
    "min_trades",
    "min_cagr",
    "min_sharpe",
    "min_cagr_gain",
    "min_sharpe_gain",
    "max_drawdown_increase",
    "extra_trials",
    "ranking_objective",
}


def validate(policy: dict) -> None:
    if not isinstance(policy, dict):
        raise TypeError("Expected a policy object")
    if unknown := policy.keys() - POLICY_KEYS:
        raise ValueError(f"Unknown policy keys: {sorted(unknown)}")
    extra = policy.get("extra_trials", 0)
    if type(extra) is not int or not 0 <= extra < policy["prior_trials_including_baseline"]:
        raise ValueError("Invalid extra_trials within prior count")
    if policy.get("bootstrap_method", "circular") not in ("circular", "stationary", "moving"):
        raise ValueError("Invalid bootstrap_method")
    if type(policy.get("dependence_block", False)) is not bool:
        raise ValueError("Invalid dependence_block")
    known = policy.get("known_lags", [])
    if (
        not isinstance(known, list)
        or any(type(k) is not int or k < 1 for k in known)
        or len(set(known)) != len(known)
    ):
        raise ValueError("known_lags must be distinct positive integer bar counts")
    blocks = policy["block_bars"]
    starts = policy["fold_starts"]
    if not isinstance(starts, list) or not all(isinstance(s, str) for s in starts):
        raise ValueError("Invalid fold_starts")
    folds = len(starts) + 1 if starts else 4
    for key in ("budget", "prior_trials_including_baseline", "min_fold_wins", "draws", "seed"):
        require_int(policy[key], f"Invalid {key}", minimum=0 if key == "seed" else 1)
    if (
        not isinstance(blocks, list)
        or not blocks
        or any(type(b) is not int or b < 1 for b in blocks)
    ):
        raise ValueError("Choose positive block lengths")
    if not 0 < policy["alpha"] < 1 or policy["min_fold_wins"] > folds:
        raise ValueError("Invalid alpha or fold requirement")
    objective = policy.get("objective", "maximize_sharpe")
    if objective not in ("maximize_sharpe", "maximize_cagr"):
        raise ValueError("Invalid objective")
    metric = objective.removeprefix("maximize_")
    other = "sharpe" if metric == "cagr" else "cagr"
    if f"min_{other}" in policy or f"min_{other}_gain" in policy:
        raise ValueError(f"Remove {other} gates for {objective}")
    mode = policy.get("selection", "paired")
    if mode not in ("paired", "constrained"):
        raise ValueError("Invalid selection")
    secondary = policy.get("secondary_objectives", [])
    if (
        not isinstance(secondary, list)
        or any(not isinstance(k, str) or k not in SECONDARY for k in secondary)
        or len(set(secondary)) != len(secondary)
    ):
        raise ValueError("Invalid secondary_objectives")
    ranking = policy.get("ranking_objective", objective)
    if not isinstance(ranking, str) or (
        ranking != objective and (mode != "constrained" or ranking not in SECONDARY)
    ):
        raise ValueError("Invalid ranking_objective")
    if ranking in secondary:
        raise ValueError("Duplicate ranking_objective")
    tol = require_finite(
        policy.get("objective_tie_tolerance", 0.0), "Invalid objective_tie_tolerance", ge=0.0
    )
    if tol and (mode != "constrained" or not secondary):
        raise ValueError(
            "objective_tie_tolerance requires constrained selection and secondary_objectives"
        )
    if mode == "constrained":
        if f"min_{metric}_gain" in policy or "max_drawdown_increase" in policy:
            raise ValueError(
                "Remove paired gain and relative drawdown gates for constrained selection"
            )
        if policy.get(f"min_{metric}", 0.0) is None:
            raise ValueError("Constrained selection needs a standalone floor")
    elif secondary:
        raise ValueError("Secondary objectives require constrained selection")
    limits = policy.get("constraints", {})
    if not isinstance(limits, dict) or limits.keys() - LIMITS.keys():
        raise ValueError("Invalid constraints")
    for name, value in limits.items():
        require_finite(value, f"Invalid {name}", ge=0.0)
    stress = policy.get("stress_constraints", {})
    if not isinstance(stress, dict) or stress.keys() - LIMITS.keys() - {"max_cagr_degradation"}:
        raise ValueError("Invalid stress_constraints")
    for name, value in stress.items():
        require_finite(value, f"Invalid stress {name}", ge=0.0)
    label = "Sharpe" if metric == "sharpe" else "CAGR"
    require_finite(
        policy.get(f"min_{metric}_gain", 0 if mode == "constrained" else None),
        f"Invalid {label} margin",
        ge=0.0,
    )
    minimum = policy.get(f"min_{metric}", 0.0)
    if minimum is not None:
        require_finite(minimum, f"Invalid minimum {label}")
    require_int(policy.get("min_trades", 0), "Invalid minimum trade count", minimum=0)
    require_finite(policy.get("max_drawdown_increase", 0.0), "Invalid drawdown tolerance", ge=0.0)
    if "calibration" in policy:
        validate_calibration(policy)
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
    marks = pl.read_parquet(path / "equity.parquet")
    if "market_close" in marks.columns:
        if not marks["ts_event"].equals(ts):
            raise ValueError("Market and return clocks differ")
        frame = frame.hstack(marks.select("market_close", "market_volume"))
    if meta["signals_sha256"]:
        signals = pl.read_parquet(path / "signals.parquet")
        if (
            not signal_clock_matches(signals, ts, bindings(meta["manifest"])[0])
            or fingerprint(signals, meta["signal_fields"]) != meta["signals_sha256"]
        ):
            raise ValueError(f"Invalid signal evidence in {path}")
        if "market_close" in frame.columns:
            fields = meta["signal_fields"]
            if "research_weight" in fields:
                score = signals["research_weight"].cast(pl.Float64)
            else:
                score = pl.Series(np.zeros(len(frame), dtype=np.float64))
                for side, sign in (("long", 1.0), ("short", -1.0)):
                    key = f"research_{side}_enter"
                    if key in fields:
                        score = score + signals[key].cast(pl.Float64) * sign
            frame = frame.with_columns(score.alias("decision_score"))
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


def elapsed_years(clock: np.ndarray, bar_ns: int) -> float:
    """Match engine CAGR over elapsed calendar time, including the first bar."""
    return (int(clock[-1]) - int(clock[0]) + bar_ns) / (365.25 * 86400e9)


def cagr_duration(returns, clock, timeframe):
    if np.any(returns <= -1):
        raise ValueError("CAGR requires positive wealth")
    years = elapsed_years(clock, parse_timeframe_ns(timeframe))
    if not math.isfinite(years) or years <= 0:
        raise ValueError("CAGR requires positive duration")
    return years


def cagr_scores(pair: np.ndarray, years: float) -> np.ndarray:
    return np.expm1(np.minimum(np.log1p(pair).sum(axis=0) / years, 700.0))


def trial_metric(trial: tuple[dict, pl.DataFrame], field: str) -> float | int | None:
    """Single source of truth for scalar metrics across comparison, falsification, and scores."""
    meta, frame = trial
    if field == "sharpe":
        if not len(frame):
            return None
        annual = float(frame["periods_per_year"][0])
        if not math.isfinite(annual) or annual <= 0:
            return None
        return sharpe(frame["net_return"].to_numpy(), annual)
    if field == "cagr":
        timeframe = meta.get("manifest", {}).get("timeframe")
        if timeframe and len(frame):
            rets = frame["net_return"].to_numpy()
            if np.any(rets <= -1):
                return None
            years = elapsed_years(frame["ts_event"].to_numpy(), parse_timeframe_ns(timeframe))
            if not math.isfinite(years) or years <= 0:
                return None
            return float(np.expm1(min(float(np.log1p(rets).sum()) / years, 700.0)))
        return finite_or_none(meta.get("diagnostics", {}).get("cagr"))
    return finite_or_none(
        meta.get("diagnostics", {}).get(field, meta.get("quality", {}).get(field))
    )


def trial_scores(trial: tuple[dict, pl.DataFrame]) -> dict[str, float | int | None]:
    meta, _ = trial
    diag = meta.get("diagnostics", {})
    return {k: trial_metric(trial, k) for k in SCORE_KEYS if k in diag or k in ("sharpe", "cagr")}


def bootstrap_bounds(
    pair: np.ndarray,
    block: int,
    annual: float,
    policy: dict,
    *,
    quantile: float | None = None,
    years: float | None = None,
) -> tuple[float | None, float | None]:
    """Paired block resampling with shared starts and lengths for both paths."""
    n = len(pair)
    method = policy.get("bootstrap_method", "circular")
    if method not in ("stationary", "moving", "circular") or not 1 <= block <= n:
        raise ValueError("Invalid bootstrap method or length")
    extension = n if method == "stationary" else block
    sizes = np.full((n + block - 1) // block, block)
    sizes[-1] = n - (len(sizes) - 1) * block
    rng = np.random.default_rng(policy["seed"])
    if policy.get("objective") == "maximize_cagr":
        if years is None or years <= 0 or np.any(pair <= -1):
            raise ValueError("CAGR requires positive duration and positive wealth")
        center = None
        logs = np.log1p(pair)
        extended = np.concatenate((logs, logs[:extension]))
        prefix = np.vstack((np.zeros(2), extended.cumsum(axis=0)))
    else:
        years = None
        pair = _rescale(pair)
        center = pair.mean(axis=0)
        shifted = pair - center
        raw_ext = np.concatenate((pair, pair[:extension]))
        extended = np.concatenate((shifted, shifted[:extension]))
        moments = np.column_stack((extended, extended**2, (raw_ext != 0.0).astype(np.float64)))
        prefix = np.vstack((np.zeros(6), moments.cumsum(axis=0)))
    batch = max(1, 200_000 // len(sizes))
    if method == "stationary":
        batch = min(batch, max(1, 1_000_000 // n))
    draws = policy["draws"]
    gains = np.empty(draws, dtype=np.float64)
    cand_scores = np.empty(draws, dtype=np.float64)
    bad_base = False
    bad_cand = False
    sqrt_annual = math.sqrt(annual)
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        runs = None
        if method == "stationary":
            # A Bernoulli restart at each observation gives geometric runs.
            jumps = rng.random((count, n)) < 1 / block
            jumps[:, 0] = True
            starts = np.flatnonzero(jumps)
            lengths = np.diff(starts, append=count * n)
            offsets = np.flatnonzero(starts % n == 0)
            runs = offsets, starts, lengths
            idx = rng.integers(n, size=len(starts))
            sums = np.add.reduceat(prefix[idx + lengths] - prefix[idx], offsets, axis=0)
        else:
            stop = n if method == "circular" else n - block + 1
            idx = rng.integers(stop, size=(count, len(sizes)))
            sums = (prefix[idx + sizes] - prefix[idx]).sum(axis=1)
        if years is not None:
            scores = np.expm1(np.minimum(sums / years, 700.0))
            gains[start : start + count] = scores[:, 1] - scores[:, 0]
            cand_scores[start : start + count] = scores[:, 1]
            continue
        assert center is not None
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
                if runs is not None:
                    offsets, starts, lengths = runs
                    begin = offsets[row]
                    end = offsets[row + 1] if row + 1 < count else len(idx)
                    displacement = idx[begin:end] - starts[begin:end]
                    indices = (np.arange(n) + np.repeat(displacement, lengths[begin:end])) % n
                else:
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
    if extra_trials and "calibration" in updated:
        validate_calibration(policy)
        # Same deterministic expansion rule as bootstrap draws, frozen before scoring.
        spec = updated["calibration"]
        required = calibration_plan(tail(updated))["required_replications"]
        updated["calibration"] = dict(spec, replications=max(spec["replications"], required))
    return updated


def fold_cuts(ts: np.ndarray, policy: dict) -> int | np.ndarray:
    if any(k >= len(ts) for k in policy.get("known_lags", [])):
        raise ValueError("known_lags must be shorter than the sample")
    if max(policy["block_bars"]) >= len(ts):
        raise ValueError("Block length must be shorter than the sample")
    starts = [boundary_ns(t) for t in policy["fold_starts"]]
    if starts and (starts != sorted(set(starts)) or not np.isin(starts, ts).all()):
        raise ValueError("Use increasing fold starts on scored timestamps")
    cuts = np.searchsorted(ts, starts) if starts else 4
    if min(map(len, np.array_split(ts, cuts))) < 2:
        raise ValueError("Each fold needs at least two observations")
    return cuts


WILSON_Z = 1.96


def calibration_plan(quantile: float, replications: int | None = None) -> dict:
    """Size a two-sided Wilson lower-limit check under nominal coverage."""
    margin = min(0.02, quantile)
    allowed_miss = quantile + margin
    floor = 1 - allowed_miss
    if not 0 < floor < 1:
        raise ValueError("Unresolvable calibration tail")
    minimum = math.ceil(WILSON_Z**2 * floor / allowed_miss)
    required = max(1000, minimum)

    # Invert the score test. With n paths, the lower limit clears floor
    # iff misses <= n*(1-floor) - z*sqrt(n*floor*(1-floor)).
    def power(n):
        cutoff = math.floor(n * allowed_miss - WILSON_Z * math.sqrt(n * floor * allowed_miss))
        if cutoff < 0:
            return 0.0
        # Sum the binomial lower tail in log space, even for rare misses.
        log_mass = n * math.log1p(-quantile)
        log_odds = math.log(quantile) - math.log1p(-quantile)
        probability = math.exp(log_mass)
        for k in range(1, cutoff + 1):
            log_mass += math.log((n - k + 1) / k) + log_odds
            probability += math.exp(log_mass)
        return min(1.0, probability)

    # Start with the normal approximation, then check discrete power.
    scale = WILSON_Z * math.sqrt(floor * allowed_miss) + 0.842 * math.sqrt(
        quantile * (1 - quantile)
    )
    recommended = max(required, math.ceil((scale / margin) ** 2))
    while (probability := power(recommended)) < 0.80:
        recommended = math.ceil(1.05 * recommended)
    plan = {
        "minimum_coverage": floor,
        "minimum_feasible_replications": minimum,
        "required_replications": required,
        "recommended_replications": recommended,
        "power_at_recommendation": probability,
        "assumed_coverage": 1 - quantile,
    }

    if replications is not None:
        configured = power(replications)
        plan.update(
            configured_replications=replications,
            power_at_configured_replications=configured,
            target_power=0.80,
            power_warning="Configured calibration power below 80% at nominal coverage"
            if configured < 0.80
            else None,
        )
    return plan


def validate_calibration(policy):
    spec = policy["calibration"]
    if (
        policy.get("objective") != "maximize_cagr"
        or not isinstance(spec, dict)
        or set(spec) != {"lag", "rho", "seed", "replications"}
        or any(type(spec[k]) is not int for k in ("lag", "seed", "replications"))
        or spec["lag"] < 1
        or spec["seed"] < 0
        or spec["replications"] < 1000
        or type(spec["rho"]) not in (int, float)
        or not 0 <= spec["rho"] < 1
    ):
        raise ValueError(
            "Invalid calibration. Use CAGR, lag >= 1, 0 <= rho < 1, seed >= 0, replications >= 1000"
        )

    plan = calibration_plan(tail(policy))
    if spec["replications"] < plan["required_replications"]:
        raise ValueError(
            f"Infeasible calibration even with perfect coverage. Require at least "
            f"{plan['required_replications']} replications, recommend "
            f"{plan['recommended_replications']} for 80% power at nominal coverage"
        )


def calibration_preflight(policy, clock, timeframe):
    """Time a short uncached pilot. Timing must never enter frozen comparisons."""
    q = tail(policy)
    count = policy["calibration"]["replications"]
    runs = 3
    pilot = dict(policy, calibration=dict(policy["calibration"], replications=runs))
    start = time.perf_counter()
    years = elapsed_years(clock, parse_timeframe_ns(timeframe))
    reference_counts(json.dumps(pilot, sort_keys=True), len(clock), years, q)
    elapsed = time.perf_counter() - start
    return {
        **calibration_plan(q, count),
        "pilot_replications": runs,
        "estimated_uncached_seconds": elapsed * count / runs,
    }


CACHE = Path(".naughty-calibration.sqlite3")


class CalibrationError(ValueError):
    """Calibration could not complete. The evaluated trial can be replayed."""


class CalibrationCacheError(CalibrationError):
    """Calibration cache corruption or invalid persisted counts."""


def calibration_design(policy, n, years, quantile, manifest, evaluator):
    design = {
        "policy": policy,
        "manifest_sha256": metadata_digest(manifest),
        "scored_bars": n,
        "years": years,
        "tail": quantile,
        "engine": nt.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "evaluator_sha256": evaluator,
        "implementation": IMPLEMENTATION,
    }
    return metadata_digest(design)


def _verify_cache_row(key: str, row: tuple, count: int) -> tuple[str, int, int]:
    hits, persistence_hits, stored_checksum = row
    if any(type(x) is not int or not 0 <= x <= count for x in (hits, persistence_hits)):
        raise CalibrationCacheError("Invalid calibration cache counts")
    checksum = metadata_digest(
        {"design_sha256": key, "hits": hits, "persistence_hits": persistence_hits}
    )
    if stored_checksum != checksum:
        raise CalibrationCacheError(
            "Calibration cache checksum mismatch. Quarantine the cache and replay."
        )
    return checksum, hits, persistence_hits


def cached_reference(policy, n, years, quantile, manifest, evaluator, *, cache_path=None):
    """Serialize cold computations across CLI processes and verify every read."""
    target = CACHE if cache_path is None else Path(cache_path)
    key = calibration_design(policy, n, years, quantile, manifest, evaluator)
    count = policy["calibration"]["replications"]
    # Fast read-only lookup avoids blocking cache hits behind an active cold writer.
    if target.is_file():
        ro_uri = f"{target.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(ro_uri, uri=True, timeout=60)) as ro:
            has_table = ro.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='calibration'"
            ).fetchone()
            row = (
                ro.execute(
                    "SELECT hits, persistence_hits, checksum "
                    "FROM calibration WHERE design_sha256=?",
                    (key,),
                ).fetchone()
                if has_table
                else None
            )
        if row is not None:
            checksum, hits, persistence_hits = _verify_cache_row(key, row, count)
            return key, checksum, hits, persistence_hits
    encoded = json.dumps(policy, sort_keys=True, allow_nan=False)
    with closing(sqlite3.connect(target, timeout=3600)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS calibration (
            design_sha256 TEXT PRIMARY KEY, hits INTEGER NOT NULL,
            persistence_hits INTEGER NOT NULL, checksum TEXT NOT NULL)""")
        row = db.execute(
            "SELECT hits, persistence_hits, checksum FROM calibration WHERE design_sha256=?",
            (key,),
        ).fetchone()
        if row is not None:
            checksum, hits, persistence_hits = _verify_cache_row(key, row, count)
            return key, checksum, hits, persistence_hits
        hits, persistence_hits = reference_counts(encoded, n, years, quantile)
        if any(type(x) is not int or not 0 <= x <= count for x in (hits, persistence_hits)):
            raise CalibrationCacheError("Invalid calibration cache counts")
        checksum = metadata_digest(
            {"design_sha256": key, "hits": hits, "persistence_hits": persistence_hits}
        )
        db.execute(
            "INSERT INTO calibration VALUES (?,?,?,?)", (key, hits, persistence_hits, checksum)
        )
    return key, checksum, hits, persistence_hits


_PLAN_CACHE_BYTES = 64 * 1024**2


def _build_null_cagr_plan(n: int, block: int, draws: int, seed: int, method: str, remaining: int):
    """Return a reusable plan and its index bytes, or defer to batched bootstrap."""
    blocks = (n + block - 1) // block
    batch = max(1, 200_000 // blocks)
    index_bytes = np.dtype(np.intp).itemsize
    if method == "stationary":
        # Each draw needs at least one start, one end and one offset.
        if draws * n > 4_000_000 or 3 * draws * index_bytes > remaining:
            return None, 0
        batch = min(batch, max(1, 1_000_000 // n))
        rng = np.random.default_rng(seed)
        chunks = []
        used = 0
        for start in range(0, draws, batch):
            count = min(batch, draws - start)
            jumps = rng.random((count, n)) < 1 / block
            jumps[:, 0] = True
            starts = np.flatnonzero(jumps)
            used += (2 * len(starts) + count) * index_bytes
            if used > remaining:
                return None, 0
            lengths = np.diff(starts, append=count * n)
            offsets = np.flatnonzero(starts % n == 0)
            # Match bootstrap_bounds' RNG stream even on 32-bit platforms.
            idx = rng.integers(n, size=len(starts)).astype(np.intp, copy=False)
            chunks.append((idx, np.add(idx, lengths, dtype=np.intp), offsets))
        return ("stationary", chunks), used
    used = 2 * draws * blocks * index_bytes
    if draws * blocks > 4_000_000 or used > remaining:
        return None, 0
    sizes = np.full(blocks, block, dtype=np.intp)
    sizes[-1] = n - (blocks - 1) * block
    rng = np.random.default_rng(seed)
    stop = n if method == "circular" else n - block + 1
    idx = np.empty((draws, len(sizes)), dtype=np.intp)
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        idx[start : start + count] = rng.integers(stop, size=(count, len(sizes)))
    return ("fixed", idx, idx + sizes), used


def _null_cagr_lower_bound(
    prefix: np.ndarray,
    plan,
    *,
    years: float,
    draws: int,
    lo_i: int,
    hi_i: int,
    frac: float,
) -> float:
    if plan[0] == "fixed":
        _, idx, idx_end = plan
        sums = (prefix[idx_end] - prefix[idx]).sum(axis=1)
    else:
        _, chunks = plan
        sums = np.empty(draws, dtype=np.float64)
        pos = 0
        for idx, idx_end, offsets in chunks:
            count = len(offsets)
            sums[pos : pos + count] = np.add.reduceat(prefix[idx_end] - prefix[idx], offsets)
            pos += count
    part = np.partition(sums, [lo_i, hi_i] if lo_i != hi_i else lo_i)
    v_lo = math.expm1(min(float(part[lo_i]) / years, 700.0))
    if lo_i == hi_i:
        return v_lo
    v_hi = math.expm1(min(float(part[hi_i]) / years, 700.0))
    return v_lo + frac * (v_hi - v_lo)


def persistence_contrast(spread, block):
    """Fixed two-half contrast and descriptive Bartlett HAC standard error."""
    half = len(spread) // 2
    past, recent = spread[:half], spread[half:]
    left, right = past.mean(), recent.mean()
    # Overlapping sums include covariance across the midpoint.
    residual = np.r_[(left - past) / len(past), (recent - right) / len(recent)]
    sums = np.cumsum(np.pad(residual, (block, block - 1)))
    se = np.linalg.norm(sums[block:] - sums[:-block]) / math.sqrt(block)
    return float(left), float(right), float(se)


def reference_counts(encoded_policy, n, years, quantile):
    """Replay the frozen lower-bound rule under zero log growth vs flat cash.

    Condition on the actual bootstrap RNG seed. Independent market paths
    start in stationarity, with marginal per-bar log SD fixed at one percent.
    """
    policy = json.loads(encoded_policy)
    spec = policy["calibration"]
    lag, rho = spec["lag"], spec["rho"]
    if lag >= n:
        raise ValueError("Calibration lag must be shorter than the scoring sample")
    method = policy.get("bootstrap_method", "circular")
    if method not in ("stationary", "moving", "circular"):
        raise ValueError("Invalid bootstrap method or length")
    draws = policy["draws"]
    seed = policy["seed"]
    pos = quantile * (draws - 1)
    lo_i, hi_i = math.floor(pos), math.ceil(pos)
    frac = pos - lo_i
    plans: dict[int, object] = {}
    remaining = _PLAN_CACHE_BYTES
    rng = np.random.default_rng(spec["seed"])
    hits = persistence_hits = 0
    scale = math.sqrt(1 - rho**2)
    base_lengths = set(policy["block_bars"])
    use_dep = bool(policy.get("dependence_block"))
    known_lags = policy.get("known_lags", [])
    for _ in range(spec["replications"]):
        x = rng.normal(0, 0.01, n)
        x[lag:] *= scale
        for i in range(lag, n):
            x[i] += rho * x[i - lag]
        simple = np.expm1(x)
        logs = np.log1p(simple)
        lengths = set(base_lengths)
        if use_dep:
            lengths.add(nt.validation.dependence_block_length(logs, known_lags=known_lags))
        ordered = sorted(lengths)
        if ordered[0] < 1 or ordered[-1] > n:
            raise ValueError("Invalid bootstrap method or length")
        max_ext = n if method == "stationary" else ordered[-1]
        prefix = np.empty(n + max_ext + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(logs, out=prefix[1 : n + 1])
        np.cumsum(logs[:max_ext], out=prefix[n + 1 :])
        prefix[n + 1 :] += prefix[n]
        # A claim must clear every block length. Flat baseline makes
        # standalone and paired lower bounds identical at this null.
        covered = False
        for b in ordered:
            if b not in plans:
                plans[b], used = _build_null_cagr_plan(n, b, draws, seed, method, remaining)
                remaining -= used
            plan = plans[b]
            if plan is None:
                pair = np.column_stack((np.zeros(n), simple))
                bound = bootstrap_bounds(pair, b, 1, policy, quantile=quantile, years=years)[1]
            else:
                bound = _null_cagr_lower_bound(
                    prefix, plan, years=years, draws=draws, lo_i=lo_i, hi_i=hi_i, frac=frac
                )
            if bound is None or not math.isfinite(bound):
                raise ValueError("Invalid calibration draw")
            if bound <= 0:
                covered = True
                break
        hits += int(covered)
        # Separate two-sided 95% diagnostic for a zero midpoint change
        # in simple net returns under this same stationary cash null.
        left, right, se = persistence_contrast(simple, ordered[-1])
        persistence_hits += int(abs(right - left) <= 1.96 * se)
    return hits, persistence_hits


def reference_hits(encoded_policy, n, years, quantile):
    """Standalone count with a separate cache key from manifest-bound campaigns."""
    policy = json.loads(encoded_policy)
    return cached_reference(policy, n, years, quantile, {}, IMPLEMENTATION["evaluate"])[2]


def wilson_interval(hits, count):
    p = hits / count
    z = WILSON_Z
    center = (p + z * z / (2 * count)) / (1 + z * z / count)
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * count)) / count) / (1 + z * z / count)
    return [max(0, center - half), min(1, center + half)]


def calibrate(result, n, years, quantile, manifest, evaluator=None):
    policy = result["policy"]
    spec = policy["calibration"]
    try:
        key, checksum, hits, persistence_hits = cached_reference(
            policy, n, years, quantile, manifest, evaluator
        )
    except (CalibrationError, sqlite3.Error, OSError) as exc:
        raise CalibrationError(f"Calibration unavailable ({exc})") from exc
    count = spec["replications"]
    p = hits / count
    lower, upper = wilson_interval(hits, count)
    nominal = result["nominal_confidence"]
    # Never allow a two-point margin to swamp a small corrected tail.
    plan = calibration_plan(quantile, count)
    floor = plan["minimum_coverage"]
    status = (
        "insufficient_evidence"
        if upper < floor
        else "inconclusive"
        if lower < floor
        else "within_tolerance"
    )
    result["calibration"] = {
        "scope": "marginal_log_growth_vs_cash",
        "representative_null": spec,
        "scored_bars": n,
        "years": years,
        "engine": nt.__version__,
        "design_sha256": key,
        "artifact_sha256": checksum,
        "implementation": IMPLEMENTATION,
        "evaluator_sha256": evaluator,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "method": result["bootstrap_method"],
        "nominal_confidence": nominal,
        "hits": hits,
        "empirical_coverage": p,
        "interval_95": [lower, upper],
        **plan,
        "status": status,
    }
    if "edge_persistence" in result:
        diagnostic = result["edge_persistence"]
        interval = wilson_interval(persistence_hits, count)
        diagnostic["reference_calibration"] = {
            "scope": "two_sided_midpoint_change_vs_cash",
            "nominal_coverage": 0.95,
            "empirical_coverage": persistence_hits / count,
            "hits": persistence_hits,
            "interval_95": interval,
            "replications": count,
            "design_sha256": key,
        }
        if interval[1] < 0.95:
            diagnostic["uncertainty_risks"].append("Reference midpoint coverage below 95%")
            diagnostic["uncertainty_status"] = "unreliable"
    result["calibration_coverage"] = p
    if status == "insufficient_evidence":
        result["inference_status"] = status
        result["inference_risks"].append("Reference coverage interval entirely below tolerance")
    elif status == "inconclusive":
        result["inference_status"] = "undercoverage_risk"
        result["inference_risks"].append("Reference coverage interval overlaps tolerance")
    elif not result["inference_risks"]:
        result["inference_status"] = status


def edge_persistence(pair, frame, block, *, dependence=False):
    """Fixed descriptive windows, independent of ranking, gates and fold choices."""
    n = len(pair)
    half = n // 2
    width = n // 4
    risks = []
    spans = [half / block, (n - half) / block]
    if min(spans) < 5:
        risks.append("Fewer than five HAC block spans in a half")
    if dependence:
        risks.append("Detected or declared dependence may exceed the HAC span")
    report = {
        "diagnostic_only": True,
        "benchmark": "baseline",
        "window_bars": width,
        "blocks_per_half": spans,
        "uncertainty_status": "unreliable" if risks else "uncalibrated",
        "uncertainty_risks": risks,
        "reference_calibration": None,
        "significance_test_supported": False,
    }
    if np.abs(pair).max() > 1e140:
        return dict(report, unavailable="Returns outside diagnostic range")
    spread = pair[:, 1] - pair[:, 0]
    left, right, se = persistence_contrast(spread, block)
    if not se:
        risks.append("Degenerate HAC variance")
        report["uncertainty_status"] = "unreliable"
    centered = np.cumsum(spread - spread.mean())
    peak = width + int(np.argmax(np.abs(centered[width - 1 : n - width])))
    market = score = None
    regimes: dict[str, dict] = {}
    if "market_close" in frame.columns:
        close = frame["market_close"].to_numpy()
        market = np.diff(np.log(close))
        if "decision_score" in frame.columns:
            score = frame["decision_score"].to_numpy()
        for name, values in (
            ("absolute_log_move", np.abs(market)),
            ("volume", frame["market_volume"].to_numpy()[1:]),
        ):
            if not np.isfinite(values).all():
                continue
            median = np.median(values)
            high = values > median
            regimes[name] = {"median": float(median)}
            for label, mask in (("above", high), ("at_or_below", ~high)):
                kept = spread[1:][mask]
                omitted = spread[1:][~mask]
                regimes[name][label] = {
                    "bars": len(kept),
                    "mean_excess": float(kept.mean()) if len(kept) else None,
                    "without_regime": float(omitted.mean()) if len(omitted) else None,
                }
    rolling = []
    for end in np.unique(np.linspace(width, n, min(13, n - width + 1), dtype=int)):
        start = end - width
        ic = None
        if score is not None and market is not None:
            x, y = score[start : end - 1], market[start : end - 1]
            if len(x) >= 3 and np.isfinite(x).all() and x.max() != x.min() and y.max() != y.min():
                value = np.corrcoef(_rescale(x), y)[0, 1]
                if math.isfinite(value):
                    ic = float(value)
        rolling.append(
            {
                "end_exclusive": int(end),
                "mean_excess": float(spread[start:end].mean()),
                "next_bar_ic": ic,
            }
        )
    return dict(
        report,
        rolling=rolling,
        historical_mean_excess=left,
        recent_mean_excess=right,
        recent_minus_historical=right - left,
        hac_block_bars=block,
        hac_standard_error=float(se),
        peak_cusum_split=peak if spread.max() != spread.min() else None,
        peak_abs_cusum=float(abs(centered[peak - 1])) if spread.max() != spread.min() else 0.0,
        regimes=regimes or None,
    )


def _qualify(report: dict) -> dict:
    """Compute final decision and eligibility in one pass from measured report fields."""
    decision = report["decision"]
    if report["inference_status"] == "insufficient_evidence":
        eligibility = Eligibility.BLOCKED
        if decision == Decision.REVIEW:
            decision = Decision.INCONCLUSIVE
            report = {**report, "reason": "insufficient_evidence"}
    elif report["signal_verification"] == "failed" or report.get("stress_status") in (
        "failed",
        "ineffective",
    ):
        eligibility = Eligibility.BLOCKED
    elif report["signal_verification"] == "pending" or report.get("stress_status") == "pending":
        eligibility = (
            Eligibility.PENDING_VERIFICATION if decision != Decision.REJECT else Eligibility.BLOCKED
        )
    else:
        eligibility = Eligibility.REVIEW if decision == Decision.REVIEW else Eligibility.BLOCKED
    return {**report, "decision": str(decision), "eligibility": str(eligibility)}


def compare(
    base: tuple[dict, pl.DataFrame],
    trial: tuple[dict, pl.DataFrame],
    policy: dict,
    *,
    _quantile: float | None = None,
) -> dict:
    """Compare two frozen development trials and qualify the decision."""
    return _qualify(_measure(base, trial, policy, quantile=_quantile))


def _measure(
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
    sharpes = [sharpe(x, annual) for x in pair.T]
    metric = policy.get("objective", "maximize_sharpe").removeprefix("maximize_")
    years = None
    if metric == "cagr":
        clock = a["ts_event"].to_numpy()
        timeframe = old["manifest"]["timeframe"]
        years = cagr_duration(pair, clock, timeframe)
        bar_ns = parse_timeframe_ns(timeframe)
        scores = cagr_scores(pair, years).tolist()
        splits = [
            cagr_scores(f, elapsed_years(t, bar_ns)).tolist()
            for f, t in zip(folds, np.array_split(clock, cuts), strict=True)
        ]
    else:
        scores = sharpes
        splits = [[sharpe(x, annual) for x in fold.T] for fold in folds]
    drawdowns = [float(m["diagnostics"]["max_drawdown"]) for m in (old, new)]
    if not all(math.isfinite(x) for x in drawdowns):
        raise ValueError("Undefined drawdown")
    checks = [(m.get("signal_check") or {}).get("status", "manual") for m in (old, new)]
    lengths = list(policy["block_bars"])
    # Use one common binary scale so the spread cannot overflow.
    sample = (
        np.log1p(pair) if metric == "cagr" else np.ldexp(pair, -np.frexp(np.abs(pair).max())[1])
    )
    profiles = {
        name: nt.validation.dependence_profile(series, known_lags=policy.get("known_lags", []))
        for name, series in zip(
            ("baseline", "candidate", "spread"),
            (*sample.T, sample[:, 1] - sample[:, 0]),
            strict=True,
        )
    }
    recommended = max(p["block_length"] for p in profiles.values())
    detected = sorted({k for p in profiles.values() for k in p["detected_lags"]})
    if policy.get("dependence_block") and recommended not in lengths:
        lengths.append(recommended)
    stationary = policy.get("bootstrap_method") == "stationary"
    blocks = {
        str(b): 1 + (len(pair) - 1) / b if stationary else math.ceil(len(pair) / b) for b in lengths
    }
    risks = []
    if detected:
        risks.append("Detected serial dependence in returns or absolute deviations")
    if any(p["capped"] for p in profiles.values()):
        risks.append("Recommended horizon capped by sample size")
    if max(lengths) < recommended:
        risks.append("All blocks shorter than dependence estimate")
    if min(blocks.values()) < 5:
        risks.append("Fewer than five blocks per draw")
    if any(k >= max(lengths) for k in policy.get("known_lags", [])):
        risks.append("Declared lag outside all fixed block spans")
    result: dict = {
        "inference_status": "undercoverage_risk" if risks else "unknown",
        "inference_risks": risks,
        "dependence_detected": bool(detected),
        "detected_lags": detected,
        "dependence_profiles": profiles,
        "calibration_coverage": None,
        "promotion_requires_review": True,
        "constraints": policy.get("constraints", {}).copy(),
        "stress_constraints": stress_limits(policy).copy(),
        "min_trades": policy.get("min_trades", 0),
        "policy": policy.copy(),
        "signal_verification": "failed"
        if "failed" in checks
        else "matched"
        if checks == ["matched", "matched"]
        else "attested"
        if all(v in ("attested", "matched") for v in checks)
        else "pending",
        "signal_reviews": [(m.get("signal_check") or {}).get("review") for m in (old, new)],
        "blocks_per_draw": blocks,
        "blocks_per_draw_is_expectation": stationary,
        "bootstrap_method": policy.get("bootstrap_method", "circular"),
        "dependence_block_length": recommended,
        "edge_persistence": edge_persistence(
            pair, b, max(lengths), dependence=bool(detected or policy.get("known_lags"))
        ),
        "nominal_confidence": 1 - quantile,
        "warnings": [
            f"Only {count:.3g} blocks per draw at length {b}. Check dependence and sample size."
            for b, count in blocks.items()
            if count < 5
        ],
        "signal_checks": checks,
        "objective": f"maximize_{metric}",
        "selection": policy.get("selection", "paired"),
        "sharpe": sharpes,
        "path_metrics": [
            {
                key: m["diagnostics"].get(key)
                for key in (
                    "cagr",
                    "volatility",
                    "downside_volatility",
                    "ulcer_index",
                    "time_underwater_pct",
                    "max_drawdown_duration_bars",
                )
            }
            | m.get("quality", {})
            for m in (old, new)
        ],
        "folds": splits,
        "drawdown": drawdowns,
        "tail": quantile,
        "total_trials": policy["prior_trials_including_baseline"] + policy["budget"],
        "extra_trials": int(policy.get("extra_trials", 0)),
        "draws": policy["draws"],
    }
    if max(lengths) < recommended:
        result["warnings"].append(
            f"All blocks shorter than dependence estimate {recommended}. Check empirical coverage."
        )
    if "calibration" in policy:
        calibrate(result, len(pair), years, quantile, old["manifest"], old["evaluator_sha256"])
    if metric == "cagr":
        result["cagr"] = scores
    stresses = stress_checks(new, policy)
    if stresses:
        result["scenarios"] = stresses
        if "scored_bars" in new:
            result["sample_diversity"] = diversity(new)
        statuses = {r["status"] for r in stresses}
        result["stress_status"] = next(
            key
            for key in ("failed", "diagnostic_only", "ineffective", "pending", "passed")
            if key in statuses
        )
    if "failed" in checks or any(r["verification"] == "failed" for r in stresses):
        return dict(result, decision="inconclusive", reason="Signal replay mismatch")
    min_trades = policy.get("min_trades", 0)
    trades_ok = True
    if min_trades > 0:
        trades_ok = require_trade_count(new["diagnostics"].get("trade_count")) >= min_trades
    base_score, cand_score = scores
    if cand_score is None and not trades_ok:
        return dict(
            result,
            gates={"trades": False},
            decision="reject",
            reason="Insufficient trades",
        )
    constrained = result["selection"] == "constrained"
    if cand_score is None or (base_score is None and not constrained):
        return dict(result, decision="inconclusive", reason="Undefined Sharpe")
    minimum = policy.get(f"min_{metric}", 0.0)
    floor = None if minimum is None else float(minimum)
    hurdles = [(floor if constrained else left, right) for left, right in splits]
    defined_folds = sum(
        left is not None and (not constrained or right is not None) for left, right in hurdles
    )
    wins = sum(right is not None and left is not None and right > left for left, right in hurdles)
    sampled = {
        str(b): bootstrap_bounds(pair, b, annual, policy, quantile=quantile, years=years)
        for b in lengths
    }
    bounds = {k: v[0] for k, v in sampled.items()}
    cand_bounds = {k: v[1] for k, v in sampled.items()}
    gates = {
        "floor": floor is None or cand_score > floor,
        "trades": trades_ok,
        **meets_limits(new["diagnostics"], policy),
    }
    if stresses:
        gates["robustness"] = result["stress_status"] == "passed"
    if not constrained:
        gates["margin"] = cand_score > base_score + policy[f"min_{metric}_gain"]
        gates["drawdown"] = drawdowns[1] <= drawdowns[0] + policy.get("max_drawdown_increase", 0.0)
    unresolved = result.get("stress_status") in ("pending", "diagnostic_only", "ineffective")
    point_pass = all(v for k, v in gates.items() if not (unresolved and k == "robustness"))
    gates["folds"] = wins >= policy["min_fold_wins"]
    if not constrained:
        gates["paired"] = all(v is not None and v > 0 for v in bounds.values())
    if floor is not None:
        gates["standalone"] = all(v is not None and v > floor for v in cand_bounds.values())
    reason: str | None = None
    if not point_pass:
        decision = "reject"
    elif unresolved:
        decision = "inconclusive"
        reason = "Stress checks: " + result["stress_status"]
    elif not gates["folds"]:
        if defined_folds < policy["min_fold_wins"]:
            decision = "inconclusive"
            reason = "Insufficient active folds"
        else:
            decision = "reject"
    elif not constrained and not gates["paired"]:
        decision = "inconclusive"
        reason = (
            "Zero-variance bootstrap draw"
            if any(v is None for v in bounds.values())
            else "Paired uncertainty overlaps zero"
        )
    elif floor is not None and not gates["standalone"]:
        decision = "inconclusive"
        reason = (
            "Zero-variance bootstrap draw"
            if any(v is None for v in cand_bounds.values())
            else f"Standalone uncertainty overlaps min_{metric}"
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
    sensitivity = compare(base, trial, policy, _quantile=policy["alpha"] / adjusted)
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
