"""Paired marginal coverage study on frozen reference markets, before selection."""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np

import naughty as nt

PROCESSES = {
    "iid": (1, 0.0),
    "ar60": (1, 0.6),
    "ar80": (1, 0.8),
    "weekly": (5, 0.8),
    "monthly": (21, 0.8),
}
N = 256


def path(seed, name):
    lag, rho = PROCESSES[name]
    x = np.random.default_rng(seed).normal(0, 0.01, N + 128)
    if name == "monthly":
        x[:lag] /= math.sqrt(1 - rho**2)  # stationary, independent seasonal chains
    for t in range(lag, len(x)):
        x[t] += rho * x[t - lag]
    return x[128:]


def circular(x, length, seed, draws):
    # Independent reference on log growth. Against flat cash, exponentiation
    # preserves which side of zero each sampled mean falls on.
    sizes = np.full(math.ceil(len(x) / length), length)
    sizes[-1] = len(x) - (len(sizes) - 1) * length
    starts = np.random.default_rng(seed).integers(len(x), size=(draws, len(sizes)))
    prefix = np.r_[0.0, np.cumsum(np.tile(x, 2))]
    return prefix[starts + sizes] - prefix[starts]


def plugin_length(x):
    """Circular Politis-White flat-top plug-in with the corrected circular constant."""
    n = len(x)
    k = max(5, math.ceil(math.log10(n)))
    limit = min(n - 1, math.ceil(math.sqrt(n)) + k)
    z = x - x.mean()
    gamma = np.array([z[i:] @ z[: n - i] / n for i in range(limit + 1)])
    if not gamma[0]:
        return 1
    quiet = abs(gamma / gamma[0]) < 2 * math.sqrt(math.log10(n) / n)
    m = limit
    for lag in range(limit - k + 1):
        if quiet[lag + 1 : lag + 1 + k].all():
            m = min(limit, 2 * max(1, lag))
            break
    lags = np.arange(1, m + 1)
    weights = np.minimum(1.0, 2 * (1 - lags / m))
    g = 2 * (lags * weights) @ gamma[1 : m + 1]
    long_run = gamma[0] + 2 * weights @ gamma[1 : m + 1]
    cap = math.ceil(min(3 * math.sqrt(n), n / 3))
    return min(cap, max(1, round((1.5 * n * (g / long_run) ** 2) ** (1 / 3)))) if long_run else cap


def sensitivities(x, sums, q):
    # Fixed 16-bar circular block-t. Studentize each draw with its own
    # block means, using nonoverlapping blocks for the original statistic.
    blocks = sums / 16
    count = blocks.shape[1]
    se = blocks.std(axis=1, ddof=1) / math.sqrt(count)
    if np.any(se <= 0):
        raise ValueError("Degenerate studentized draw")
    pivot = (blocks.mean(axis=1) - x.mean()) / se
    original = x.reshape(count, 16).mean(axis=1).std(ddof=1) / math.sqrt(count)
    # Bartlett HAC lag 15, normal approximation to the mean.
    z = x - x.mean()
    variance = z @ z + 2 * sum((1 - i / 16) * (z[i:] @ z[:-i]) for i in range(1, 16))
    if variance <= 0:
        raise ValueError("Degenerate HAC variance")
    critical = np.array([NormalDist().inv_cdf(1 - p) for p in q])
    return {
        "block_t16": x.mean() - np.quantile(pivot, 1 - q) * original,
        "hac15": x.mean() - critical * math.sqrt(variance) / len(x),
    }


def measure(task):
    seed, name, draws = task
    row = {"seed": seed, "market": name}
    try:
        x = path(seed, name)
        profile = nt.validation.dependence_profile(x)
        auto = profile["block_length"]
        row["scan_through"] = profile["scan_through"]
        row["detected_lags"] = profile["detected_lags"]
        row["plugin"] = plugin_length(x)
        row["auto"] = auto
        bounds = {}
        q = np.array([0.05, 0.025])
        lengths = {"4": 4, "16": 16, "auto": auto, "plugin": row["plugin"]}
        lag, rho = PROCESSES[name]
        if name == "monthly":
            lengths["declared"] = nt.validation.dependence_block_length(x, known_lags=[lag])
            # Exact Gaussian benchmark, with finite-sample pair counts.
            pairs = N + 2 * sum((N - h) * rho ** (h // lag) for h in range(lag, N, lag))
            row["oracle_se"] = 0.01 * math.sqrt(pairs / (1 - rho**2)) / N
            bounds["oracle"] = x.mean() - row["oracle_se"] * np.array(
                [NormalDist().inv_cdf(1 - p) for p in q]
            )
        for key, length in lengths.items():
            sums = circular(x, length, seed, draws)
            if key == "16":
                bounds.update(sensitivities(x, sums, q))
            # Interpolate in CAGR space as the campaign does, then return
            # the equivalent per-bar log bound for comparison with HAC.
            growth = np.expm1(sums.sum(axis=1) * (365.25 / N))
            bounds[key] = np.log1p(np.quantile(growth, q)) / 365.25
        bounds["combined"] = np.minimum.reduce([bounds[k] for k in ("4", "16", "auto")])
        row["bounds"] = {k: v.tolist() for k, v in bounds.items()}
        json.dumps(row, allow_nan=False)
    except Exception as exc:
        return {"seed": seed, "market": name, "error": repr(exc)}
    return row


def summarize(rows):
    report = {}
    for name, (lag, rho) in PROCESSES.items():
        subset = [r for r in rows if r["market"] == name]
        ok = [r for r in subset if "bounds" in r]
        n = len(ok)
        cell = report[name] = {"attempts": len(subset), "failures": len(subset) - n}
        if not n:
            continue
        cell["median_auto"] = float(np.median([r["auto"] for r in ok]))
        cell["detected"] = sum(bool(r["detected_lags"]) for r in ok)
        detected = [r for r in ok if lag in r["detected_lags"]] if rho else []
        cell["injected_hits"] = len(detected) if rho else None
        cell["injected_rate"] = len(detected) / n if rho else None
        cell["iid_false_rate"] = cell["detected"] / n if not rho else None
        cell["harmonic_rates"] = {
            str(k): sum(k in r["detected_lags"] for r in ok) / n
            for k in (2 * lag, 3 * lag)
            if rho and k <= ok[0]["scan_through"]
        }
        cell["median_last_detection"] = float(
            np.median([max(r["detected_lags"], default=0) for r in ok])
        )
        cell["median_plugin"] = float(np.median([r["plugin"] for r in ok]))
        for j, confidence in enumerate((0.95, 0.975)):
            rates = cell[str(confidence)] = {}
            cell.setdefault("coverage_given_injected_detection", {})[str(confidence)] = (
                sum(r["bounds"]["auto"][j] <= 0 for r in detected) / len(detected)
                if detected
                else None
            )
            for k in ok[0]["bounds"]:
                hits = sum(r["bounds"][k][j] <= 0 for r in ok)
                p = hits / n
                z = 1.96
                center = (p + z * z / (2 * n)) / (1 + z * z / n)
                half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
                rates[k] = {
                    "hits": hits,
                    "empirical": p,
                    "interval": [center - half, center + half],
                    "insufficient_evidence": center + half < confidence - 0.02,
                    "undercoverage_risk": p < confidence - 0.02 and center + half < confidence,
                }
    return report


# Hits on 1,000 shared paths per market at 95% and 97.5%, respectively.
PREVIOUS = {"iid": (935, 968), "ar60": (914, 949), "ar80": (893, 933), "weekly": (733, 764)}
FROZEN = {
    "iid": (937, 970),
    "ar60": (914, 946),
    "ar80": (891, 928),
    "weekly": (795, 839),
    "monthly": (698, 732),
}


def regression(report):
    failures = [name + " missing" for name in PROCESSES.keys() - report.keys()]
    for name, cell in report.items():
        if cell["failures"] or cell["attempts"] != 1000:
            failures.append(name + " incomplete")
            continue
        for j, level in enumerate(("0.95", "0.975")):
            result = cell[level]["auto"]
            if name in PREVIOUS:
                result["delta_hits_187ed66"] = result["hits"] - PREVIOUS[name][j]
            result["delta_hits_frozen"] = result["hits"] - FROZEN[name][j]
            if min(result["delta_hits_frozen"], result.get("delta_hits_187ed66", 0)) < -5:
                failures.append(f"{name} at {level} lost over five covered seeds")
            if name == "iid" and result["empirical"] < float(level) - 0.02:
                failures.append(f"IID coverage below absolute floor at {level}")
            if name == "monthly" and (
                cell[level]["oracle"]["empirical"] < float(level) - 0.02
                or cell[level]["declared"]["hits"] < (701, 723)[j]
            ):
                failures.append(f"Monthly oracle or declared-lag coverage regressed at {level}")
        if name == "iid":
            if cell["iid_false_rate"] > 0.04:
                failures.append("Excess IID false detections")
        elif cell["injected_hits"] < 990:
            failures.append(f"{name} missed injected lag {PROCESSES[name][0]}")
        if name == "weekly" and (
            cell["median_auto"] < 25
            or cell["median_last_detection"] < 15
            or min(cell["harmonic_rates"].get(k, 0) for k in ("10", "15")) < 0.98
        ):
            failures.append("Weekly harmonics or estimated horizon regressed")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--seed", type=int, default=101000)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regression and (args.seed, args.replicates, args.draws) != (101000, 1000, 2000):
        parser.error("Regression requires the frozen seed range and draw count")
    if min(args.replicates, args.draws, args.workers) < 1 or args.seed < 0:
        parser.error("Use positive counts and nonnegative seed")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[key] = "1"
    jobs = [
        (i, k, args.draws) for i in range(args.seed, args.seed + args.replicates) for k in PROCESSES
    ]
    rows = []
    with (
        ProcessPoolExecutor(args.workers) as pool,
        args.output.with_suffix(".rows.jsonl").open("w") as log,
    ):
        for row in pool.map(measure, jobs, chunksize=8):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
    report = summarize(rows)
    failures = regression(report) if args.regression else []
    for name, cell in report.items():
        for level in ("0.95", "0.975"):
            if level in cell and cell[level]["auto"]["undercoverage_risk"]:
                print(
                    f"::warning::Undercoverage risk {name} nominal {level} "
                    f"observed {cell[level]['auto']['empirical']}"
                )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if failures:
        raise SystemExit(", ".join(failures))
    if any(c["failures"] for c in report.values()):
        raise SystemExit("Failed paths. See per-seed log.")
