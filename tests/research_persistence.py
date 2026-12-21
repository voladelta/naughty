"""Independent stationary null checks for the frozen midpoint HAC diagnostic."""

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from research_nulls import SKILL, wilson

N = 256
BLOCK = 48
MARKETS = {"iid": (1, 0.0), "ar80": (1, 0.8), "monthly": (21, 0.8)}


def oracle(lag, rho):
    """Exact SD of the two-half contrast under stationary seasonal AR innovations."""
    weights = np.repeat([-2 / N, 2 / N], N // 2)
    variance = weights @ weights
    for k in range(lag, N, lag):
        variance += 2 * rho ** (k // lag) * (weights[:-k] @ weights[k:])
    return 0.01 * math.sqrt(variance / (1 - rho**2))


def study(contrast, seed, count):
    """Use disjoint training and evaluation seeds. Pair innovations across markets."""
    results = {}
    for name, (lag, rho) in MARKETS.items():
        changes, errors = [], []
        for i in range(2 * count):
            x = np.random.default_rng(seed + i).normal(0, 0.01, N)
            x[:lag] /= math.sqrt(1 - rho**2)
            for k in range(lag, N):
                x[k] += rho * x[k - lag]
            left, right, se = contrast(x, BLOCK)
            if not math.isfinite(se) or se <= 0 or not math.isfinite(right - left):
                raise ValueError(f"Invalid contrast in {name}, seed {seed + i}")
            changes.append(right - left)
            errors.append(se)
        scores = np.abs(changes) / errors
        critical = float(np.sort(scores[:count])[math.ceil(0.95 * (count + 1)) - 1])
        test = scores[count:]
        alarms = int((test > 1.96).sum())
        adjusted = int((test > critical).sum())
        results[name] = {
            "oracle_se": oracle(lag, rho),
            "empirical_sd": float(np.std(changes[count:], ddof=1)),
            "mean_hac_se": float(np.mean(errors[count:])),
            "false_alarm_rate": alarms / count,
            "interval_95": wilson(alarms, count),
            "training_critical": critical,
            "calibrated_false_alarm_rate": adjusted / count,
            "calibrated_interval_95": wilson(adjusted, count),
        }
    return {"seed": seed, "per_split": count, "bars": N, "block": BLOCK, "markets": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=620000)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.replicates < 20:
        parser.error("Use a nonnegative seed and at least 20 replications per split")
    sys.path.insert(0, str(SKILL / "assets/research"))
    persistence_contrast = importlib.import_module("compare").persistence_contrast

    results = study(persistence_contrast, args.seed, args.replicates)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
