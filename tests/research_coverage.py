"""Calibrate one-sided campaign growth bounds on independent synthetic paths."""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import naughty as nt
from research_nulls import DEV, SKILL, market

sys.path.insert(0, str(SKILL / "assets/research"))
import compare

sys.path.pop(0)


def sample(task):
    seed, rho, draws = task
    try:
        case = "iid" if rho == 0 else "ar"
        _, x = market(case, seed, 1, rho=rho)
        pair = np.column_stack((np.zeros(DEV), np.expm1(x)))
        auto = nt.validation.dependence_block_length(x)
        results = {}
        for method in ("circular", "stationary", "moving"):
            policy = {
                "objective": "maximize_cagr",
                "bootstrap_method": method,
                "seed": seed,
                "draws": draws,
            }
            for length in (4, 16, 32, 64, "auto"):
                block = auto if length == "auto" else length
                lower, _ = compare.bootstrap_bounds(
                    pair, block, 365.25, policy, quantile=0.05, years=DEV / 365.25
                )
                if lower is None or not math.isfinite(lower):
                    return {"seed": seed, "rho": rho, "error": f"Invalid bound {method}/{length}"}
                results[f"{method}/{length}"] = lower
    except Exception as exc:
        return {"seed": seed, "rho": rho, "error": repr(exc)}
    return {"seed": seed, "rho": rho, "auto": auto, "bounds": results}


def summarize(rows):
    ok = [r for r in rows if "bounds" in r]
    result = {"attempts": len(rows), "failures": len(rows) - len(ok), "nominal": 0.95, "cells": {}}
    if not ok:
        return result
    result["median_auto"] = float(np.median([r["auto"] for r in ok]))
    for key in ok[0]["bounds"]:
        p = sum(r["bounds"][key] <= 0 for r in ok) / len(ok)
        # Two-sided Wilson interval for independent market replications.
        z, n = 1.96, len(ok)
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        result["cells"][key] = {
            "empirical": p,
            "interval": [center - half, center + half],
            "flag": p < 0.93 and center + half < 0.95,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=91200)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--rho", type=float, nargs="+", default=[0.0, 0.6])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fail-on-flag", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.seed < 0
        or min(args.replicates, args.draws, args.workers) < 1
        or not all(abs(r) < 1 for r in args.rho)
    ):
        parser.error("Use positive counts and stationary AR coefficients")
    if len(set(args.rho)) != len(args.rho):
        parser.error("Repeated coefficients would double-count seeds")
    for key in ("OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    jobs = [
        (i, r, args.draws) for i in range(args.seed, args.seed + args.replicates) for r in args.rho
    ]
    with (
        ProcessPoolExecutor(args.workers) as pool,
        args.output.with_suffix(".rows.jsonl").open("w") as log,
    ):
        rows = []
        for row in pool.map(sample, jobs, chunksize=4):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
    report = {str(r): summarize([row for row in rows if row["rho"] == r]) for r in args.rho}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(v["failures"] for v in report.values()):
        raise SystemExit("Incomplete calibration. See the per-seed log.")
    if args.fail_on_flag and any(c["flag"] for v in report.values() for c in v["cells"].values()):
        raise SystemExit("Material undercoverage. See flagged cells in the report.")
