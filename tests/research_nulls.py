"""Offline, seeded operating-characteristic experiments for the shipped research campaign."""

import argparse
import hashlib
import importlib
import io
import json
import math
import os
import platform
import runpy
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir, redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

import naughty as nt

SKILL = Path(__file__).resolve().parents[1] / ".agents/skills/naughty"
CASES = ("iid", "drift", "ar", "cluster", "random_signal", "identical", "weak_edge", "lookahead")
WARM, DEV, TEST = 16, 256, 128
START = datetime(2020, 1, 1, tzinfo=UTC)


def market(case, seed, budget):
    # Independent streams by case and replicate. Pair the budgets within a replicate.
    prices, signals = np.random.SeedSequence([seed, CASES.index(case)]).spawn(2)
    n = WARM + DEV + TEST
    noise = np.random.default_rng(prices).standard_normal(n)
    x = noise * 0.01
    if case == "drift":
        x += 0.0006
    elif case == "ar":
        for i in range(1, n):
            x[i] += 0.6 * x[i - 1]
    elif case == "cluster":
        for i in range(1, n):
            x[i] = noise[i] * math.sqrt(0.00001 + 0.9 * x[i - 1] ** 2)
    fields = {}
    for j, child in enumerate(signals.spawn(budget)):
        rng = np.random.default_rng(child)
        signal = rng.choice([-1.0, 1.0], n)
        if case != "random_signal":
            signal = np.repeat(signal, 8)[:n]
        if case == "weak_edge" and j == 0:
            x[1:] += 0.001 * signal[:-1]
        if case == "lookahead":
            signal = np.sign(np.roll(x, -1))
        fields[f"feature{j}"] = signal
    close = 100 * np.cumprod(1 + x)
    times = pl.datetime_range(START, START + timedelta(days=n - 1), interval="1d", eager=True)
    bars = pl.DataFrame(
        {
            "timestamp": times,
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": np.full(n, 10000.0),
            **fields,
            "published_ns": times.dt.epoch("ns") + int(case == "lookahead") * 86400_000_000_000,
        }
    )
    return bars, x[WARM : WARM + DEV]


def strategy(j):
    if j is None:
        return (
            "import naughty as nt\n"
            "strategy=nt.Strategy('passive').long(enter=nt.close>0).size(qty=1)\n"
        )
    return (
        "import naughty as nt\n"
        + f"s=nt.stream('feature{j}')\n"
        + f"strategy=nt.Strategy('v{j}').long(enter=s>0,exit=s<0).size(qty=2)\n"
    )


def coverage(cmp, sample, policy):
    # Separate reference experiment: observed shocks as log returns vs flat cash.
    # The population mean log return is known exactly (symmetric for the zero-drift cases).
    pair = np.column_stack((np.zeros(DEV), np.expm1(sample)))
    return {
        str(b): cmp.bootstrap_bounds(pair, b, 365.25, policy, quantile=0.05, years=DEV / 365.25)[0]
        for b in policy["block_bars"]
    }


def experiment(task):
    case, seed, budget = task
    with tempfile.TemporaryDirectory() as temp, chdir(temp):
        shutil.copytree(
            SKILL / "assets/research",
            ".",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        # Each worker reuses engine imports. Reload only the copied, directory-bound harness.
        for name in ("campaign", "evaluate", "compare", "integrity"):
            sys.modules.pop(name, None)
        sys.path.insert(0, temp)
        campaign = importlib.import_module("campaign")
        sys.path.pop(0)
        cmp = sys.modules["compare"]
        bars, sample = market(case, seed, budget)
        dev = Path("development.parquet")
        bars.head(WARM + DEV).write_parquet(dev)
        bars.slice(DEV).write_parquet("sealed.parquet")
        config = json.loads(Path("manifest.json").read_text())
        config.update(
            timeframe="1d",
            venue="EQUITY",
            settle_funding=False,
            capital=1000,
            sha256=hashlib.sha256(dev.read_bytes()).hexdigest(),
            score_start=bars["timestamp"][WARM].isoformat(),
            holdout_start=bars["timestamp"][WARM + DEV].isoformat(),
            point_in_time=["published_ns"],
            mechanism="Synthetic directional prediction",
            fees={"maker": 0.00005, "taker": 0.00005},
            robustness={"cost_multipliers": [2]},
            holdout_constraints={"min_cagr": 0},
        )
        Path("manifest.json").write_text(json.dumps(config))
        policy = {
            "budget": budget,
            "objective": "maximize_cagr",
            "min_cagr": 0,
            "min_cagr_gain": 0,
            "constraints": {"max_drawdown": 1},
            "max_drawdown_increase": 1,
            "min_trades": 1,
            "fold_starts": [],
            "min_fold_wins": 2,
            "prior_trials_including_baseline": 1,
            "block_bars": [4, 16],
            "draws": 1000 * (1 + budget),
            "seed": seed,
            "alpha": 0.05,
        }
        Path("gates.json").write_text(json.dumps(policy))

        def cli(*args):
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(io.StringIO()):
                sys.argv = ["campaign.py", *args]
                campaign.main()
            return json.loads(output.getvalue())

        row = {"case": case, "seed": seed, "budget": budget, "selected": None, "promoted": False}
        path = Path("variant.py")
        path.write_text(strategy(None))
        if case == "lookahead":
            try:
                cli("init", str(path))
            except ValueError as exc:
                if "Future information in published_ns" not in str(exc):
                    raise
                return {**row, "leakage_rejected": True}
            raise AssertionError("Known future feature entered the campaign")
        cli("init", str(path))
        row["reference_lower"] = coverage(cmp, sample, policy)
        candidates = []
        for j in range(budget):
            path.write_text(strategy(None if case == "identical" else j))
            result = cli("run", str(path), f"Synthetic variant {j}")
            report = result["comparison"]
            if report["signal_verification"] != "matched":
                raise AssertionError(report["signal_verification"])
            if report["eligibility"] == "review":
                candidates.append((report["cagr"][1] - report["cagr"][0], result["trial"]))
        row["discoveries"] = len(candidates)
        truth = "T001" if case == "weak_edge" else None
        row["false_discovery_proportion"] = sum(t != truth for _, t in candidates) / max(
            1, len(candidates)
        )
        if case == "identical" and candidates:
            raise AssertionError("Identical variant selected")
        if not candidates:
            return row
        gain, trial = max(candidates, key=lambda pair: pair[0])
        row.update(selected=trial, development_gain=gain)
        cli("recheck", trial, "--extra-trials", "0")
        cli("holdout", trial, "sealed.parquet", "--extra-trials", "0")
        cli("holdout", "T000", "sealed.parquet")

        def cagr(name):
            return campaign.load_trial(Path("holdout_eval") / name)[0]["diagnostics"]["cagr"]

        row["holdout_gain"] = cagr(trial) - cagr("T000")
        # Test-only reviewer. Give every subjective gate a favorable verdict except
        # when the prespecified held-out passive comparison fails.
        for topic in ("rationale", "control", "search", "robustness", "unseen"):
            evidence = dict.fromkeys(
                ("parameters", "alternative_samples", "execution", "point_in_time"),
                "Synthetic calibration fixture",
            )
            Path("fixture.json").write_text(json.dumps(evidence))
            verdict = "reject" if topic == "unseen" and row["holdout_gain"] <= 0 else "accept"
            cli("attest", trial, topic, verdict, "fixture.json", "--reviewer", "synthetic-fixture")
        runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"](Path.cwd())
        audit = cli("audit", "--registry", "registry.sqlite3")
        if audit["promotion"] == "pending":
            raise AssertionError(audit)
        row["promoted"] = audit["promotion"] == "eligible"
        return row


def summarize(rows):
    case = rows[0]["case"]
    n = len(rows)
    if case == "lookahead":
        return {"n": n, "leakage_rejected": sum(r["leakage_rejected"] for r in rows)}
    selected = [r for r in rows if r["selected"]]
    truth = "T001" if case == "weak_edge" else None
    target = math.expm1(365.25 * (0.0006 if case == "drift" else 0))
    return {
        "n": n,
        "selected": len(selected),
        "false_discovery_rate": sum(r["false_discovery_proportion"] for r in rows) / n,
        "promotions": sum(r["promoted"] for r in rows),
        "false_selection_rate": sum(r["selected"] != truth for r in selected) / n,
        "false_promotion_rate": sum(r["promoted"] and r["selected"] != truth for r in selected) / n,
        "selection_power": sum(r["selected"] == truth for r in selected) / n if truth else None,
        "promotion_power": sum(r["promoted"] and r["selected"] == truth for r in selected) / n
        if truth
        else None,
        "mean_gain_decay": float(
            np.mean([r["development_gain"] - r["holdout_gain"] for r in selected])
        )
        if selected
        else None,
        "reference_coverage": {
            b: sum(r["reference_lower"][b] <= target for r in rows) / n for b in ("4", "16")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=81000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.replicates, args.workers, *args.budgets) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative seed")
    for key in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    tasks = [
        (case, args.seed + i, b)
        for case in CASES
        for b in args.budgets
        for i in range(args.replicates)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(experiment, tasks))
    summary = {
        f"{case}/{b}": summarize([r for r in rows if r["case"] == case and r["budget"] == b])
        for case in CASES
        for b in args.budgets
    }
    result = {
        "python": platform.python_version(),
        "naughty": nt.__version__,
        "numpy": np.__version__,
        "polars": pl.__version__,
        "summary": summary,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
