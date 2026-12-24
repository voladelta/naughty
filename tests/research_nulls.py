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
import traceback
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


def market(
    case,
    seed,
    budget,
    *,
    dev=DEV,
    bps=10,
    rho=None,
    lag=1,
    persistence=8,
    correlation=0.0,
    adaptive=False,
    regime=None,
):
    # Independent streams by case and replicate. Pair the budgets within a replicate.
    prices, signals = np.random.SeedSequence([seed, CASES.index(case)]).spawn(2)
    n = WARM + dev + TEST
    noise = np.random.default_rng(prices).standard_normal(n)
    x = noise * 0.01
    if case == "drift":
        x += 0.0006
    elif case == "ar" or rho:
        coefficient = 0.6 if rho is None else rho
        for i in range(lag, n):
            x[i] += coefficient * x[i - lag]
    elif case == "cluster":
        for i in range(1, n):
            x[i] = noise[i] * math.sqrt(0.00001 + 0.9 * x[i - 1] ** 2)
    if regime == "volatility":
        x[WARM + dev // 2 :] *= 3
    fields = {}
    for j, child in enumerate(signals.spawn(budget)):
        rng = np.random.default_rng(child)
        signal = rng.choice([-1.0, 1.0], n)
        if case != "random_signal":
            signal = np.repeat(signal, persistence)[:n]
        if j and correlation:
            copy = np.repeat(rng.random(n) < correlation, persistence)[:n]
            signal = np.where(copy, fields["feature0"], signal)
        if adaptive and j:
            fields[f"switch{j}"] = np.repeat(rng.choice([-1.0, 1.0], n), persistence)[:n]
        if case == "weak_edge" and j == 0:
            strength = np.full(n, bps / 10000)
            if regime == "disappear":
                strength[WARM + dev // 2 :] = 0
            elif regime == "reverse":
                strength[WARM + dev :] *= -1
            elif regime == "intermittent":
                strength[((np.arange(n) - WARM) // 64) % 2 == 1] = 0
            x[1:] += strength[1:] * signal[:-1]
        if case == "lookahead":
            signal = np.sign(np.roll(x, -1))
        fields[f"feature{j}"] = signal
    # ARCH innovations are log returns, with conditional mean log growth zero.
    # No clipping or rejection of extreme negative simple returns.
    if case == "cluster":
        with np.errstate(over="raise", under="raise", invalid="raise"):
            close = 100 * np.exp(np.cumsum(x))
    else:
        close = 100 * np.cumprod(1 + x)
    times = pl.datetime_range(START, START + timedelta(days=n - 1), interval="1d", eager=True)
    bars = pl.DataFrame(
        {
            "timestamp": times,
            "open": close,
            "high": close + 0.1,
            "low": np.maximum(close - 0.1, close * 0.5),
            "close": close,
            "volume": np.full(n, 10000.0),
            **fields,
            "published_ns": times.dt.epoch("ns") + int(case == "lookahead") * 86400_000_000_000,
        }
    )
    return bars, x[WARM : WARM + dev]


def strategy(j, expression=None):
    if j is None:
        return (
            "import naughty as nt\n"
            "strategy=nt.Strategy('passive').long(enter=nt.close>0).size(qty=1)\n"
        )
    expression = expression or f"nt.stream('feature{j}')"
    return (
        "import naughty as nt\n"
        + f"s={expression}\n"
        + f"strategy=nt.Strategy('v{j}').long(enter=s>0,exit=s<0).size(qty=2)\n"
    )


def coverage(cmp, sample, policy):
    # Separate reference experiment: observed shocks as log returns vs flat cash.
    # The population mean log return is known exactly (symmetric for the zero-drift cases).
    pair = np.column_stack((np.zeros(len(sample)), np.expm1(sample)))
    return {
        str(b): cmp.bootstrap_bounds(
            pair, b, 365.25, policy, quantile=0.05, years=len(sample) / 365.25
        )[0]
        for b in policy["block_bars"]
    }


def experiment(task):
    case, seed, budget, design = task
    dev_length = design.get("dev", DEV)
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
        bars, sample = market(
            case, seed, budget, **{k: v for k, v in design.items() if k != "stop_first"}
        )
        dev = Path("development.parquet")
        bars.head(WARM + dev_length).write_parquet(dev)
        bars.slice(dev_length).write_parquet("sealed.parquet")
        config = json.loads(Path("manifest.json").read_text())
        config.update(
            timeframe="1d",
            venue="EQUITY",
            settle_funding=False,
            capital=1000,
            sha256=hashlib.sha256(dev.read_bytes()).hexdigest(),
            score_start=bars["timestamp"][WARM].isoformat(),
            holdout_start=bars["timestamp"][WARM + dev_length].isoformat(),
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
        if "lag" in design:
            policy.update(known_lags=[design["lag"]], dependence_block=True)
        Path("gates.json").write_text(json.dumps(policy))

        def cli(*args):
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(io.StringIO()):
                sys.argv = ["campaign.py", *args]
                campaign.main()
            return json.loads(output.getvalue())

        row: dict[str, object] = {
            "design": design,
            "case": case,
            "seed": seed,
            "budget": budget,
            "selected": None,
            "promoted": False,
        }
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
        if "regime" in design:
            # Generator diagnostics only, never inputs to search or the reviewer.
            aligned = bars["feature0"].to_numpy()[WARM - 1 : WARM - 1 + dev_length] * sample
            row["quarter_signal_bps"] = [float(v.mean() * 1e4) for v in np.array_split(aligned, 4)]
            left, right = np.array_split(sample, 2)
            row["volatility_ratio"] = float(right.std() / left.std())
        candidates = []
        history = []
        feedback: list[dict[str, float]] = []
        statuses: list[str] = []
        for j in range(budget):
            expression = f"nt.stream('feature{j}')"
            if design.get("adaptive") and j:
                # Mutate the strongest previous development result. Reverse the
                # inherited signal if even the leader lost to passive exposure.
                k = max(range(j), key=lambda i: history[i][0])
                gain, parent = history[k]
                sign = 1.0 if gain >= 0 else -1.0
                expression = (
                    f"nt.when(nt.stream('switch{j}')>0,{expression}).otherwise(({parent})*{sign})"
                )
                feedback.append({"parent": k, "sign": sign})
            path.write_text(strategy(None if case == "identical" else j, expression))
            result = cli("run", str(path), f"Synthetic variant {j}")
            report = result["comparison"]
            if report["signal_verification"] != "matched":
                raise AssertionError(report["signal_verification"])
            statuses.append(report["inference_status"])
            if "regime" in design and j == 0:
                # Fixed signal vs passive, including losers. Never feed the
                # synthetic change point into candidate selection.
                row["recent_minus_historical"] = report["edge_persistence"][
                    "recent_minus_historical"
                ]
                row["quarter_cagr_gain"] = [right - left for left, right in report["folds"]]
            history.append((report["cagr"][1] - report["cagr"][0], expression))
            if report["eligibility"] == "review":
                candidates.append((report["cagr"][1] - report["cagr"][0], result["trial"]))
                if design.get("stop_first"):
                    break
        if feedback:
            row["feedback"] = feedback
        if statuses:
            row["inference"] = statuses
        row["attempted_candidates"] = len(history)
        row["discoveries"] = len(candidates)
        truth = "T001" if case == "weak_edge" and design.get("bps", 10) > 0 else None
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

        holdout_gain = cagr(trial) - cagr("T000")
        row["holdout_gain"] = holdout_gain
        # Test-only reviewer. Give every subjective gate a favorable verdict except
        # when the prespecified held-out passive comparison fails.
        inference = cli("status")["inference_record"]
        for topic in ("rationale", "control", "search", "robustness", "unseen"):
            evidence: dict[str, object] = dict.fromkeys(
                ("parameters", "alternative_samples", "execution", "point_in_time", "inference"),
                "Synthetic calibration fixture",
            )
            evidence["inference"] = dict(
                inference,
                decision="override",
                justification="Synthetic campaign measures selection without a calibration veto",
            )
            Path("fixture.json").write_text(json.dumps(evidence))
            verdict = "reject" if topic == "unseen" and holdout_gain <= 0 else "accept"
            cli("attest", trial, topic, verdict, "fixture.json", "--reviewer", "synthetic-fixture")
        runpy.run_path(str(SKILL / "scripts/research_registry.py"))["refresh"](Path.cwd())
        audit = cli("audit", "--registry", "registry.sqlite3")
        if audit["promotion"] == "pending":
            raise AssertionError(audit)
        row["promoted"] = audit["promotion"] == "eligible"
        return row


def attempt(task):
    try:
        row = experiment(task)
        json.dumps(row, allow_nan=False)
    except (Exception, SystemExit) as exc:
        case, seed, budget, design = task
        return {
            "case": case,
            "seed": seed,
            "budget": budget,
            "design": design,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
    return row


def summarize(rows):
    valid = [r for r in rows if "error" not in r]
    return {
        "attempted": len(rows),
        "failures": len(rows) - len(valid),
        **(_rates(valid) if valid else {"n": 0}),
    }


def wilson(hits, n):
    p = hits / n
    z = 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def _rates(rows):
    case = rows[0]["case"]
    n = len(rows)
    if case == "lookahead":
        return {"n": n, "leakage_rejected": sum(r["leakage_rejected"] for r in rows)}
    selected = [r for r in rows if r["selected"]]
    truth = "T001" if case == "weak_edge" and rows[0]["design"].get("bps", 10) > 0 else None
    regime = rows[0]["design"].get("regime")
    # The development signal may have disappeared by the time of promotion.
    persistent = None if regime in ("disappear", "reverse") else truth
    target = math.expm1(365.25 * (0.0006 if case == "drift" else 0))
    return {
        "n": n,
        "selected": len(selected),
        **(
            {
                "quarter_signal_bps": np.mean(
                    [r["quarter_signal_bps"] for r in rows], axis=0
                ).tolist(),
                "mean_quarter_cagr_gain": np.mean(
                    [r["quarter_cagr_gain"] for r in rows], axis=0
                ).tolist(),
                "mean_recent_change_bps": float(
                    np.mean([r["recent_minus_historical"] for r in rows]) * 1e4
                ),
                "lost_last_two_folds": sum(max(r["quarter_cagr_gain"][-2:]) <= 0 for r in rows),
                "median_volatility_ratio": float(np.median([r["volatility_ratio"] for r in rows])),
                "holdout_outperformance": sum(r["holdout_gain"] > 0 for r in selected),
            }
            if regime
            else {}
        ),
        "mean_attempted_candidates": sum(r["attempted_candidates"] for r in rows) / n,
        "intervals_95": {
            "false_selection": wilson(sum(r["selected"] != truth for r in selected), n),
            "false_promotion": wilson(
                sum(r["promoted"] and r["selected"] != persistent for r in selected), n
            ),
            "selection_power": wilson(sum(r["selected"] == truth for r in selected), n)
            if truth
            else None,
            "promotion_power": wilson(
                sum(r["promoted"] and r["selected"] == persistent for r in selected), n
            )
            if persistent
            else None,
        },
        "false_discovery_rate": sum(r["false_discovery_proportion"] for r in rows) / n,
        "promotions": sum(r["promoted"] for r in rows),
        "false_selection_rate": sum(r["selected"] != truth for r in selected) / n,
        "false_promotion_rate": sum(r["promoted"] and r["selected"] != persistent for r in selected)
        / n,
        "selection_power": sum(r["selected"] == truth for r in selected) / n if truth else None,
        "promotion_power": sum(r["promoted"] and r["selected"] == persistent for r in selected) / n
        if persistent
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


def designs(stage, budgets):
    if stage == "classic":
        for case in CASES:
            for b in budgets:
                yield f"{case}/{b}", case, b, {}
    elif stage == "power":
        for dev in (256, 512, 1024, 2048):
            for bps in (0, 2, 5, 10, 20, 40):
                yield f"{dev}/{bps}", "weak_edge", 1, {"bps": bps, "dev": dev}
    elif stage == "breaks":
        for b in budgets:
            for regime in ("stable", "disappear", "reverse", "volatility", "intermittent"):
                yield f"{regime}/{b}", "weak_edge", b, {"regime": regime, "bps": 20}
    elif stage == "seasonal":
        for b in budgets:
            yield f"weekly/{b}", "ar", b, {"lag": 5, "rho": 0.8}
            yield f"monthly/{b}", "ar", b, {"lag": 21, "rho": 0.8}
    elif stage == "stopping":
        for b in budgets:
            for stop in (False, True):
                yield f"{b}/{stop}", "iid", b, {"adaptive": True, "stop_first": stop}
    elif stage == "adaptive":
        for b in budgets:
            for adaptive in (False, True):
                yield f"{b}/{adaptive}", "iid", b, {"adaptive": adaptive}
    else:
        # One factor at a time. Correlation and budget challenges use the null,
        # so a proxy for a true signal is never mislabeled a false discovery.
        for b in (1, 4, 16, 64):
            yield f"budget/{b}", "iid", b, {}
        for rho in (0, 0.2, 0.4, 0.6, 0.8):
            yield f"rho/{rho}", "iid", 4, {"rho": rho}
        for persistence in (1, 5, 20, 60):
            yield f"persistence/{persistence}", "weak_edge", 1, {"persistence": persistence}
        for correlation in (0, 0.5, 0.9, 0.99):
            yield f"correlation/{correlation}", "iid", 4, {"correlation": correlation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["classic", "power", "adaptive", "stopping", "seasonal", "breaks", "sensitivity"],
        default="classic",
    )
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=81000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.replicates, args.workers, *args.budgets) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative seed")
    if len(set(args.budgets)) != len(args.budgets):
        parser.error("Repeated budgets would double-count seeds")
    for key in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    cells = list(designs(args.stage, args.budgets))
    tasks = [
        (case, args.seed + i, b, design)
        for _, case, b, design in cells
        for i in range(args.replicates)
    ]
    rows = []
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        args.output.with_suffix(".rows.jsonl").open("w") as log,
    ):
        for row in pool.map(attempt, tasks):
            row["cell"] = cells[len(rows) // args.replicates][0]
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
    summary = {name: summarize([r for r in rows if r["cell"] == name]) for name, *_ in cells}
    result = {
        "stage": args.stage,
        "python": platform.python_version(),
        "naughty": nt.__version__,
        "numpy": np.__version__,
        "polars": pl.__version__,
        "summary": summary,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if any("error" in r for r in rows):
        raise SystemExit("Incomplete experiments. See per-seed errors in output.")
