"""Evidence-bound manual reviews and research promotion checks."""

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from evaluate import is_finite_number, metadata_digest, require_trade_count

import naughty as nt
from naughty.expr import InvalidExprError

TOPICS = ("signals", "holdout_signals", "rationale", "control", "search", "robustness", "unseen")


def initialize(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE calibration_failures(
        trial TEXT PRIMARY KEY, checkpoint TEXT NOT NULL,
        recorded TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("""CREATE TABLE reviews(
        trial TEXT, topic TEXT, result TEXT, verdict TEXT, reviewer TEXT, evidence TEXT,
        recorded TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(trial, topic))""")
    db.execute("""CREATE TABLE inspections(
        trial TEXT, snapshot TEXT, extra INTEGER, recorded TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("""CREATE TABLE resolutions(
        inspection INTEGER PRIMARY KEY, decision TEXT NOT NULL, reviewer TEXT, evidence TEXT,
        recorded TEXT DEFAULT CURRENT_TIMESTAMP)""")
    for table in (
        "calibration_failures",
        "resolutions",
        "protocol",
        "trials",
        "holdout",
        "closing_counts",
        "external_counts",
        "reviews",
        "inspections",
    ):
        # Permit only the single pending -> terminal transition in reservation tables.
        condition = ""
        if table in ("trials", "holdout"):
            identity = (
                "OLD.id IS NOT NEW.id OR OLD.source IS NOT NEW.source"
                if table == "trials"
                else (
                    "OLD.trial_id IS NOT NEW.trial_id OR "
                    "OLD.holdout_sha256 IS NOT NEW.holdout_sha256"
                )
            )
            condition = f"""WHEN {identity} OR OLD.finished IS NOT NULL OR NEW.finished IS NULL
                OR json_extract(OLD.record,'$.decision') IS NOT 'pending'
                OR json_extract(NEW.record,'$.decision') IS 'pending'"""
        db.execute(f"""CREATE TRIGGER protect_row_{table} BEFORE INSERT ON {table}
            WHEN EXISTS(SELECT 1 FROM {table} WHERE rowid=NEW.rowid)
            BEGIN SELECT RAISE(ABORT,'Immutable campaign history'); END""")
        for action in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER protect_{table}_{action} BEFORE {action} ON {table}
                {condition if action == "UPDATE" else ""}
                BEGIN SELECT RAISE(ABORT,'Immutable campaign history'); END""")
    for table, key in (
        ("calibration_failures", "trial"),
        ("trials", "id"),
        ("holdout", "trial_id"),
        ("reviews", "trial,topic"),
        ("protocol", ""),
    ):
        where = (
            f"WHERE ({key}) = (" + ",".join(f"NEW.{k}" for k in key.split(",")) + ")" if key else ""
        )
        db.execute(f"""CREATE TRIGGER prevent_replace_{table} BEFORE INSERT ON {table}
            WHEN EXISTS(SELECT 1 FROM {table} {where})
            BEGIN SELECT RAISE(ABORT,'Immutable campaign history'); END""")


def exposure_history(db):
    return [
        dict(
            zip(
                (
                    "id",
                    "trial",
                    "snapshot",
                    "extra",
                    "inspected",
                    "decision",
                    "reviewer",
                    "evidence",
                    "resolved",
                ),
                row,
                strict=True,
            )
        )
        for row in db.execute("""SELECT i.rowid,i.*,r.decision,r.reviewer,r.evidence,r.recorded
                FROM inspections i LEFT JOIN resolutions r ON i.rowid=r.inspection
                ORDER BY i.rowid""")
    ]


def state(history, holds):
    if any(item["decision"] == "retire" for item in history):
        return "retired"
    if any(item["decision"] is None for item in history):
        return "exposed"
    return "sealed" if holds else "development"


def check_exposure(history):
    if state(history, []) in ("exposed", "retired"):
        raise ValueError("Campaign exposed or retired. Adjudicate unresolved inspections first")


def adjudicate(db, args, history):
    if not any(r["id"] == args.inspection and r["decision"] is None for r in history):
        raise ValueError("Expected an unresolved inspection ID")
    evidence = args.evidence.read_text()
    if not args.reviewer.strip() or not evidence.strip():
        raise ValueError("Provide the reviewer and written exposure assessment")
    db.execute(
        "INSERT INTO resolutions(inspection,decision,reviewer,evidence) VALUES(?,?,?,?)",
        (args.inspection, args.decision, args.reviewer, evidence),
    )


def attach(db, records, holds):
    for trial, topic, result, verdict, reviewer, evidence, recorded in db.execute(
        "SELECT trial,topic,result,verdict,reviewer,evidence,recorded FROM reviews"
    ):
        scope = records if topic == "signals" else holds
        target = next((r for r in scope if r["trial_id"] == trial), None)
        if not target or target.get("artifacts", {}).get("result.json") != result:
            raise ValueError("Review does not match evidence")
        target.setdefault("reviews", {})[topic] = {
            "verdict": verdict,
            "reviewer": reviewer,
            "recorded": recorded,
            "evidence": evidence,
            "result": result,
        }


def attest(db, args, records, holds, load, manifest=None):
    if not args.reviewer.strip():
        raise ValueError("Identify the reviewer")
    evidence = args.evidence.read_text()
    if not evidence.strip():
        raise ValueError("Supply written evidence")
    details = {}
    if args.topic == "robustness" and args.verdict == "accept":
        details = json.loads(evidence)
        required = ("parameters", "alternative_samples", "execution", "point_in_time")
        if not isinstance(details, dict) or any(
            not isinstance(details.get(key), str) or not details[key].strip() for key in required
        ):
            raise ValueError(f"Missing robustness evidence for {required}")
    development = args.topic == "signals"
    scope = records if development else holds
    target = next((r for r in scope if r["trial_id"] == args.trial), None)
    if not target or target["decision"] == "calibration_pending" or not target.get("artifacts"):
        raise ValueError("Review requires completed evidence")
    if development and holds:
        raise ValueError("Development reviews closed after opening holdout")
    if args.topic.endswith("signals"):
        meta, _ = load(Path(target["evidence"]))
        statuses = [r["signal_check"]["status"] for r in [meta, *meta.get("scenarios", [])]]
        if "manual" not in statuses or "failed" in statuses:
            raise ValueError("Only unresolved manual checks can be reviewed")
    elif not holds or target is not holds[0] or any(h["decision"] != "evaluated" for h in holds):
        raise ValueError("Review the evaluated finalist")
    if args.topic == "unseen":
        expected_holds = 2 if (manifest or {}).get("compare_baseline", True) else 1
        if len(holds) != expected_holds:
            raise ValueError("Complete baseline holdout evaluation before attesting unseen")
    if args.topic == "robustness" and args.verdict == "accept":
        validate_inference(details.get("inference"), target["final_comparison"])
    result = target["artifacts"]["result.json"]
    db.execute(
        "INSERT INTO reviews(trial,topic,result,verdict,reviewer,evidence) VALUES(?,?,?,?,?,?)",
        (args.trial, args.topic, result, args.verdict, args.reviewer, evidence),
    )
    return {"trial": args.trial, "topic": args.topic, "verdict": args.verdict, "result": result}


def reviewed(record, load):
    trial = load(Path(record["evidence"]))
    review = record.get("reviews", {}).get("signals")
    if not review:
        return trial
    meta, frame = trial

    def resolve(run):
        if run["signal_check"]["status"] != "manual":
            return run
        status = "attested" if review["verdict"] == "accept" else "failed"
        return {**run, "signal_check": {"status": status, "review": review}}

    return {**resolve(meta), "scenarios": [resolve(r) for r in meta["scenarios"]]}, frame


def benchmark_attribution(returns, baseline, annual):
    """Descriptive single-factor fit on aligned net returns, with an intercept."""
    if len(returns) < 3 or np.ptp(baseline) == 0:
        return {"reason": "Need a variable benchmark and at least three observations"}
    x = baseline - baseline.mean()
    y = returns - returns.mean()
    energy = x @ x
    if not energy:
        return {"reason": "Negligible benchmark variation"}
    beta = (x @ y) / energy
    residual = y - beta * x
    fit = {
        "beta": float(beta),
        "annual_arithmetic_intercept": float((returns.mean() - beta * baseline.mean()) * annual),
        "annual_residual_volatility": float(residual.std(ddof=1) * math.sqrt(annual)),
        "r_squared": float(1 - (residual @ residual) / (y @ y)) if y @ y else None,
    }
    if not all(v is None or math.isfinite(v) for v in fit.values()):
        return {"reason": "Nonfinite benchmark fit"}
    return fit


def diagnostics(records, trial, total, policy, load):
    """Use actual attempts for DSR. PBO describes only aligned distinct development paths."""
    _, frame = load(Path(trial["evidence"]))
    annual = frame["periods_per_year"][0]
    x = frame["net_return"].to_numpy()
    result = {"nominal": total, "finalist": trial["trial_id"], "diagnostic_only": True}
    result["benchmark_T000"] = {"reason": "No aligned baseline"}
    paths = {}
    excluded = {}
    for r in records:
        key = r["trial_id"]
        if not r.get("returns_sha256"):
            excluded[key] = r["decision"]
            continue
        _, f = load(Path(r["evidence"]))
        values = f["net_return"].to_numpy()
        if not f["ts_event"].equals(frame["ts_event"]) or not f["periods_per_year"].equals(
            frame["periods_per_year"]
        ):
            excluded[key] = "unaligned"
            continue
        if key == "T000":
            result["benchmark_T000"] = benchmark_attribution(x, values, annual)
        if np.ptp(values) == 0:
            excluded[key] = "constant"
        elif r["returns_sha256"] in paths:
            excluded[key] = "duplicate"
        else:
            paths[r["returns_sha256"]] = (key, values)
    result.update(
        included=[k for k, _ in paths.values()], excluded=excluded, unpooled=total - len(records)
    )
    result["scope"] = "Nominal Sharpe DSR and distinct-path PBO exclude selection gates"
    if np.ptp(x) and len(x) >= 3:
        try:
            dsr = nt.validation.deflated_sharpe_ratio(
                x, periods_per_year=annual, n_trials=total, seed=policy["seed"]
            )
            result["dsr"] = dsr.dsr if math.isfinite(dsr.dsr) else None
            result["expected_max_sharpe"] = dsr.expected_max_sharpe
        except InvalidExprError as exc:
            result["dsr_reason"] = str(exc)
    else:
        result["dsr_reason"] = "Insufficient variable returns"
    if len(paths) >= 2 and len(x) >= 8:
        matrix = np.column_stack([values for _, values in paths.values()])
        metric = "total_return" if policy.get("objective") == "maximize_cagr" else "sharpe"
        pbo = nt.validation.cscv_pbo(
            matrix, periods_per_year=annual, metric=metric, seed=policy["seed"]
        )
        result["pbo"] = {
            "metric": metric,
            "probability": pbo.pbo,
            "tie_frequency": pbo.tie_frequency,
            "partitions": pbo.n_partitions,
            "splits": pbo.n_combinations,
            "oos_loss": pbo.prob_oos_loss,
        }
    else:
        result["pbo_reason"] = "Need two distinct variable paths and eight aligned observations"
    return result


def diversity(meta):
    """All starts are suffixes of the same snapshot. Cost shocks do not add samples."""
    windows = [
        meta,
        *(
            r
            for r in meta.get("scenarios", [])
            if r["cost_multiplier"] == 1 and not r.get("execution")
        ),
    ]
    lengths = [r["scored_bars"] for r in windows]
    if any(type(n) is not int or n <= 0 for n in lengths) or lengths != sorted(
        set(lengths), reverse=True
    ):
        raise ValueError("Duplicate or invalid scored windows")
    return {
        "windows": len(lengths),
        "disjoint_windows": 1,
        "unique_bars": lengths[0],
        "reused_bar_fraction": 1 - lengths[0] / sum(lengths),
        "shortest_fraction": lengths[-1] / lengths[0],
    }


def registry_check(registry, records, holds, inspections, screens=()):
    finalist = holds[0] if holds else {}
    if not registry or not finalist or finalist["decision"] != "evaluated":
        return {"status": "pending"}
    path = registry.resolve(strict=True)
    name = Path.cwd().relative_to(path.parent).as_posix()
    snapshot = finalist["holdout_sha256"]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")

        completed = dict(db.execute("SELECT trial,digest FROM completed WHERE campaign=?", (name,)))
        history = dict(db.execute("SELECT event,digest FROM history WHERE campaign=?", (name,)))
        expected = {
            f"screen/{screen['screen_id']}": metadata_digest(
                {k: v for k, v in screen.items() if k not in ("reserved", "finished")}
            )
            for screen in screens
            if screen["finished"] is not None
        }
        for row in [*records, *holds]:
            trial = row["trial_id"]
            raw = {k: v for k, v in row.items() if k != "reviews"}
            if "holdout_sha256" in row:
                if row["decision"] != "pending":
                    expected[f"holdout/{trial}/closed"] = metadata_digest(raw)
            elif completed.get(trial) != metadata_digest(raw):
                return {"status": "pending", "reason": "Refresh the development registry"}
            for topic, review in row.get("reviews", {}).items():
                expected[f"review/{trial}/{topic}"] = metadata_digest(
                    [
                        trial,
                        topic,
                        review["result"],
                        review["verdict"],
                        review["reviewer"],
                        review["evidence"],
                        review["recorded"],
                    ]
                )
        for item in inspections:
            seq = item["id"]
            expected[f"inspection/{seq}"] = metadata_digest(
                [seq, item["trial"], item["snapshot"], item["extra"], item["inspected"]]
            )
            if item["decision"]:
                expected[f"resolution/{seq}"] = metadata_digest(
                    [seq, item["decision"], item["reviewer"], item["evidence"], item["resolved"]]
                )
        archived = {
            k: v
            for k, v in history.items()
            if k.startswith(("review/", "inspection/", "resolution/", "screen/"))
            or k.endswith("/closed")
        }
        if expected != archived or len(completed) != len(records):
            return {"status": "pending", "reason": "Refresh the review and holdout registry"}
        other = db.execute(
            """SELECT campaign FROM inspections WHERE snapshot=? AND campaign!=?
            UNION SELECT campaign FROM openings WHERE snapshot=? AND campaign!=?
            UNION SELECT name FROM campaigns WHERE snapshot=? AND name!=? ORDER BY 1""",
            (snapshot, name) * 3,
        ).fetchall()
        related = db.execute(
            """SELECT t.campaign,t.trial,t.decision,c.score_start,c.holdout_start
            FROM trials t JOIN campaigns c ON t.campaign=c.name
            WHERE t.revision=? AND t.campaign!=? ORDER BY t.campaign,t.trial""",
            (finalist["revision"], name),
        ).fetchall()
    return {
        "status": "failed" if other else "checked",
        "reused_by": [r[0] for r in other],
        "same_revision_elsewhere": related,
    }


def validate_grid(grid):
    if not isinstance(grid, dict) or set(grid) != {"values", "max_drop", "parameter"}:
        raise ValueError("Invalid parameter_grid")
    values = grid["values"]
    if (
        not isinstance(grid["parameter"], str)
        or not grid["parameter"].strip()
        or not isinstance(values, dict)
        or len(values) < 3
        or any(not is_finite_number(v) for v in [*values.values(), grid["max_drop"]])
        or len(set(values.values())) != len(values)
        or grid["max_drop"] < 0
    ):
        raise ValueError("Invalid parameter_grid")


def verification(row):
    status = row.get("signal_check", {}).get("status")
    if status == "matched":
        return "passed"
    verdict = row.get("reviews", {}).get("signals", {}).get("verdict")
    if status == "failed" or verdict == "reject":
        return "failed"
    return "passed" if status == "manual" and verdict == "accept" else "pending"


def plateau(grid, records, trial, policy):
    if not grid or not trial:
        return {"status": "pending"}
    values = grid["values"]
    ordered = sorted(values, key=values.get)
    t = trial["trial_id"]
    if t not in ordered[1:-1]:
        return {"status": "pending", "reason": "Missing interior candidate"}
    i = ordered.index(t)
    key = policy.get("objective", "maximize_sharpe").removeprefix("maximize_")
    rows = {r["trial_id"]: r for r in records}
    scores = {}
    revisions = set()
    for k in ordered[i - 1 : i + 2]:
        row = rows.get(k, {})
        score = json.loads(row.get("scores") or "{}").get(key)
        if not is_finite_number(score):
            return {"status": "pending", "reason": f"Missing {key} for {k}"}
        if verification(row) != "passed":
            return {"status": verification(row), "reason": f"Unverified neighbor {k}"}
        scores[k] = score
        revisions.add(row["revision"])
    if len(revisions) != 3:
        return {"status": "pending", "reason": "Duplicate revisions"}
    drop = scores[t] - min(scores.values())
    return {
        "status": "passed" if drop <= grid["max_drop"] else "failed",
        "metric": key,
        "scores": scores,
        "worst_drop": drop,
        "grid": grid,
    }


def inference_record(comparison):
    """Bind review to the exact journal artifact including design and adjusted tail."""
    artifact = json.dumps(comparison, sort_keys=True, allow_nan=False).encode()
    calibration = comparison.get("calibration") or {}
    return {
        "comparison_sha256": hashlib.sha256(artifact).hexdigest(),
        "method": comparison["bootstrap_method"],
        "nominal_confidence": comparison["nominal_confidence"],
        "calibration_status": calibration.get("status", "unknown"),
        "representative_null": calibration.get("representative_null"),
        "empirical_coverage": calibration.get("empirical_coverage"),
        "replications": (calibration.get("representative_null") or {}).get("replications"),
    }


def validate_inference(review, comparison):
    expected = inference_record(comparison)
    if not isinstance(review, dict) or set(review) != set(expected) | {"decision", "justification"}:
        raise ValueError("Structured inference evidence required")
    if any(
        json.dumps(review[k], sort_keys=True, allow_nan=False) != json.dumps(v, sort_keys=True)
        for k, v in expected.items()
    ):
        raise ValueError("Inference evidence does not match the frozen comparison")
    status = expected["calibration_status"]
    if status == "insufficient_evidence":
        allowed = ("insufficient_evidence",)
    elif status == "within_tolerance" and not comparison["inference_risks"]:
        allowed = ("accept", "insufficient_evidence")
    else:
        allowed = ("override", "insufficient_evidence")
    if review["decision"] not in allowed:
        raise ValueError(f"Inference decision must be one of {allowed}")
    if not isinstance(review["justification"], str) or not review["justification"].strip():
        raise ValueError("Explain the inference decision and null applicability")
    return review["decision"]


def inference_summary(comparison, reviews=None):
    """Never infer empirical coverage from a similar-looking reference null."""
    review = (reviews or {}).get("robustness", {})
    decision = None
    if review.get("verdict") == "accept":
        decision = validate_inference(json.loads(review["evidence"]).get("inference"), comparison)
    return {
        "inference_decision": decision,
        "calibration": comparison.get("calibration"),
        "inference_record": inference_record(comparison)
        if "bootstrap_method" in comparison
        else None,
        "inference_status": decision
        if decision == "insufficient_evidence"
        else comparison.get("inference_status", "unknown"),
        "nominal_confidence": comparison.get("nominal_confidence"),
        "calibration_coverage": comparison.get("calibration_coverage"),
        "dependence_detected": comparison.get("dependence_detected"),
        "detected_lags": comparison.get("detected_lags", []),
        "inference_risks": comparison.get("inference_risks", []),
        "promotion_requires_review": True,
    }


def audit(records, holds, manifest, policy, load, meets_limits, registry, inspections, screens=()):

    finalist = holds[0] if holds else {}
    trial = next((r for r in records if r["trial_id"] == finalist.get("trial_id")), {})
    reviews = finalist.get("reviews", {})
    final = finalist.get("final_comparison", {})
    latest = json.loads(records[-1].get("gates") or "{}") if records else {}
    inference = inference_summary(final if holds else latest, reviews)
    decision = inference["inference_decision"]
    insufficient = inference["inference_status"] == "insufficient_evidence"
    reviewed_inference = decision is not None
    extra = final.get("extra_trials")
    if extra is None:
        total = None
    elif (
        isinstance(final.get("policy"), dict)
        and "prior_trials_including_baseline" in final["policy"]
    ):
        total = final["policy"]["prior_trials_including_baseline"] + len(records) - 1
    else:
        total = (
            policy["prior_trials_including_baseline"]
            + extra
            - int(policy.get("extra_trials", 0))
            + len(records)
            - 1
        )
    checks = {}

    def answer(topic, ready, failed=False, **details):
        review = reviews.get(topic)
        status = "pending"
        if failed or (review and review["verdict"] == "reject"):
            status = "failed"
        elif ready and review:
            status = "passed"
        checks[topic] = {"status": status, "review": review, **details}

    record_mechanism = trial.get("mechanism_id")
    mechanism = (
        record_mechanism
        if isinstance(record_mechanism, str) and record_mechanism.strip()
        else manifest.get("mechanism", "")
    )
    answer("rationale", bool(isinstance(mechanism, str) and mechanism.strip()), mechanism=mechanism)
    experiment = json.loads(trial.get("gates") or "{}").get("falsification", {})
    control_spec = trial["control"] if isinstance(trial.get("control"), dict) else {}
    control_ref = experiment.get("control") or control_spec.get("ref")
    control = next((r for r in records if r["trial_id"] == control_ref), {})
    answer(
        "control",
        experiment.get("outcome") == "supported"
        and is_finite_number(experiment.get("control_value"))
        and is_finite_number(experiment.get("candidate_value"))
        and verification(control) == "passed",
        experiment.get("outcome") == "falsified" or verification(control) == "failed",
        verification=verification(control),
        experiment=experiment,
        control_spec=control_spec or None,
        hypothesis=trial.get("hypothesis"),
    )
    answer(
        "search",
        total is not None and all(s["finished"] is not None for s in screens),
        pending_screens=[s["screen_id"] for s in screens if s["finished"] is None],
        journaled_alternatives=sum(s["alternatives"] for s in screens),
        nominal=total,
        extra=extra,
        prior_including_baseline=policy["prior_trials_including_baseline"],
        attempted_candidates=len(records) - 1,
        reserved_budget=policy["budget"],
    )
    stats = None
    sample = None
    if trial:
        meta, _ = load(Path(trial["evidence"]))
        sample = diversity(meta)
        if total is not None:
            stats = diagnostics(records, trial, total, policy, load)
    neighbors = plateau(manifest.get("parameter_grid"), records, trial, policy)
    scenarios = final.get("scenarios", [])
    shocks = [
        {
            k: r.get(k)
            for k in (
                "score_start",
                "cost_multiplier",
                "execution",
                "effect",
                "effective_fees",
                "fill_model",
                "reference_returns_sha256",
                "returns_sha256",
            )
        }
        for r in scenarios
        if r["cost_multiplier"] > 1 or r.get("execution")
    ]
    cost = any(
        r["cost_multiplier"] > 1 and r["effect"] in ("applied", "insensitive") for r in shocks
    )
    ineffective = any(r["effect"] not in ("applied", "insensitive") for r in shocks)
    answer(
        "robustness",
        cost
        and reviewed_inference
        and not ineffective
        and final.get("stress_status") == "passed"
        and ("parameter_grid" not in manifest or neighbors["status"] == "passed"),
        insufficient or final.get("stress_status") == "failed" or neighbors["status"] == "failed",
        inference_reviewed=reviewed_inference,
        parameter_stability=neighbors,
        cost_shock=cost,
        shocks=shocks,
        sample_diversity=sample,
        execution_models=[r["execution"] for r in scenarios if r.get("execution")],
        human_checks=[
            "inference reliability and dependence calibration",
            "parameter perturbations",
            "independent markets or regimes",
            "stateful execution realism",
            "point-in-time provenance and universe",
        ],
    )
    limits = manifest.get("holdout_constraints", {})
    gates = {}
    signals = {}
    failed = any(h["decision"] in ("invalid", "error") for h in holds)
    for h in holds:
        if h["decision"] != "evaluated":
            continue
        status = h["signal_check"]["status"]
        if status == "manual":
            status = h.get("reviews", {}).get("holdout_signals", {}).get("verdict", "pending")
        signals[h["trial_id"]] = status
        failed |= status in ("failed", "reject")
        if h is finalist:
            meta, _ = load(Path(h["evidence"]))
            gates = meets_limits(meta["diagnostics"], {"constraints": limits})
            gates["trades"] = require_trade_count(
                meta["diagnostics"].get("trade_count")
            ) >= policy.get("min_trades", 0)
    history = registry_check(registry, records, holds, inspections, screens)
    lifecycle = state(inspections, holds)
    failed |= lifecycle == "retired"
    ready = (
        lifecycle == "sealed"
        and history["status"] == "checked"
        and bool(limits)
        and len(signals) == (2 if manifest.get("compare_baseline", True) else 1)
        and all(v in ("matched", "accept") for v in signals.values())
    )
    answer(
        "unseen",
        ready,
        failed or not all(gates.values()) or history["status"] == "failed",
        history=history,
        gates=gates,
        signals=signals,
        snapshot=finalist.get("holdout_sha256"),
        constraints=limits,
    )
    states = {q["status"] for q in checks.values()}
    return {
        **inference,
        "campaign_state": lifecycle,
        "inspections": inspections,
        "promotion": "blocked"
        if insufficient or "failed" in states
        else "pending"
        if "pending" in states
        else "eligible",
        "finalist": finalist.get("trial_id"),
        "questions": checks,
        "selection_bias": stats,
    }
