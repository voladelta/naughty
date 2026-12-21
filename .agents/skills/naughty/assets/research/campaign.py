"""Single-writer campaign journal for a fixed baseline and trusted local strategies."""

import argparse
import csv
import hashlib
import json
import math
import shlex
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import integrity
import numpy as np
import polars as pl
from compare import (
    CalibrationError,
    Decision,
    apply_cli_overrides,
    cagr_duration,
    calibration_design,
    calibration_plan,
    calibration_preflight,
    compare,
    fold_cuts,
    load_trial,
    meets_limits,
    ranking_value,
    sharpe,
    tail,
    trial_metric,
    trial_scores,
    validate,
)
from evaluate import (
    boundary_ns,
    digest,
    evaluate,
    is_finite_number,
    preflight_holdout,
    scenarios,
)

import naughty as nt
from naughty.runner.data import _extract_timestamps_ns

COLUMNS = [
    "trial_id",
    "parent_id",
    "hypothesis",
    "revision",
    "parameters",
    "command",
    "scores",
    "signal_check",
    "gates",
    "decision",
    "duplicate_of",
    "evidence",
    "error",
]
FROZEN = (
    "program.md",
    "manifest.json",
    "gates.json",
    "campaign.py",
    "compare.py",
    "evaluate.py",
    "evaluate_pit.py",
    "integrity.py",
)


UNFINISHED = (Decision.PENDING, Decision.CALIBRATION_PENDING)


@dataclass(frozen=True, slots=True)
class _CampaignState:
    frozen: dict
    manifest: dict
    records: list[dict]
    ho_records: list[dict]
    inspections: list[dict]


def rows(db: sqlite3.Connection) -> list[dict]:
    records = [json.loads(row[0]) for row in db.execute("SELECT record FROM trials ORDER BY rowid")]
    # Keep the reservation immutable until its single terminal transition.
    if records and records[-1]["decision"] in UNFINISHED:
        failure = db.execute(
            "SELECT checkpoint FROM calibration_failures WHERE trial=?", (records[-1]["trial_id"],)
        ).fetchone()
        if failure:
            records[-1].update(json.loads(failure[0]), decision=str(Decision.CALIBRATION_PENDING))
    return records


def holdout_rows(db: sqlite3.Connection) -> list[dict]:
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='holdout'"
    ).fetchone()
    if not exists:
        return []
    return [json.loads(row[0]) for row in db.execute("SELECT record FROM holdout ORDER BY rowid")]


def export(db: sqlite3.Connection, budget: int) -> dict:
    # The TSV is a derived view. Recreate it even after a crash between commit and rename.
    with db:
        db.execute("BEGIN IMMEDIATE")
        records = rows(db)
        ho_records = holdout_rows(db)
        integrity.attach(db, records, ho_records)
        inspections = integrity.exposure_history(db)
        with TemporaryDirectory(dir=".") as tmp:
            temp = Path(tmp) / "results.tsv"
            with temp.open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(
                    {
                        **row,
                        "signal_check": (
                            json.dumps(row["signal_check"], allow_nan=False)
                            if isinstance(row.get("signal_check"), dict)
                            else row.get("signal_check", "")
                        ),
                    }
                    for row in records
                )
            temp.replace("results.tsv")
    used = max(0, len(records) - 1)
    last = records[-1]
    comparison = json.loads(last.get("gates") or "{}")
    inference = ho_records[0].get("final_comparison", {}) if ho_records else comparison
    return {
        **integrity.inference_summary(
            inference or {}, ho_records[0].get("reviews") if ho_records else None
        ),
        "campaign_state": integrity.state(inspections, ho_records),
        "inspections": inspections,
        "reviews": {r["trial_id"]: r["reviews"] for r in records if r.get("reviews")},
        "holdout_reviews": {r["trial_id"]: r["reviews"] for r in ho_records if r.get("reviews")},
        "used": used,
        "remaining": budget - used,
        "trial": last["trial_id"],
        "decision": last["decision"],
        "evidence": last["evidence"],
        "scores": json.loads(last.get("scores", "{}")),
        "signal_check": last.get("signal_check"),
        "comparison": comparison,
        "duplicate_of": json.loads(last.get("duplicate_of") or "{}"),
        "error": last.get("error"),
        "holdout": [
            {
                "trial": h["trial_id"],
                "decision": h["decision"],
                "holdout_sha256": h["holdout_sha256"],
                "evidence": h["evidence"],
                "scores": json.loads(h.get("scores", "{}")),
                "final_comparison": h.get("final_comparison"),
                "signal_check": h.get("signal_check"),
                "error": h.get("error"),
            }
            for h in ho_records
        ]
        or None,
    }


def initialize(db: sqlite3.Connection, frozen: dict) -> None:
    log = Path("results.tsv")
    if log.exists() and log.read_text().strip() != "\t".join(COLUMNS):
        raise ValueError("Existing results.tsv requires a separate campaign directory")
    db.execute("CREATE TABLE closing_counts (extra INTEGER NOT NULL)")
    db.execute("CREATE TABLE protocol (config TEXT NOT NULL)")
    db.execute("INSERT INTO protocol VALUES (?)", (json.dumps(frozen),))
    db.execute("""CREATE TABLE trials (
        id TEXT PRIMARY KEY, source BLOB NOT NULL, record TEXT NOT NULL,
        reserved TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT
    )""")
    db.execute("""CREATE TABLE holdout (
        trial_id TEXT PRIMARY KEY, holdout_sha256 TEXT NOT NULL, record TEXT NOT NULL,
        opened TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT
    )""")
    integrity.initialize(db)


def verify(record: dict) -> None:
    saved = Path(record["parameters"])
    if not saved.is_file():
        raise ValueError(f"Missing saved candidate: {saved}")
    if digest(saved) != record["revision"]:
        raise ValueError("Saved candidate changed")
    evidence_root = Path(record["evidence"]).resolve()
    for name, expected in record.get("artifacts", {}).items():
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError(f"Invalid artifact path for {record['trial_id']}: {name!r}")
        artifact = (evidence_root / name).resolve()
        if not artifact.is_relative_to(evidence_root) or artifact == evidence_root:
            raise ValueError(f"Artifact path escapes evidence for {record['trial_id']}: {name!r}")
        if not artifact.is_file():
            raise ValueError(f"Missing evidence for {record['trial_id']}: {name}")
        if digest(artifact) != expected:
            raise ValueError(f"Evidence changed for {record['trial_id']}: {name}")


def trial_paths(trial: str) -> tuple[Path, Path]:
    saved = Path("revisions") / f"{trial}.py"
    out = Path("evidence") / trial
    for path in (saved, out):
        if path.exists() or path.is_symlink():
            raise ValueError(f"Trial path already exists: {path}")
        if (path.parent.exists() or path.parent.is_symlink()) and not path.parent.is_dir():
            raise ValueError(f"Expected a directory: {path.parent}")
    return saved, out


def reserve(
    db: sqlite3.Connection, records: list[dict], args: argparse.Namespace, policy: dict
) -> dict:
    budget = policy["budget"]
    if not args.hypothesis.strip():
        raise ValueError("Provide a hypothesis before scoring")
    if records and (
        records[-1]["decision"] in UNFINISHED or records[0]["decision"] != Decision.BASELINE
    ):
        raise ValueError("Resolve the pending trial or failed baseline before continuing")
    if len(records) > budget:
        raise ValueError("Budget exhausted")
    trial = f"T{len(records):03}"
    parent = args.parent if records else ""
    if records:
        parent_record = next(
            (
                r
                for r in records
                if r["trial_id"] == parent
                and r["decision"] not in (Decision.ERROR, Decision.INVALID)
            ),
            None,
        )
        if parent_record is None:
            raise ValueError("Unknown or failed parent")
        prediction = args.prediction or policy.get("objective", "maximize_sharpe")
        _, field = prediction.split("_", 1)
        parent_value = trial_metric(load_trial(Path(parent_record["evidence"])), field)
        if parent_value is None:
            raise ValueError(
                f"Control {parent} has undefined {field}; "
                "pass an explicit --prediction such as maximize_cagr"
            )
    source = args.source.read_bytes()
    saved, out = trial_paths(trial)
    record = {
        "trial_id": trial,
        "parent_id": parent,
        "prediction": args.prediction if records else None,
        "hypothesis": args.hypothesis,
        "revision": hashlib.sha256(source).hexdigest(),
        "parameters": saved.as_posix(),
        "command": f"uv run python evaluate.py {saved.as_posix()} {out.as_posix()}",
        "decision": str(Decision.PENDING),
        "evidence": out.as_posix(),
    }
    db.execute(
        "INSERT INTO trials(id,source,record) VALUES(?,?,?)", (trial, source, json.dumps(record))
    )
    return record


def check_count(db: sqlite3.Connection, extra: int | None) -> None:
    if extra is not None:
        prior = db.execute(
            "SELECT max(extra) FROM (SELECT extra FROM closing_counts "
            "UNION ALL SELECT extra FROM inspections)"
        ).fetchone()[0]
        if prior is not None and extra < prior:
            raise ValueError("Extra trial count cannot decrease after ranking")


def eligible_for_recheck(record):
    if record["decision"] == "review":
        return True
    return (
        record["decision"] == "inconclusive"
        and json.loads(record.get("gates") or "{}").get("stress_status") == "pending"
    )


def _rank_trials(records: list[dict], policy: dict, extra_trials: int) -> tuple[dict, dict | None]:
    """Recheck provisional finalists with the closing denominator on verified evidence."""
    if policy.get("selection") != "constrained":
        raise ValueError("Ranking requires constrained selection")
    if (
        not records
        or records[0]["decision"] != Decision.BASELINE
        or records[-1]["decision"] in UNFINISHED
    ):
        raise ValueError("Complete the baseline and pending trials before ranking")
    corrected = apply_cli_overrides(policy, extra_trials=extra_trials)
    base = integrity.reviewed(records[0], load_trial)
    metric = policy.get("objective", "maximize_sharpe").removeprefix("maximize_")
    objective = policy.get("ranking_objective", f"maximize_{metric}")

    def direction(key: str) -> int:
        return -1 if key.startswith("maximize_") else 1

    ranked: list[dict] = []
    reports: dict[str, dict] = {}
    excluded = {}
    for r in records[1:]:
        trial = r["trial_id"]
        if not eligible_for_recheck(r):
            excluded[trial] = r["decision"]
            continue
        candidate = integrity.reviewed(r, load_trial)
        report = compare(base, candidate, corrected)
        if report.get("eligibility") == "pending_verification":
            excluded[trial] = "pending_verification"
            continue
        if report["decision"] != Decision.REVIEW:
            excluded[trial] = report["decision"]
            continue
        secondary = {
            k: ranking_value(candidate[0], k) for k in policy.get("secondary_objectives", [])
        }
        score = (
            report[metric][1]
            if objective == f"maximize_{metric}"
            else ranking_value(candidate[0], objective)
        )
        reports[trial] = report
        ranked.append(
            {
                "trial": trial,
                "score": score,
                "secondary": secondary,
                **integrity.inference_summary(report),
            }
        )
    tol = float(policy.get("objective_tie_tolerance", 0.0))
    if ranked:
        sign = direction(objective)
        cutoff = min(sign * row["score"] for row in ranked) + tol
        for row in ranked:
            row["in_top_band"] = sign * row["score"] <= cutoff

        def rank_key(row: dict) -> tuple:
            secondary = tuple(direction(k) * v for k, v in row["secondary"].items())
            primary = sign * row["score"]
            return (
                not row["in_top_band"],
                secondary if row["in_top_band"] else (),
                primary,
                secondary,
                int(row["trial"][1:]),
            )

        ranked.sort(key=rank_key)
    finalist = ranked[0]["trial"] if ranked else None
    result = {
        "metric": objective.split("_", 1)[1],
        "ranking_objective": objective,
        "objective_tie_tolerance": tol,
        "extra_trials": extra_trials,
        "ranked": ranked,
        "excluded": excluded,
        "finalist": finalist,
    }
    return result, (reports[finalist] if finalist is not None else None)


def rank_trials(records: list[dict], policy: dict, extra_trials: int) -> dict:
    """Recheck provisional finalists with the closing denominator on verified evidence."""
    return _rank_trials(records, policy, extra_trials)[0]


def _check_holdout_reservation(
    records: list[dict],
    ho_records: list[dict],
    trial_id: str,
    holdout_path: Path,
    manifest: dict,
    policy: dict,
    extra_trials: int | None,
    *,
    expected_holdout_sha256: str | None = None,
) -> tuple[dict, str, dict | None]:
    if not records or records[-1]["decision"] in UNFINISHED or records[0]["decision"] != "baseline":
        raise ValueError("Resolve the pending trial or failed baseline before holdout")
    if ho_records and ho_records[-1]["decision"] == "pending":
        raise ValueError(f"Resolve the pending holdout for {ho_records[-1]['trial_id']}")
    target = next((r for r in records if r["trial_id"] == trial_id), None)
    if target is None:
        raise ValueError(f"Unknown trial: {trial_id}")
    if not ho_records:
        if not eligible_for_recheck(target):
            raise ValueError("Only a 'review' candidate may open the sealed holdout")
    else:
        first = ho_records[0]
        allow_baseline = (
            manifest.get("compare_baseline", True)
            and trial_id == "T000"
            and first["decision"] == "evaluated"
            and all(h["trial_id"] != "T000" for h in ho_records)
        )
        if not allow_baseline:
            raise ValueError(f"Sealed holdout already opened for {first['trial_id']}")
    root = Path("holdout_eval")
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError("Expected a real directory at holdout_eval")
    targets = [trial_id]
    if not ho_records and manifest.get("compare_baseline", True):
        targets.append("T000")
    for name in targets:
        out = root / name
        if out.exists() or out.is_symlink():
            raise ValueError(f"Holdout output path already exists: {out}")
    # Never inspect holdout bytes until the full development search qualifies.
    final = None
    if not ho_records:
        if extra_trials is None:
            raise ValueError("Declare --extra-trials for the finalist (use 0 if none)")
        if policy.get("selection") == "constrained":
            ranking, final = _rank_trials(records, policy, extra_trials)
            if ranking["finalist"] != trial_id:
                raise ValueError(
                    f"Only the top constrained finalist may open holdout: {ranking['finalist']}"
                )
        if final is None:
            corrected = apply_cli_overrides(policy, extra_trials=extra_trials)
            final = compare(
                integrity.reviewed(records[0], load_trial),
                integrity.reviewed(target, load_trial),
                corrected,
            )
        if final.get("eligibility", final["decision"]) != "review":
            raise ValueError(f"Full-search comparison blocked holdout: {json.dumps(final)}")
    elif extra_trials is not None:
        raise ValueError("T000 uses the finalist's frozen search count. Omit --extra-trials.")
    if not holdout_path.is_file():
        raise ValueError(f"Holdout snapshot not found: {holdout_path}")
    ho_sha = digest(holdout_path)
    if expected_holdout_sha256 is not None and ho_sha != expected_holdout_sha256:
        raise ValueError("Holdout snapshot changed since preflight")
    if ho_sha == manifest["sha256"]:
        raise ValueError("Holdout snapshot matches development snapshot")
    if ho_records and ho_sha != ho_records[0]["holdout_sha256"]:
        raise ValueError(f"Sealed holdout already opened for {ho_records[0]['trial_id']}")
    return target, ho_sha, final


def _write_atomic(path: Path, data: bytes) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(data)
        staged.replace(path)


def _ensure_pending_revision(db: sqlite3.Connection, record: dict) -> None:
    if record["decision"] != "pending":
        return
    saved = Path(record["parameters"])
    if saved.exists():
        if digest(saved) != record["revision"]:
            raise ValueError("Saved candidate changed")
        return
    row = db.execute("SELECT source FROM trials WHERE id=?", (record["trial_id"],)).fetchone()
    if row is None:
        return
    source: bytes = row[0]
    if hashlib.sha256(source).hexdigest() != record["revision"]:
        raise ValueError("Saved candidate changed")
    saved.parent.mkdir(exist_ok=True)
    _write_atomic(saved, source)


def reserve_holdout(
    db: sqlite3.Connection,
    records: list[dict],
    ho_records: list[dict],
    args: argparse.Namespace,
    manifest: dict,
    policy: dict,
    *,
    expected_holdout_sha256: str | None = None,
) -> dict:
    target, ho_sha, final = _check_holdout_reservation(
        records,
        ho_records,
        args.trial,
        args.holdout,
        manifest,
        policy,
        args.extra_trials,
        expected_holdout_sha256=expected_holdout_sha256,
    )
    out = Path("holdout_eval") / args.trial
    record = {
        "trial_id": args.trial,
        "revision": target["revision"],
        "parameters": target["parameters"],
        "holdout_sha256": ho_sha,
        "decision": "pending",
        "evidence": out.as_posix(),
    }
    if final is not None:
        record["final_comparison"] = final
    out.parent.mkdir(exist_ok=True)
    db.execute(
        "INSERT INTO holdout(trial_id,holdout_sha256,record) VALUES(?,?,?)",
        (args.trial, ho_sha, json.dumps(record)),
    )
    return record


def _populate_evidence_fields(record: dict, trial: tuple[dict, pl.DataFrame], out: Path) -> None:
    meta, _ = trial
    record["artifacts"] = {**meta["artifacts"], "result.json": digest(out / "result.json")}
    record["scores"] = json.dumps(trial_scores(trial))
    record["signal_check"] = meta["signal_check"]


def complete(record: dict, records: list[dict], policy: dict, frozen: dict) -> None:
    verify(record)
    out = Path(record["evidence"])
    trial = load_trial(out)
    meta, frame = trial
    if (
        meta["manifest"] != json.loads(Path("manifest.json").read_text())
        or "holdout_sha256" in meta
        or meta["naughty"] != frozen["engine"]
        or meta["candidate_sha256"] != record["revision"]
        or meta["evaluator_sha256"] != frozen["evaluate.py"]
    ):
        raise ValueError("Result does not match reservation")
    cuts = fold_cuts(frame["ts_event"].to_numpy(), policy)
    if len(records) == 1:
        if meta.get("signal_check", {}).get("status") == "failed":
            raise ValueError("Baseline signal replay failed")
        if not math.isfinite(float(meta["diagnostics"]["max_drawdown"])):
            raise ValueError("Baseline drawdown is undefined")
        annual = float(frame["periods_per_year"][0])
        rets = frame["net_return"].to_numpy()
        if not math.isfinite(annual) or annual <= 0 or frame["periods_per_year"].n_unique() != 1:
            raise ValueError("Invalid baseline annualization")
        if policy.get("objective") == "maximize_cagr":
            cagr_duration(rets, frame["ts_event"].to_numpy(), meta["manifest"]["timeframe"])
        elif policy.get("selection", "paired") == "paired":
            active_folds = sum(
                sharpe(fold, annual) is not None for fold in np.array_split(rets, cuts)
            )
            if sharpe(rets, annual) is None or active_folds < policy["min_fold_wins"]:
                raise ValueError(
                    "Baseline Sharpe is undefined or has fewer active folds than min_fold_wins"
                )
    _populate_evidence_fields(record, trial, out)
    duplicates = {}
    for key in ("signals_sha256", "returns_sha256"):
        record[key] = meta[key]
        for earlier in records[:-1]:
            if meta[key] and earlier.get(key) == meta[key]:
                duplicates[key] = earlier["trial_id"]
                break
    record["duplicate_of"] = json.dumps(duplicates) if duplicates else ""
    if len(records) == 1:
        record["decision"] = str(Decision.BASELINE)
        return
    if "calibration" in policy:
        years = cagr_duration(
            frame["net_return"].to_numpy(),
            frame["ts_event"].to_numpy(),
            meta["manifest"]["timeframe"],
        )
        design = calibration_design(
            policy, len(frame), years, tail(policy), meta["manifest"], meta["evaluator_sha256"]
        )
        if record.get("calibration_design", design) != design:
            raise ValueError("Restore the original calibration design and runtime before finish")
        record["calibration_design"] = design
    report = compare(load_trial(Path(records[0]["evidence"])), trial, policy)
    record.pop("error", None)
    control = next(r for r in records if r["trial_id"] == record["parent_id"])
    parent_trial = load_trial(Path(control["evidence"]))
    prediction = record.get("prediction") or policy.get("objective", "maximize_sharpe")
    direction, field = prediction.split("_", 1)
    left, right = (trial_metric(t, field) for t in (parent_trial, trial))
    outcome = "undefined"
    if is_finite_number(left) and is_finite_number(right):
        improved = (
            float(right) > float(left) if direction == "maximize" else float(right) < float(left)
        )
        outcome = "supported" if improved else "falsified"
    report["falsification"] = {
        "control": control["trial_id"],
        "prediction": prediction,
        "control_value": left,
        "candidate_value": right,
        "outcome": outcome,
    }
    record["decision"] = report["decision"]
    record["gates"] = json.dumps(report, allow_nan=False)


def complete_holdout(record: dict, frozen: dict) -> None:
    verify(record)
    out = Path(record["evidence"])
    trial = load_trial(out)
    meta, frame = trial
    record["last_scored_ns"] = int(frame["ts_event"][-1])
    if (
        meta["manifest"] != json.loads(Path("manifest.json").read_text())
        or meta.get("holdout_sha256") != record["holdout_sha256"]
        or meta["naughty"] != frozen["engine"]
        or meta["candidate_sha256"] != record["revision"]
        or meta["evaluator_sha256"] != frozen["evaluate.py"]
    ):
        raise ValueError("Holdout result does not match reservation")
    _populate_evidence_fields(record, trial, out)
    record["decision"] = str(Decision.EVALUATED)


def _load_verified_campaign(db: sqlite3.Connection) -> _CampaignState:
    frozen = {name: digest(Path(name)) for name in FROZEN}
    original = json.loads(db.execute("SELECT config FROM protocol").fetchone()[0])
    if "engine" not in original:
        raise ValueError(
            "Use the original frozen scripts for a legacy journal without an engine version"
        )
    frozen["engine"] = original["engine"]
    if original != frozen:
        raise ValueError("Frozen campaign files changed")
    manifest = json.loads(Path("manifest.json").read_text())
    if digest(Path(manifest["development"])) != manifest["sha256"]:
        raise ValueError("Development snapshot changed")
    records = rows(db)
    ho_records = holdout_rows(db)
    integrity.attach(db, records, ho_records)
    inspections = integrity.exposure_history(db)
    for r in (*records, *ho_records):
        if r["decision"] not in (Decision.PENDING, Decision.ERROR, Decision.INVALID):
            verify(r)
    return _CampaignState(frozen, manifest, records, ho_records, inspections)


def _close_pending_error(latest: dict, reason: str, complete_fn) -> None:
    if not reason.strip():
        raise ValueError("Provide the failure reason")
    if (Path(latest["evidence"]) / "result.json").exists():
        # Preserve valid evidence even when a caller mistakenly requests an error.
        try:
            complete_fn(latest.copy())
        except CalibrationError, sqlite3.Error:
            raise
        except Exception as exc:
            latest.update(decision=str(Decision.INVALID), error=f"{reason}: {exc}")
        else:
            raise ValueError("Recover completed evidence with finish")
    else:
        latest.update(decision=str(Decision.ERROR), error=reason)


def _finish_pending_trial(
    db: sqlite3.Connection,
    args: argparse.Namespace,
    policy: dict,
    state: _CampaignState,
) -> None:
    latest = state.records[-1]
    if args.trial != latest["trial_id"]:
        raise ValueError("Expected the pending trial ID")
    if latest["decision"] == Decision.PENDING:
        _ensure_pending_revision(db, latest)
    recovering = latest["decision"] == Decision.CALIBRATION_PENDING
    if recovering and args.action != "finish":
        raise ValueError("Recover calibration with finish using the original evidence")
    if args.action == "error":
        _close_pending_error(
            latest, args.reason, lambda copy: complete(copy, state.records, policy, state.frozen)
        )
    else:
        try:
            complete(latest, state.records, policy, state.frozen)
        except CalibrationError as exc:
            if not recovering:
                checkpoint = {
                    "artifacts": latest["artifacts"],
                    "calibration_design": latest["calibration_design"],
                    "error": str(exc),
                }
                db.execute(
                    "INSERT INTO calibration_failures(trial,checkpoint) VALUES(?,?)",
                    (args.trial, json.dumps(checkpoint)),
                )
                db.commit()  # Preserve the validated evidence even as the CLI fails.
            raise
    db.execute(
        "UPDATE trials SET record=?,finished=CURRENT_TIMESTAMP WHERE id=?",
        (json.dumps(latest), args.trial),
    )


def _finish_pending_holdout(
    db: sqlite3.Connection, args: argparse.Namespace, state: _CampaignState
) -> None:
    latest_ho = state.ho_records[-1]
    if args.trial != latest_ho["trial_id"]:
        raise ValueError("Expected the pending trial ID")
    if args.action == "error":
        _close_pending_error(
            latest_ho, args.reason, lambda copy: complete_holdout(copy, state.frozen)
        )
    else:
        complete_holdout(latest_ho, state.frozen)
    db.execute(
        "UPDATE holdout SET record=?,finished=CURRENT_TIMESTAMP WHERE trial_id=?",
        (json.dumps(latest_ho), args.trial),
    )


def _recheck_trial(
    db: sqlite3.Connection, args: argparse.Namespace, policy: dict, state: _CampaignState
) -> dict:
    if state.ho_records or state.records[-1]["decision"] in UNFINISHED:
        raise ValueError("Recheck completed development trials before opening holdout")
    target = next((r for r in state.records[1:] if r["trial_id"] == args.trial), None)
    if not target or not target.get("artifacts"):
        raise ValueError("Expected a completed candidate")
    check_count(db, args.extra_trials)
    corrected = apply_cli_overrides(policy, extra_trials=args.extra_trials)
    report = compare(
        integrity.reviewed(state.records[0], load_trial),
        integrity.reviewed(target, load_trial),
        corrected,
    )
    total = corrected["prior_trials_including_baseline"] + len(state.records) - 1
    report["selection_bias"] = integrity.diagnostics(
        state.records, target, total, policy, load_trial
    )
    report["falsification"] = json.loads(target["gates"])["falsification"]
    db.execute("INSERT INTO closing_counts VALUES(?)", (args.extra_trials,))
    return report


def _list_ledgers(state: _CampaignState) -> dict:
    paths = {}
    excluded = {}
    for record in state.records:
        trial = record["trial_id"]
        if record["decision"] not in (
            Decision.BASELINE,
            Decision.REVIEW,
            Decision.REJECT,
            Decision.INCONCLUSIVE,
        ):
            excluded[trial] = record["decision"]
            continue
        out = Path(record["evidence"])
        load_trial(out)  # verify() above also binds the files to the journal.
        paths[trial] = str(out / "returns.parquet")
    return {"paths": paths, "excluded": excluded}


def update(
    db: sqlite3.Connection,
    args: argparse.Namespace,
    policy: dict,
    *,
    expected_holdout_sha256: str | None = None,
) -> dict | None:
    with db:
        db.execute("BEGIN IMMEDIATE")
        if args.action == "init":
            frozen = {name: digest(Path(name)) for name in FROZEN}
            frozen["engine"] = nt.__version__
            initialize(db, frozen)
            manifest = json.loads(Path("manifest.json").read_text())
            if digest(Path(manifest["development"])) != manifest["sha256"]:
                raise ValueError("Development snapshot changed")
            return reserve(db, [], args, policy)
        state = _load_verified_campaign(db)
        if args.action == "run" and nt.__version__ != state.frozen["engine"]:
            raise ValueError(f"Restore naughty {state.frozen['engine']} before reserving a trial")
        if args.action == "holdout" and nt.__version__ != state.frozen["engine"]:
            raise ValueError(f"Restore naughty {state.frozen['engine']} before holdout evaluation")
        if args.action in ("run", "rank", "recheck", "attest", "ledgers"):
            integrity.check_exposure(state.inspections)
        match args.action:
            case "adjudicate":
                integrity.adjudicate(db, args, state.inspections)
                return None
            case "attest":
                return integrity.attest(
                    db, args, state.records, state.ho_records, load_trial, manifest=state.manifest
                )
            case "audit":
                return integrity.audit(
                    state.records,
                    state.ho_records,
                    state.manifest,
                    policy,
                    load_trial,
                    meets_limits,
                    args.registry,
                    state.inspections,
                )
            case "run":
                if state.ho_records:
                    raise ValueError("Campaign closed after opening the sealed holdout")
                return reserve(db, state.records, args, policy)
            case "holdout":
                check_count(db, args.extra_trials)
                if (
                    not state.inspections
                    or state.inspections[-1]["decision"] is not None
                    or state.inspections[-1]["id"] != args.inspection
                    or state.inspections[-1]["trial"] != args.trial
                    or state.inspections[-1]["snapshot"] != expected_holdout_sha256
                ):
                    raise ValueError("Holdout inspection is no longer current")
                record = reserve_holdout(
                    db,
                    state.records,
                    state.ho_records,
                    args,
                    state.manifest,
                    policy,
                    expected_holdout_sha256=expected_holdout_sha256,
                )
                db.execute(
                    "INSERT INTO resolutions(inspection,decision) VALUES(?, 'sealed')",
                    (args.inspection,),
                )
                return record
            case "recheck":
                return _recheck_trial(db, args, policy, state)
            case "rank":
                if state.ho_records:
                    raise ValueError("Selection closed after opening the sealed holdout")
                check_count(db, args.extra_trials)
                ranking = rank_trials(state.records, policy, args.extra_trials)
                db.execute("INSERT INTO closing_counts VALUES(?)", (args.extra_trials,))
                return ranking
            case "ledgers":
                return _list_ledgers(state)
            case "status":
                if state.records and state.records[-1]["decision"] == Decision.PENDING:
                    _ensure_pending_revision(db, state.records[-1])
                return None
            case "finish" | "error":
                if state.records and state.records[-1]["decision"] in UNFINISHED:
                    _finish_pending_trial(db, args, policy, state)
                    return None
                if state.ho_records and state.ho_records[-1]["decision"] == Decision.PENDING:
                    _finish_pending_holdout(db, args, state)
                    return None
                raise ValueError("Expected the pending trial ID")
            case _:
                raise ValueError(f"Unknown action: {args.action}")


def preflight_init(source: Path, policy: dict) -> dict | None:
    """Validate frozen inputs and fold boundaries before creating campaign.sqlite3."""
    validate(policy)
    if not source.is_file():
        raise ValueError(f"Baseline strategy not found: {source}")
    log = Path("results.tsv")
    if log.exists() and log.read_text().strip() != "\t".join(COLUMNS):
        raise ValueError("Existing results.tsv requires a separate campaign directory")
    trial_paths("T000")
    summary = evaluate(source, None, quiet=True)
    if isinstance(summary, dict):
        warnings = summary.get("warnings")
        if summary.get("blocked"):
            reason = (
                " ".join(map(str, warnings)) if isinstance(warnings, list) else "Preflight blocked"
            )
            raise ValueError(reason)
        if isinstance(warnings, list):
            for warning in warnings:
                print(f"warning: {warning}", file=sys.stderr)
    manifest = json.loads(Path("manifest.json").read_text())
    if "parameter_grid" in manifest:
        integrity.validate_grid(manifest["parameter_grid"])
    if "holdout_constraints" in manifest:
        if not manifest["holdout_constraints"]:
            raise ValueError("Empty holdout_constraints")
        validate(dict(policy, constraints=manifest["holdout_constraints"]))
    grid = scenarios(manifest)
    ranking = [policy.get("ranking_objective", ""), *policy.get("secondary_objectives", [])]
    if any("_start_cagr_" in key for key in ranking) and not any(
        cell.cost_multiplier == 1 and cell.execution is None for cell in grid
    ):
        raise ValueError("Start CAGR ranking requires additional start dates")
    if policy.get("stress_constraints") and not grid:
        raise ValueError("Stress constraints require development scenarios")
    score_start = boundary_ns(manifest["score_start"])
    available = _extract_timestamps_ns(pl.read_parquet(Path(manifest["development"])))
    scored_ts = np.unique(available[available >= score_start])
    fold_cuts(scored_ts, policy)
    if policy.get("calibration", {}).get("lag", 0) >= len(scored_ts):
        raise ValueError("Calibration lag must be shorter than the scoring sample")
    if "calibration" in policy:
        plan = calibration_preflight(policy, scored_ts, manifest["timeframe"])
        print("Calibration plan " + json.dumps(plan), file=sys.stderr)
        return plan
    return None


def preflight_holdout_action(journal: Path, args: argparse.Namespace, policy: dict) -> str:
    """Run holdout validation outside the SQLite BEGIN IMMEDIATE write lock."""
    ro_uri = f"{journal.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(ro_uri, uri=True, timeout=60)) as db:
        state = _load_verified_campaign(db)
        if nt.__version__ != state.frozen["engine"]:
            raise ValueError(f"Restore naughty {state.frozen['engine']} before holdout evaluation")
        integrity.check_exposure(state.inspections)
        check_count(db, args.extra_trials)
    target, expected, _ = _check_holdout_reservation(
        state.records,
        state.ho_records,
        args.trial,
        args.holdout,
        state.manifest,
        policy,
        args.extra_trials,
    )
    # Persist exposure even if the snapshot later fails structural preflight.
    with closing(sqlite3.connect(journal, timeout=60)) as log, log:
        log.execute("BEGIN IMMEDIATE")
        integrity.check_exposure(integrity.exposure_history(log))
        if len(rows(log)) != len(state.records) or len(holdout_rows(log)) != len(state.ho_records):
            raise ValueError("Campaign changed before holdout inspection")
        check_count(log, args.extra_trials)
        args.inspection = log.execute(
            "INSERT INTO inspections(trial,snapshot,extra) VALUES(?,?,?)",
            (args.trial, expected, args.extra_trials),
        ).lastrowid
    verify(target)
    saved = Path(target["parameters"])
    snapshot = preflight_holdout(saved, args.holdout, policy=policy)
    if snapshot != expected:
        raise ValueError("Holdout snapshot changed since eligibility check")
    if not state.ho_records and state.manifest.get("compare_baseline", True):
        baseline = Path(state.records[0]["parameters"])
        if preflight_holdout(baseline, args.holdout, policy=policy) != snapshot:
            raise ValueError("Holdout snapshot changed since preflight")
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser(
        "init", help="Freeze settings and score T000 outside the candidate budget"
    )
    init.add_argument("source", type=Path)
    init.set_defaults(hypothesis="Fixed baseline", parent="")
    run = sub.add_parser("run", help="Reserve one attempt, score and record it")
    run.add_argument("source", type=Path)
    run.add_argument("hypothesis")
    run.add_argument("--parent", default="T000")
    run.add_argument(
        "--prediction",
        choices=[
            "maximize_cagr",
            "maximize_sharpe",
            "minimize_max_drawdown",
            "minimize_volatility",
            "minimize_ulcer_index",
        ],
        help="Prediction to test against the parent, defaults to the frozen objective",
    )
    ho = sub.add_parser(
        "holdout", help="Evaluate one qualified review finalist once on the sealed holdout"
    )
    ho.set_defaults(inspection=None)
    ho.add_argument("trial")
    ho.add_argument("holdout", type=Path)
    ho.add_argument(
        "--extra-trials",
        type=int,
        help="Required for the finalist. Count mid-campaign screens and sweep cells, even if zero.",
    )
    sub.add_parser(
        "rank", help="Rank constrained review candidates before opening holdout"
    ).add_argument("--extra-trials", type=int, required=True)
    adjudicate = sub.add_parser("adjudicate", help="Resolve a holdout exposure after human review")
    adjudicate.add_argument("inspection", type=int)
    adjudicate.add_argument("decision", choices=["resume", "retire"])
    adjudicate.add_argument("evidence", type=Path)
    adjudicate.add_argument("--reviewer", required=True)
    recheck = sub.add_parser("recheck", help="Recheck a development trial with journal reviews")
    recheck.add_argument("trial")
    recheck.add_argument("--extra-trials", type=int, required=True)
    review = sub.add_parser("attest", help="Record a human review against immutable evidence")
    review.add_argument("trial")
    review.add_argument("topic", choices=integrity.TOPICS)
    review.add_argument("verdict", choices=["accept", "reject"])
    review.add_argument("evidence", type=Path)
    review.add_argument("--reviewer", required=True)
    audit = sub.add_parser(
        "audit", help="Check five promotion questions against verified campaign evidence"
    )
    audit.add_argument("--registry", type=Path)
    sub.add_parser("ledgers", help="List verified development ledgers in trial order")
    sub.add_parser("status", help="Recover the export and display the remaining budget")
    sub.add_parser("finish", help="Recover completed evidence without scoring").add_argument(
        "trial"
    )
    fail = sub.add_parser("error", help="Close a failed or interrupted attempt")
    fail.add_argument("trial")
    fail.add_argument("reason")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parent:
        parser.error("Run inside the copied campaign directory")
    policy = json.loads(Path("gates.json").read_text())
    validate(policy)
    journal = Path("campaign.sqlite3")
    initial_plan = None
    expected_ho_sha: str | None = None
    if args.action == "init":
        if journal.exists():
            parser.error("Campaign journal already exists")
        initial_plan = preflight_init(args.source, policy)
    elif not journal.is_file():
        parser.error("Initialize a new campaign or restore the missing journal")
    with closing(sqlite3.connect(journal, timeout=60)) as db:
        action = args.action
        try:
            if action == "holdout":
                expected_ho_sha = preflight_holdout_action(journal, args, policy)
            record = update(db, args, policy, expected_holdout_sha256=expected_ho_sha)
        except CalibrationError:
            inspected = action == "holdout" and args.inspection is not None
            if action != "holdout" or inspected:
                export(db, policy["budget"])
            if inspected:
                print(
                    f"Restore calibration and have a reviewer assess inspection {args.inspection}. "
                    f"Use campaign.py adjudicate {args.inspection} with the decision and evidence. "
                    "Retry holdout only if the reviewer approves resuming.",
                    file=sys.stderr,
                )
            else:
                retry = shlex.join(["campaign.py", *sys.argv[1:]])
                print(f"Restore calibration and run {retry}", file=sys.stderr)
            raise
        if action in ("ledgers", "rank", "attest", "audit", "recheck"):
            print(json.dumps(record, indent=2, allow_nan=False))
            return
        status = export(db, policy["budget"])
        if record:
            trial_id = record["trial_id"]
            saved = Path(record["parameters"])
            if action == "holdout":
                print(f"Reserved holdout {trial_id}", file=sys.stderr, flush=True)
            else:
                print(f"Reserved {trial_id}", file=sys.stderr, flush=True)
                # A concurrent status check may already have restored this revision.
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    _ensure_pending_revision(db, record)
            phase = "Evaluation"
            try:
                out = Path(record["evidence"])
                if action == "holdout":
                    evaluate(
                        saved,
                        out,
                        holdout=args.holdout,
                        expected_holdout_sha256=record["holdout_sha256"],
                    )
                else:
                    evaluate(saved, out)
                phase = "Finish"
                update(db, argparse.Namespace(action="finish", trial=trial_id), policy)
            except CalibrationError:
                export(db, policy["budget"])
                print(f"Restore calibration and run campaign.py finish {trial_id}", file=sys.stderr)
                raise
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                reason = (
                    f"{phase} failed ({detail})"
                    if (Path(record["evidence"]) / "result.json").exists()
                    else detail
                )
                try:
                    update(
                        db,
                        argparse.Namespace(action="error", trial=trial_id, reason=reason),
                        policy,
                    )
                    export(db, policy["budget"])
                except Exception as fallback_exc:
                    print(
                        f"Original {phase.lower()} failure before journal error: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    raise fallback_exc from exc
                raise
            status = export(db, policy["budget"])
        if "calibration" in policy:
            status["initial_calibration_plan"] = (
                initial_plan
                if initial_plan is not None
                else calibration_plan(tail(policy), policy["calibration"]["replications"])
            )
        print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
