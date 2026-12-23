"""Single-writer campaign journal for a fixed baseline and trusted local strategies."""

import argparse
import csv
import hashlib
import json
import math
import shlex
import shutil
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import integrity
import numpy as np
import polars as pl
import research_profile as profile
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
    "research_profile.py",
)


UNFINISHED = (Decision.PENDING, Decision.CALIBRATION_PENDING)


@dataclass(frozen=True, slots=True)
class _CampaignState:
    frozen: dict
    manifest: dict
    records: list[dict]
    ho_records: list[dict]
    inspections: list[dict]
    screens: list[dict]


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


def screen_rows(db: sqlite3.Connection) -> list[dict]:
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='screens'"
    ).fetchone()
    if not exists:
        return []
    result = []
    for record, reserved, finished in db.execute(
        "SELECT record,reserved,finished FROM screens ORDER BY rowid"
    ):
        data = json.loads(record)
        if not isinstance(data, dict):
            raise TypeError("Invalid screen record")
        if type(data.get("alternatives")) is not int or data["alternatives"] < 1:
            raise ValueError("Invalid screen alternatives")
        result.append({**data, "reserved": reserved, "finished": finished})
    return result


def journaled_screen_alternatives(db: sqlite3.Connection) -> int:
    return sum(screen["alternatives"] for screen in screen_rows(db))


def external_count(db: sqlite3.Connection) -> int:
    return db.execute("SELECT coalesce(max(external),0) FROM external_counts").fetchone()[0]


def closing_count(db: sqlite3.Connection, external: int | None, *, record=False) -> int | None:
    if external is None:
        return None
    if type(external) is not int or external < 0:
        raise ValueError("Invalid extra_trials")
    if external < external_count(db):
        raise ValueError("Extra trial count cannot decrease after ranking")
    screens = journaled_screen_alternatives(db)
    total = external + screens
    check_count(db, total)
    if record:
        db.execute("INSERT INTO external_counts VALUES(?,?)", (external, screens))
    return total


def brief_policy(db, policy, state):
    return {
        **policy,
        "_external": external_count(db),
        "_journal": _record_digest(
            {
                "counts": db.execute("SELECT * FROM external_counts ORDER BY rowid").fetchall(),
                "closing": db.execute("SELECT extra FROM closing_counts ORDER BY rowid").fetchall(),
                "holds": state.ho_records,
                "inspections": state.inspections,
            }
        ),
    }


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
        "screens_used": len(screen_rows(db)),
        "screen_alternatives": journaled_screen_alternatives(db),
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
    db.execute("""CREATE TABLE external_counts (
        external INTEGER NOT NULL CHECK(external>=0),
        screens INTEGER NOT NULL CHECK(screens>=0)
    )""")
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
    db.execute("""CREATE TABLE screens (
        id TEXT PRIMARY KEY, record TEXT NOT NULL,
        reserved TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT
    )""")
    db.execute("""CREATE TRIGGER protect_screens_insert BEFORE INSERT ON screens
        WHEN EXISTS(SELECT 1 FROM screens WHERE id=NEW.id OR rowid=NEW.rowid)
          OR NEW.finished IS NOT NULL OR json_extract(NEW.record,'$.status') IS NOT 'pending'
          OR json_extract(NEW.record,'$.screen_id') IS NOT NEW.id
        BEGIN SELECT RAISE(ABORT,'Immutable campaign history'); END""")
    db.execute("""CREATE TRIGGER protect_screens_delete BEFORE DELETE ON screens
        BEGIN SELECT RAISE(ABORT,'Immutable campaign history'); END""")
    db.execute("""CREATE TRIGGER protect_screens_update BEFORE UPDATE ON screens
        WHEN OLD.finished IS NOT NULL OR NEW.finished IS NULL OR NEW.id IS NOT OLD.id
          OR NEW.rowid IS NOT OLD.rowid OR NEW.reserved IS NOT OLD.reserved
          OR json_extract(OLD.record,'$.status') IS NOT 'pending'
          OR coalesce(json_extract(NEW.record,'$.status'),'')
                NOT IN ('completed','rejected','error')
          OR json_remove(OLD.record,'$.status','$.artifacts','$.ledger','$.summary','$.note',
                         '$.signals_sha256','$.returns_sha256')
             IS NOT json_remove(NEW.record,'$.status','$.artifacts','$.ledger','$.summary','$.note',
                                '$.signals_sha256','$.returns_sha256')
        BEGIN SELECT RAISE(ABORT,'Immutable campaign history'); END""")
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
    manifest = json.loads(Path("manifest.json").read_text())
    trial = f"T{len(records):03}"
    if records:
        parent = args.parent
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
        control_ref = getattr(args, "control_ref", None) or parent
        control_record = next(
            (
                r
                for r in records
                if r["trial_id"] == control_ref
                and r["decision"]
                not in (
                    Decision.ERROR,
                    Decision.INVALID,
                    Decision.PENDING,
                    Decision.CALIBRATION_PENDING,
                )
            ),
            None,
        )
        if control_record is None:
            raise ValueError("Unknown or failed control")
        control_metric = getattr(args, "control_metric", None)
        control_direction = getattr(args, "control_direction", None)
        prediction = args.prediction or policy.get("objective", "maximize_sharpe")
        direction, field = prediction.split("_", 1)
        if args.prediction and (
            (control_metric is not None and field != control_metric)
            or (control_direction is not None and direction != control_direction)
        ):
            raise ValueError("Control metric or direction conflicts with --prediction")
        if control_metric is not None:
            field = control_metric
            direction = (
                "minimize" if field in ("max_drawdown", "volatility", "ulcer_index") else "maximize"
            )
        direction = control_direction or direction
        prediction = f"{direction}_{field}"
        control_value = trial_metric(load_trial(Path(control_record["evidence"])), field)
        if control_value is None:
            raise ValueError(
                f"Control {control_ref} has undefined {field}; "
                "pass an explicit --prediction such as maximize_cagr"
            )
        minimum_effect = getattr(args, "control_min_effect", None)
        if minimum_effect is not None and not (
            isinstance(minimum_effect, (int, float))
            and not isinstance(minimum_effect, bool)
            and math.isfinite(minimum_effect)
            and minimum_effect >= 0
        ):
            raise ValueError("Control minimum effect must be a finite non-negative number")
        mechanism_id = getattr(args, "mechanism", None) or manifest.get("mechanism")
        kind = getattr(args, "kind", None) or "discovery"
        control = {
            "ref": control_ref,
            "rival": getattr(args, "control_rival", None),
            "metric": field,
            "direction": direction,
            "minimum_effect": minimum_effect,
        }
    else:
        parent = ""
        prediction = None
        mechanism_id = manifest.get("mechanism")
        kind = "baseline"
        control = None
    source = args.source.read_bytes()
    saved, out = trial_paths(trial)
    record = {
        "trial_id": trial,
        "parent_id": parent,
        "prediction": prediction,
        "hypothesis": args.hypothesis,
        "revision": hashlib.sha256(source).hexdigest(),
        "parameters": saved.as_posix(),
        "command": f"uv run python evaluate.py {saved.as_posix()} {out.as_posix()}",
        "decision": str(Decision.PENDING),
        "evidence": out.as_posix(),
        "mechanism_id": mechanism_id,
        "kind": kind,
        "control": control,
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
    extra_trials: int | None = None,
) -> dict:
    effective_extra = args.extra_trials if extra_trials is None else extra_trials
    target, ho_sha, final = _check_holdout_reservation(
        records,
        ho_records,
        args.trial,
        args.holdout,
        manifest,
        policy,
        effective_extra,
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
        record["evidence_summary"] = profile.common_evidence_summary(
            record, trial, policy, meta["manifest"]
        )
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
    control_spec = record["control"] if isinstance(record.get("control"), dict) else {}
    control_ref = control_spec.get("ref") or record["parent_id"]
    control = next(r for r in records if r["trial_id"] == control_ref)
    parent_trial = load_trial(Path(control["evidence"]))
    prediction = record.get("prediction")
    if not prediction and control_spec.get("metric"):
        prediction = f"{control_spec.get('direction') or 'maximize'}_{control_spec['metric']}"
    prediction = prediction or policy.get("objective", "maximize_sharpe")
    direction, field = prediction.split("_", 1)
    left, right = (trial_metric(t, field) for t in (parent_trial, trial))
    outcome = "undefined"
    minimum_effect = control_spec.get("minimum_effect")
    if is_finite_number(left) and is_finite_number(right):
        improved = (
            float(right) > float(left) if direction == "maximize" else float(right) < float(left)
        )
        if improved and minimum_effect is not None:
            improvement = (
                float(right) - float(left)
                if direction == "maximize"
                else float(left) - float(right)
            )
            improved = improvement >= float(minimum_effect)
        outcome = "supported" if improved else "falsified"
    report["falsification"] = {
        "control": control["trial_id"],
        "prediction": prediction,
        "control_value": left,
        "candidate_value": right,
        "outcome": outcome,
    }
    if minimum_effect is not None:
        report["falsification"]["minimum_effect"] = minimum_effect
    record["decision"] = report["decision"]
    record["gates"] = json.dumps(report, allow_nan=False)
    record["evidence_summary"] = profile.common_evidence_summary(
        record, trial, policy, meta["manifest"]
    )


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
    profile.resolve_research_contract(manifest)
    if digest(Path(manifest["development"])) != manifest["sha256"]:
        raise ValueError("Development snapshot changed")
    records = rows(db)
    ho_records = holdout_rows(db)
    integrity.attach(db, records, ho_records)
    inspections = integrity.exposure_history(db)
    for r in (*records, *ho_records):
        if r["decision"] not in (Decision.PENDING, Decision.ERROR, Decision.INVALID):
            verify(r)
    screens = screen_rows(db)
    for screen in screens:
        verify_screen(screen)
    return _CampaignState(frozen, manifest, records, ho_records, inspections, screens)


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
    effective_extra = closing_count(db, args.extra_trials, record=True)
    assert effective_extra is not None
    corrected = apply_cli_overrides(policy, extra_trials=effective_extra)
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
    db.execute("INSERT INTO closing_counts VALUES(?)", (effective_extra,))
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
            profile.resolve_research_contract(manifest)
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
        if args.action == "screen":
            integrity.check_exposure(state.inspections)
            if state.ho_records:
                raise ValueError("Campaign closed after opening the sealed holdout")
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
                    screens=state.screens,
                )
            case "run":
                if state.ho_records:
                    raise ValueError("Campaign closed after opening the sealed holdout")
                return reserve(db, state.records, args, policy)
            case "holdout":
                effective_extra = closing_count(db, args.extra_trials)
                if (
                    not state.inspections
                    or state.inspections[-1]["decision"] is not None
                    or state.inspections[-1]["id"] != args.inspection
                    or state.inspections[-1]["extra"] != effective_extra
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
                    extra_trials=effective_extra,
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
                effective_extra = closing_count(db, args.extra_trials, record=True)
                assert effective_extra is not None
                ranking = rank_trials(state.records, policy, effective_extra)
                db.execute("INSERT INTO closing_counts VALUES(?)", (effective_extra,))
                return ranking
            case "screen":
                if args.screen_action == "reserve":
                    return _screen_reserve(db, args, state)
                return _screen_finish(db, args)
            case "screens":
                return _screens_summary(state.manifest, screen_rows(db))
            case "brief":
                return build_brief(
                    args.role,
                    state.records,
                    state.screens,
                    brief_policy(db, policy, state),
                    state.manifest,
                    state.frozen,
                    trial_id=args.trial,
                )
            case "collision":
                return _collision(state.records, screen_rows(db), args, state.manifest)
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


def _screen_next_id(screens: list[dict]) -> str:
    numbers = []
    for screen in screens:
        sid = str(screen.get("screen_id") or "")
        if sid.startswith("S") and sid[1:].isdigit():
            numbers.append(int(sid[1:]))
    return f"S{(max(numbers) + 1 if numbers else 1):03d}"


def archive_screen_file(screen_id: str, kind: str, source: Path) -> Path:
    if not source.is_file():
        raise ValueError(f"Screen {kind} not found: {source}")
    folder = Path("screen_evidence") / screen_id
    if folder.parent.is_symlink() or folder.is_symlink():
        raise ValueError("Expected a real screen evidence directory")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / kind
    with TemporaryDirectory(dir=folder) as tmp:
        saved = Path(tmp) / kind
        shutil.copyfile(source, saved)
        saved.replace(path)
    return path


def verify_screen(screen: dict) -> None:
    folder = Path("screen_evidence") / screen["screen_id"]
    for kind, expected in {"spec": screen["spec_sha256"], **screen["artifacts"]}.items():
        path = folder / kind
        if (
            kind not in ("spec", "ledger", "summary")
            or not path.is_file()
            or path.resolve() != path.absolute()
            or digest(path) != expected
        ):
            raise ValueError(f"Screen evidence changed: {path}")


def _screen_reserve(
    db: sqlite3.Connection, args: argparse.Namespace, state: _CampaignState
) -> dict:
    contract = profile.resolve_research_contract(state.manifest)
    mechanism_id = args.mechanism_id.strip() if isinstance(args.mechanism_id, str) else ""
    kind = args.kind.strip() if isinstance(args.kind, str) else ""
    if not mechanism_id:
        raise ValueError("Provide a mechanism ID for the screen")
    if not kind:
        raise ValueError("Provide a kind for the screen")
    alternatives = args.alternatives
    if type(alternatives) is not int or alternatives < 1:
        raise ValueError("Screen alternatives must be a positive integer")
    spec = Path(args.spec)
    if not spec.is_file():
        raise ValueError(f"Screen specification not found: {spec}")
    used = journaled_screen_alternatives(db)
    budget = contract["screen_budget"]
    if contract["version"] >= 2 and used + alternatives > budget:
        raise ValueError(f"Screen budget exceeded: {used} used + {alternatives} > {budget}")
    screens = screen_rows(db)
    screen_id = _screen_next_id(screens)
    saved_spec = archive_screen_file(screen_id, "spec", spec)
    record = {
        "screen_id": screen_id,
        "mechanism_id": mechanism_id,
        "kind": kind,
        "hypothesis": args.hypothesis or "",
        "spec_path": saved_spec.as_posix(),
        "spec_sha256": digest(saved_spec),
        "development_sha256": digest(Path(state.manifest["development"])),
        "alternatives": alternatives,
        "status": "pending",
        "artifacts": {},
        "ledger": None,
        "note": None,
    }
    db.execute("INSERT INTO screens(id,record) VALUES(?,?)", (screen_id, json.dumps(record)))
    return record


def _screen_finish(db: sqlite3.Connection, args: argparse.Namespace) -> dict:
    row = db.execute(
        "SELECT record,reserved,finished FROM screens WHERE id=?", (args.screen_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown screen: {args.screen_id}")
    record = json.loads(row[0])
    if not isinstance(record, dict):
        raise TypeError("Invalid screen record")
    if row[2] is not None:
        raise ValueError(f"Screen already finished: {args.screen_id}")
    artifacts = {}
    for kind in ("summary", "ledger"):
        source = getattr(args, kind)
        if source is not None:
            saved = archive_screen_file(args.screen_id, kind, source)
            artifacts[kind] = digest(saved)
            record[kind] = saved.as_posix()
    if args.status == "completed" and not artifacts:
        raise ValueError("Completed screen requires a summary or ledger")
    for field in ("signals_sha256", "returns_sha256"):
        value = getattr(args, field)
        if value is not None:
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
                raise ValueError(f"Invalid {field}")
            record[field] = value.lower()
    record["status"] = args.status
    record["artifacts"] = artifacts
    if args.note is not None:
        record["note"] = args.note
    db.execute(
        "UPDATE screens SET record=?,finished=CURRENT_TIMESTAMP WHERE id=? AND finished IS NULL",
        (json.dumps(record), args.screen_id),
    )
    updated = db.execute(
        "SELECT reserved,finished FROM screens WHERE id=?", (args.screen_id,)
    ).fetchone()
    return {**record, "reserved": updated[0], "finished": updated[1]}


def _screens_summary(manifest: dict, screens: list[dict]) -> dict:
    contract = profile.resolve_research_contract(manifest)
    used = sum(
        screen["alternatives"]
        for screen in screens
        if type(screen.get("alternatives")) is int and screen["alternatives"] > 0
    )
    budget = contract["screen_budget"]
    remaining = max(0, budget - used) if contract["version"] >= 2 else None
    pending = [s for s in screens if s.get("status") == "pending"]
    return {
        "screens": screens,
        "used_alternatives": used,
        "screen_budget": budget,
        "remaining_alternatives": remaining,
        "pending": pending,
    }


def _record_digest(record: object) -> str:
    payload = json.dumps(record, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def _snapshot_stamp(records: list[dict], screens: list[dict], frozen: dict, journal=None) -> dict:
    protocol_sha256 = hashlib.sha256(
        json.dumps(frozen, sort_keys=True, default=str).encode()
    ).hexdigest()
    state_payload = json.dumps(
        {
            "protocol": protocol_sha256,
            "journal": journal,
            "trials": [_record_digest(record) for record in records],
            "screens": [_record_digest(screen) for screen in screens],
        },
        sort_keys=True,
    ).encode()
    return {
        "protocol_sha256": protocol_sha256,
        "latest_trial_id": records[-1].get("trial_id") if records else None,
        "trial_count": len(records),
        "latest_screen_id": (
            (screens[-1].get("screen_id") or screens[-1].get("id")) if screens else None
        ),
        "screen_count": len(screens),
        "state_sha256": hashlib.sha256(state_payload).hexdigest(),
    }


def _parse_report(record: dict) -> dict:
    value = record.get("gates")
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _parse_scores(record: dict) -> dict:
    value = record.get("scores")
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _budget_info(policy: dict, records: list[dict], screens: list[dict], contract: dict) -> dict:
    used = max(0, len(records) - 1)
    budget = policy.get("budget", 0)
    if type(budget) is not int or budget < 0:
        budget = 0
    used_alternatives = sum(
        screen["alternatives"]
        for screen in screens
        if type(screen.get("alternatives")) is int and screen["alternatives"] > 0
    )
    screen_budget = contract["screen_budget"]
    screen_remaining = (
        max(0, screen_budget - used_alternatives) if contract["version"] >= 2 else None
    )
    return {
        "external_trials": policy.get("_external", 0),
        "total_counted_trials": policy.get("prior_trials_including_baseline", 1)
        + used
        + used_alternatives
        + policy.get("_external", 0),
        "engine_budget": budget,
        "engine_used": used,
        "engine_remaining": max(0, budget - used),
        "screen_budget": screen_budget,
        "screen_used_alternatives": used_alternatives,
        "screen_remaining_alternatives": screen_remaining,
        "screen_count": len(screens),
    }


def _manifest_brief(manifest: dict, contract: dict) -> dict:
    symbols = manifest.get("symbols")
    if not isinstance(symbols, list):
        symbols = []
        if manifest.get("symbol") is not None:
            symbols.append(manifest["symbol"])
        references = manifest.get("reference_symbols")
        if isinstance(references, list):
            symbols.extend(references)
    return {
        "research": contract,
        "venue": manifest.get("venue"),
        "timeframe": manifest.get("timeframe"),
        "fees": manifest.get("fees"),
        "symbols": symbols,
        "reference_symbols": manifest.get("reference_symbols", []),
        "capital": manifest.get("capital"),
        "price_precision": manifest.get("price_precision"),
        "settle_funding": manifest.get("settle_funding"),
        "score_start": manifest.get("score_start"),
        "holdout_start": manifest.get("holdout_start"),
        "compare_baseline": manifest.get("compare_baseline"),
    }


def _gates_brief(policy: dict, budget: dict) -> dict:
    keys = (
        "objective",
        "selection",
        "constraints",
        "stress_constraints",
        "min_trades",
        "min_fold_wins",
        "min_sharpe",
        "min_sharpe_gain",
        "min_cagr",
        "min_cagr_gain",
        "max_drawdown_increase",
        "block_bars",
        "draws",
        "seed",
        "calibration",
    )
    return {
        **{key: policy[key] for key in keys if key in policy},
        "budget": budget,
    }


def _brief_target(records: list[dict], trial_id: str | None) -> dict:
    if trial_id is not None:
        target = next((r for r in records if r.get("trial_id") == trial_id), None)
        if target is None:
            raise ValueError(f"Unknown trial: {trial_id}")
        return target
    completed = [
        record
        for record in records
        if record.get("decision")
        not in (str(Decision.PENDING), str(Decision.CALIBRATION_PENDING), "error", "invalid")
    ]
    if not completed:
        raise ValueError("No completed trial available for brief")
    return completed[-1]


def _brief_lineage(records: list[dict], target: dict) -> list[dict]:
    by_id = {r.get("trial_id"): r for r in records}
    chain = []
    seen = set()
    current = target
    while current is not None and current.get("trial_id") not in seen:
        tid = current.get("trial_id")
        seen.add(tid)
        chain.append(
            {
                "trial_id": tid,
                "parent_id": current.get("parent_id"),
                "mechanism_id": current.get("mechanism_id"),
                "kind": current.get("kind"),
                "hypothesis": current.get("hypothesis"),
                "decision": current.get("decision"),
            }
        )
        parent_id = current.get("parent_id")
        current = by_id.get(parent_id) if parent_id else None
    chain.reverse()
    return chain


def _reviewed_brief_records(
    records: list[dict], target: dict, policy: dict, manifest: dict, *, review_all: bool
) -> list[dict]:
    """Refresh comparisons without rewriting the journal's original decisions."""
    if records[0]["decision"] != Decision.BASELINE:
        return records
    base = integrity.reviewed(records[0], load_trial)
    benchmark = base[1]
    refreshed = []
    for record in records:
        if (not review_all and record is not target) or record["decision"] in (
            Decision.PENDING,
            Decision.CALIBRATION_PENDING,
            Decision.ERROR,
            Decision.INVALID,
        ):
            refreshed.append(record)
            continue
        row = record.copy()
        trial = base
        if record is not records[0]:
            trial = integrity.reviewed(record, load_trial)
            report = compare(base, trial, policy)
            report["falsification"] = _parse_report(record).get("falsification")
            row.update(decision=report["decision"], gates=report)
            frame = trial[1]
            if all(frame[k].equals(benchmark[k]) for k in ("ts_event", "periods_per_year")):
                row["benchmark_T000"] = integrity.benchmark_attribution(
                    frame["net_return"].to_numpy(),
                    benchmark["net_return"].to_numpy(),
                    frame["periods_per_year"][0],
                )
        row["signal_check"] = trial[0]["signal_check"]
        row["evidence_summary"] = profile.common_evidence_summary(row, trial, policy, manifest)
        refreshed.append(row)
    return refreshed


def _brief_diagnostics(target: dict) -> dict:
    report = _parse_report(target)
    meta = {}
    evidence = target.get("evidence")
    if isinstance(evidence, str):
        result = Path(evidence) / "result.json"
        if result.is_file():
            try:
                loaded = json.loads(result.read_text())
            except OSError, json.JSONDecodeError:
                loaded = {}
            if isinstance(loaded, dict):
                meta = loaded
    return {
        "decision": target.get("decision"),
        "reason": report.get("reason"),
        "scores": _parse_scores(target),
        "gates": report.get("gates"),
        "folds": report.get("folds"),
        "stress": {
            "status": report.get("stress_status"),
            "scenarios": report.get("scenarios"),
        },
        "control": {
            "spec": target.get("control"),
            "falsification": report.get("falsification"),
        },
        "metrics": meta.get("diagnostics"),
        "quality": meta.get("quality"),
    }


def _mechanism_summary(records: list[dict], screens: list[dict], manifest: dict) -> dict:
    fallback = manifest.get("mechanism") if isinstance(manifest.get("mechanism"), str) else None
    summary: dict[str, dict] = {}

    def entry(mechanism: str) -> dict:
        return summary.setdefault(
            mechanism,
            {
                "mechanism_id": mechanism,
                "trials": [],
                "screens": [],
                "kinds": [],
                "decisions": {},
                "screen_statuses": {},
                "screen_alternatives": 0,
                "hypotheses": [],
            },
        )

    for record in records:
        mechanism = record.get("mechanism_id") or fallback or "<unspecified>"
        item = entry(mechanism)
        tid = record.get("trial_id")
        if tid is not None:
            item["trials"].append(tid)
        kind = record.get("kind")
        if isinstance(kind, str) and kind not in item["kinds"]:
            item["kinds"].append(kind)
        decision = record.get("decision")
        if isinstance(decision, str):
            item["decisions"][decision] = item["decisions"].get(decision, 0) + 1
        hypothesis = record.get("hypothesis")
        if isinstance(hypothesis, str) and hypothesis not in item["hypotheses"]:
            item["hypotheses"].append(hypothesis)
    for screen in screens:
        mechanism = screen.get("mechanism_id") or "<unspecified>"
        item = entry(mechanism)
        sid = screen.get("screen_id") or screen.get("id")
        if sid is not None:
            item["screens"].append(sid)
        kind = screen.get("kind")
        if isinstance(kind, str) and kind not in item["kinds"]:
            item["kinds"].append(kind)
        status = screen.get("status")
        if isinstance(status, str):
            item["screen_statuses"][status] = item["screen_statuses"].get(status, 0) + 1
        alternatives = screen.get("alternatives")
        if type(alternatives) is int and alternatives > 0:
            item["screen_alternatives"] += alternatives
        hypothesis = screen.get("hypothesis")
        if isinstance(hypothesis, str) and hypothesis not in item["hypotheses"]:
            item["hypotheses"].append(hypothesis)
    return summary


def _duplicate_links(records: list[dict]) -> list[dict]:
    links = []
    for index, record in enumerate(records):
        for key in ("signals_sha256", "returns_sha256"):
            value = record.get(key)
            if not isinstance(value, str) or not value:
                continue
            earlier = next(
                (
                    prior
                    for prior in records[:index]
                    if prior.get(key) == value and prior.get("trial_id") != record.get("trial_id")
                ),
                None,
            )
            if earlier is not None:
                links.append(
                    {
                        "trial_id": record.get("trial_id"),
                        "related_trial": earlier.get("trial_id"),
                        "field": key,
                        "sha256": value,
                    }
                )
    return links


def build_brief(
    role: str,
    records: list[dict],
    screens: list[dict],
    policy: dict,
    manifest: dict,
    frozen: dict,
    *,
    trial_id: str | None = None,
) -> dict:
    contract = profile.resolve_research_contract(manifest)
    snapshot = _snapshot_stamp(records, screens, frozen, policy.get("_journal"))
    budget = _budget_info(policy, records, screens, contract)
    if role == "discovery":
        text = (
            "# Discovery mandate\n\n"
            "Propose a hypothesis and a falsifiable control under the research contract "
            "and gates in brief.json. Prior campaign notes are withheld.\n"
        )
        return {
            "role": "discovery",
            "snapshot": snapshot,
            "mandate": {
                "path": "program.md",
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": text,
            },
            "manifest": _manifest_brief(manifest, contract),
            "gates": _gates_brief(policy, budget),
            "profile": {
                "profile": contract["profile"],
                "profiles": list(profile.PROFILES),
                "routing_flags": list(profile.ROUTING_FLAGS),
                "claim": contract["claim"],
                "observation_unit": contract["observation_unit"],
                "independence_unit": contract["independence_unit"],
                "benchmark": contract["benchmark"],
            },
            "budget": budget,
        }
    target = _brief_target(records, trial_id)
    target_id = target.get("trial_id")
    corrected = apply_cli_overrides(
        {key: value for key, value in policy.items() if not key.startswith("_")},
        extra_trials=policy.get("_external", 0) + budget["screen_used_alternatives"],
    )
    records = _reviewed_brief_records(
        records, target, corrected, manifest, review_all=role == "review"
    )
    target = _brief_target(records, target_id)
    if role == "refinement":
        return {
            "role": "refinement",
            "snapshot": snapshot,
            "trial": target_id,
            "lineage": _brief_lineage(records, target),
            "evidence_summary": target.get("evidence_summary")
            or profile.common_evidence_summary(target, None, policy, manifest),
            "diagnostics": _brief_diagnostics(target),
            "budget": budget,
        }
    if role == "falsification":
        report = _parse_report(target)
        return {
            "role": "falsification",
            "snapshot": snapshot,
            "trial": target_id,
            "mechanism_id": target.get("mechanism_id") or manifest.get("mechanism"),
            "hypothesis": target.get("hypothesis"),
            "control": target.get("control"),
            "falsification": report.get("falsification"),
            "routing_diagnostics": profile.diagnose_routing_flags(
                records, screens, target, policy, manifest
            ),
            "decision": target.get("decision"),
            "budget": budget,
        }
    if role == "review":
        return {
            "role": "review",
            "snapshot": snapshot,
            "mechanisms": _mechanism_summary(records, screens, manifest),
            "duplicates": _duplicate_links(records),
            "routing_flags": profile.diagnose_routing_flags(
                records, screens, None, policy, manifest
            ),
            "budget": {
                **budget,
                "trials_used": max(0, len(records) - 1),
                "screens_used_alternatives": budget["screen_used_alternatives"],
            },
        }
    raise ValueError(f"Unknown brief role: {role}")


def _brief_markdown(brief: dict) -> str:
    lines = [f"# {str(brief.get('role', 'research')).capitalize()} brief", ""]
    snapshot = brief.get("snapshot")
    if isinstance(snapshot, dict):
        lines.append("## Snapshot")
        for key, value in snapshot.items():
            lines.append(f"- **{key}**: `{value}`")
        lines.append("")
    for key, value in brief.items():
        if key in ("role", "snapshot"):
            continue
        lines.append(f"## {key}")
        lines.append("```json")
        lines.append(json.dumps(value, indent=2, sort_keys=True, default=str))
        lines.append("```")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _token_overlap(candidate: str, existing: object) -> bool:
    if not isinstance(existing, str):
        return False
    a = profile._tokens(candidate)
    b = profile._tokens(existing)
    if not a or not b:
        return False
    shared = a & b
    if not shared:
        return False
    jaccard = len(shared) / len(a | b)
    return (
        len(shared) >= 2 or jaccard >= 0.5 or candidate.strip().lower() == existing.strip().lower()
    )


def _collision(
    records: list[dict], screens: list[dict], args: argparse.Namespace, manifest: dict
) -> dict:
    mechanism = args.mechanism.strip() if isinstance(args.mechanism, str) else ""
    if not mechanism:
        raise ValueError("Provide a mechanism ID to check")
    fallback = manifest.get("mechanism") if isinstance(manifest.get("mechanism"), str) else None

    def matching_fields(row: dict, mid: str | None) -> list[str]:
        matched = ["mechanism_id"] if mid == mechanism else []
        for key in ("signals_sha256", "returns_sha256"):
            value = getattr(args, key, None)
            if value and row.get(key) == value.lower():
                matched.append(key)
        if args.hypothesis and _token_overlap(args.hypothesis, row.get("hypothesis")):
            matched.append("hypothesis")
        control = row.get("control") or {}
        ref = getattr(args, "control_ref", None)
        rival = getattr(args, "control_rival", None)
        if ref and ref == control.get("ref"):
            matched.append("control_ref")
        if rival and _token_overlap(rival, control.get("rival")):
            matched.append("control_rival")
        return matched

    matches = []
    for record in records:
        mid = record.get("mechanism_id") or fallback
        matched = matching_fields(record, mid)
        if not matched:
            continue
        report = _parse_report(record)
        matches.append(
            {
                "kind": "trial",
                "control": record.get("control"),
                "id": record.get("trial_id"),
                "trial_id": record.get("trial_id"),
                "mechanism_id": mid,
                "hypothesis": record.get("hypothesis"),
                "decision": record.get("decision"),
                "status": None,
                "matched_on": matched,
                "scores": _parse_scores(record),
                "falsification": report.get("falsification"),
                "revision": record.get("revision"),
            }
        )
    for screen in screens:
        mid = screen.get("mechanism_id")
        matched = matching_fields(screen, mid)
        if not matched:
            continue
        matches.append(
            {
                "kind": "screen",
                "id": screen.get("screen_id") or screen.get("id"),
                "screen_id": screen.get("screen_id") or screen.get("id"),
                "mechanism_id": mid,
                "hypothesis": screen.get("hypothesis"),
                "decision": None,
                "status": screen.get("status"),
                "matched_on": matched,
                "alternatives": screen.get("alternatives"),
                "artifacts": screen.get("artifacts"),
                "note": screen.get("note"),
            }
        )
    lines = []
    if matches:
        lines.append("Targeted prior evidence for matched mechanisms/trials:")
        for match in matches:
            if match["kind"] == "trial":
                detail = (
                    f"- {match['id']} (trial, decision={match['decision']}, "
                    f"mechanism={match['mechanism_id']}, matched_on={match['matched_on']})"
                )
                if match.get("hypothesis"):
                    detail += f" hypothesis={match['hypothesis']!r}"
                if match.get("scores"):
                    detail += f" scores={json.dumps(match['scores'], sort_keys=True)}"
                if match.get("falsification"):
                    detail += f" falsification={json.dumps(match['falsification'], sort_keys=True)}"
                lines.append(detail)
            else:
                lines.append(
                    f"- {match['id']} (screen, status={match['status']}, "
                    f"mechanism={match['mechanism_id']}, matched_on={match['matched_on']}, "
                    f"alternatives={match.get('alternatives')})"
                    + (f" hypothesis={match['hypothesis']!r}" if match.get("hypothesis") else "")
                )
    return {
        "collision": bool(matches),
        "matches": matches,
        "targeted_feedback": "\n".join(lines),
    }


def _verified_journal_records(
    journal: Path, policy: dict
) -> tuple[list[dict], list[dict], dict, dict, dict]:
    ro_uri = f"{journal.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(ro_uri, uri=True, timeout=60)) as db:
        db.execute("BEGIN")
        state = _load_verified_campaign(db)
        return (
            state.records,
            state.screens,
            state.frozen,
            state.manifest,
            brief_policy(db, policy, state),
        )


def fixture_command(args: argparse.Namespace, policy: dict) -> dict:
    journal = Path("campaign.sqlite3")
    if journal.is_file():
        records, screens, frozen, manifest, policy = _verified_journal_records(journal, policy)
    else:
        manifest = json.loads(Path("manifest.json").read_text())
        profile.resolve_research_contract(manifest)
        records, screens = [], []
        frozen = {name: digest(Path(name)) for name in FROZEN}
        frozen["engine"] = nt.__version__
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        if not out_dir.is_dir() or out_dir.is_symlink():
            raise ValueError("Fixture output path must be a directory")
        if any(out_dir.iterdir()):
            raise ValueError("Fixture output directory is not empty")
    else:
        out_dir.mkdir(parents=True)
    fixture_meta = profile.synthesize_fixture(
        Path(manifest["development"]), out_dir / "fixture.parquet", manifest, rows=args.rows, seed=0
    )
    fixture_manifest = dict(manifest)
    if args.role == "discovery":
        allowed = (
            "venue",
            "timeframe",
            "symbol",
            "symbols",
            "reference_symbols",
            "capital",
            "fees",
            "price_precision",
            "settle_funding",
            "compare_baseline",
            "point_in_time",
        )
        fixture_manifest = {key: manifest[key] for key in allowed if key in manifest}
        if "research" in manifest:
            fixture_manifest["research"] = profile.resolve_research_contract(manifest)
    fixture_manifest["development"] = "fixture.parquet"
    fixture_manifest["sha256"] = fixture_meta["sha256"]

    def timestamp(index: int) -> str:
        ns = fixture_meta["start_ns"] + index * fixture_meta["spacing_ns"]
        return str(np.datetime_as_string(np.datetime64(ns, "ns"), timezone="UTC"))

    # Reserve half the synthetic series for strategy warmup. Use four equal folds.
    warmup = args.rows // 2
    scored = args.rows - warmup
    fixture_manifest.update(score_start=timestamp(warmup), holdout_start=timestamp(args.rows))
    if "robustness" in fixture_manifest:
        fixture_manifest["robustness"] = dict(fixture_manifest["robustness"], start_dates=[])
    gates = json.loads(Path("gates.json").read_text())
    gates.update(
        fold_starts=[],
        min_fold_wins=min(gates["min_fold_wins"], 4),
        block_bars=sorted({max(1, min(size, scored - 1)) for size in gates["block_bars"]}),
    )
    if "known_lags" in gates:
        gates["known_lags"] = [lag for lag in gates["known_lags"] if lag < scored]
    brief = build_brief(
        args.role,
        records,
        screens,
        policy,
        manifest,
        frozen,
        trial_id=args.trial,
    )
    (out_dir / "brief.json").write_text(
        json.dumps(brief, indent=2, allow_nan=False, sort_keys=False) + "\n"
    )
    (out_dir / "brief.md").write_text(_brief_markdown(brief))
    (out_dir / "gates.json").write_text(json.dumps(gates, indent=2) + "\n")
    program = (
        brief["mandate"]["text"] if args.role == "discovery" else Path("program.md").read_text()
    )
    (out_dir / "program.md").write_text(program)
    (out_dir / "manifest.fixture.json").write_text(
        json.dumps(fixture_manifest, indent=2, allow_nan=False) + "\n"
    )
    staged = [
        "brief.json",
        "brief.md",
        "gates.json",
        "program.md",
        "fixture.parquet",
        "manifest.fixture.json",
    ]
    record = {
        "role": args.role,
        "snapshot": brief["snapshot"],
        "files": {name: digest(out_dir / name) for name in staged},
        "fixture": {key: value for key, value in fixture_meta.items() if key != "path"},
    }
    (out_dir / "fixture_manifest.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    return record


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
    profile.resolve_research_contract(manifest)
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
        db.execute("BEGIN")
        state = _load_verified_campaign(db)
        if nt.__version__ != state.frozen["engine"]:
            raise ValueError(f"Restore naughty {state.frozen['engine']} before holdout evaluation")
        integrity.check_exposure(state.inspections)
        if any(s["status"] == "pending" for s in state.screens):
            raise ValueError("Resolve pending screens before opening holdout")
        effective_extra = closing_count(db, args.extra_trials)
        snapshot_policy = brief_policy(db, policy, state)
    target, expected, _ = _check_holdout_reservation(
        state.records,
        state.ho_records,
        args.trial,
        args.holdout,
        state.manifest,
        policy,
        effective_extra,
    )
    # Persist exposure even if the snapshot later fails structural preflight.
    with closing(sqlite3.connect(journal, timeout=60)) as log, log:
        log.execute("BEGIN IMMEDIATE")
        integrity.check_exposure(integrity.exposure_history(log))
        current = _load_verified_campaign(log)
        if current != state or brief_policy(log, policy, current) != snapshot_policy:
            raise ValueError("Campaign changed before holdout inspection")
        effective_log = closing_count(log, args.extra_trials, record=True)
        args.inspection = log.execute(
            "INSERT INTO inspections(trial,snapshot,extra) VALUES(?,?,?)",
            (args.trial, expected, effective_log),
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
    run.add_argument("--mechanism", help="Claimed economic mechanism ID")
    run.add_argument(
        "--kind",
        choices=["discovery", "refinement", "control", "replication"],
        help="Trial kind, defaults to discovery",
    )
    run.add_argument("--control-ref", help="Control trial ID, defaults to parent")
    run.add_argument("--control-rival", help="Competing explanation tested by this control")
    run.add_argument("--control-metric", help="Control comparison metric name")
    run.add_argument(
        "--control-direction",
        choices=["maximize", "minimize"],
        help="Direction of the control comparison metric",
    )
    run.add_argument(
        "--control-min-effect",
        type=float,
        help="Minimum improvement over the control required for support",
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
        help="Required for the finalist. Count only unjournaled external trials, even if zero.",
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
    screen = sub.add_parser("screen", help="Journal a pre-specified external screen")
    screen_actions = screen.add_subparsers(dest="screen_action", required=True)
    screen_reserve = screen_actions.add_parser("reserve", help="Reserve one screen")
    screen_reserve.add_argument("mechanism_id")
    screen_reserve.add_argument("kind")
    screen_reserve.add_argument("spec", type=Path)
    screen_reserve.add_argument("--alternatives", type=int, required=True)
    screen_reserve.add_argument("--hypothesis", default="")
    screen_finish = screen_actions.add_parser("finish", help="Close a pending screen")
    screen_finish.add_argument("screen_id")
    screen_finish.add_argument(
        "--status", choices=["completed", "rejected", "error"], required=True
    )
    screen_finish.add_argument("--summary", type=Path)
    screen_finish.add_argument("--ledger", type=Path)
    screen_finish.add_argument("--note")
    screen_finish.add_argument("--signals-sha256")
    screen_finish.add_argument("--returns-sha256")
    sub.add_parser("screens", help="List journaled screens and the screen budget")
    brief = sub.add_parser("brief", help="Build a deterministic role-specific brief")
    brief.add_argument(
        "--role",
        choices=["discovery", "refinement", "falsification", "review"],
        required=True,
    )
    brief.add_argument("--trial")
    brief.add_argument("--format", choices=["json", "md"], default="json")
    collision = sub.add_parser("collision", help="Check a mechanism against prior evidence")
    collision.add_argument("--mechanism", required=True)
    collision.add_argument("--hypothesis")
    collision.add_argument("--control-ref")
    collision.add_argument("--control-rival")
    collision.add_argument("--signals-sha256", dest="signals_sha256")
    collision.add_argument("--returns-sha256", dest="returns_sha256")
    fixture = sub.add_parser("fixture", help="Stage an allowlisted synthetic research fixture")
    fixture.add_argument("out_dir", type=Path)
    fixture.add_argument(
        "--role",
        choices=["discovery", "refinement", "falsification", "review"],
        required=True,
    )
    fixture.add_argument("--trial")
    fixture.add_argument("--rows", type=int, default=64)
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parent:
        parser.error("Run inside the copied campaign directory")
    policy = json.loads(Path("gates.json").read_text())
    validate(policy)
    journal = Path("campaign.sqlite3")
    initial_plan = None
    expected_ho_sha: str | None = None
    if args.action == "fixture":
        result = fixture_command(args, policy)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.action == "init":
        if journal.exists():
            parser.error("Campaign journal already exists")
        initial_plan = preflight_init(args.source, policy)
    elif not journal.is_file():
        if args.action in ("brief", "collision", "screens"):
            manifest = json.loads(Path("manifest.json").read_text())
            profile.resolve_research_contract(manifest)
            frozen = {name: digest(Path(name)) for name in FROZEN}
            frozen["engine"] = nt.__version__
            records: list[dict] = []
            screens: list[dict] = []
            if args.action == "screens":
                result = _screens_summary(manifest, screens)
            elif args.action == "brief":
                result = build_brief(
                    args.role,
                    records,
                    screens,
                    policy,
                    manifest,
                    frozen,
                    trial_id=args.trial,
                )
            else:
                result = _collision(records, screens, args, manifest)
            if args.action == "brief" and args.format == "md":
                print(_brief_markdown(result))
            else:
                print(json.dumps(result, indent=2, allow_nan=False))
            return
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
        if action == "brief":
            assert record is not None
            if args.format == "md":
                print(_brief_markdown(record))
            else:
                print(json.dumps(record, indent=2, allow_nan=False))
            return
        if action in (
            "ledgers",
            "rank",
            "attest",
            "audit",
            "recheck",
            "screen",
            "screens",
            "collision",
        ):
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
