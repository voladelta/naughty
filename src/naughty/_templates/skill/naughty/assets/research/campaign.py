"""Single-writer campaign journal for a fixed baseline and trusted local strategies."""

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
from compare import compare, fold_cuts, load_trial, sharpe, validate
from evaluate import boundary_ns, digest, evaluate, preflight_holdout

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
FROZEN = ("program.md", "manifest.json", "gates.json", "campaign.py", "compare.py", "evaluate.py")


def rows(db: sqlite3.Connection) -> list[dict]:
    return [json.loads(row[0]) for row in db.execute("SELECT record FROM trials ORDER BY rowid")]


def holdout_rows(db: sqlite3.Connection) -> list[dict]:
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='holdout'"
    ).fetchone()
    if not exists:
        return []
    return [json.loads(row[0]) for row in db.execute("SELECT record FROM holdout ORDER BY rowid")]


def ensure_holdout_table(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS holdout (
        trial_id TEXT PRIMARY KEY, holdout_sha256 TEXT NOT NULL, record TEXT NOT NULL,
        opened TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT
    )""")


def export(db: sqlite3.Connection, budget: int) -> dict:
    # The TSV is a derived view. Recreate it even after a crash between commit and rename.
    with db:
        db.execute("BEGIN IMMEDIATE")
        records = rows(db)
        ho_records = holdout_rows(db)
        temp = Path("results.tsv.tmp")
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
    return {
        "used": used,
        "remaining": budget - used,
        "trial": last["trial_id"],
        "decision": last["decision"],
        "evidence": last["evidence"],
        "scores": json.loads(last.get("scores", "{}")),
        "signal_check": last.get("signal_check"),
        "comparison": json.loads(last.get("gates", "{}")),
        "duplicate_of": json.loads(last.get("duplicate_of") or "{}"),
        "error": last.get("error"),
        "holdout": [
            {
                "trial": h["trial_id"],
                "decision": h["decision"],
                "holdout_sha256": h["holdout_sha256"],
                "evidence": h["evidence"],
                "scores": json.loads(h.get("scores", "{}")),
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
    db.execute("CREATE TABLE protocol (config TEXT NOT NULL)")
    db.execute("INSERT INTO protocol VALUES (?)", (json.dumps(frozen),))
    db.execute("""CREATE TABLE trials (
        id TEXT PRIMARY KEY, source BLOB NOT NULL, record TEXT NOT NULL,
        reserved TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT
    )""")
    ensure_holdout_table(db)


def verify(record: dict) -> None:
    if digest(Path(record["parameters"])) != record["revision"]:
        raise ValueError("Saved candidate changed")
    for name, expected in record.get("artifacts", {}).items():
        if digest(Path(record["evidence"]) / name) != expected:
            raise ValueError(f"Evidence changed for {record['trial_id']}: {name}")


def reserve(
    db: sqlite3.Connection, records: list[dict], args: argparse.Namespace, budget: int
) -> dict:
    if not args.hypothesis.strip():
        raise ValueError("Provide a hypothesis before scoring")
    if records and (records[-1]["decision"] == "pending" or records[0]["decision"] != "baseline"):
        raise ValueError("Resolve the pending trial or failed baseline before continuing")
    if len(records) > budget:
        raise ValueError("Budget exhausted")
    trial = f"T{len(records):03}"
    parent = args.parent if records else ""
    if records and not any(
        r["trial_id"] == parent and r["decision"] not in ("error", "invalid") for r in records
    ):
        raise ValueError("Unknown or failed parent")
    source = args.source.read_bytes()
    saved = Path("revisions") / f"{trial}.py"
    out = Path("evidence") / trial
    if saved.exists() or out.exists():
        raise ValueError("Trial path already exists")
    record = {
        "trial_id": trial,
        "parent_id": parent,
        "hypothesis": args.hypothesis,
        "revision": hashlib.sha256(source).hexdigest(),
        "parameters": saved.as_posix(),
        "command": f"uv run python evaluate.py {saved.as_posix()} {out.as_posix()}",
        "decision": "pending",
        "evidence": out.as_posix(),
    }
    db.execute(
        "INSERT INTO trials(id,source,record) VALUES(?,?,?)", (trial, source, json.dumps(record))
    )
    return record


def reserve_holdout(
    db: sqlite3.Connection,
    records: list[dict],
    ho_records: list[dict],
    args: argparse.Namespace,
    manifest: dict,
) -> dict:
    if not records or records[-1]["decision"] == "pending" or records[0]["decision"] != "baseline":
        raise ValueError("Resolve the pending trial or failed baseline before holdout")
    if ho_records and ho_records[-1]["decision"] == "pending":
        raise ValueError(f"Resolve the pending holdout for {ho_records[-1]['trial_id']}")
    if not args.holdout.is_file():
        raise ValueError(f"Holdout snapshot not found: {args.holdout}")
    ho_sha = digest(args.holdout)
    if ho_sha == manifest["sha256"]:
        raise ValueError("Holdout snapshot matches development snapshot")
    target = next((r for r in records if r["trial_id"] == args.trial), None)
    if target is None:
        raise ValueError(f"Unknown trial: {args.trial}")
    if not ho_records:
        if target["decision"] != "review":
            raise ValueError("Only a 'review' candidate may open the sealed holdout")
    else:
        first = ho_records[0]
        allow_baseline = (
            args.trial == "T000"
            and first["decision"] == "evaluated"
            and ho_sha == first["holdout_sha256"]
            and all(h["trial_id"] != "T000" for h in ho_records)
        )
        if not allow_baseline:
            raise ValueError(f"Sealed holdout already opened for {first['trial_id']}")
    out = Path("holdout_eval") / args.trial
    if out.exists():
        raise ValueError("Holdout output path already exists")
    preflight_holdout(Path(target["parameters"]), args.holdout)
    record = {
        "trial_id": args.trial,
        "revision": target["revision"],
        "parameters": target["parameters"],
        "holdout_sha256": ho_sha,
        "decision": "pending",
        "evidence": out.as_posix(),
    }
    ensure_holdout_table(db)
    db.execute(
        "INSERT INTO holdout(trial_id,holdout_sha256,record) VALUES(?,?,?)",
        (args.trial, ho_sha, json.dumps(record)),
    )
    return record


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
        annual = float(frame["periods_per_year"][0])
        rets = frame["net_return"].to_numpy()
        active_folds = sum(sharpe(fold, annual) is not None for fold in np.array_split(rets, cuts))
        if sharpe(rets, annual) is None or active_folds < policy["min_fold_wins"]:
            raise ValueError(
                "Baseline Sharpe is undefined or has fewer active folds than min_fold_wins"
            )
    record["artifacts"] = {**meta["artifacts"], "result.json": digest(out / "result.json")}
    record["scores"] = json.dumps(
        {k: meta["diagnostics"][k] for k in ("sharpe", "max_drawdown", "trade_count")}
    )
    record["signal_check"] = meta["signal_check"]
    record["decision"] = "baseline"
    duplicates = {}
    for key in ("signals_sha256", "returns_sha256"):
        record[key] = meta[key]
        for earlier in records[:-1]:
            if meta[key] and earlier.get(key) == meta[key]:
                duplicates[key] = earlier["trial_id"]
                break
    record["duplicate_of"] = json.dumps(duplicates) if duplicates else ""
    if len(records) > 1:
        report = compare(load_trial(Path(records[0]["evidence"])), trial, policy)
        record["decision"] = report["decision"]
        record["gates"] = json.dumps(report, allow_nan=False)


def complete_holdout(record: dict, frozen: dict) -> None:
    verify(record)
    out = Path(record["evidence"])
    meta, _ = load_trial(out)
    if (
        meta["manifest"] != json.loads(Path("manifest.json").read_text())
        or meta.get("holdout_sha256") != record["holdout_sha256"]
        or meta["naughty"] != frozen["engine"]
        or meta["candidate_sha256"] != record["revision"]
        or meta["evaluator_sha256"] != frozen["evaluate.py"]
    ):
        raise ValueError("Holdout result does not match reservation")
    record["artifacts"] = {**meta["artifacts"], "result.json": digest(out / "result.json")}
    record["scores"] = json.dumps(
        {k: meta["diagnostics"][k] for k in ("sharpe", "max_drawdown", "trade_count")}
    )
    record["signal_check"] = meta["signal_check"]
    record["decision"] = "evaluated"


def update(db: sqlite3.Connection, args: argparse.Namespace, policy: dict) -> dict | None:
    with db:
        db.execute("BEGIN IMMEDIATE")
        frozen = {name: digest(Path(name)) for name in FROZEN}
        if args.action == "init":
            frozen["engine"] = nt.__version__
            initialize(db, frozen)
        else:
            original = json.loads(db.execute("SELECT config FROM protocol").fetchone()[0])
            if "engine" not in original:
                raise ValueError("Use the original frozen scripts for a pre-0.16.1 journal")
            frozen["engine"] = original["engine"]
            if original != frozen:
                raise ValueError("Frozen campaign files changed")
            if args.action == "run" and nt.__version__ != frozen["engine"]:
                raise ValueError(f"Restore naughty {frozen['engine']} before reserving a trial")
            if args.action == "holdout" and nt.__version__ != frozen["engine"]:
                raise ValueError(f"Restore naughty {frozen['engine']} before holdout evaluation")
        manifest = json.loads(Path("manifest.json").read_text())
        if digest(Path(manifest["development"])) != manifest["sha256"]:
            raise ValueError("Development snapshot changed")
        records = rows(db)
        ho_records = holdout_rows(db)
        for r in records:
            if r["decision"] not in ("pending", "error", "invalid"):
                verify(r)
        for h in ho_records:
            if h["decision"] not in ("pending", "error", "invalid"):
                verify(h)
        if args.action in ("init", "run"):
            if ho_records:
                raise ValueError("Campaign closed after opening the sealed holdout")
            return reserve(db, records, args, policy["budget"])
        if args.action == "holdout":
            return reserve_holdout(db, records, ho_records, args, manifest)
        if args.action == "status":
            return None
        if records and records[-1]["decision"] == "pending":
            latest = records[-1]
            if args.trial != latest["trial_id"]:
                raise ValueError("Expected the pending trial ID")
            if args.action == "error":
                if not args.reason.strip():
                    raise ValueError("Provide the failure reason")
                if (Path(latest["evidence"]) / "result.json").exists():
                    # Preserve valid evidence even when a caller mistakenly requests an error.
                    try:
                        complete(latest.copy(), records, policy, frozen)
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        OSError,
                        pl.exceptions.PolarsError,
                    ) as exc:
                        latest.update(decision="invalid", error=f"{args.reason}: {exc}")
                    else:
                        raise ValueError("Recover completed evidence with finish")
                else:
                    latest.update(decision="error", error=args.reason)
            else:
                complete(latest, records, policy, frozen)
            db.execute(
                "UPDATE trials SET record=?,finished=CURRENT_TIMESTAMP WHERE id=?",
                (json.dumps(latest), args.trial),
            )
            return None
        if ho_records and ho_records[-1]["decision"] == "pending":
            latest_ho = ho_records[-1]
            if args.trial != latest_ho["trial_id"]:
                raise ValueError("Expected the pending trial ID")
            if args.action == "error":
                if not args.reason.strip():
                    raise ValueError("Provide the failure reason")
                if (Path(latest_ho["evidence"]) / "result.json").exists():
                    try:
                        complete_holdout(latest_ho.copy(), frozen)
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        OSError,
                        pl.exceptions.PolarsError,
                    ) as exc:
                        latest_ho.update(decision="invalid", error=f"{args.reason}: {exc}")
                    else:
                        raise ValueError("Recover completed evidence with finish")
                else:
                    latest_ho.update(decision="error", error=args.reason)
            else:
                complete_holdout(latest_ho, frozen)
            db.execute(
                "UPDATE holdout SET record=?,finished=CURRENT_TIMESTAMP WHERE trial_id=?",
                (json.dumps(latest_ho), args.trial),
            )
            return None
        raise ValueError("Expected the pending trial ID")


def preflight_init(source: Path, policy: dict) -> None:
    """Validate frozen inputs and fold boundaries before creating campaign.sqlite3."""
    if not source.is_file():
        raise ValueError(f"Baseline strategy not found: {source}")
    log = Path("results.tsv")
    if log.exists() and log.read_text().strip() != "\t".join(COLUMNS):
        raise ValueError("Existing results.tsv requires a separate campaign directory")
    evaluate(source, None, quiet=True)
    manifest = json.loads(Path("manifest.json").read_text())
    score_start = boundary_ns(manifest["score_start"])
    available = _extract_timestamps_ns(pl.read_parquet(Path(manifest["development"])))
    scored_ts = np.sort(available[available >= score_start])
    fold_cuts(scored_ts, policy)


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
    ho = sub.add_parser(
        "holdout", help="Evaluate one qualified review finalist once on the sealed holdout"
    )
    ho.add_argument("trial")
    ho.add_argument("holdout", type=Path)
    sub.add_parser("status", help="Recover the export and display the remaining budget")
    sub.add_parser("finish", help="Recover completed evidence without scoring").add_argument(
        "trial"
    )
    fail = sub.add_parser("error", help="Close a failed or interrupted attempt")
    fail.add_argument("trial")
    fail.add_argument("reason")
    args = parser.parse_args()
    if Path.cwd() != Path(__file__).resolve().parent:
        parser.error("Run inside the copied campaign directory")
    policy = json.loads(Path("gates.json").read_text())
    validate(policy)
    journal = Path("campaign.sqlite3")
    if args.action == "init":
        if journal.exists():
            parser.error("Campaign journal already exists")
        preflight_init(args.source, policy)
    elif not journal.is_file():
        parser.error("Initialize a new campaign or restore the missing journal")
    with closing(sqlite3.connect(journal, timeout=60)) as db:
        action = args.action
        record = update(db, args, policy)
        status = export(db, policy["budget"])
        if record:
            args.trial = record["trial_id"]
            saved = Path(record["parameters"])
            if action == "holdout":
                print(f"Reserved holdout {args.trial}", file=sys.stderr, flush=True)
                Path(record["evidence"]).parent.mkdir(exist_ok=True)
            else:
                print(f"Reserved {args.trial}", file=sys.stderr, flush=True)
                saved.parent.mkdir(exist_ok=True)
                source = db.execute(
                    "SELECT source FROM trials WHERE id=?", (args.trial,)
                ).fetchone()[0]
                with saved.open("xb") as stream:
                    stream.write(source)
            phase = "Evaluation"
            try:
                out = Path(record["evidence"])
                if action == "holdout":
                    evaluate(saved, out, holdout=args.holdout)
                else:
                    evaluate(saved, out)
                phase = "Finish"
                args.action = "finish"
                update(db, args, policy)
            except Exception as exc:
                args.action = "error"
                args.reason = (
                    f"{phase} failed"
                    if (Path(record["evidence"]) / "result.json").exists()
                    else f"{type(exc).__name__}: {exc}"
                )
                update(db, args, policy)
                export(db, policy["budget"])
                raise
            status = export(db, policy["budget"])
        print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
