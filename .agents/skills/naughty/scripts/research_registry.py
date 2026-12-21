"""Refresh a local, cross-campaign index without importing candidates or opening holdout files."""

import argparse
import hashlib
import json
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl


def _digest(item: object) -> str:
    return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()


def checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed evidence: {path}")
    return data


def index_campaign(db: sqlite3.Connection, root: Path, journal: Path) -> None:
    folder = journal.parent
    name = folder.relative_to(root).as_posix()
    with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as source:
        source.execute("BEGIN")
        frozen = json.loads(source.execute("SELECT config FROM protocol").fetchone()[0])
        manifest = json.loads(checked(folder / "manifest.json", frozen["manifest.json"]))
        gates = json.loads(checked(folder / "gates.json", frozen["gates.json"]))
        records = [
            json.loads(row[0]) for row in source.execute("SELECT record FROM trials ORDER BY rowid")
        ]
        ranked_extra = 0
        if source.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='closing_counts'"
        ).fetchone():
            ranked_extra = source.execute(
                "SELECT coalesce(max(extra),0) FROM closing_counts"
            ).fetchone()[0]
        holds = [
            json.loads(row[0])
            for row in source.execute("SELECT record FROM holdout ORDER BY rowid")
        ]
        tables = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        events = {"protocol": frozen}
        if "calibration_failures" in tables:
            for row in source.execute("SELECT * FROM calibration_failures"):
                events[f"calibration_failure/{row[0]}"] = row
        if "reviews" in tables:
            for row in source.execute("SELECT * FROM reviews"):
                events[f"review/{row[0]}/{row[1]}"] = row
        if "resolutions" in tables:
            for row in source.execute("SELECT * FROM resolutions"):
                events[f"resolution/{row[0]}"] = row
        if "inspections" in tables:
            for row in source.execute("SELECT rowid,* FROM inspections"):
                events[f"inspection/{row[0]}"] = row
                db.execute(
                    "INSERT OR IGNORE INTO inspections VALUES(?,?,?,?,?)",
                    (name, row[0], row[1], row[2], row[4]),
                )
                ranked_extra = max(ranked_extra, row[3] or 0)
    for h in holds:
        key = "holdout/" + h["trial_id"]
        events[key] = [
            h.get(k) for k in ("trial_id", "revision", "holdout_sha256", "final_comparison")
        ]
        if h["decision"] != "pending":
            events[key + "/closed"] = h
    for snapshot, trial, last in db.execute(
        "SELECT snapshot,trial,last_scored_ns FROM openings WHERE campaign=?", (name,)
    ):
        if not any(
            h["trial_id"] == trial
            and h["holdout_sha256"] == snapshot
            and (last is None or h.get("last_scored_ns") == last)
            for h in holds
        ):
            raise ValueError(f"Holdout history changed: {name}")
    known_events = dict(db.execute("SELECT event,digest FROM history WHERE campaign=?", (name,)))
    fingerprints = {k: _digest(v) for k, v in events.items()}
    if not known_events.items() <= fingerprints.items():
        raise ValueError(f"Research history changed: {name}")
    db.executemany(
        "INSERT OR IGNORE INTO history VALUES(?,?,?)",
        [(name, k, v) for k, v in fingerprints.items()],
    )
    if not records:
        raise ValueError(f"Missing baseline in {name}")
    # Refuse to overwrite prior history when a folder is recycled or a journal rolled back.
    known = db.execute(
        "SELECT trial,revision,decision,signals,returns_hash FROM trials WHERE campaign=?", (name,)
    )
    indexed = {r["trial_id"]: r for r in records}
    if len(indexed) != len(records):
        raise ValueError(f"Duplicate trial in {name}")
    for trial, revision, decision, signals, returns in known:
        current = indexed.get(trial)
        if not current or current["revision"] != revision:
            raise ValueError(f"Campaign history changed: {name}")
        if decision != "pending" and (
            current["decision"],
            current.get("signals_sha256"),
            current.get("returns_sha256"),
        ) != (decision, signals, returns):
            raise ValueError(f"Completed trial evidence changed: {name}/{trial}")
    previous = db.execute(
        "SELECT snapshot,extra,prior_including_baseline FROM campaigns WHERE name=?", (name,)
    ).fetchone()
    holdout_extras = [h.get("final_comparison", {}).get("extra_trials", 0) for h in holds]
    if any(type(n) is not int or n < 0 for n in [ranked_extra, *holdout_extras]):
        raise ValueError(f"Invalid extra trial count in {name}")
    prior_extra = int(gates.get("extra_trials", 0))
    extra = max([ranked_extra, *(max(0, n - prior_extra) for n in holdout_extras)])
    if previous:
        if previous[0] != manifest["sha256"]:
            raise ValueError(f"Development data changed for {name}")
        if extra < previous[1] or gates["prior_trials_including_baseline"] < previous[2]:
            raise ValueError(f"Declared trial counts cannot decrease: {name}")
    for r in records:
        if r["decision"] == "pending":
            continue
        fingerprint = _digest(r)
        key = (name, r["trial_id"])
        db.execute("INSERT OR IGNORE INTO completed VALUES(?,?,?)", (*key, fingerprint))
        saved = db.execute("SELECT digest FROM completed WHERE campaign=? AND trial=?", key)
        if saved.fetchone()[0] != fingerprint:
            raise ValueError(f"Completed trial evidence changed: {name}/{r['trial_id']}")
    db.execute(
        """INSERT OR REPLACE INTO campaigns VALUES(?,?,?,?,?,?,?,?)""",
        (
            name,
            manifest.get("parent_campaign"),
            manifest.get("mechanism"),
            manifest["score_start"],
            manifest["holdout_start"],
            gates["prior_trials_including_baseline"],
            extra,
            manifest["sha256"],
        ),
    )
    for h in holds:
        db.execute(
            "INSERT OR REPLACE INTO openings VALUES(?,?,?,?,?)",
            (
                name,
                h["holdout_sha256"],
                manifest["holdout_start"],
                h["trial_id"],
                h.get("last_scored_ns"),
            ),
        )
    for r in records:
        clock = vector = None
        if r.get("returns_sha256") and r["decision"] in (
            "baseline",
            "review",
            "reject",
            "inconclusive",
        ):
            trial = r["trial_id"]
            if not trial.startswith("T") or not trial[1:].isdigit():
                raise ValueError(f"Invalid trial {trial}")
            path = folder / "evidence" / trial / "returns.parquet"
            frame = pl.read_parquet(checked(path, r["artifacts"]["returns.parquet"]))
            if frame["code_version"].unique().to_list() != [r["revision"]]:
                raise ValueError(f"Revision mismatch: {path}")
            key = hashlib.sha256(frame["ts_event"].to_numpy().astype("<i8").tobytes())
            key.update(frame["periods_per_year"].to_numpy().astype("<f8").tobytes())
            clock = key.hexdigest()
            values = frame["net_return"].to_numpy().astype("<f8")
            if np.ptp(values) > 0:
                vector = zlib.compress(values.tobytes())
        db.execute(
            """INSERT OR REPLACE INTO trials VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                name,
                r["trial_id"],
                r["revision"],
                r.get("parent_id"),
                r.get("hypothesis"),
                r["decision"],
                r.get("signals_sha256"),
                r.get("returns_sha256"),
                clock,
                vector,
            ),
        )


def similarities(db: sqlite3.Connection) -> list[dict]:
    """Nearest other path per trial on exactly matching clocks, in bounded row batches."""
    matches = []
    for (clock,) in db.execute("SELECT DISTINCT clock FROM trials WHERE vector IS NOT NULL"):
        labels, vectors = [], []
        for campaign, trial, blob in db.execute(
            "SELECT campaign,trial,vector FROM trials WHERE clock=? "
            "AND vector IS NOT NULL ORDER BY campaign,trial",
            (clock,),
        ):
            labels.append(f"{campaign}/{trial}")
            values = np.frombuffer(zlib.decompress(blob), dtype="<f8")
            centered = values / np.max(np.abs(values))
            centered -= centered.mean()
            vectors.append(centered / np.linalg.norm(centered))
        if len(labels) < 2:
            continue
        matrix = np.stack(vectors)
        for i in range(0, len(labels), 128):
            correlations = matrix[i : i + 128] @ matrix.T
            for j, row in enumerate(correlations, i):
                row[j] = -np.inf
                k = int(row.argmax())
                matches.append(
                    {
                        "trial": labels[j],
                        "nearest": labels[k],
                        "correlation": float(np.clip(row[k], -1, 1)),
                    }
                )
    return matches


def refresh(root: Path, exhausted: list[str] | None = None) -> dict:
    root = root.resolve(strict=True)
    with closing(sqlite3.connect(root / "registry.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
        CREATE TABLE IF NOT EXISTS campaigns(name TEXT PRIMARY KEY,parent TEXT,mechanism TEXT,
            score_start TEXT,holdout_start TEXT,prior_including_baseline INTEGER,
            extra INTEGER,snapshot TEXT);
        CREATE TABLE IF NOT EXISTS trials(campaign TEXT,trial TEXT,revision TEXT,parent TEXT,
            hypothesis TEXT,decision TEXT,signals TEXT,returns_hash TEXT,clock TEXT,vector BLOB,
            PRIMARY KEY(campaign,trial));
        CREATE TABLE IF NOT EXISTS completed(campaign TEXT,trial TEXT,digest TEXT,
            PRIMARY KEY(campaign,trial));
        CREATE TABLE IF NOT EXISTS openings(campaign TEXT,snapshot TEXT,start TEXT,
            trial TEXT,last_scored_ns INTEGER,
            PRIMARY KEY(campaign,snapshot,trial));
        CREATE TABLE IF NOT EXISTS history(campaign TEXT,event TEXT,digest TEXT,
            PRIMARY KEY(campaign,event));
        CREATE TABLE IF NOT EXISTS inspections(campaign TEXT,seq INTEGER,trial TEXT,snapshot TEXT,
            recorded TEXT,PRIMARY KEY(campaign,seq));
        CREATE TABLE IF NOT EXISTS exhausted(mechanism TEXT PRIMARY KEY);
        """)
        with db:
            db.execute("BEGIN IMMEDIATE")
            for journal in sorted(root.rglob("campaign.sqlite3")):
                index_campaign(db, root, journal)
            db.executemany(
                "INSERT OR IGNORE INTO exhausted VALUES(?)", [(m,) for m in exhausted or []]
            )

        def query(sql: str) -> list[dict]:
            return [dict(row) for row in db.execute(sql)]

        campaigns = query(
            "SELECT campaigns.*, count(trial) AS attempts FROM campaigns "
            "JOIN trials ON campaign=name GROUP BY name ORDER BY name"
        )
        return {
            "campaigns": campaigns,
            "engine_attempts": sum(c["attempts"] for c in campaigns),
            "declared_extra_trials": sum(c["extra"] for c in campaigns),
            "inspections": query("SELECT * FROM inspections ORDER BY campaign,seq"),
            "reused_holdouts": query(
                "SELECT snapshot, count(DISTINCT campaign) AS campaigns FROM "
                "(SELECT campaign,snapshot FROM inspections UNION "
                "SELECT campaign,snapshot FROM openings) "
                "GROUP BY snapshot HAVING count(DISTINCT campaign)>1 ORDER BY snapshot"
            ),
            "repeated_hypotheses": query(
                "SELECT lower(trim(hypothesis)) AS hypothesis,count(*) AS attempts FROM trials "
                "WHERE trial!='T000' AND hypothesis IS NOT NULL GROUP BY lower(trim(hypothesis)) "
                "HAVING count(*)>1 ORDER BY attempts DESC,hypothesis"
            ),
            "openings": query("SELECT * FROM openings ORDER BY start,campaign"),
            "rejected": query(
                "SELECT campaign,trial,hypothesis FROM trials "
                "WHERE decision='reject' ORDER BY campaign,trial"
            ),
            "duplicate_paths": query(
                "SELECT returns_hash,group_concat(campaign || '/' || trial) AS members "
                "FROM trials WHERE returns_hash IS NOT NULL GROUP BY returns_hash HAVING count(*)>1"
            ),
            "exhausted": query("SELECT mechanism FROM exhausted ORDER BY mechanism"),
            "similarity": similarities(db),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--exhausted", action="append", help="Record a reviewed mechanism as exhausted"
    )
    args = parser.parse_args()
    print(json.dumps(refresh(args.root, args.exhausted), indent=2, allow_nan=False))
