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


def _add_column(db: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def upgrade_registry(db: sqlite3.Connection) -> None:
    """Upgrade an existing registry in place without discarding indexed rows."""
    db.executescript("""
    CREATE TABLE IF NOT EXISTS campaigns(name TEXT PRIMARY KEY,parent TEXT,mechanism TEXT,
        score_start TEXT,holdout_start TEXT,prior_including_baseline INTEGER,
        extra INTEGER,snapshot TEXT,profile TEXT DEFAULT 'bar_returns.v1',
        screen_alternatives INTEGER DEFAULT 0,research_context TEXT);
    CREATE TABLE IF NOT EXISTS trials(campaign TEXT,trial TEXT,revision TEXT,parent TEXT,
        hypothesis TEXT,decision TEXT,signals TEXT,returns_hash TEXT,clock TEXT,vector BLOB,
        mechanism_id TEXT,kind TEXT,PRIMARY KEY(campaign,trial));
    CREATE TABLE IF NOT EXISTS completed(campaign TEXT,trial TEXT,digest TEXT,
        PRIMARY KEY(campaign,trial));
    CREATE TABLE IF NOT EXISTS openings(campaign TEXT,snapshot TEXT,start TEXT,
        trial TEXT,last_scored_ns INTEGER,
        PRIMARY KEY(campaign,snapshot,trial));
    CREATE TABLE IF NOT EXISTS history(campaign TEXT,event TEXT,digest TEXT,
        PRIMARY KEY(campaign,event));
    CREATE TABLE IF NOT EXISTS inspections(campaign TEXT,seq INTEGER,trial TEXT,snapshot TEXT,
        recorded TEXT,PRIMARY KEY(campaign,seq));
    """)
    for table, column, definition in (
        ("campaigns", "profile", "TEXT DEFAULT 'bar_returns.v1'"),
        ("campaigns", "screen_alternatives", "INTEGER DEFAULT 0"),
        ("campaigns", "research_context", "TEXT"),
        ("trials", "mechanism_id", "TEXT"),
        ("trials", "kind", "TEXT"),
    ):
        _add_column(db, table, column, definition)
    exhausted_columns = {row[1] for row in db.execute("PRAGMA table_info(exhausted)")}
    if not exhausted_columns:
        db.execute(
            "CREATE TABLE exhausted(mechanism TEXT, context TEXT NOT NULL DEFAULT 'default', "
            "PRIMARY KEY(mechanism,context))"
        )
    elif "context" not in exhausted_columns:
        db.execute("ALTER TABLE exhausted RENAME TO exhausted_legacy")
        db.execute(
            "CREATE TABLE exhausted(mechanism TEXT, context TEXT NOT NULL DEFAULT 'default', "
            "PRIMARY KEY(mechanism,context))"
        )
        db.execute(
            "INSERT OR IGNORE INTO exhausted(mechanism,context) "
            "SELECT mechanism,'default' FROM exhausted_legacy"
        )
        db.execute("DROP TABLE exhausted_legacy")
    # Archived campaigns may have no source journal available for re-indexing.
    db.execute("UPDATE campaigns SET extra=screen_alternatives WHERE extra<screen_alternatives")
    db.commit()


def research_contract(manifest: dict, name: str) -> tuple[str, str]:
    research = manifest.get("research", {})
    if not isinstance(research, dict):
        raise TypeError(f"Invalid research contract in {name}")
    version, profile = 1, "bar_returns.v1"
    if "research" in manifest:
        version = research.get("version")
        if type(version) is not int or version != 2:
            raise ValueError(f"Invalid research contract version in {name}")
        profile = research.get("profile")
        if profile not in ("bar_returns.v1", "event_probability.v1"):
            raise ValueError(f"Invalid research profile in {name}")
        for key in ("claim", "observation_unit", "independence_unit", "benchmark"):
            if not isinstance(research.get(key), str) or not research[key].strip():
                raise ValueError(f"Invalid research {key} in {name}")
        budget = research.get("screen_budget")
        if type(budget) is not int or budget < 0:
            raise ValueError(f"Invalid screen budget in {name}")
    venue = manifest.get("venue")
    if (
        version >= 2
        and profile == "bar_returns.v1"
        and (not isinstance(venue, str) or not venue.strip())
    ):
        raise ValueError(f"Missing explicit venue for bar_returns.v1 in {name}")
    universe = manifest.get("symbols") or manifest.get("universe")
    if not universe and manifest.get("symbol"):
        universe = [manifest["symbol"]]
    explicit = research.get("context", manifest.get("research_context"))
    if explicit is not None:
        context = explicit if isinstance(explicit, str) else json.dumps(explicit, sort_keys=True)
    else:
        context = json.dumps(
            {"profile": profile, "venue": venue, "universe": universe or []},
            sort_keys=True,
        )
    return profile, context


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
        external = 0
        if "external_counts" in tables:
            external = source.execute(
                "SELECT coalesce(max(external),0) FROM external_counts"
            ).fetchone()[0]
            if type(external) is not int or external < 0:
                raise ValueError(f"Invalid external count in {name}")
        screen_alternatives = 0
        finished_screens: list[dict] = []
        if "screens" in tables:
            for row in source.execute("SELECT record,finished FROM screens ORDER BY rowid"):
                screen = json.loads(row[0])
                alternatives = screen.get("alternatives")
                if type(alternatives) is not int or alternatives < 1:
                    raise ValueError(f"Invalid screen alternatives in {name}")
                screen_alternatives += alternatives
                if "external_counts" in tables:
                    sid = screen["screen_id"]
                    if not sid.startswith("S") or not sid[1:].isdigit():
                        raise ValueError(f"Invalid screen ID in {name}")
                    evidence = folder / "screen_evidence" / sid
                    for kind, expected in {
                        "spec": screen["spec_sha256"],
                        **screen["artifacts"],
                    }.items():
                        path = evidence / kind
                        if kind not in ("spec", "summary", "ledger") or path.resolve() != path:
                            raise ValueError(f"Invalid screen evidence in {name}")
                        with path.open("rb") as stream:
                            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                                raise ValueError(f"Changed evidence: {path}")
                if row[1] is not None:
                    finished_screens.append(screen)
        events = {"protocol": frozen}
        for screen in finished_screens:
            sid = screen.get("screen_id")
            if isinstance(sid, str) and sid:
                events[f"screen/{sid}"] = screen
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
    profile, research_context = research_contract(manifest, name)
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
        "SELECT snapshot,extra,prior_including_baseline,screen_alternatives "
        "FROM campaigns WHERE name=?",
        (name,),
    ).fetchone()
    holdout_extras = [h.get("final_comparison", {}).get("extra_trials", 0) for h in holds]
    if any(type(n) is not int or n < 0 for n in [ranked_extra, *holdout_extras]):
        raise ValueError(f"Invalid extra trial count in {name}")
    if type(screen_alternatives) is not int or screen_alternatives < 0:
        raise ValueError(f"Invalid screen alternatives in {name}")
    prior_extra = int(gates.get("extra_trials", 0))
    extra = max(
        [
            ranked_extra,
            external + screen_alternatives,
            *(max(0, n - prior_extra) for n in holdout_extras),
        ]
    )
    if previous:
        if previous[0] != manifest["sha256"]:
            raise ValueError(f"Development data changed for {name}")
        if (
            extra < previous[1]
            or gates["prior_trials_including_baseline"] < previous[2]
            or screen_alternatives < (previous[3] or 0)
        ):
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
        """INSERT OR REPLACE INTO campaigns
        (name,parent,mechanism,score_start,holdout_start,prior_including_baseline,
         extra,snapshot,profile,screen_alternatives,research_context)
        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (
            name,
            manifest.get("parent_campaign"),
            manifest.get("mechanism"),
            manifest["score_start"],
            manifest["holdout_start"],
            gates["prior_trials_including_baseline"],
            extra,
            manifest["sha256"],
            profile,
            screen_alternatives,
            research_context,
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
            artifacts = r.get("artifacts") or {}
            load_returns = "returns.parquet" in artifacts or profile == "bar_returns.v1"
            if load_returns:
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
            """INSERT OR REPLACE INTO trials
            (campaign,trial,revision,parent,hypothesis,decision,signals,returns_hash,
             clock,vector,mechanism_id,kind)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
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
                r.get("mechanism_id") or manifest.get("mechanism"),
                r.get("kind"),
            ),
        )


def similarities(db: sqlite3.Connection) -> list[dict]:
    """Nearest other path per trial on matching profiles, clocks and annualizations."""
    matches = []
    for clock, profile in db.execute(
        "SELECT DISTINCT t.clock,c.profile FROM trials t "
        "JOIN campaigns c ON c.name=t.campaign "
        "WHERE t.vector IS NOT NULL ORDER BY c.profile,t.clock"
    ):
        labels, vectors = [], []
        for campaign, trial, blob in db.execute(
            "SELECT t.campaign,t.trial,t.vector FROM trials t "
            "JOIN campaigns c ON c.name=t.campaign "
            "WHERE t.clock=? AND c.profile=? AND t.vector IS NOT NULL "
            "ORDER BY t.campaign,t.trial",
            (clock, profile),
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


def _exhausted_items(
    exhausted: list[str | tuple[str, str]] | None, context: str
) -> list[tuple[str, str]]:
    items = []
    for item in exhausted or []:
        if isinstance(item, (tuple, list)):
            items.append((str(item[0]), str(item[1])))
        else:
            items.append((str(item), context))
    return items


def refresh(
    root: Path,
    exhausted: list[str | tuple[str, str]] | None = None,
    context: str = "default",
) -> dict:
    root = root.resolve(strict=True)
    with closing(sqlite3.connect(root / "registry.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        upgrade_registry(db)
        with db:
            db.execute("BEGIN IMMEDIATE")
            for journal in sorted(root.rglob("campaign.sqlite3")):
                index_campaign(db, root, journal)
            db.executemany(
                "INSERT OR IGNORE INTO exhausted VALUES(?,?)",
                _exhausted_items(exhausted, context),
            )

        def query(sql: str, params: tuple = ()) -> list[dict]:
            return [dict(row) for row in db.execute(sql, params)]

        campaigns = query(
            "SELECT campaigns.*, count(trial) AS attempts FROM campaigns "
            "JOIN trials ON campaign=name GROUP BY name ORDER BY name"
        )
        if context == "default":
            exhausted_rows = query(
                "SELECT mechanism FROM exhausted WHERE context='default' ORDER BY mechanism"
            )
        else:
            exhausted_rows = query(
                "SELECT mechanism,context FROM exhausted WHERE context=? ORDER BY mechanism",
                (context,),
            )
        return {
            "campaigns": campaigns,
            "engine_attempts": sum(c["attempts"] for c in campaigns),
            "declared_extra_trials": sum(c["extra"] for c in campaigns),
            "journaled_screen_alternatives": sum(c["screen_alternatives"] or 0 for c in campaigns),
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
            "exhausted": exhausted_rows,
            "exhausted_by_context": query(
                "SELECT mechanism,context FROM exhausted ORDER BY context,mechanism"
            ),
            "similarity": similarities(db),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--exhausted", action="append", help="Record a reviewed mechanism as exhausted"
    )
    parser.add_argument(
        "--context", default="default", help="Context scope for exhausted mechanisms"
    )
    args = parser.parse_args()
    print(json.dumps(refresh(args.root, args.exhausted, args.context), indent=2, allow_nan=False))
