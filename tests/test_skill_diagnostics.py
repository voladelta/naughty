"""Check skill helpers against actual runner data and diagnostics."""

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

import naughty as nt

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents/skills/naughty/scripts"
SKILL = ROOT / ".agents/skills/naughty"


def _bars() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [1_735_689_600, 1_735_693_200, 1_735_700_400],
            "open": [10, 11, 12],
            "high": [11, 12, 13],
            "low": [9, 10, 11],
            "close": [11, 12, 13],
            "volume": [0, 1, 2],
            "oi": [1, None, 2],
        }
    )


def test_audit_uses_engine_clock_and_checks_aux(tmp_path: Path) -> None:
    audit = runpy.run_path(str(SCRIPTS / "audit_data.py"))["audit"]
    path = tmp_path / "bars.parquet"
    _bars().write_parquet(path)
    report = audit(path, "1h", "open", ("oi",))
    assert report["first_available_utc"] == "2025-01-01T01:00:00+00:00"
    assert report["intervals_longer_than_step"] == 1
    assert report["timestamps_off_grid"] == 0
    assert report["finite_aux_rows"] == {"oi": 2}
    assert report["zero_volume_bars"] == 1
    assert audit(path, "1h", "close")["first_available_utc"] == "2025-01-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="funding"):
        audit(path, "1h", "close", ("funding",))

    shifted = tmp_path / "shifted.parquet"
    _bars().with_columns(
        timestamp=pl.Series([1_735_689_600 + 1800, 1_735_693_200 + 1800, 1_735_696_800 + 1800])
    ).write_parquet(shifted)
    shifted_report = audit(shifted, "1h", "close")
    assert shifted_report["intervals_off_cadence"] == 0
    assert shifted_report["timestamps_off_grid"] == 3


def test_audit_rejects_malformed_bars(tmp_path: Path) -> None:
    audit = runpy.run_path(str(SCRIPTS / "audit_data.py"))["audit"]
    path = tmp_path / "bars.csv"
    pl.concat([_bars(), _bars()]).write_csv(path)
    with pytest.raises(nt.CompilationError, match="Duplicate"):
        audit(path, "1h", "close")
    _bars().with_columns(high=pl.lit(1)).write_csv(path)
    with pytest.raises(ValueError, match="OHLC"):
        audit(path, "1h", "close")
    _bars().with_columns(close=-10.0, open=-10.0, high=-9.0, low=-11.0).write_csv(path)
    with pytest.raises(ValueError, match="Non-positive OHLC"):
        audit(path, "1h", "close")
    _bars().with_columns(Close=pl.col("close") + 0.5).write_parquet(tmp_path / "dup.parquet")
    with pytest.raises(ValueError, match="Duplicate case-insensitive"):
        audit(tmp_path / "dup.parquet", "1h", "close")

    # Canonical Monday-aligned 1w bars must report timestamps_off_grid == 0.
    mon = datetime(2026, 1, 5)  # noqa: DTZ001
    weekly = pl.DataFrame(
        {
            "timestamp": [mon + timedelta(weeks=i) for i in range(5)],
            "open": [10.0] * 5,
            "high": [11.0] * 5,
            "low": [9.0] * 5,
            "close": [10.5] * 5,
            "volume": [1.0] * 5,
        }
    )
    weekly_path = tmp_path / "weekly.parquet"
    weekly.write_parquet(weekly_path)
    weekly_report = audit(weekly_path, "1w", "close")
    assert weekly_report["intervals_off_cadence"] == 0
    assert weekly_report["timestamps_off_grid"] == 0
    assert weekly_report["timestamp_tz"] is None
    assert "Datetime" in str(weekly_report["timestamp_dtype"])


def test_diagnose_supports_engine_and_cli_payloads(tmp_path: Path) -> None:
    diagnose = runpy.run_path(str(SCRIPTS / "diagnose_run.py"))["diagnose"]
    strategy = nt.Strategy("inactive").long(enter=nt.close < 0).size(qty=1)
    strategy.inspect(timeframe="1h", symbol="TEST")
    result = nt.run(strategy, data=_bars(), timeframe="1h", symbol="TEST")
    raw = json.loads(json.dumps(result.diagnose()))
    report = diagnose(raw)
    assert report == diagnose({"diagnostics": raw})
    assert report["trade_count"] == 0
    assert "Zero trades" in report["review"][0]
    raw["universe_drop_exits"] = 3
    assert "universe_drop_exits=3" in diagnose(raw)["review"][-1]
    with pytest.raises(ValueError, match="order_rejections"):
        diagnose({"trade_count": 2})

    # Also accepts evaluate.py's result.json directly.
    shutil.copytree(SKILL / "assets/research", tmp_path, dirs_exist_ok=True)
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    snapshot = tmp_path / "development.parquet"
    data.write_parquet(snapshot)
    manifest = tmp_path / "manifest.json"
    config = json.loads(manifest.read_text())
    config["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(config))
    cand = tmp_path / "s.py"
    cand.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('ok').long(enter=nt.close>0).size(qty=1)\n"
    )
    out = tmp_path / "trial"
    runpy.run_path(str(tmp_path / "evaluate.py"))["evaluate"](cand, out)
    ev_report = diagnose(json.loads((out / "result.json").read_text()))
    assert ev_report["trade_count"] == 1 and ev_report["review"] == []


def test_audit_ts_init_precedence_and_cli_paths(tmp_path: Path) -> None:
    audit_path = SCRIPTS / "audit_data.py"
    audit = runpy.run_path(str(audit_path))["audit"]

    # ts_init-only Parquet reports timestamp_dtype/tz for ts_init.
    ts_init_only = tmp_path / "ts_init.parquet"
    _bars().rename({"timestamp": "ts_init"}).write_parquet(ts_init_only)
    ts_init_report = audit(ts_init_only, "1h", "close")
    assert ts_init_report["timestamp_dtype"] == "Int64"
    assert ts_init_report["first_available_utc"] == "2025-01-01T00:00:00+00:00"

    # Runner timestamp precedence picks ts_event (Int64) even when String 'time' appears earlier.
    precedence = tmp_path / "prec.parquet"
    pl.DataFrame(
        {
            "time": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z", "2025-01-01T02:00:00Z"],
            "ts_event": [1_735_689_600, 1_735_693_200, 1_735_696_800],
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [11.0, 12.0, 13.0],
            "volume": [1.0, 2.0, 3.0],
        }
    ).write_parquet(precedence)
    assert audit(precedence, "1h", "close")["timestamp_dtype"] == "Int64"

    # --require excludes OHLCV columns (case-sensitive aux only).
    ok_cli = subprocess.run(
        [
            sys.executable,
            str(audit_path),
            str(precedence),
            "--timeframe",
            "1h",
            "--bar-timestamps",
            "close",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_cli.returncode == 0 and json.loads(ok_cli.stdout)["rows"] == 3
    bad_req = subprocess.run(
        [
            sys.executable,
            str(audit_path),
            str(precedence),
            "--timeframe",
            "1h",
            "--bar-timestamps",
            "close",
            "--require",
            "volume",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_req.returncode != 0 and "volume" in bad_req.stderr

    # diagnose_run.py CLI happy + invalid JSON/missing-counter error paths.
    diag_path = SCRIPTS / "diagnose_run.py"
    strategy = nt.Strategy("inactive").long(enter=nt.close < 0).size(qty=1)
    strategy.inspect(timeframe="1h", symbol="TEST")
    raw = json.loads(
        json.dumps(nt.run(strategy, data=_bars(), timeframe="1h", symbol="TEST").diagnose())
    )
    diag_json = tmp_path / "run.json"
    diag_json.write_text(json.dumps(raw))
    diag_ok = subprocess.run(
        [sys.executable, str(diag_path), str(diag_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert diag_ok.returncode == 0 and json.loads(diag_ok.stdout)["trade_count"] == 0
    bad_diag = tmp_path / "bad.json"
    bad_diag.write_text('{"trade_count": 2}')
    diag_err = subprocess.run(
        [sys.executable, str(diag_path), str(bad_diag)], capture_output=True, text=True, check=False
    )
    assert diag_err.returncode != 0 and "order_rejections" in diag_err.stderr
    corrupt_diag = tmp_path / "corrupt.json"
    corrupt_diag.write_text("{not-json")
    diag_corrupt = subprocess.run(
        [sys.executable, str(diag_path), str(corrupt_diag)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert diag_corrupt.returncode != 0 and "Traceback" not in diag_corrupt.stderr


def test_reconcile_cli_invalid_decimal_and_strict_mode(tmp_path: Path) -> None:
    rec_path = SCRIPTS / "reconcile_equity.py"
    bad_csv = tmp_path / "bad_events.csv"
    bad_csv.write_text("ts_ns,event,qty,price,fee,rate,equity\n1,fill,1,10,,,\n2,mark,,10,,,100\n")
    proc = subprocess.run(
        [sys.executable, str(rec_path), str(bad_csv), "--capital", "100", "--atol", "0.01"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Invalid numeric value" in proc.stderr
    assert "Traceback" not in proc.stderr

    # --strict rejects legacy result.json missing metadata_sha256 / artifacts.
    shutil.copytree(SKILL / "assets/research", tmp_path / "camp")
    camp = tmp_path / "camp"
    data = runpy.run_path(str(SKILL / "examples/minimal_offline.py"))["load_data"]()
    snapshot = camp / "development.parquet"
    data.write_parquet(snapshot)
    manifest = camp / "manifest.json"
    cfg = json.loads(manifest.read_text())
    cfg["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(cfg))
    cand = camp / "s.py"
    cand.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('ok').long(enter=nt.close>0).size(qty=1)\n"
    )
    out = camp / "trial"
    runpy.run_path(str(camp / "evaluate.py"))["evaluate"](cand, out)
    meta = json.loads((out / "result.json").read_text())
    meta.pop("metadata_sha256")
    (out / "result.json").write_text(json.dumps(meta))
    legacy_ok = subprocess.run(
        [sys.executable, str(rec_path), str(out), "--bars", str(snapshot), "--atol", "0.01"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert legacy_ok.returncode == 0
    strict_fail = subprocess.run(
        [
            sys.executable,
            str(rec_path),
            str(out),
            "--bars",
            str(snapshot),
            "--atol",
            "0.01",
            "--strict",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert strict_fail.returncode == 2 and "Missing metadata_sha256" in strict_fail.stderr
