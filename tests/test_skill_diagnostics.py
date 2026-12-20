"""Check skill helpers against actual runner data and diagnostics."""

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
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
    config["settle_funding"] = False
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
    cfg["settle_funding"] = False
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


def test_audit_reports_unsorted_ts_init_aux_funding_and_blank_symbol(tmp_path: Path) -> None:
    audit_path = SCRIPTS / "audit_data.py"
    audit = runpy.run_path(str(audit_path))["audit"]

    unsorted = tmp_path / "unsorted.parquet"
    pl.DataFrame(
        {
            "timestamp": [1_735_693_200, 1_735_689_600, 1_735_696_800],
            "open": [11.0, 10.0, 12.0],
            "high": [12.0, 11.0, 13.0],
            "low": [10.0, 9.0, 11.0],
            "close": [11.5, 10.5, 12.5],
            "volume": [1.0, 1.0, 1.0],
        }
    ).write_parquet(unsorted)
    u_report = audit(unsorted, "1h", "close")
    assert u_report["input_sorted"] is False
    assert any("not sorted" in w for w in u_report["warnings"])

    delayed = tmp_path / "delayed.parquet"
    pl.DataFrame(
        {
            "timestamp": [1_735_689_600, 1_735_693_200, 1_735_696_800],
            "ts_init": [1_735_690_200, 1_735_693_200, 1_735_697_400],
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [1.0, 1.0, 1.0],
        }
    ).write_parquet(delayed)
    d_report = audit(delayed, "1h", "close")
    assert d_report["ts_init_present"] is True
    assert d_report["ts_init_dtype"] == "Int64"
    assert d_report["delayed_bars"] == 2
    assert any("ts_init" in w for w in d_report["warnings"])

    aux_path = tmp_path / "aux.parquet"
    pl.DataFrame(
        {
            "timestamp": [1_735_689_600, 1_735_693_200, 1_735_696_800, 1_735_700_400],
            "open": [10.0, 11.0, 12.0, 13.0],
            "high": [11.0, 12.0, 13.0, 14.0],
            "low": [9.0, 10.0, 11.0, 12.0],
            "close": [10.5, 11.5, 12.5, 13.5],
            "volume": [1.0, 1.0, 1.0, 1.0],
            "funding": [0.0001, float("inf"), float("nan"), None],
            "funding_settlement": ["bad", "bad", "bad", "bad"],
        }
    ).write_parquet(aux_path)
    with pytest.raises(ValueError, match="funding_settlement"):
        audit(aux_path, "1h", "close", ("funding",))
    pl.read_parquet(aux_path).drop("funding_settlement").write_parquet(aux_path)
    a_report = audit(aux_path, "1h", "close", ("funding",))
    assert a_report["finite_aux_rows"] == {"funding": 1}
    assert a_report["non_finite_aux_rows"] == {"funding": {"null": 1, "nan_or_inf": 2}}
    assert any("funding_settlement" in w for w in a_report["warnings"])

    blank_sym = tmp_path / "blank_sym.parquet"
    _bars().with_columns(symbol=pl.lit("   ")).write_parquet(blank_sym)
    with pytest.raises(ValueError, match="blank or whitespace"):
        audit(blank_sym, "1h", "close")

    missing_cli = subprocess.run(
        [
            sys.executable,
            str(audit_path),
            str(tmp_path / "does_not_exist.parquet"),
            "--timeframe",
            "1h",
            "--bar-timestamps",
            "close",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_cli.returncode == 2 and "Traceback" not in missing_cli.stderr


def test_diagnose_real_cli_json_and_invalid_inputs(tmp_path: Path) -> None:
    diag_path = SCRIPTS / "diagnose_run.py"
    diagnose = runpy.run_path(str(diag_path))["diagnose"]
    checks = runpy.run_path(str(diag_path))["CHECKS"]

    for bad_payload in (
        {"trade_count": True, **dict.fromkeys(checks, 0)},
        {"trade_count": -1, **dict.fromkeys(checks, 0)},
        {"trade_count": 0, **dict.fromkeys(checks, 0), "order_rejections": -2},
        {"trade_count": 0, **dict.fromkeys(checks, 0), "late_bars": False},
    ):
        with pytest.raises(ValueError, match="Missing or invalid counter"):
            diagnose(bad_payload)
    with pytest.raises(TypeError, match="Expected a JSON object"):
        diagnose([])

    strat = tmp_path / "strat.py"
    strat.write_text(
        "import naughty as nt\n"
        "strategy = nt.Strategy('diag_cli').long(enter=nt.close > 0).size(qty=1)\n"
    )
    bars = tmp_path / "bars.parquet"
    _bars().write_parquet(bars)
    bt = subprocess.run(
        [
            sys.executable,
            "-m",
            "naughty",
            "backtest",
            str(strat),
            "--data",
            str(bars),
            "--timeframe",
            "1h",
            "--symbol",
            "TEST",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bt.returncode == 0, bt.stderr
    bt_json = tmp_path / "bt.json"
    bt_json.write_text(bt.stdout, encoding="utf-8")
    diag_proc = subprocess.run(
        [sys.executable, str(diag_path), str(bt_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert diag_proc.returncode == 0, diag_proc.stderr
    summary = json.loads(diag_proc.stdout)
    # Bar 0 in _bars() has volume=0, so the engine rejects the first order and reports it.
    assert summary["trade_count"] == 1
    assert any("order_rejections=1" in item for item in summary["review"])


def test_reconcile_edge_cases_and_security_checks(tmp_path: Path) -> None:
    rec_path = SCRIPTS / "reconcile_equity.py"
    rec_mod = runpy.run_path(str(rec_path))
    reconcile = rec_mod["reconcile"]
    check_trial = rec_mod["check_trial"]

    # CSV rejects zero-quantity fills and extra trailing columns.
    zero_qty = tmp_path / "zero_qty.csv"
    zero_qty.write_text(
        "ts_ns,event,qty,price,fee,rate,equity\n1,fill,0,10,0,,\n2,mark,,10,,,100\n"
    )
    with pytest.raises(ValueError, match="Zero-quantity fill"):
        reconcile(
            [
                {
                    "ts_ns": "1",
                    "event": "fill",
                    "qty": "0",
                    "price": "10",
                    "fee": "0",
                    "rate": "",
                    "equity": "",
                },
                {
                    "ts_ns": "2",
                    "event": "mark",
                    "qty": "",
                    "price": "10",
                    "fee": "",
                    "rate": "",
                    "equity": "100",
                },
            ],
            "100",
            "0.0",
        )
    extra_col = tmp_path / "extra.csv"
    extra_col.write_text("ts_ns,event,qty,price,fee,rate,equity\n1,mark,,10,,,100,extra\n")
    extra_proc = subprocess.run(
        [sys.executable, str(rec_path), str(extra_col), "--capital", "100", "--atol", "0.0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert extra_proc.returncode == 2
    assert "Unexpected extra CSV column" in extra_proc.stderr

    # Build a valid zero-fee trial with exact binary prices so Decimal equity matches at 0.0
    # while float64 cum_prod(1 + net_return) * capital requires the ULP ledger floor.
    camp = tmp_path / "camp"
    shutil.copytree(SKILL / "assets/research", camp)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    n = 40
    prices = [100.0 + i * 0.5 for i in range(n)]
    data = pl.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(n)],
            "open": prices,
            "high": [p + 1.0 for p in prices],
            "low": [p - 1.0 for p in prices],
            "close": prices,
            "volume": [100.0] * n,
        }
    )
    snapshot = camp / "development.parquet"
    data.write_parquet(snapshot)
    manifest = camp / "manifest.json"
    cfg = json.loads(manifest.read_text())
    cfg["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    cfg["settle_funding"] = False
    cfg["score_start"] = (start + timedelta(hours=10)).isoformat()
    cfg["holdout_start"] = (start + timedelta(hours=n)).isoformat()
    cfg["fees"] = {"maker": 0.0, "taker": 0.0}
    manifest.write_text(json.dumps(cfg))
    cand = camp / "s.py"
    cand.write_text(
        "import naughty as nt\nstrategy=nt.Strategy('ok').long(enter=nt.close>0).size(qty=1)\n"
    )
    out = camp / "trial"
    runpy.run_path(str(camp / "evaluate.py"))["evaluate"](cand, out)

    # --atol 0.0 tolerates float64 cum_prod rounding while keeping Decimal checks strict.
    assert check_trial(out, snapshot, "0.0", strict=True)[0] > 0

    base_meta = json.loads((out / "result.json").read_text())

    # Missing and NaN total_funding_pnl are rejected even when metadata_sha256 is absent.
    for bad_label, mutator in (
        ("nan", lambda m: m["diagnostics"].__setitem__("total_funding_pnl", "NaN")),
        ("missing", lambda m: m["diagnostics"].pop("total_funding_pnl")),
    ):
        trial_dir = camp / f"trial_{bad_label}"
        shutil.copytree(out, trial_dir)
        meta = json.loads(json.dumps(base_meta))
        meta.pop("metadata_sha256")
        mutator(meta)
        (trial_dir / "result.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="Missing or invalid total_funding_pnl"):
            check_trial(trial_dir, snapshot, "0.01", strict=False)

    # Invalid venue triggers CompilationError caught cleanly by CLI (exit 2, no traceback).
    bad_venue_dir = camp / "trial_bad_venue"
    shutil.copytree(out, bad_venue_dir)
    bv_meta = json.loads(json.dumps(base_meta))
    bv_meta.pop("metadata_sha256")
    bv_meta["manifest"]["venue"] = "NO_SUCH_VENUE"
    (bad_venue_dir / "result.json").write_text(json.dumps(bv_meta))
    bv_proc = subprocess.run(
        [
            sys.executable,
            str(rec_path),
            str(bad_venue_dir),
            "--bars",
            str(snapshot),
            "--atol",
            "0.01",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bv_proc.returncode == 2 and "Traceback" not in bv_proc.stderr

    # Artifact path traversal (../) is rejected.
    escape_dir = camp / "trial_escape"
    shutil.copytree(out, escape_dir)
    esc_meta = json.loads(json.dumps(base_meta))
    esc_meta.pop("metadata_sha256")
    esc_meta["artifacts"]["../development.parquet"] = cfg["sha256"]
    (escape_dir / "result.json").write_text(json.dumps(esc_meta))
    with pytest.raises(ValueError, match="escapes trial directory"):
        check_trial(escape_dir, snapshot, "0.01", strict=False)


@pytest.mark.parametrize(
    ("header", "row"),
    [
        ("ts_ns,event,qty,price,fee,rate,equity,fee", "1,fill,1,10,9,,,0"),
        ("ts_ns,event,price,equity", "1,mark,10,100"),
        ("ts_ns,event,qty,price,fee,rate,equity", "1,fill,1,10,0"),
    ],
)
def test_reconcile_csv_shape(tmp_path, header, row):
    events = tmp_path / "events.csv"
    events.write_text(f"{header}\n{row}\n2,mark,,10,,,100\n")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "reconcile_equity.py"),
            str(events),
            "--capital",
            "100",
            "--atol",
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_audit_detects_event_issues_hidden_by_publication_delays(tmp_path: Path) -> None:
    audit = runpy.run_path(str(SCRIPTS / "audit_data.py"))["audit"]
    path = tmp_path / "bars.parquet"
    _bars().with_columns(
        timestamp=pl.Series([1_735_693_200, 1_735_689_600, 1_735_693_200]),
        ts_init=pl.Series([1_735_693_200, 1_735_696_800, 1_735_700_400]),
    ).write_parquet(path)
    report = audit(path, "1h", "close")
    assert report["input_sorted"] and report["intervals_longer_than_step"] == 0
    assert any("Duplicate event timestamps" in message for message in report["warnings"])
    assert any("out of order" in message for message in report["warnings"])


def test_audit_warns_about_invalid_cost_values_with_finite_coverage(tmp_path: Path) -> None:
    audit = runpy.run_path(str(SCRIPTS / "audit_data.py"))["audit"]
    path = tmp_path / "bars.parquet"
    _bars().with_columns(
        funding_settlement=pl.Series([None, 0.01, float("inf")]),
        spread=pl.Series([0.0, 1.0, -1.0]),
    ).write_parquet(path)
    report = audit(path, "1h", "close", ("funding_settlement", "spread"))
    assert any("Infinite funding_settlement" in message for message in report["warnings"])
    assert any("Negative spread" in message for message in report["warnings"])
