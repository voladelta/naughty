"""Check skill helpers against actual runner data and diagnostics."""

import json
import runpy
from pathlib import Path

import polars as pl
import pytest

import naughty as nt

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents/skills/naughty/scripts"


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
    assert report["finite_aux_rows"] == {"oi": 2}
    assert report["zero_volume_bars"] == 1
    assert audit(path, "1h", "close")["first_available_utc"] == "2025-01-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="funding"):
        audit(path, "1h", "close", ("funding",))


def test_audit_rejects_malformed_bars(tmp_path: Path) -> None:
    audit = runpy.run_path(str(SCRIPTS / "audit_data.py"))["audit"]
    path = tmp_path / "bars.csv"
    pl.concat([_bars(), _bars()]).write_csv(path)
    with pytest.raises(nt.CompilationError, match="Duplicate"):
        audit(path, "1h", "close")
    _bars().with_columns(high=pl.lit(1)).write_csv(path)
    with pytest.raises(ValueError, match="OHLC"):
        audit(path, "1h", "close")


def test_diagnose_supports_engine_and_cli_payloads() -> None:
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
