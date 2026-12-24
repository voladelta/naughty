"""Regression checks for discovery isolation and current evidence in briefs."""

from __future__ import annotations

import json
import runpy
import shutil
from typing import TYPE_CHECKING

from test_skill_universal_research import TEMPLATE, _make_campaign_dir, _write_strategy
from test_skill_universal_research import _cli as run_cli

if TYPE_CHECKING:
    from pathlib import Path


def _cli(camp: Path, *args: str) -> dict:
    result = run_cli(camp, *args)
    assert isinstance(result, dict)
    return result


def test_discovery_fixture_is_blind_and_runnable(tmp_path: Path) -> None:
    camp = _make_campaign_dir(tmp_path)
    (camp / "program.md").write_text("private_campaign_notes")
    manifest = json.loads((camp / "manifest.json").read_text())
    manifest.update(
        parent_campaign="private_parent",
        incumbent="private_incumbent",
        parameter_grid={"parameter": "private_alpha"},
        custom="private_custom",
    )
    (camp / "manifest.json").write_text(json.dumps(manifest))
    _cli(camp, "fixture", "stage", "--role", "discovery")
    stage = camp / "stage"
    for path in stage.iterdir():
        if path.suffix in (".json", ".md"):
            assert "private_" not in path.read_text()
    for script in TEMPLATE.glob("*.py"):
        shutil.copy(script, stage)
    shutil.copy(stage / "manifest.fixture.json", stage / "manifest.json")
    _write_strategy(stage / "base.py")
    assert _cli(stage, "init", "base.py")["decision"] == "baseline"


def test_brief_attestation_and_exposure(tmp_path: Path) -> None:
    camp = _make_campaign_dir(tmp_path)
    (camp / "base.py").write_text(
        "import naughty as nt\n"
        "strategy=nt.Strategy('s').long(enter=nt.close>0).size(qty=1).max_hold('500b')\n"
    )
    _cli(camp, "init", "base.py")
    _cli(camp, "run", "base.py", "duplicate", "--control-rival", "T000")
    (camp / "notes").write_text("Reviewed manual replay")
    for trial in ("T000", "T001"):
        _cli(camp, "attest", trial, "signals", "accept", "notes", "--reviewer", "tester")
    brief = _cli(camp, "brief", "--role", "refinement")
    checks = {item["id"]: item["status"] for item in brief["evidence_summary"]["checks"]}
    assert checks["signal_check"] == "passed"
    flags = _cli(camp, "brief", "--role", "falsification")["routing_diagnostics"]
    assert "confounded_exposure" in {item["flag"] for item in flags}
    hit = _cli(
        camp,
        "collision",
        "--mechanism",
        "other",
        "--control-ref",
        "T000",
        "--control-rival",
        "T000",
    )
    assert hit["matches"][0]["matched_on"] == ["control_ref", "control_rival"]
    _cli(camp, "screen", "reserve", "prior", "forecast", "notes", "--alternatives", "1")
    _cli(
        camp,
        "screen",
        "finish",
        "S001",
        "--status",
        "completed",
        "--summary",
        "notes",
        "--signals-sha256",
        "a" * 64,
        "--returns-sha256",
        "b" * 64,
    )
    screen_hit = _cli(
        camp,
        "collision",
        "--mechanism",
        "other",
        "--signals-sha256",
        "A" * 64,
        "--returns-sha256",
        "b" * 64,
    )
    assert screen_hit["matches"][0]["matched_on"] == ["signals_sha256", "returns_sha256"]


def test_parameter_normalization_keeps_categorical_literals() -> None:
    normalize = runpy.run_path(str(TEMPLATE / "research_profile.py"))["_normalized_ast"]
    assert normalize("threshold = -2") == normalize("threshold = 1.2")
    assert normalize("enabled = True") != normalize("enabled = False")
    assert normalize("symbol = 'BTC'") != normalize("symbol = 'ETH'")
