"""On-disk contract of a run directory: layout, lock, manifest, controls and inspection."""

import json
import os
from unittest.mock import Mock
lazy from pathlib import Path

import pytest

from naughty.compiler._primitives import _STATE_BLOB_KEY
from naughty.compiler.persistence import STRATEGY_STATE_VERSION
from naughty.live.run_dir import (
    ControlKind,
    RunDirectory,
    RunManifest,
    RunStatus,
    StateDirLockError,
)
from naughty.live.state import save_strategy_state


def _manifest(name: str = "run-a", *, unit_name: str | None = None) -> RunManifest:
    return RunManifest(
        name=name,
        mode="paper",
        strategy_name="strat",
        target="demo:strat",
        timeframe="1h",
        symbols=("BTC",),
        state_dir="/tmp/run-a",
        unit_name=unit_name,
    )


def test_layout_resolves_every_artifact_under_one_root(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    for path in (
        run.lock_path,
        run.control_lock_path,
        run.manifest_path,
        run.ledger_path,
        run.events_path,
        run.state_path,
        run.strategy_state_path,
    ):
        assert path.parent == tmp_path
    assert run.control(ControlKind.HALT).path == tmp_path / ".halt_request"
    assert run.control(ControlKind.RESUME).path == tmp_path / ".resume_request"
    assert run.control(ControlKind.FLATTEN).path == tmp_path / ".flatten_request"
    assert run.control("halt") == run.control(ControlKind.HALT)


def test_lock_excludes_a_second_holder(tmp_path: Path) -> None:
    with RunDirectory(tmp_path).lock() as held:
        assert held.lock_path == tmp_path / ".lock"
        assert RunDirectory(tmp_path).probe_lock() == (True, os.getpid())
        with pytest.raises(StateDirLockError, match="already held"):
            held.acquire()
        with pytest.raises(StateDirLockError, match="locked by another process"):
            RunDirectory(tmp_path).lock().acquire()
    assert RunDirectory(tmp_path).probe_lock()[0] is False


def test_manifest_round_trip_and_corrupt_handling(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    assert run.manifest() is None

    manifest = _manifest()
    assert run.save_manifest(manifest) == run.manifest_path
    assert run.manifest() == manifest

    run.manifest_path.write_text("{not json", encoding="utf-8")
    assert run.manifest() is None
    run.manifest_path.write_text("[1, 2]", encoding="utf-8")
    assert run.manifest() is None


def test_mark_started_then_stopped_round_trips(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    started = run.mark_started(
        name="run-a",
        mode="paper",
        strategy_name="strat",
        target="demo:strat",
        timeframe="1h",
        symbols=("BTC",),
    )
    assert started.pid == os.getpid()
    assert started.started_at_utc is not None
    assert run.manifest() == started

    stopped = run.mark_stopped()
    assert stopped is not None
    assert stopped.pid is None
    assert stopped.stopped_at_utc is not None
    assert run.manifest() == stopped


@pytest.mark.parametrize("kind", list(ControlKind))
def test_control_write_peek_consume_clear(tmp_path: Path, kind: ControlKind) -> None:
    request = RunDirectory(tmp_path).control(kind)
    assert not request.exists()
    assert request.peek() is None
    assert request.consume() is None

    assert request.write(reason="operator") == tmp_path / kind.filename
    assert request.exists()
    peeked = request.peek()
    assert peeked is not None and peeked["reason"] == "operator"

    assert request.consume() == peeked
    assert not request.exists()

    request.write(reason="again")
    request.clear()
    assert not request.exists()


def test_consume_falls_back_to_peek_when_directory_is_read_only(tmp_path: Path) -> None:
    """Shutdown must still honor a pending flatten when the state dir became read-only."""
    request = RunDirectory(tmp_path).control(ControlKind.FLATTEN)
    request.write(reason="shutdown")
    peeked = request.peek()
    assert peeked is not None and peeked["reason"] == "shutdown"

    tmp_path.chmod(0o500)
    try:
        assert request.consume() == peeked
        assert request.exists()
    finally:
        tmp_path.chmod(0o700)


def test_clear_leaves_a_newer_request(tmp_path: Path) -> None:
    request = RunDirectory(tmp_path).control(ControlKind.HALT)
    request.write(reason="first")
    first = request.peek()
    assert first is not None
    request.write(reason="second")

    request.clear(expected_requested_at_utc=str(first["requested_at_utc"]))
    pending = request.peek()
    assert pending is not None and pending["reason"] == "second"


def test_corrupt_control_payloads(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    resume = run.control(ControlKind.RESUME)
    resume.path.write_bytes(b"\xff")
    assert resume.peek() is None

    halt = run.control(ControlKind.HALT)
    halt.path.write_text("not json", encoding="utf-8")
    assert halt.peek() == {"reason": "halt"}


def test_inspect_running_from_lock(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    with run.lock():
        inspection = run.inspect()
    assert inspection.status is RunStatus.RUNNING
    assert inspection.lock_held is True
    assert inspection.pid == os.getpid()


def test_inspect_running_from_unit_probe(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    run.save_manifest(_manifest(unit_name="naughty-run-a.service"))
    unit_dir = tmp_path / "units"
    inspection = run.inspect(
        systemd_dir=unit_dir,
        unit_active_probe=lambda unit: unit == "naughty-run-a.service",
    )
    assert inspection.status is RunStatus.RUNNING
    assert inspection.unit_active is True
    assert inspection.unit_path == unit_dir / "naughty-run-a.service"


def test_inspect_lifecycle_states(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    assert run.inspect().status is RunStatus.UNKNOWN

    run.mark_started(
        name="run-a",
        mode="paper",
        strategy_name="strat",
        target="demo:strat",
        timeframe="1h",
        symbols=("BTC",),
    )
    assert run.inspect().status is RunStatus.STALE

    run.mark_stopped()
    assert run.inspect().status is RunStatus.STOPPED

    run.manifest_path.write_text("{corrupt", encoding="utf-8")
    assert run.inspect().status is RunStatus.UNKNOWN


def test_inspect_surfaces_halt_and_risk_state(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    strategy = Mock()
    strategy.on_save.return_value = {
        _STATE_BLOB_KEY: json.dumps(
            {
                "version": STRATEGY_STATE_VERSION,
                "halted": True,
                "halt_reason": "risk_limit",
                "risk_guard": {"tripped": True},
            }
        ).encode()
    }
    strategy.naughty_plan.strategy_name = "strat"
    strategy.naughty_plan.base_timeframe = "1h"
    strategy.naughty_plan_fingerprint.return_value = "fingerprint"
    save_strategy_state(run.strategy_state_path, strategy)

    inspection = run.inspect()
    assert inspection.halted is True
    assert inspection.risk_tripped is True
    assert inspection.halt_reason == "risk_limit"
    halt = run.strategy_halt_status()
    assert (halt.halted, halt.risk_tripped, halt.halt_reason) == (True, True, "risk_limit")
    assert halt.corrupt is False


def test_corrupt_checkpoint_reports_unknown_halt_not_false(tmp_path: Path) -> None:
    run = RunDirectory(tmp_path)
    run.strategy_state_path.write_text("{not json", encoding="utf-8")

    halt = run.strategy_halt_status()
    assert halt.halted is None
    assert halt.corrupt is True
    inspection = run.inspect()
    assert inspection.halted is None
    assert inspection.halt_reason is None
