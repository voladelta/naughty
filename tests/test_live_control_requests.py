"""Ordering and recovery of file-based operator controls."""

import gc
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from naughty.live import bridge as bridge_module
from naughty.live.bridge import _LiveAuxBridgeActor
from naughty.live.state import (
    HALT_REQUEST_FILENAME,
    RESUME_REQUEST_FILENAME,
    consume_halt_request,
    peek_halt_request,
    peek_resume_request,
    write_halt_request,
    write_resume_request,
)


@pytest.fixture
def bridge(tmp_path: Path) -> _LiveAuxBridgeActor:
    actor = _LiveAuxBridgeActor()
    actor._state_root = tmp_path
    actor._strategy_state_path = tmp_path / "strategy_state.json"
    strategy = Mock()
    strategy.on_save.return_value = {"test": b"ok"}
    strategy.naughty_plan.strategy_name = "controls"
    strategy.naughty_plan.base_timeframe = "1m"
    strategy.naughty_plan_fingerprint.return_value = "test"
    actor._compiled = actor._compiled_live = strategy
    return actor


@pytest.mark.parametrize(
    ("halt", "resume", "winner"),
    [
        (None, "2026-01-01T12:00:00Z", "halt"),
        ("2026-01-01T12:00:00Z", None, "halt"),
        ("2026-01-01T12:00:00Z", "2026-01-01T12:00:00Z", "halt"),
        ("2026-01-01T12:00:00Z", "2026-01-01T12:00:00.001Z", "resume"),
        ("2026-01-01T12:00:00Z", "2026-01-01T13:00:00+02:00", "halt"),
        ("2026-01-01T12:00:00Z", "invalid", "halt"),
    ],
)
def test_competing_controls(
    tmp_path: Path, bridge: _LiveAuxBridgeActor, halt: str | None, resume: str | None, winner: str
) -> None:
    for filename, stamp in [(HALT_REQUEST_FILENAME, halt), (RESUME_REQUEST_FILENAME, resume)]:
        payload = {"requested_at_utc": stamp} if stamp else {}
        (tmp_path / filename).write_text(json.dumps(payload))
    bridge.poll_control_files()
    assert bridge._compiled.naughty_halt.called == (winner == "halt")
    assert bridge._compiled.naughty_resume.called == (winner == "resume")
    assert (tmp_path / "strategy_state.json").is_file()
    assert peek_halt_request(tmp_path) is peek_resume_request(tmp_path) is None


def test_checkpoint_failure_retries_on_next_poll(
    tmp_path: Path, bridge: _LiveAuxBridgeActor, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = write_halt_request(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(bridge_module, "save_strategy_state", Mock(side_effect=OSError("disk full")))
        bridge.poll_control_files()
    assert request.exists()
    assert bridge.checkpoints_written == 0
    bridge.poll_control_files()
    assert bridge.checkpoints_written == 1
    assert not request.exists()


def test_replacement_during_checkpoint_survives(
    tmp_path: Path, bridge: _LiveAuxBridgeActor
) -> None:
    write_resume_request(tmp_path, reason="first")

    def replace_request() -> dict[str, bytes]:
        write_resume_request(tmp_path, reason="second")
        return {}

    bridge._compiled.on_save.side_effect = replace_request
    bridge.poll_control_files()
    pending = peek_resume_request(tmp_path)
    assert pending is not None and pending["reason"] == "second"


def test_invalid_resume_does_not_enable_entries(
    tmp_path: Path, bridge: _LiveAuxBridgeActor
) -> None:
    (tmp_path / RESUME_REQUEST_FILENAME).write_bytes(b"\xff")
    bridge.poll_control_files()
    bridge._compiled.naughty_resume.assert_not_called()


def test_ack_failure_cannot_leave_an_older_resume_alone(
    tmp_path: Path, bridge: _LiveAuxBridgeActor, monkeypatch: pytest.MonkeyPatch
) -> None:
    resume = write_resume_request(tmp_path)
    halt = write_halt_request(tmp_path)
    unlink = Path.unlink

    def fail_resume(path: Path, *, missing_ok: bool = False) -> None:
        if path == resume:
            raise PermissionError("busy")
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_resume)
        bridge.poll_control_files()
    assert halt.exists()
    bridge.poll_control_files()
    bridge._compiled.naughty_resume.assert_not_called()
    assert not halt.exists()
    assert not resume.exists()


def test_control_has_only_one_consumer(tmp_path: Path) -> None:
    gc.collect()  # Finalize thread-bound Nautilus actors before launching workers.
    write_halt_request(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as workers:
        requests = list(workers.map(consume_halt_request, [tmp_path] * 16))
    assert sum(request is not None for request in requests) == 1
