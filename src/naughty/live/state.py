"""Strategy-checkpoint persistence and structured JSONL event logging."""

import logging
from enum import StrEnum
from typing import Any, Self, TextIO
lazy import contextlib
lazy import json
lazy import threading
lazy from datetime import UTC, datetime
lazy from pathlib import Path

from naughty.live._defaults import (
    DEFAULT_EVENTS_BACKUP_COUNT,
    DEFAULT_EVENTS_MAX_BYTES,
)
lazy from naughty.adapters._http import atomic_write_json as _atomic_write_json
lazy from naughty.compiler import NaughtyStrategy
lazy from naughty.compiler.persistence import (
    STRATEGY_STATE_ENVELOPE_VERSION,
    CheckpointCompatibilityError,
    HaltStatus,
    StrategyStateEnvelope,
)
lazy from naughty.funding import FundingLedgerFSM

logger = logging.getLogger(__name__)


def save_strategy_state(
    path: Path,
    compiled_strategy: NaughtyStrategy,
    funding_ledger: FundingLedgerFSM | None = None,
) -> None:
    """Atomically persist ``compiled_strategy.on_save()`` and ``FundingLedgerFSM`` state."""
    payload = StrategyStateEnvelope.encode(
        compiled_strategy.on_save(),
        compiled_strategy.naughty_plan,
        funding_ledger,
        plan_hash=compiled_strategy.naughty_plan_fingerprint(),
    )
    _atomic_write_json(path, payload)


def load_strategy_state(
    path: Path,
    *,
    expected_strategy_name: str | None = None,
    expected_timeframe: str | None = None,
    expected_plan_hash: str | None = None,
) -> tuple[dict[str, bytes] | None, FundingLedgerFSM | None]:
    """Load and validate ``(strategy_state_bytes, FundingLedgerFSM)`` from checkpoint JSON."""
    envelope = StrategyStateEnvelope.decode(
        path,
        expected_strategy_name=expected_strategy_name,
        expected_timeframe=expected_timeframe,
        expected_plan_hash=expected_plan_hash,
    )
    if envelope is None:
        return None, None
    try:
        ledger = (
            FundingLedgerFSM.from_dict(envelope.funding_ledger)
            if envelope.funding_ledger is not None
            else None
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise CheckpointCompatibilityError(f"Invalid checkpoint at {path}: {exc}") from exc
    return dict(envelope.strategy_state), ledger


def read_strategy_halt_status(checkpoint_path: str | Path) -> HaltStatus:
    """Read typed halt state from a strategy checkpoint file.

    A corrupt checkpoint yields ``HaltStatus(corrupt=True)`` with ``halted=None`` (unknown),
    never a false "not halted". Callers that hold a run directory pass
    ``RunDirectory.strategy_state_path`` so the filename has one owner.
    """
    status = StrategyStateEnvelope.peek_halt(Path(checkpoint_path))
    return status if status is not None else HaltStatus(False, False, None)


class _LogState(StrEnum):
    UNOPENED = "unopened"
    CLOSED = "closed"


class _JsonlEventLogger:
    """Thread-safe structured JSONL logger with size-based atomic rotation.

    Rotates ``events.jsonl`` -> ``events.jsonl.1`` -> ... -> ``events.jsonl.<backup_count>``
    using atomic ``os.replace`` whenever writing a record would exceed ``max_bytes`` (default:
    10 MiB x 5 backups = 60 MiB max). Never reopens the log handle after ``close()`` and
    forwards warning/error/tripwire events to Python's standard ``logging`` subsystem so
    operational issues remain visible even when ``state_dir=None``.
    """

    def __init__(
        self,
        path: Path | None,
        *,
        max_bytes: int | None = DEFAULT_EVENTS_MAX_BYTES,
        backup_count: int = DEFAULT_EVENTS_BACKUP_COUNT,
    ) -> None:
        if max_bytes is not None:
            if isinstance(max_bytes, bool) or int(max_bytes) < 0:
                raise ValueError(
                    f"max_bytes must be a non-negative integer or None, got {max_bytes!r}."
                )
            eff_max = int(max_bytes) or None
        else:
            eff_max = None
        if isinstance(backup_count, bool) or int(backup_count) < 0:
            raise ValueError(f"backup_count must be a non-negative integer, got {backup_count!r}.")
        self._path = path
        self._max_bytes: int | None = eff_max
        self._backup_count: int = int(backup_count)
        self._lock = threading.Lock()
        # The open handle itself is the writable state.
        self._state: _LogState | TextIO = _LogState.UNOPENED
        self._bytes_written: int = 0
        self.rotations: int = 0
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def closed(self) -> bool:
        return self._state is _LogState.CLOSED

    @property
    def max_bytes(self) -> int | None:
        return self._max_bytes

    @property
    def backup_count(self) -> int:
        return self._backup_count

    def _open_handle_locked(self) -> TextIO:
        state = self._state
        if state is _LogState.CLOSED or self._path is None:
            raise RuntimeError("Cannot open a closed or disabled event log.")
        if not isinstance(state, _LogState) and not state.closed:
            return state
        try:
            self._bytes_written = self._path.stat().st_size
        except FileNotFoundError:
            self._bytes_written = 0
        self._state = self._path.open("a", encoding="utf-8")
        return self._state

    def _rotate_locked(self, fh: TextIO) -> None:
        if fh is not self._state:
            raise RuntimeError("Cannot rotate an inactive event log handle.")
        assert self._path is not None
        self._state = _LogState.UNOPENED
        fh.close()
        parent = self._path.parent
        base_name = self._path.name
        prefix = f"{base_name}."
        min_prune = max(1, self._backup_count)
        with contextlib.suppress(OSError):
            for entry in parent.iterdir():
                name = entry.name
                if not name.startswith(prefix):
                    continue
                suffix = name[len(prefix) :]
                if suffix.isdigit() and int(suffix) >= min_prune and entry.is_file():
                    with contextlib.suppress(FileNotFoundError):
                        entry.unlink()
        if self._backup_count > 0:
            for idx in range(self._backup_count - 1, 0, -1):
                src = parent / f"{base_name}.{idx}"
                if src.exists():
                    dst = parent / f"{base_name}.{idx + 1}"
                    src.replace(dst)
            if self._path.exists():
                self._path.replace(parent / f"{base_name}.1")
        else:
            with contextlib.suppress(FileNotFoundError):
                self._path.unlink()
        self._bytes_written = 0
        self.rotations += 1

    def log(self, event: str, **fields: Any) -> None:
        if event.endswith(("_error", "_tripwire")) or event in (
            "risk_breaker_tripped",
            "emergency_flatten",
        ):
            logger.error("live[%s] %s", event, fields)
        elif event.endswith("_warning") or event in (
            "instrument_missing",
            "risk_order_blocked",
        ):
            logger.warning("live[%s] %s", event, fields)
        if self._path is None:
            return
        record = {
            "ts_utc": datetime.now(tz=UTC).isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        line_bytes = len(line.encode("utf-8"))
        with self._lock:
            if self.closed:
                logger.debug("Dropping event %r after JsonlEventLogger.close().", event)
                return
            fh = self._open_handle_locked()
            if (
                self._max_bytes is not None
                and self._bytes_written > 0
                and (self._bytes_written + line_bytes) > self._max_bytes
            ):
                self._rotate_locked(fh)
                fh = self._open_handle_locked()
            fh.write(line)
            fh.flush()
            self._bytes_written += line_bytes

    def close(self) -> None:
        with self._lock:
            fh = self._state
            self._state = _LogState.CLOSED
        if not isinstance(fh, _LogState):
            fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        fh = getattr(self, "_state", _LogState.CLOSED)
        if not isinstance(fh, _LogState):
            with contextlib.suppress(Exception):
                fh.close()


__all__ = [
    "DEFAULT_EVENTS_BACKUP_COUNT",
    "DEFAULT_EVENTS_MAX_BYTES",
    "STRATEGY_STATE_ENVELOPE_VERSION",
    "HaltStatus",
    "_JsonlEventLogger",
    "_atomic_write_json",
    "load_strategy_state",
    "read_strategy_halt_status",
    "save_strategy_state",
]
