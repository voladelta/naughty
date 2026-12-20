"""On-disk contract of one live/paper run directory.

Owns the ``state_dir`` layout (lock, manifest, ledger, events, state and control files), the
exclusive writer lock and its probe, the one-shot control-request protocol, and the inspection
state derived from them.
"""

import fcntl
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Self
lazy import base64
lazy import contextlib
lazy import json
lazy from collections.abc import Callable, Generator, Mapping, Sequence
lazy from contextlib import contextmanager
lazy from dataclasses import asdict, replace
lazy from datetime import UTC, datetime

from naughty.expr import NaughtyError
lazy from naughty.adapters._http import atomic_write_json as _atomic_write_json
lazy from naughty.compiler._primitives import _STATE_BLOB_KEY
lazy from naughty.compiler.persistence import STRATEGY_STATE_VERSION
lazy from naughty.live.ledger import LEDGER_FILENAME, LiveLedgerReader
lazy from naughty.live.state import STRATEGY_STATE_ENVELOPE_VERSION

LOCK_FILENAME: Final[str] = ".lock"
CONTROL_LOCK_FILENAME: Final[str] = ".control.lock"
RUN_MANIFEST_FILENAME: Final[str] = "run.json"
STATE_FILENAME: Final[str] = "state.json"
STRATEGY_STATE_FILENAME: Final[str] = "strategy_state.json"
EVENTS_FILENAME: Final[str] = "events.jsonl"
FLATTEN_REQUEST_FILENAME: Final[str] = ".flatten_request"
HALT_REQUEST_FILENAME: Final[str] = ".halt_request"
RESUME_REQUEST_FILENAME: Final[str] = ".resume_request"


class StateDirLockError(NaughtyError, RuntimeError):
    """Raised when an exclusive advisory lock on ``state_dir/.lock`` cannot be acquired."""


_LOCK_FLAGS: Final[int] = fcntl.LOCK_EX | fcntl.LOCK_NB


class StateDirLock:
    """Exclusive non-blocking advisory lock preventing concurrent writers on ``state_dir``.

    ``probe`` is the non-destructive counterpart used by inspection: it reads the recorded
    writer PID and tries the very same flock flags, so writer and prober cannot disagree.
    """

    def __init__(self, state_dir: str | Path, *, lock_path: Path | None = None) -> None:
        self.state_dir = Path(state_dir)
        self.lock_path = lock_path if lock_path is not None else self.state_dir / LOCK_FILENAME
        self._fd: int | None = None

    @staticmethod
    def _read_pid(fd: int) -> int | None:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            raw = os.read(fd, 64).decode("ascii", errors="ignore").strip()
        except OSError:
            return None
        if not raw:
            return None
        try:
            pid = int(raw.splitlines()[0].strip())
        except ValueError:
            return None
        return pid if pid > 0 else None

    @classmethod
    def probe(cls, state_dir: str | Path) -> tuple[bool, int | None]:
        """Non-destructively probe ``<state_dir>/.lock`` -> ``(is_held, recorded_pid)``."""
        lock_path = Path(state_dir) / LOCK_FILENAME
        if not lock_path.is_file():
            return False, None
        try:
            fd = os.open(lock_path, os.O_RDWR)
        except OSError:
            try:
                fd = os.open(lock_path, os.O_RDONLY)
            except OSError:
                return False, None
        try:
            pid = cls._read_pid(fd)
            try:
                fcntl.flock(fd, _LOCK_FLAGS)
            except BlockingIOError:
                return True, pid
            except OSError:
                return False, pid
            return False, pid
        finally:
            os.close(fd)

    def acquire(self) -> Self:
        if self._fd is not None:
            raise StateDirLockError(f"State lock already held: {self.lock_path}")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, _LOCK_FLAGS)
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            os.fsync(fd)
        except BlockingIOError as exc:
            os.close(fd)
            raise StateDirLockError(
                f"State directory {self.state_dir} is locked by another process "
                f"({self.lock_path}). Stop the other instance or pass a different state_dir."
            ) from exc
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> Self:
        return self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


def probe_state_lock(state_dir: str | Path) -> tuple[bool, int | None]:
    """Non-destructively probe a run directory's writer lock."""
    return StateDirLock.probe(state_dir)


class ControlKind(StrEnum):
    """The one-shot operator controls a running node polls for."""

    HALT = "halt"
    RESUME = "resume"
    FLATTEN = "flatten"

    @property
    def filename(self) -> str:
        return _CONTROL_FILENAMES[self]

    @property
    def default_reason(self) -> str:
        return _CONTROL_DEFAULT_REASONS[self]


_CONTROL_FILENAMES: Final[Mapping[ControlKind, str]] = {
    ControlKind.HALT: HALT_REQUEST_FILENAME,
    ControlKind.RESUME: RESUME_REQUEST_FILENAME,
    ControlKind.FLATTEN: FLATTEN_REQUEST_FILENAME,
}
_CONTROL_DEFAULT_REASONS: Final[Mapping[ControlKind, str]] = {
    ControlKind.HALT: "halt",
    ControlKind.RESUME: "resume",
    ControlKind.FLATTEN: "flatten",
}


@contextmanager
def _control_lock(root: Path) -> Generator[None]:
    """Serialize request replacement and acknowledgement across CLI and node processes."""
    # The node holds .lock for its entire lifetime. Controls need a separate short lock.
    with (root / CONTROL_LOCK_FILENAME).open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield  # Closing the handle releases the lock, including on failure.


@dataclass(frozen=True, slots=True)
class ControlRequest:
    """Typed one-shot control file (write, peek, consume, clear) inside a run directory."""

    root: Path
    kind: ControlKind

    @property
    def path(self) -> Path:
        return self.root / self.kind.filename

    def exists(self) -> bool:
        return self.path.is_file()

    def write(self, *, reason: str | None = None) -> Path:
        """Atomically replace the request with a timestamped payload."""
        self.root.mkdir(parents=True, exist_ok=True)
        with _control_lock(self.root):
            _atomic_write_json(
                self.path,
                {
                    "requested_at_utc": datetime.now(tz=UTC).isoformat(),
                    "reason": str(self.kind.default_reason if reason is None else reason),
                },
            )
        return self.path

    def peek(self) -> dict[str, Any] | None:
        """Read the request without removing it."""
        if not self.path.is_file():
            return None
        try:
            raw = json.loads(self.path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, Mapping):
            return dict(raw)
        # A corrupt or unreadable file cannot authorize taking new exposure.
        if self.kind is ControlKind.RESUME:
            return None
        return {"reason": self.kind.default_reason}

    def clear(self, *, expected_requested_at_utc: str | None = None) -> None:
        """Remove the request, leaving a newer one in place when a timestamp is expected."""
        if not self.path.is_file():
            return
        with _control_lock(self.root):
            if expected_requested_at_utc is not None:
                current = self.peek()
                if (
                    current is None
                    or str(current.get("requested_at_utc") or "") != expected_requested_at_utc
                ):
                    return
            self.path.unlink(missing_ok=True)

    def consume(self) -> dict[str, Any] | None:
        """Atomically read and remove the request."""
        if not self.path.is_file():
            return None
        with _control_lock(self.root):
            payload = self.peek()
            if payload is not None:
                self.path.unlink(missing_ok=True)
            return payload


class RunStatus(StrEnum):
    """Explicit lifecycle state of a managed paper/live run."""

    RUNNING = "running"
    STOPPED = "stopped"
    STALE = "stale"
    UNKNOWN = "unknown"


_STATUS_SORT_ORDER: Final[Mapping[RunStatus, int]] = {
    RunStatus.RUNNING: 0,
    RunStatus.STALE: 1,
    RunStatus.STOPPED: 2,
    RunStatus.UNKNOWN: 3,
}


def status_sort_key(status: RunStatus) -> int:
    """Order inspections RUNNING, STALE, STOPPED, UNKNOWN."""
    return _STATUS_SORT_ORDER[status]


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Atomic ``run.json`` manifest persisted in ``state_dir``."""

    name: str
    mode: str
    strategy_name: str
    target: str
    timeframe: str
    symbols: tuple[str, ...]
    state_dir: str
    pid: int | None = None
    unit_name: str | None = None
    created_at_utc: str = ""
    started_at_utc: str | None = None
    stopped_at_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "symbols": list(self.symbols)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunManifest:
        raw_syms = data.get("symbols")
        symbols = (
            tuple(str(s) for s in raw_syms)
            if isinstance(raw_syms, Sequence) and not isinstance(raw_syms, str)
            else ()
        )
        raw_pid = data.get("pid")
        pid = int(raw_pid) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        raw_unit = data.get("unit_name")
        unit_name = str(raw_unit) if isinstance(raw_unit, str) and raw_unit.strip() else None
        raw_started = data.get("started_at_utc")
        raw_stopped = data.get("stopped_at_utc")
        return cls(
            name=str(data.get("name", "")),
            mode=str(data.get("mode", "")),
            strategy_name=str(data.get("strategy_name", "")),
            target=str(data.get("target", "")),
            timeframe=str(data.get("timeframe", "")),
            symbols=symbols,
            state_dir=str(data.get("state_dir", "")),
            pid=pid,
            unit_name=unit_name,
            created_at_utc=str(data.get("created_at_utc", "")),
            started_at_utc=str(raw_started) if isinstance(raw_started, str) else None,
            stopped_at_utc=str(raw_stopped) if isinstance(raw_stopped, str) else None,
        )


@dataclass(frozen=True, slots=True)
class RunInspection:
    """Explicit inspected status of a run directory."""

    state_dir: Path
    name: str
    status: RunStatus
    pid: int | None
    lock_held: bool
    unit_name: str | None
    unit_path: Path | None
    unit_active: bool
    manifest: RunManifest | None
    halted: bool = False
    risk_tripped: bool = False
    halt_reason: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


type UnitActiveProbe = Callable[[str], bool]


class RunDirectory:
    """Value object owning the layout and protocol of one run directory."""

    __slots__ = ("_root",)

    def __init__(self, path: str | Path) -> None:
        self._root = Path(path)

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self) -> RunDirectory:
        return RunDirectory(self._root.expanduser().resolve())

    def __fspath__(self) -> str:
        return os.fspath(self._root)

    def __str__(self) -> str:
        return str(self._root)

    def __repr__(self) -> str:
        return f"RunDirectory({str(self._root)!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RunDirectory) and self._root == other._root

    def __hash__(self) -> int:
        return hash(self._root)

    # -- Layout -----------------------------------------------------------------
    @property
    def lock_path(self) -> Path:
        return self._root / LOCK_FILENAME

    @property
    def control_lock_path(self) -> Path:
        return self._root / CONTROL_LOCK_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self._root / RUN_MANIFEST_FILENAME

    @property
    def ledger_path(self) -> Path:
        return self._root / LEDGER_FILENAME

    @property
    def events_path(self) -> Path:
        return self._root / EVENTS_FILENAME

    @property
    def state_path(self) -> Path:
        return self._root / STATE_FILENAME

    @property
    def strategy_state_path(self) -> Path:
        return self._root / STRATEGY_STATE_FILENAME

    # -- Lock -------------------------------------------------------------------
    def lock(self) -> StateDirLock:
        return StateDirLock(self._root, lock_path=self.lock_path)

    def probe_lock(self) -> tuple[bool, int | None]:
        return StateDirLock.probe(self._root)

    # -- Manifest ---------------------------------------------------------------
    def manifest(self) -> RunManifest | None:
        return load_run_manifest(self._root)

    def save_manifest(self, manifest: RunManifest) -> Path:
        return save_run_manifest(self._root, manifest)

    def mark_started(self, **kwargs: Any) -> RunManifest:
        return mark_manifest_started(state_dir=self._root, **kwargs)

    def mark_stopped(self, *, clear_unit_name: bool = False) -> RunManifest | None:
        return mark_manifest_stopped(self._root, clear_unit_name=clear_unit_name)

    # -- Controls ---------------------------------------------------------------
    def control(self, kind: ControlKind | str) -> ControlRequest:
        return ControlRequest(self._root, ControlKind(kind))

    def acknowledge_controls(
        self,
        halt: Mapping[str, Any] | None,
        resume: Mapping[str, Any] | None,
        *,
        halted: bool,
    ) -> None:
        """Remove superseded intent first so interruption cannot replay it alone."""
        halt_req = self.control(ControlKind.HALT)
        resume_req = self.control(ControlKind.RESUME)
        with _control_lock(self._root):
            if halt_req.peek() != halt or resume_req.peek() != resume:
                return  # A writer changed the decision. Re-evaluate both on the next poll.
            requests = ((halt_req, halt), (resume_req, resume))
            for request, payload in reversed(requests) if halted else requests:
                if payload is not None:
                    request.path.unlink(missing_ok=True)

    # -- State ------------------------------------------------------------------
    def load_state(self) -> dict[str, Any] | None:
        """Load persisted JSON telemetry state from ``state.json`` if present."""
        if not self.state_path.is_file():
            return None
        return dict(json.loads(self.state_path.read_text()))

    def strategy_halt_status(self) -> tuple[bool, bool, str | None]:
        """Read ``(halted, risk_tripped, halt_reason)`` from ``strategy_state.json``."""
        return read_strategy_halt_status(self._root)

    # -- Inspection -------------------------------------------------------------
    def inspect(
        self,
        *,
        systemd_dir: Path | None = None,
        unit_active_probe: UnitActiveProbe | None = None,
    ) -> RunInspection:
        """Inspect this directory and return an explicit ``RunStatus`` and runtime details."""
        run = self.resolve()
        manifest = run.manifest()
        lock_held, lock_pid = run.probe_lock()

        name = manifest.name if manifest and manifest.name else run.root.name
        unit_name = manifest.unit_name if manifest else None
        unit_path = (
            Path(systemd_dir) / unit_name
            if unit_name is not None and systemd_dir is not None
            else None
        )
        unit_active = bool(
            unit_name is not None
            and unit_active_probe is not None
            and unit_active_probe(unit_name)
        )

        pid: int | None
        if lock_held:
            pid = lock_pid
        elif manifest is not None and manifest.pid is not None:
            pid = manifest.pid
        else:
            pid = lock_pid

        status: RunStatus
        if lock_held or unit_active:
            status = RunStatus.RUNNING
        elif manifest is not None:
            if manifest.stopped_at_utc is not None:
                status = RunStatus.STOPPED
            elif (
                manifest.started_at_utc is not None
                or manifest.pid is not None
                or lock_pid is not None
            ):
                status = RunStatus.STALE
            else:
                status = RunStatus.STOPPED
        elif run.ledger_path.is_file():
            stopped_ns: int | None = None
            with contextlib.suppress(Exception), LiveLedgerReader(run.ledger_path) as rdr:
                meta = rdr.meta()
                stopped_ns = meta.stopped_at_ns if meta is not None else None
            status = RunStatus.STOPPED if stopped_ns is not None else RunStatus.STALE
        else:
            status = RunStatus.UNKNOWN

        halted, risk_tripped, halt_reason = run.strategy_halt_status()
        return RunInspection(
            state_dir=run.root,
            name=name,
            status=status,
            pid=pid,
            lock_held=lock_held,
            unit_name=unit_name,
            unit_path=unit_path,
            unit_active=unit_active,
            manifest=manifest,
            halted=halted,
            risk_tripped=risk_tripped,
            halt_reason=halt_reason,
        )


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------


def load_run_manifest(state_dir: str | Path) -> RunManifest | None:
    """Load ``run.json`` from a run directory if present and valid JSON."""
    path = RunDirectory(state_dir).manifest_path
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return RunManifest.from_dict(payload) if isinstance(payload, Mapping) else None


def save_run_manifest(state_dir: str | Path, manifest: RunManifest) -> Path:
    """Atomically write a run directory's ``run.json``."""
    path = RunDirectory(state_dir).manifest_path
    _atomic_write_json(path, manifest.to_dict())
    return path


def mark_manifest_started(
    *,
    state_dir: Path,
    name: str,
    mode: str,
    strategy_name: str,
    target: str,
    timeframe: str,
    symbols: Sequence[str],
    pid: int | None = None,
    unit_name: str | None = None,
    _default_current_pid: bool = True,
) -> RunManifest:
    """Create or update ``run.json`` when a foreground or service-backed run starts."""
    existing = load_run_manifest(state_dir)
    now_iso = _utc_now_iso()
    manifest = RunManifest(
        name=name,
        mode=mode,
        strategy_name=strategy_name,
        target=target,
        timeframe=timeframe,
        symbols=tuple(symbols),
        state_dir=str(Path(state_dir).resolve()),
        pid=(os.getpid() if _default_current_pid else None) if pid is None else pid,
        unit_name=(
            unit_name if unit_name is not None else (existing.unit_name if existing else None)
        ),
        created_at_utc=(
            existing.created_at_utc if existing and existing.created_at_utc else now_iso
        ),
        started_at_utc=now_iso,
        stopped_at_utc=None,
    )
    save_run_manifest(state_dir, manifest)
    return manifest


def mark_manifest_stopped(
    state_dir: Path,
    *,
    clear_unit_name: bool = False,
) -> RunManifest | None:
    """Update ``run.json`` on clean exit or stop, preserving history and optional unit link."""
    existing = load_run_manifest(state_dir)
    if existing is None:
        return None
    updated = replace(
        existing,
        pid=None,
        unit_name=None if clear_unit_name else existing.unit_name,
        stopped_at_utc=existing.stopped_at_utc or _utc_now_iso(),
    )
    save_run_manifest(state_dir, updated)
    return updated


def load_live_state(state_dir: str | Path) -> dict[str, Any] | None:
    """Load persisted JSON telemetry state from a run directory's ``state.json``."""
    return RunDirectory(state_dir).load_state()


def read_strategy_halt_status(state_dir: str | Path) -> tuple[bool, bool, str | None]:
    """Read ``(halted, risk_tripped, halt_reason)`` from a run directory's checkpoint."""
    path = RunDirectory(state_dir).strategy_state_path
    if not path.is_file():
        return False, False, None
    try:
        envelope = json.loads(path.read_text())
        if (
            not isinstance(envelope, Mapping)
            or envelope.get("version") != STRATEGY_STATE_ENVELOPE_VERSION
        ):
            return False, False, None
        raw_b64 = envelope.get("strategy_state_b64")
        if not isinstance(raw_b64, Mapping):
            return False, False, None
        blob = raw_b64.get(_STATE_BLOB_KEY)
        if not isinstance(blob, str):
            return False, False, None
        inner = json.loads(base64.b64decode(blob.encode("ascii")).decode("utf-8"))
        if not isinstance(inner, Mapping) or inner.get("version") != STRATEGY_STATE_VERSION:
            return False, False, None
        halted = bool(inner.get("halted", False))
        raw_reason = inner.get("halt_reason")
        halt_reason = str(raw_reason) if isinstance(raw_reason, str) and raw_reason else None
        rg_raw = inner.get("risk_guard")
        risk_tripped = bool(isinstance(rg_raw, Mapping) and rg_raw.get("tripped"))
    except Exception:
        return False, False, None
    else:
        return halted, risk_tripped, halt_reason


__all__ = [
    "CONTROL_LOCK_FILENAME",
    "EVENTS_FILENAME",
    "FLATTEN_REQUEST_FILENAME",
    "HALT_REQUEST_FILENAME",
    "LOCK_FILENAME",
    "RESUME_REQUEST_FILENAME",
    "RUN_MANIFEST_FILENAME",
    "STATE_FILENAME",
    "STRATEGY_STATE_FILENAME",
    "ControlKind",
    "ControlRequest",
    "RunDirectory",
    "RunInspection",
    "RunManifest",
    "RunStatus",
    "StateDirLock",
    "StateDirLockError",
    "UnitActiveProbe",
    "load_live_state",
    "load_run_manifest",
    "mark_manifest_started",
    "mark_manifest_stopped",
    "probe_state_lock",
    "read_strategy_halt_status",
    "save_run_manifest",
    "status_sort_key",
]
