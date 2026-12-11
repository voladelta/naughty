"""Zero-dependency systemd ``sd_notify`` watchdog and stale-feed liveness helpers."""

import math
import os
import socket
from typing import Any, Final, Literal
lazy import contextlib

from naughty.expr import NaughtyError, parse_timeframe_ns, parse_wall_duration_ns

type StaleFeedTimeoutInput = float | int | str | None
type EquitySnapshotIntervalInput = float | int | str | None

DEFAULT_WATCHDOG_SECS: Final[int] = 60
DEFAULT_STALE_FEED_MIN_SECS: Final[float] = 180.0
_STALE_FEED_BAR_MULTIPLIER: Final[float] = 2.5
_MIN_WATCHDOG_PING_INTERVAL_SECS: Final[float] = 0.05
_MAX_WATCHDOG_PING_INTERVAL_SECS: Final[float] = 30.0
_DISABLE_TOKENS: Final[frozenset[str]] = frozenset({"off", "none", "disabled", "false", "0"})
_AUTO_TOKEN: Final[Literal["auto"]] = "auto"


class StaleFeedError(NaughtyError, RuntimeError):
    """Raised when a live/paper session stops due to a silent market-data stall.

    Exiting with ``StaleFeedError`` causes CLI sessions to return a non-zero exit code so
    ``systemd`` units configured with ``Restart=on-failure`` automatically restart cleanly
    after state and ledger persistence complete.
    """

    def __init__(
        self,
        message: str,
        *,
        elapsed_secs: float,
        timeout_secs: float,
        result: Any = None,
    ) -> None:
        super().__init__(message)
        self.elapsed_secs = float(elapsed_secs)
        self.timeout_secs = float(timeout_secs)
        self.result = result


def _parse_positive_duration_secs(
    spec: float | int | str,
    *,
    param_name: str,
    allow_zero_disable: bool = False,
) -> float | None:
    """Parse seconds or a wall-clock duration string (e.g. ``'60s'``, ``'3m'``)."""
    if isinstance(spec, bool) or not isinstance(spec, int | float | str):
        raise TypeError(
            f"{param_name} must be a float, int, duration string, or None, got {spec!r}."
        )
    if isinstance(spec, int | float):
        val = float(spec)
        if not math.isfinite(val):
            raise ValueError(f"{param_name} must be finite, got {spec!r}.")
        if val == 0.0 and allow_zero_disable:
            return None
        if val <= 0.0:
            bound = ">= 0" if allow_zero_disable else "> 0"
            raise ValueError(f"{param_name} must be {bound}, got {spec!r}.")
        return val
    text = spec.strip()
    lowered = text.lower()
    if allow_zero_disable and lowered in _DISABLE_TOKENS:
        return None
    try:
        numeric = float(text)
    except ValueError:
        numeric = None
    if numeric is not None:
        if not math.isfinite(numeric):
            raise ValueError(f"{param_name} must be finite, got {spec!r}.")
        if numeric == 0.0 and allow_zero_disable:
            return None
        if numeric <= 0.0:
            bound = ">= 0" if allow_zero_disable else "> 0"
            raise ValueError(f"{param_name} must be {bound}, got {spec!r}.")
        return numeric
    try:
        ns = parse_wall_duration_ns(text)
    except Exception as exc:
        raise ValueError(
            f"Invalid {param_name} value {spec!r}; expected positive seconds or wall-clock "
            "duration (e.g. '60s', '3m')."
        ) from exc
    return ns / 1_000_000_000.0


def resolve_stale_feed_timeout_secs(
    timeout: StaleFeedTimeoutInput,
    *,
    timeframe: str,
    has_continuous_feed: bool,
) -> float | None:
    """Resolve ``stale_feed_timeout`` into positive seconds or ``None`` (disabled).

    - ``"auto"``: ``180.0``s when continuous streams (quotes, trades, mark/index prices, or
      native WS asset contexts) are subscribed; otherwise ``max(180.0, 2.5 * timeframe_secs)``
      so slower bar-only timeframes (e.g. ``1h``/``4h``) never false-trip between bar closes.
    - ``None`` / ``0`` / ``"off"``: disabled (returns ``None``).
    - Positive ``int``/``float`` or wall-clock duration string (e.g. ``"90s"``, ``"5m"``): exact
      timeout in seconds.
    """
    if timeout is None:
        return None
    if isinstance(timeout, str) and timeout.strip().lower() == _AUTO_TOKEN:
        if has_continuous_feed:
            return DEFAULT_STALE_FEED_MIN_SECS
        tf_secs = parse_timeframe_ns(timeframe) / 1_000_000_000.0
        return max(DEFAULT_STALE_FEED_MIN_SECS, _STALE_FEED_BAR_MULTIPLIER * tf_secs)
    return _parse_positive_duration_secs(
        timeout,
        param_name="stale_feed_timeout",
        allow_zero_disable=True,
    )


def resolve_equity_snapshot_interval_secs(
    interval: EquitySnapshotIntervalInput,
    *,
    default_secs: float = 60.0,
) -> float | None:
    """Resolve ``equity_snapshot_interval_secs`` into positive seconds or ``None`` (every bar).

    - Positive ``int``/``float`` or wall-clock duration string (e.g. ``"60s"``, ``"5m"``): throttle
      bar-flush equity snapshots to at most once per interval.
    - ``None`` / ``0`` / ``"off"``: disable throttling (record on every bar flush).
    """
    del default_secs  # Reserved for caller documentation; callers pass explicit default.
    if interval is None:
        return None
    return _parse_positive_duration_secs(
        interval,
        param_name="equity_snapshot_interval_secs",
        allow_zero_disable=True,
    )


def _normalize_notify_socket(raw: str | None) -> str | None:
    if not raw:
        return None
    addr = raw.strip()
    if len(addr) < 2:
        return None
    if addr.startswith("@"):
        return "\0" + addr[1:]
    if addr.startswith("/"):
        return addr
    return None


def _parse_watchdog_usec(raw_usec: str | None, raw_pid: str | None, *, current_pid: int) -> int | None:
    if not raw_usec:
        return None
    try:
        usec = int(raw_usec.strip())
    except ValueError:
        return None
    if usec <= 0:
        return None
    if raw_pid:
        try:
            expected_pid = int(raw_pid.strip())
        except ValueError:
            return None
        if expected_pid != current_pid:
            return None
    return usec


class SystemdNotifier:
    """Zero-dependency ``sd_notify(3)`` client over Unix ``SOCK_DGRAM`` sockets.

    Becomes a clean no-op when ``NOTIFY_SOCKET`` is unset (interactive runs, non-systemd hosts,
    or unit tests without a mock socket).
    """

    __slots__ = ("_addr", "_watchdog_usec")

    def __init__(
        self,
        *,
        notify_socket: str | None = None,
        watchdog_usec: int | None = None,
        from_env: bool = True,
    ) -> None:
        if notify_socket is not None:
            self._addr = _normalize_notify_socket(notify_socket)
        elif from_env:
            self._addr = _normalize_notify_socket(os.environ.get("NOTIFY_SOCKET"))
        else:
            self._addr = None

        if watchdog_usec is not None:
            if isinstance(watchdog_usec, bool) or int(watchdog_usec) < 0:
                raise ValueError(
                    f"watchdog_usec must be a non-negative integer, got {watchdog_usec!r}."
                )
            self._watchdog_usec = int(watchdog_usec) if int(watchdog_usec) > 0 else None
        elif from_env:
            self._watchdog_usec = _parse_watchdog_usec(
                os.environ.get("WATCHDOG_USEC"),
                os.environ.get("WATCHDOG_PID"),
                current_pid=os.getpid(),
            )
        else:
            self._watchdog_usec = None

    @property
    def enabled(self) -> bool:
        """Return ``True`` when a valid systemd ``NOTIFY_SOCKET`` is configured."""
        return self._addr is not None

    @property
    def watchdog_usec(self) -> int | None:
        """Return configured ``WATCHDOG_USEC`` (microseconds) when active, else ``None``."""
        return self._watchdog_usec if self._addr is not None else None

    @property
    def watchdog_secs(self) -> float | None:
        """Return configured watchdog timeout in seconds when active, else ``None``."""
        usec = self.watchdog_usec
        return (usec / 1_000_000.0) if usec is not None else None

    @property
    def watchdog_ping_interval_secs(self) -> float | None:
        """Return recommended ``WATCHDOG=1`` heartbeat interval (``watchdog_secs / 3``)."""
        secs = self.watchdog_secs
        if secs is None:
            return None
        return min(
            _MAX_WATCHDOG_PING_INTERVAL_SECS,
            max(_MIN_WATCHDOG_PING_INTERVAL_SECS, secs / 3.0),
        )

    def notify(self, state: str) -> bool:
        """Send a raw ``sd_notify`` payload; returns ``True`` if delivered, ``False`` otherwise."""
        if self._addr is None or not state:
            return False
        af_unix = getattr(socket, "AF_UNIX", None)
        if af_unix is None:  # pragma: no cover - non-POSIX fallback
            return False
        payload = state.encode("utf-8")
        try:
            with socket.socket(af_unix, socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                sock.sendto(payload, self._addr)
        except OSError:
            return False
        return True

    @staticmethod
    def _sanitize_status(status: str) -> str:
        return status.replace("\r", " ").replace("\n", " ").strip()

    def notify_ready(self, *, status: str | None = None) -> bool:
        """Emit ``READY=1`` (and optional ``STATUS=...``) once startup completes."""
        lines = ["READY=1"]
        if status:
            lines.append(f"STATUS={self._sanitize_status(status)}")
        return self.notify("\n".join(lines))

    def notify_watchdog(self, *, status: str | None = None) -> bool:
        """Emit ``WATCHDOG=1`` (and optional ``STATUS=...``) while event loop & feed are healthy."""
        lines = ["WATCHDOG=1"]
        if status:
            lines.append(f"STATUS={self._sanitize_status(status)}")
        return self.notify("\n".join(lines))

    def notify_status(self, status: str) -> bool:
        """Emit a human-readable ``STATUS=...`` update for ``systemctl --user status``."""
        cleaned = self._sanitize_status(status)
        return self.notify(f"STATUS={cleaned}") if cleaned else False

    def notify_stopping(self, *, status: str | None = None) -> bool:
        """Emit ``STOPPING=1`` when initiating graceful shutdown."""
        lines = ["STOPPING=1"]
        if status:
            lines.append(f"STATUS={self._sanitize_status(status)}")
        return self.notify("\n".join(lines))


def safe_notify(fn: Any, *args: Any, **kwargs: Any) -> bool:
    """Invoke a notifier method suppressing any unexpected transport error."""
    with contextlib.suppress(Exception):
        return bool(fn(*args, **kwargs))
    return False


__all__ = [
    "DEFAULT_STALE_FEED_MIN_SECS",
    "DEFAULT_WATCHDOG_SECS",
    "EquitySnapshotIntervalInput",
    "StaleFeedError",
    "StaleFeedTimeoutInput",
    "SystemdNotifier",
    "resolve_equity_snapshot_interval_secs",
    "resolve_stale_feed_timeout_secs",
    "safe_notify",
]
