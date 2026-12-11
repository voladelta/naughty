"""Unified live event model, fan-out ``EventBus``, and non-blocking coalescing ``WebhookSink``.

Design invariants:
- Zero new third-party dependencies (stdlib ``queue`` + ``threading`` + existing ``httpx``).
- Zero hot-loop blocking: ``WebhookSink.emit()`` is O(1) ``put_nowait`` with per-``(event, symbol)``
  cooldown coalescing so venue outages never trigger HTTP 429 bans or stall the trading thread.
- Single fan-out hub: ``EventBus`` accepts operational events from strategy, OMS, bridge, feed,
  and node lifecycle, fanning them out to ``events.jsonl``, ``ledger.db`` ``events``, and any
  attached ``EventSinkProtocol``.
"""

import logging
import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal, Protocol, Self, get_args, runtime_checkable
lazy import contextlib
lazy from collections.abc import Callable, Mapping
lazy from datetime import UTC, datetime

lazy import httpx

logger = logging.getLogger(__name__)

type EventSeverityLiteral = Literal["info", "warning", "error", "critical"]
type WebhookModeLiteral = Literal["auto", "json", "telegram", "discord"]

_WEBHOOK_MODES: Final[frozenset[str]] = frozenset(get_args(WebhookModeLiteral.__value__))
DEFAULT_WEBHOOK_COOLDOWN_SECS: Final[float] = 10.0
DEFAULT_WEBHOOK_TIMEOUT_SECS: Final[float] = 5.0
DEFAULT_WEBHOOK_DRAIN_SECS: Final[float] = 3.0
DEFAULT_WEBHOOK_MAX_QUEUE: Final[int] = 1024

# High-frequency sampled events that must never bloat ledger.db's operational events table.
_NON_SQL_EVENTS: Final[frozenset[str]] = frozenset(
    {"aux_poll", "bar_step", "quote_tick", "trade_tick", "mark_tick"}
)

_CRITICAL_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "risk_breaker_tripped",
        "emergency_flatten",
        "disconnect_flatten",
        "signal_feed_disconnect_timeout",
        "session_error",
        "run_stale_crash",
    }
)
_ERROR_EVENTS: Final[frozenset[str]] = frozenset(
    {"order_rejected", "order_denied", "stale_feed_tripwire"}
)
_WARNING_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "rebalance_timeout",
        "risk_order_blocked",
        "instrument_missing",
        "run_halted",
        "run_resumed",
    }
)


class EventSeverity(StrEnum):
    """Severity level for operational live-trading events."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


SEVERITY_RANK: Final[frozendict[EventSeverity, int]] = frozendict(
    {
        EventSeverity.INFO: 0,
        EventSeverity.WARNING: 1,
        EventSeverity.ERROR: 2,
        EventSeverity.CRITICAL: 3,
    }
)


def parse_severity(value: EventSeverity | str) -> EventSeverity:
    """Validate and normalize a severity value into ``EventSeverity``."""
    if isinstance(value, EventSeverity):
        return value
    try:
        return EventSeverity(str(value).strip().lower())
    except ValueError as exc:
        raise ValueError(
            f"Invalid severity {value!r}; expected one of {[s.value for s in EventSeverity]}."
        ) from exc


def infer_event_severity(
    event: str,
    fields: Mapping[str, Any] | None = None,
) -> EventSeverity:
    """Infer canonical operational severity from event name and payload fields."""
    if fields:
        raw_sev = fields.get("severity")
        if raw_sev is not None:
            with contextlib.suppress(ValueError):
                return parse_severity(raw_sev)
        if event in ("order_rejected", "order_denied") and bool(fields.get("reduce_only", False)):
            return EventSeverity.CRITICAL
    if event in _CRITICAL_EVENTS:
        return EventSeverity.CRITICAL
    if event in _ERROR_EVENTS or event.endswith(("_error", "_tripwire")):
        return EventSeverity.ERROR
    if event in _WARNING_EVENTS or event.endswith("_warning"):
        return EventSeverity.WARNING
    return EventSeverity.INFO


def _default_message(event: str, symbol: str | None, fields: Mapping[str, Any]) -> str:
    if isinstance(msg := fields.get("message"), str) and msg.strip():
        return msg.strip()
    parts: list[str] = [event]
    if symbol:
        parts.append(f"[{symbol}]")
    if isinstance(reason := fields.get("reason"), str) and reason:
        parts.append(reason)
    elif isinstance(detail := fields.get("detail"), str) and detail:
        parts.append(detail)
    elif isinstance(err := fields.get("error"), str) and err:
        parts.append(err)
    return " ".join(parts)


@dataclass(frozen=True, slots=True)
class LiveEvent:
    """Immutable operational event emitted across strategy, OMS, bridge, feed, and ops daemon."""

    ts_event: int
    severity: EventSeverity
    event: str
    symbol: str | None = None
    message: str = ""
    fields: Mapping[str, Any] = field(default_factory=frozendict)

    def __post_init__(self) -> None:
        if not isinstance(self.severity, EventSeverity):
            object.__setattr__(self, "severity", parse_severity(self.severity))
        if not isinstance(self.fields, frozendict):
            object.__setattr__(self, "fields", frozendict(self.fields))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts_event": self.ts_event,
            "severity": self.severity.value,
            "event": self.event,
            "symbol": self.symbol,
            "message": self.message,
            "fields": dict(self.fields),
        }


def make_live_event(
    event: str,
    *,
    severity: EventSeverity | EventSeverityLiteral | None = None,
    symbol: str | None = None,
    message: str | None = None,
    ts_event: int | None = None,
    fields: Mapping[str, Any] | None = None,
) -> LiveEvent:
    """Construct a normalized ``LiveEvent`` with inferred severity and timestamp."""
    raw_fields: dict[str, Any] = dict(fields) if fields else {}
    eff_symbol = symbol
    if eff_symbol is None:
        raw_sym = raw_fields.get("symbol")
        if isinstance(raw_sym, str) and raw_sym.strip():
            eff_symbol = raw_sym.strip()
    eff_sev = (
        parse_severity(severity)
        if severity is not None
        else infer_event_severity(event, raw_fields)
    )
    eff_ts = int(ts_event) if ts_event is not None else time.time_ns()
    eff_msg = message if message is not None else _default_message(event, eff_symbol, raw_fields)
    return LiveEvent(
        ts_event=eff_ts,
        severity=eff_sev,
        event=event,
        symbol=eff_symbol,
        message=eff_msg,
        fields=frozendict(raw_fields),
    )


@runtime_checkable
class EventSinkProtocol(Protocol):
    """Minimal non-blocking sink contract for live operational alerts."""

    def emit(self, event: LiveEvent) -> None: ...

    def close(self) -> None: ...


class _EventLedgerWriter(Protocol):
    """Minimal ledger contract used by ``EventBus`` to persist operational events."""

    def record_event(self, event: LiveEvent) -> int | None: ...


class _JsonlLogTarget(Protocol):
    """Minimal JSONL logger contract used by ``EventBus``."""

    def log(self, event: str, **fields: Any) -> None: ...


class EventBus:
    """Unified fan-out hub routing operational events to JSONL, SQLite ledger, and external sinks.

    Implements ``.log(event, **fields)`` as a drop-in replacement for ``_JsonlEventLogger`` so
    strategy, OMS, bridge, feed, and node lifecycle share a single event backbone.
    """

    __slots__ = ("_jsonl", "_ledger", "_run_name", "_sink")

    def __init__(
        self,
        *,
        jsonl_logger: _JsonlLogTarget | None = None,
        ledger: _EventLedgerWriter | None = None,
        sink: EventSinkProtocol | None = None,
        run_name: str | None = None,
    ) -> None:
        self._jsonl = jsonl_logger
        self._ledger = ledger
        self._sink = sink
        self._run_name = run_name

    def emit_event(self, live_event: LiveEvent) -> LiveEvent:
        """Fan out a pre-built ``LiveEvent`` without ever raising into the trading loop."""
        if self._jsonl is not None:
            payload = dict(live_event.fields)
            payload.setdefault("severity", live_event.severity.value)
            if live_event.symbol is not None:
                payload.setdefault("symbol", live_event.symbol)
            if live_event.message:
                payload.setdefault("message", live_event.message)
            try:
                self._jsonl.log(live_event.event, **payload)
            except Exception as exc:
                logger.warning("EventBus JSONL write failed for %s: %s", live_event.event, exc)

        if self._ledger is not None and live_event.event not in _NON_SQL_EVENTS:
            try:
                self._ledger.record_event(live_event)
            except Exception as exc:
                logger.warning("EventBus ledger write failed for %s: %s", live_event.event, exc)

        if self._sink is not None:
            try:
                self._sink.emit(live_event)
            except Exception as exc:
                logger.warning("EventBus sink emit failed for %s: %s", live_event.event, exc)

        return live_event

    def emit(
        self,
        event: str,
        *,
        severity: EventSeverity | EventSeverityLiteral | None = None,
        symbol: str | None = None,
        message: str | None = None,
        ts_event: int | None = None,
        **fields: Any,
    ) -> LiveEvent:
        """Build and fan out a ``LiveEvent``."""
        if self._run_name is not None:
            fields.setdefault("run", self._run_name)
        live_event = make_live_event(
            event,
            severity=severity,
            symbol=symbol,
            message=message,
            ts_event=ts_event,
            fields=fields,
        )
        return self.emit_event(live_event)

    def log(self, event: str, **fields: Any) -> None:
        """Drop-in ``_JsonlEventLogger.log`` compatible entrypoint."""
        raw_ts = fields.pop("ts_event", None)
        ts_ns = int(raw_ts) if isinstance(raw_ts, int) and not isinstance(raw_ts, bool) else None
        raw_sym = fields.pop("symbol", None)
        sym = raw_sym if isinstance(raw_sym, str) and raw_sym.strip() else None
        raw_sev = fields.pop("severity", None)
        sev: EventSeverity | None = None
        if raw_sev is not None:
            with contextlib.suppress(ValueError):
                sev = parse_severity(raw_sev)
        raw_msg = fields.pop("message", None)
        msg = raw_msg if isinstance(raw_msg, str) else None
        self.emit(event, severity=sev, symbol=sym, message=msg, ts_event=ts_ns, **fields)

    def close(self) -> None:
        if self._sink is not None:
            with contextlib.suppress(Exception):
                self._sink.close()


# ---------------------------------------------------------------------------
# Non-Blocking Coalescing WebhookSink (JSON / Telegram / Discord)
# ---------------------------------------------------------------------------


def _detect_webhook_mode(
    url: str, mode: WebhookModeLiteral
) -> Literal["json", "telegram", "discord"]:
    if mode != "auto":
        return mode
    lower = url.lower()
    if "api.telegram.org/bot" in lower:
        return "telegram"
    if "discord.com/api/webhooks/" in lower or "discordapp.com/api/webhooks/" in lower:
        return "discord"
    return "json"


def _format_alert_text(
    event: LiveEvent,
    *,
    suppressed: int = 0,
    cooldown_secs: float = DEFAULT_WEBHOOK_COOLDOWN_SECS,
) -> str:
    ts_iso = datetime.fromtimestamp(event.ts_event / 1_000_000_000.0, tz=UTC).strftime(
        "%Y-%m-%d %H:%M:%SZ"
    )
    run_tag = f"[{event.fields['run']}] " if "run" in event.fields else ""
    sym_tag = f" {event.symbol}" if event.symbol else ""
    header = f"[{event.severity.value.upper()}] {run_tag}{event.event}{sym_tag} ({ts_iso})"
    lines = [header]
    if event.message and event.message != event.event:
        lines.append(event.message)
    if suppressed > 0:
        lines.append(f"(+{suppressed} suppressed in last {cooldown_secs:g}s)")
    return "\n".join(lines)


def _build_webhook_payload(
    mode: Literal["json", "telegram", "discord"],
    event: LiveEvent,
    *,
    suppressed: int,
    cooldown_secs: float,
    chat_id: str | None,
) -> dict[str, Any]:
    if mode == "telegram":
        return {
            "chat_id": chat_id or "",
            "text": _format_alert_text(event, suppressed=suppressed, cooldown_secs=cooldown_secs),
        }
    if mode == "discord":
        return {
            "content": _format_alert_text(
                event, suppressed=suppressed, cooldown_secs=cooldown_secs
            ),
        }
    return {
        **event.to_dict(),
        "suppressed": suppressed,
    }


type _QueueItem = tuple[LiveEvent, int] | None
type WebhookSender = Callable[[str, dict[str, Any]], None]


class WebhookSink:
    """Non-blocking background webhook alerter with per-``(event, symbol)`` cooldown coalescing.

    - ``emit()`` is O(1) ``put_nowait`` (never blocks the trading loop).
    - First alert per ``(event, symbol)`` fires immediately; subsequent bursts within
      ``cooldown_secs`` are coalesced into ``"(+N suppressed in last Xs)"``.
    - ``close()`` drains pending alerts with a bounded ``drain_timeout_secs`` (default 3s).
    """

    __slots__ = (
        "_chat_id",
        "_client",
        "_closed",
        "_cooldown_lock",
        "_cooldown_secs",
        "_cooldown_state",
        "_drain_timeout_secs",
        "_dropped_count",
        "_headers",
        "_min_rank",
        "_mode",
        "_mono_fn",
        "_queue",
        "_sender",
        "_sent_count",
        "_thread",
        "_timeout_secs",
        "_url",
    )

    def __init__(
        self,
        url: str,
        *,
        mode: WebhookModeLiteral = "auto",
        chat_id: str | None = None,
        headers: Mapping[str, str] | None = None,
        cooldown_secs: float = DEFAULT_WEBHOOK_COOLDOWN_SECS,
        min_severity: EventSeverity | EventSeverityLiteral = EventSeverity.WARNING,
        timeout_secs: float = DEFAULT_WEBHOOK_TIMEOUT_SECS,
        drain_timeout_secs: float = DEFAULT_WEBHOOK_DRAIN_SECS,
        max_queue: int = DEFAULT_WEBHOOK_MAX_QUEUE,
        sender: WebhookSender | None = None,
        _mono_fn: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("WebhookSink url must be a non-empty string.")
        if mode not in _WEBHOOK_MODES:
            raise ValueError(
                f"WebhookSink mode must be one of {sorted(_WEBHOOK_MODES)}, got {mode!r}."
            )
        if (
            isinstance(cooldown_secs, bool)
            or not math.isfinite(float(cooldown_secs))
            or cooldown_secs < 0.0
        ):
            raise ValueError(
                f"cooldown_secs must be a non-negative finite float, got {cooldown_secs!r}."
            )
        if (
            isinstance(timeout_secs, bool)
            or not math.isfinite(float(timeout_secs))
            or timeout_secs <= 0.0
        ):
            raise ValueError(f"timeout_secs must be a positive finite float, got {timeout_secs!r}.")
        if (
            isinstance(drain_timeout_secs, bool)
            or not math.isfinite(float(drain_timeout_secs))
            or drain_timeout_secs < 0.0
        ):
            raise ValueError(
                f"drain_timeout_secs must be non-negative finite float, got {drain_timeout_secs!r}."
            )
        if isinstance(max_queue, bool) or not isinstance(max_queue, int) or max_queue < 1:
            raise ValueError(f"max_queue must be an int >= 1, got {max_queue!r}.")

        self._url = url.strip()
        self._mode = _detect_webhook_mode(self._url, mode)
        if self._mode == "telegram" and (not chat_id or not str(chat_id).strip()):
            raise ValueError("Telegram webhook mode requires a non-empty chat_id.")
        self._chat_id = str(chat_id).strip() if chat_id is not None else None
        self._headers = dict(headers) if headers else {}
        self._cooldown_secs = float(cooldown_secs)
        self._min_rank = SEVERITY_RANK[parse_severity(min_severity)]
        self._timeout_secs = float(timeout_secs)
        self._drain_timeout_secs = float(drain_timeout_secs)
        self._sender = sender
        self._mono_fn = _mono_fn or time.monotonic

        self._queue: queue.Queue[_QueueItem] = queue.Queue(maxsize=max_queue)
        self._cooldown_lock = threading.Lock()
        # key=(event, symbol) -> [last_emit_mono, suppressed_count, last_suppressed_event]
        self._cooldown_state: dict[tuple[str, str | None], list[Any]] = {}
        self._closed: bool = False
        self._sent_count = 0
        self._dropped_count = 0
        self._client: Any = None

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="naughty-webhook-sink",
            daemon=True,
        )
        self._thread.start()

    @property
    def mode(self) -> Literal["json", "telegram", "discord"]:
        return self._mode

    @property
    def sent_count(self) -> int:
        return self._sent_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def closed(self) -> bool:
        return self._closed

    def emit(self, event: LiveEvent) -> None:
        """Enqueue an alert in O(1) without blocking the caller."""
        if SEVERITY_RANK[event.severity] < self._min_rank:
            return
        now = self._mono_fn()
        key = (event.event, event.symbol)
        suppressed = 0
        with self._cooldown_lock:
            if self._closed:
                return
            entry = self._cooldown_state.get(key)
            if (
                entry is not None
                and self._cooldown_secs > 0.0
                and (now - entry[0]) < self._cooldown_secs
            ):
                entry[1] += 1
                entry[2] = event
                return
            if entry is not None:
                suppressed = int(entry[1])
                entry[0] = now
                entry[1] = 0
                entry[2] = None
            else:
                self._cooldown_state[key] = [now, 0, None]
        self._enqueue(event, suppressed)

    def _enqueue(self, event: LiveEvent, suppressed: int) -> None:
        try:
            self._queue.put_nowait((event, suppressed))
        except queue.Full:
            self._dropped_count += 1

    def _send_one(self, event: LiveEvent, suppressed: int) -> None:
        payload = _build_webhook_payload(
            self._mode,
            event,
            suppressed=suppressed,
            cooldown_secs=self._cooldown_secs,
            chat_id=self._chat_id,
        )
        if self._sender is not None:
            self._sender(self._url, payload)
            self._sent_count += 1
            return
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout_secs, headers=self._headers or None)
        resp = self._client.post(self._url, json=payload)
        resp.raise_for_status()
        self._sent_count += 1

    def _worker_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    return
                event, suppressed = item
                try:
                    self._send_one(event, suppressed)
                except Exception as exc:
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    if status_code is not None:
                        logger.warning(
                            "WebhookSink delivery failed for %s: HTTP %s (%s)",
                            event.event,
                            status_code,
                            type(exc).__name__,
                        )
                    else:
                        logger.warning(
                            "WebhookSink delivery failed for %s: %s",
                            event.event,
                            type(exc).__name__,
                        )
                finally:
                    self._queue.task_done()
        finally:
            if self._client is not None:
                with contextlib.suppress(Exception):
                    self._client.close()
                self._client = None

    def close(self, *, timeout: float | None = None) -> None:
        """Flush trailing coalesced summaries and drain pending alerts within a bounded timeout."""
        trailing: list[tuple[LiveEvent, int]] = []
        with self._cooldown_lock:
            if self._closed:
                return
            self._closed = True
            for entry in self._cooldown_state.values():
                if entry[1] > 0 and entry[2] is not None:
                    trailing.append((entry[2], int(entry[1])))
                    entry[1] = 0
                    entry[2] = None
        for ev, supp in trailing:
            self._enqueue(ev, supp)
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)
        eff_timeout = self._drain_timeout_secs if timeout is None else float(timeout)
        if self._thread.is_alive():
            self._thread.join(timeout=eff_timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def TelegramSink(
    bot_token: str,
    chat_id: str,
    *,
    cooldown_secs: float = DEFAULT_WEBHOOK_COOLDOWN_SECS,
    min_severity: EventSeverity | EventSeverityLiteral = EventSeverity.WARNING,
    timeout_secs: float = DEFAULT_WEBHOOK_TIMEOUT_SECS,
    drain_timeout_secs: float = DEFAULT_WEBHOOK_DRAIN_SECS,
    sender: WebhookSender | None = None,
) -> WebhookSink:
    """Convenience constructor for a Telegram Bot API ``sendMessage`` ``WebhookSink``."""
    token = str(bot_token).strip()
    if not token:
        raise ValueError("Telegram bot_token must be non-empty.")
    return WebhookSink(
        f"https://api.telegram.org/bot{token}/sendMessage",
        mode="telegram",
        chat_id=chat_id,
        cooldown_secs=cooldown_secs,
        min_severity=min_severity,
        timeout_secs=timeout_secs,
        drain_timeout_secs=drain_timeout_secs,
        sender=sender,
    )


def DiscordSink(
    webhook_url: str,
    *,
    cooldown_secs: float = DEFAULT_WEBHOOK_COOLDOWN_SECS,
    min_severity: EventSeverity | EventSeverityLiteral = EventSeverity.WARNING,
    timeout_secs: float = DEFAULT_WEBHOOK_TIMEOUT_SECS,
    drain_timeout_secs: float = DEFAULT_WEBHOOK_DRAIN_SECS,
    sender: WebhookSender | None = None,
) -> WebhookSink:
    """Convenience constructor for a Discord webhook ``WebhookSink``."""
    return WebhookSink(
        webhook_url,
        mode="discord",
        cooldown_secs=cooldown_secs,
        min_severity=min_severity,
        timeout_secs=timeout_secs,
        drain_timeout_secs=drain_timeout_secs,
        sender=sender,
    )


def webhook_sink_from_env(
    env: Mapping[str, str] | None = None,
    *,
    cooldown_secs: float = DEFAULT_WEBHOOK_COOLDOWN_SECS,
    min_severity: EventSeverity | EventSeverityLiteral = EventSeverity.WARNING,
    sender: WebhookSender | None = None,
) -> WebhookSink | None:
    """Build a ``WebhookSink`` from standard ``NAUGHTY_*`` environment variables if set."""
    src = os.environ if env is None else env
    if tg_token := src.get("NAUGHTY_TELEGRAM_BOT_TOKEN", "").strip():
        tg_chat = src.get("NAUGHTY_TELEGRAM_CHAT_ID", "").strip()
        if not tg_chat:
            raise ValueError("NAUGHTY_TELEGRAM_BOT_TOKEN is set without NAUGHTY_TELEGRAM_CHAT_ID.")
        return TelegramSink(
            tg_token,
            tg_chat,
            cooldown_secs=cooldown_secs,
            min_severity=min_severity,
            sender=sender,
        )
    if discord_url := src.get("NAUGHTY_DISCORD_WEBHOOK_URL", "").strip():
        return DiscordSink(
            discord_url,
            cooldown_secs=cooldown_secs,
            min_severity=min_severity,
            sender=sender,
        )
    if webhook_url := src.get("NAUGHTY_WEBHOOK_URL", "").strip():
        return WebhookSink(
            webhook_url,
            mode="auto",
            cooldown_secs=cooldown_secs,
            min_severity=min_severity,
            sender=sender,
        )
    return None


__all__ = [
    "DEFAULT_WEBHOOK_COOLDOWN_SECS",
    "DEFAULT_WEBHOOK_DRAIN_SECS",
    "DEFAULT_WEBHOOK_MAX_QUEUE",
    "DEFAULT_WEBHOOK_TIMEOUT_SECS",
    "SEVERITY_RANK",
    "DiscordSink",
    "EventBus",
    "EventSeverity",
    "EventSeverityLiteral",
    "EventSinkProtocol",
    "LiveEvent",
    "TelegramSink",
    "WebhookModeLiteral",
    "WebhookSender",
    "WebhookSink",
    "infer_event_severity",
    "make_live_event",
    "parse_severity",
    "webhook_sink_from_env",
]
