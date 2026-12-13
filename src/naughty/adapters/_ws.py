"""Shared thread-safe chunked WebSocket client lifecycle and reconnect loop."""

import contextlib
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any, Self
lazy import asyncio
lazy import json
lazy import logging
lazy import random

lazy import websockets

from naughty.adapters.base import require_finite_float


def _format_ws_error(exc: BaseException, secret: str = "") -> str:
    if isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    msg = repr(exc)
    return msg.replace(secret, "<redacted>") if secret else msg


class _WorkerPhase(StrEnum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"


class _ChunkedWsStream(ABC):
    """Base background asyncio WebSocket client with symbol chunking, ping, and reconnect."""

    _log_label: str = "WS"
    _conn_prefix: str = "ws"
    _ping_payload: Mapping[str, Any] = frozendict()
    _logger: logging.Logger

    def __init__(
        self,
        symbols: Sequence[str],
        *,
        ws_url: str,
        max_symbols_per_ws: int,
        subscribe_delay_secs: float,
        ping_interval_secs: float,
        reconnect_initial_secs: float,
        reconnect_max_secs: float,
        on_status: Callable[[str, dict[str, Any]], None] | None,
        ws_connect: Callable[..., Any] | None,
    ) -> None:
        if isinstance(max_symbols_per_ws, bool) or int(max_symbols_per_ws) < 1:
            raise ValueError(
                f"max_symbols_per_ws must be a positive integer, got {max_symbols_per_ws!r}"
            )
        reconn_init = require_finite_float(
            reconnect_initial_secs, "reconnect_initial_secs", strict=True
        )
        reconn_max = require_finite_float(
            reconnect_max_secs, "reconnect_max_secs", min_value=reconn_init
        )

        deduped = tuple(dict.fromkeys(s for raw in symbols if (s := str(raw).strip())))
        self.symbols: tuple[str, ...] = deduped
        self.max_symbols_per_ws: int = int(max_symbols_per_ws)
        self.chunks: tuple[tuple[str, ...], ...] = tuple(
            deduped[i : i + self.max_symbols_per_ws]
            for i in range(0, len(deduped), self.max_symbols_per_ws)
        )
        self._ws_url: str = ws_url
        self._ws_connect = ws_connect
        self._subscribe_delay_secs: float = max(0.0, float(subscribe_delay_secs))
        self._ping_interval_secs: float = max(1.0, float(ping_interval_secs))
        self._reconnect_initial_secs: float = reconn_init
        self._reconnect_max_secs: float = reconn_max
        self._on_status = on_status

        self._lifecycle_lock = threading.Lock()
        self._phase = _WorkerPhase.STOPPED
        self._thread: threading.Thread | None = None
        self._main_task: asyncio.Task[None] | None = None
        self._reconnect_count: int = 0

    @property
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return self._phase is not _WorkerPhase.STOPPED

    def _is_stopping(self) -> bool:
        with self._lifecycle_lock:
            return self._phase is _WorkerPhase.STOPPING

    def start(self) -> None:
        """Start the background WebSocket worker thread streaming all configured chunks."""
        with self._lifecycle_lock:
            if not self.chunks or self._phase is not _WorkerPhase.STOPPED:
                return
            thread = threading.Thread(target=self._run_loop, name=self._thread_name(), daemon=True)
            self._phase = _WorkerPhase.STARTING
            try:
                thread.start()
            except BaseException:
                self._phase = _WorkerPhase.STOPPED
                raise
            self._thread = thread

    def stop(self, *, timeout: float = 2.0) -> None:
        """Signal the background stream to stop and join its worker thread."""
        with self._lifecycle_lock:
            if self._phase is _WorkerPhase.STOPPED:
                return
            thread = self._thread
            assert thread is not None
            if self._phase is _WorkerPhase.RUNNING:
                task = self._main_task
                assert task is not None
                with contextlib.suppress(RuntimeError):
                    task.get_loop().call_soon_threadsafe(task.cancel)
            self._phase = _WorkerPhase.STOPPING

        # Callbacks can stop their own worker. Only the worker publishes STOPPED.
        if thread is threading.current_thread():
            return
        thread.join(timeout=timeout)
        if thread.is_alive():
            self._logger.warning(
                "%s worker thread %r did not exit within %.2fs",
                type(self).__name__,
                thread.name,
                timeout,
            )

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    @abstractmethod
    def _thread_name(self) -> str: ...

    @abstractmethod
    def _subscribe_payload(self, symbol: str) -> dict[str, Any]: ...

    @abstractmethod
    def _handle_message(self, conn_name: str, msg: Mapping[str, Any]) -> None: ...

    def _prepare_session(self) -> tuple[dict[str, Any], str]:
        return {}, ""

    def _on_subscribed(self, conn_name: str, group: tuple[str, ...]) -> None:
        del conn_name, group

    def _extra_tasks(self, stream_tg: asyncio.TaskGroup) -> None:
        del stream_tg

    def _run_loop(self) -> None:
        try:
            with contextlib.suppress(asyncio.CancelledError):
                asyncio.run(self._run_main())
        finally:
            with self._lifecycle_lock:
                self._main_task = None
                self._thread = None
                self._phase = _WorkerPhase.STOPPED

    async def _run_main(self) -> None:
        with self._lifecycle_lock:
            if self._phase is _WorkerPhase.STOPPING:
                return
            if self._phase is not _WorkerPhase.STARTING:
                raise RuntimeError("WebSocket worker must be started before streaming")
            self._main_task = asyncio.current_task()
            self._phase = _WorkerPhase.RUNNING
        await self._stream_all()

    async def _stream_all(self) -> None:
        connect_fn = self._ws_connect if self._ws_connect is not None else websockets.connect
        connect_kwargs, secret = self._prepare_session()
        ping_msg = json.dumps(self._ping_payload)
        log = self._logger

        async def _one_conn(group: tuple[str, ...], conn_name: str) -> None:
            backoff = self._reconnect_initial_secs
            while not self._is_stopping():
                try:
                    async with connect_fn(
                        self._ws_url,
                        ping_interval=20,
                        ping_timeout=20,
                        **connect_kwargs,
                    ) as ws:
                        for sym in group:
                            if self._is_stopping():
                                return
                            await ws.send(json.dumps(self._subscribe_payload(sym)))
                            if self._subscribe_delay_secs > 0.0:
                                await asyncio.sleep(self._subscribe_delay_secs)

                        backoff = self._reconnect_initial_secs
                        self._on_subscribed(conn_name, group)

                        async def _ping(conn: Any) -> None:
                            while not self._is_stopping():
                                await asyncio.sleep(self._ping_interval_secs)
                                if self._is_stopping():
                                    return
                                await conn.send(ping_msg)

                        async with asyncio.TaskGroup() as conn_tg:
                            conn_tg.create_task(_ping(ws))
                            while not self._is_stopping():
                                try:
                                    async with asyncio.timeout(0.5):
                                        raw_msg = await ws.recv()
                                except TimeoutError:
                                    continue
                                try:
                                    msg = json.loads(raw_msg)
                                except TypeError, ValueError:
                                    continue
                                if isinstance(msg, Mapping):
                                    self._handle_message(conn_name, msg)
                            conn_tg.cancel()
                except asyncio.CancelledError:
                    if self._is_stopping():
                        return
                    raise
                except Exception as exc:
                    self._reconnect_count += 1
                    err_text = _format_ws_error(exc, secret)
                    log.warning("%s %s disconnected: %s", self._log_label, conn_name, err_text)
                    if self._on_status is not None:
                        self._on_status(conn_name, {"type": "disconnected", "error": err_text})

                if not self._is_stopping():
                    jitter = random.uniform(0.0, min(backoff * 0.25, 0.5))
                    await asyncio.sleep(backoff + jitter)
                    backoff = min(backoff * 2.0, self._reconnect_max_secs)

        async with asyncio.TaskGroup() as stream_tg:
            self._extra_tasks(stream_tg)
            for idx, group in enumerate(self.chunks):
                stream_tg.create_task(_one_conn(group, f"{self._conn_prefix}-{idx}"))
