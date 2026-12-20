"""Validated configuration records for a live/paper ``LiveNode`` runtime.

``LiveRuntimeConfig`` is assembled once from the public ``live()``/``paper()``
arguments. Every invalid flag combination is rejected here, before the runtime
opens a lock, a ledger, or a venue connection.
"""

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict, Unpack
lazy import math
lazy import threading
lazy from collections.abc import Callable, Mapping, Sequence
lazy from pathlib import Path

lazy from nautilus_trader.common import LogLevel
lazy from nautilus_trader.execution import FeeModel
lazy from nautilus_trader.infrastructure import PostgresCacheConfig, RedisCacheConfig
lazy from nautilus_trader.live import LiveDataEngineConfig, LiveExecutionEngineConfig

lazy from naughty.adapters.live_venue import LiveVenueAdapter
lazy from naughty.compiler import RiskLimits
lazy from naughty.expr import FfillLimitInput
lazy from naughty.live.feed import SignalFeedProtocol
lazy from naughty.live.ledger import (
    DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS,
    DEFAULT_EQUITY_RAW_RETENTION_SECS,
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
)
lazy from naughty.live.sinks import EventSinkProtocol
lazy from naughty.live.state import DEFAULT_EVENTS_BACKUP_COUNT, DEFAULT_EVENTS_MAX_BYTES
lazy from naughty.live.watchdog import (
    EquitySnapshotIntervalInput,
    StaleFeedTimeoutInput,
    require_finite_secs,
    resolve_equity_snapshot_interval_secs,
    resolve_stale_feed_timeout_secs,
)
lazy from naughty.runner.venues import Fees
lazy from naughty.strategy import (
    InstrumentsInput,
    StalePositionPolicy,
    Strategy,
)

type LiveModeLiteral = Literal["paper", "live"]
type OnDisconnectLiteral = Literal["restart", "flatten_and_halt"]
type CacheDatabaseConfig = PostgresCacheConfig | RedisCacheConfig
type BuilderFactory = Callable[[str, Any, Any], Any]

_ON_DISCONNECT_POLICIES: frozenset[str] = frozenset({"restart", "flatten_and_halt"})


class _RuntimeKwargs(TypedDict, total=False, closed=True):
    """Keyword tail accepted by ``LiveRuntimeConfig.from_kwargs``."""

    timeframe: str
    venue: str | LiveVenueAdapter | None
    instruments: InstrumentsInput | None
    symbol: str | None
    symbols: Sequence[str] | None
    capital: float
    fees: Fees | None
    fee_model: FeeModel | None
    settle_funding: bool
    ffill_limit: FfillLimitInput
    stale_position: StalePositionPolicy
    state_dir: str | Path | None
    run_name: str | None
    max_seconds: float | None
    hydrate_warmup: bool
    warmup_minutes: int
    warmup_bars: int | None
    trader_id: str
    private_key: str | None
    account_address: str | None
    vault_address: str | None
    api_key: str | None
    api_secret: str | None
    api_passphrase: str | None
    universe_refresh_secs: float | None
    timeout_connection_secs: int
    stop_event: threading.Event | None
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None
    stale_stream_recovery: bool | None
    stale_feed_timeout: StaleFeedTimeoutInput
    equity_snapshot_interval_secs: EquitySnapshotIntervalInput
    equity_raw_retention_secs: float | None
    equity_downsample_bucket_secs: float
    events_max_bytes: int | None
    events_backup_count: int
    max_retries: int | None
    reconciliation: bool | None
    reconciliation_lookback_mins: int | None
    cache_database_config: CacheDatabaseConfig | None
    data_engine_config: LiveDataEngineConfig | None
    exec_engine_config: LiveExecutionEngineConfig | None
    risk_limits: RiskLimits | None
    flatten_on_stop: bool
    on_disconnect: OnDisconnectLiteral
    event_sink: EventSinkProtocol | None
    allocated_capital: float | None
    isolate_positions: bool
    log_level: str | None
    _manifest_target: str | None
    signal_feed: SignalFeedProtocol | None


@dataclass(frozen=True, slots=True)
class LiveStrategyConfig:
    """What to run and how the strategy is compiled for this venue."""

    strategy: Strategy
    mode: LiveModeLiteral
    timeframe: str = "1m"
    venue: str | LiveVenueAdapter | None = None
    instruments: InstrumentsInput | None = None
    symbol: str | None = None
    symbols: Sequence[str] | None = None
    ffill_limit: FfillLimitInput = None
    stale_position: StalePositionPolicy = "flatten"
    risk_limits: RiskLimits | None = None
    flatten_on_stop: bool = False
    allocated_capital: float | None = None
    isolate_positions: bool = False


@dataclass(frozen=True, slots=True)
class LiveWarmupConfig:
    """Historical warmup hydration inputs."""

    hydrate_warmup: bool = False
    warmup_minutes: int = 90
    warmup_bars: int | None = None


@dataclass(frozen=True, slots=True)
class LiveExecutionConfig:
    """Capital, credentials and Nautilus engine settings for the run."""

    capital: float = 100_000.0
    fees: Fees | None = None
    fee_model: FeeModel | None = None
    settle_funding: bool = True
    trader_id: str = "NAUGHTY-001"
    private_key: str | None = None
    account_address: str | None = None
    vault_address: str | None = None
    api_key: str | None = None
    api_secret: str | None = None
    api_passphrase: str | None = None
    universe_refresh_secs: float | None = None
    timeout_connection_secs: int = 12
    max_retries: int | None = None
    reconciliation: bool | None = None
    reconciliation_lookback_mins: int | None = None
    cache_database_config: CacheDatabaseConfig | None = None
    data_engine_config: LiveDataEngineConfig | None = None
    exec_engine_config: LiveExecutionEngineConfig | None = None
    on_disconnect: OnDisconnectLiteral = "restart"


@dataclass(frozen=True, slots=True)
class LiveStateConfig:
    """Run-directory, checkpoint and event-log settings."""

    state_dir: str | Path | None = None
    run_name: str | None = None
    manifest_target: str | None = None
    max_seconds: float | None = None
    equity_snapshot_interval_secs: EquitySnapshotIntervalInput = (
        DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
    )
    equity_raw_retention_secs: float | None = float(DEFAULT_EQUITY_RAW_RETENTION_SECS)
    equity_downsample_bucket_secs: float = float(DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS)
    events_max_bytes: int | None = DEFAULT_EVENTS_MAX_BYTES
    events_backup_count: int = DEFAULT_EVENTS_BACKUP_COUNT


@dataclass(frozen=True, slots=True)
class LiveFeedConfig:
    """Market-data liveness, signal-feed and logging inputs."""

    stale_stream_recovery: bool | None = None
    stale_feed_timeout: StaleFeedTimeoutInput = "auto"
    stop_event: threading.Event | None = None
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None
    event_sink: EventSinkProtocol | None = None
    signal_feed: SignalFeedProtocol | None = None
    log_level: str | None = None


@dataclass(frozen=True, slots=True)
class LiveRuntimeConfig:
    """One validated configuration tree for the whole live/paper runtime."""

    strategy: LiveStrategyConfig
    warmup: LiveWarmupConfig = field(default_factory=LiveWarmupConfig)
    execution: LiveExecutionConfig = field(default_factory=LiveExecutionConfig)
    state: LiveStateConfig = field(default_factory=LiveStateConfig)
    feed: LiveFeedConfig = field(default_factory=LiveFeedConfig)
    builder_factory: BuilderFactory | None = field(default=None, compare=False)
    eff_log_level: LogLevel | None = field(init=False, default=None, compare=False)
    eff_equity_snapshot_interval_secs: float | None = field(init=False, default=None, compare=False)

    def __post_init__(self) -> None:
        strat = self.strategy
        exec_cfg = self.execution
        state = self.state
        feed = self.feed
        if exec_cfg.on_disconnect not in _ON_DISCONNECT_POLICIES:
            raise ValueError(
                "on_disconnect must be 'restart' or 'flatten_and_halt', "
                f"got {exec_cfg.on_disconnect!r}."
            )
        if exec_cfg.on_disconnect == "flatten_and_halt" and state.state_dir is None:
            raise ValueError(
                "on_disconnect='flatten_and_halt' requires state_dir so halted state persists "
                "across process restarts."
            )
        if feed.signal_feed is not None:
            if strat.mode != "paper":
                raise ValueError(
                    "signal_feed is only supported in paper mode; nt.live() would double-execute "
                    "orders on Hyperliquid in addition to trade-gw."
                )
            target_mode = getattr(feed.signal_feed, "target_mode", "qty")
            if target_mode != "qty":
                raise ValueError(
                    "signal_feed.target_mode must be 'qty' for paper-position publishing, "
                    f"got {target_mode!r}. Paper publishing emits base-asset contract "
                    "quantities from portfolio.net_position()."
                )
        max_seconds = state.max_seconds
        if max_seconds is not None and (
            isinstance(max_seconds, bool)
            or not math.isfinite(float(max_seconds))
            or float(max_seconds) <= 0.0
        ):
            raise ValueError(f"max_seconds must be a positive finite float, got {max_seconds!r}")
        warmup_bars = self.warmup.warmup_bars
        if warmup_bars is not None and (isinstance(warmup_bars, bool) or int(warmup_bars) <= 0):
            raise ValueError(f"warmup_bars must be a positive integer or None, got {warmup_bars!r}")
        lookback = exec_cfg.reconciliation_lookback_mins
        if lookback is not None and (isinstance(lookback, bool) or int(lookback) < 0):
            raise ValueError(
                "reconciliation_lookback_mins must be a non-negative integer or None, "
                f"got {lookback!r}"
            )
        if (
            isinstance(exec_cfg.timeout_connection_secs, bool)
            or int(exec_cfg.timeout_connection_secs) <= 0
        ):
            raise ValueError(
                "timeout_connection_secs must be a positive integer, "
                f"got {exec_cfg.timeout_connection_secs!r}"
            )
        if exec_cfg.universe_refresh_secs is not None:
            raw_refresh = exec_cfg.universe_refresh_secs
            if isinstance(raw_refresh, bool) or not math.isfinite(float(raw_refresh)):
                raise ValueError(
                    "universe_refresh_secs must be a non-negative finite float or None, "
                    f"got {raw_refresh!r}"
                )
            if float(raw_refresh) < 0.0:
                raise ValueError(f"universe_refresh_secs must be >= 0, got {raw_refresh!r}")
        object.__setattr__(
            self,
            "eff_equity_snapshot_interval_secs",
            resolve_equity_snapshot_interval_secs(state.equity_snapshot_interval_secs),
        )
        require_finite_secs(
            state.equity_raw_retention_secs,
            "equity_raw_retention_secs",
            allow_zero=True,
            allow_none=True,
        )
        require_finite_secs(state.equity_downsample_bucket_secs, "equity_downsample_bucket_secs")
        if state.events_max_bytes is not None and (
            isinstance(state.events_max_bytes, bool) or int(state.events_max_bytes) < 0
        ):
            raise ValueError(
                "events_max_bytes must be a non-negative integer or None, "
                f"got {state.events_max_bytes!r}"
            )
        if isinstance(state.events_backup_count, bool) or int(state.events_backup_count) < 0:
            raise ValueError(
                "events_backup_count must be a non-negative integer, "
                f"got {state.events_backup_count!r}"
            )
        object.__setattr__(self, "eff_log_level", _resolve_log_level(feed.log_level))
        timeout = feed.stale_feed_timeout
        if not (isinstance(timeout, str) and timeout.strip().lower() == "auto"):
            resolve_stale_feed_timeout_secs(
                timeout, timeframe=strat.timeframe, has_continuous_feed=False
            )

    @classmethod
    def from_kwargs(
        cls,
        strategy: Strategy,
        *,
        mode: LiveModeLiteral,
        **kwargs: Unpack[_RuntimeKwargs],
    ) -> LiveRuntimeConfig:
        """Assemble and validate a runtime config from the public runner keywords."""
        return cls(
            strategy=LiveStrategyConfig(
                strategy=strategy,
                mode=mode,
                timeframe=kwargs.get("timeframe", "1m"),
                venue=kwargs.get("venue"),
                instruments=kwargs.get("instruments"),
                symbol=kwargs.get("symbol"),
                symbols=kwargs.get("symbols"),
                ffill_limit=kwargs.get("ffill_limit"),
                stale_position=kwargs.get("stale_position", "flatten"),
                risk_limits=kwargs.get("risk_limits"),
                flatten_on_stop=kwargs.get("flatten_on_stop", False),
                allocated_capital=kwargs.get("allocated_capital"),
                isolate_positions=kwargs.get("isolate_positions", False),
            ),
            warmup=LiveWarmupConfig(
                hydrate_warmup=kwargs.get("hydrate_warmup", False),
                warmup_minutes=kwargs.get("warmup_minutes", 90),
                warmup_bars=kwargs.get("warmup_bars"),
            ),
            execution=LiveExecutionConfig(
                capital=kwargs.get("capital", 100_000.0),
                fees=kwargs.get("fees"),
                fee_model=kwargs.get("fee_model"),
                settle_funding=kwargs.get("settle_funding", True),
                trader_id=kwargs.get("trader_id", "NAUGHTY-001"),
                private_key=kwargs.get("private_key"),
                account_address=kwargs.get("account_address"),
                vault_address=kwargs.get("vault_address"),
                api_key=kwargs.get("api_key"),
                api_secret=kwargs.get("api_secret"),
                api_passphrase=kwargs.get("api_passphrase"),
                universe_refresh_secs=kwargs.get("universe_refresh_secs"),
                timeout_connection_secs=kwargs.get("timeout_connection_secs", 12),
                max_retries=kwargs.get("max_retries"),
                reconciliation=kwargs.get("reconciliation"),
                reconciliation_lookback_mins=kwargs.get("reconciliation_lookback_mins"),
                cache_database_config=kwargs.get("cache_database_config"),
                data_engine_config=kwargs.get("data_engine_config"),
                exec_engine_config=kwargs.get("exec_engine_config"),
                on_disconnect=kwargs.get("on_disconnect", "restart"),
            ),
            state=LiveStateConfig(
                state_dir=kwargs.get("state_dir"),
                run_name=kwargs.get("run_name"),
                manifest_target=kwargs.get("_manifest_target"),
                max_seconds=kwargs.get("max_seconds"),
                equity_snapshot_interval_secs=kwargs.get(
                    "equity_snapshot_interval_secs", DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
                ),
                equity_raw_retention_secs=kwargs.get(
                    "equity_raw_retention_secs", float(DEFAULT_EQUITY_RAW_RETENTION_SECS)
                ),
                equity_downsample_bucket_secs=kwargs.get(
                    "equity_downsample_bucket_secs",
                    float(DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS),
                ),
                events_max_bytes=kwargs.get("events_max_bytes", DEFAULT_EVENTS_MAX_BYTES),
                events_backup_count=kwargs.get("events_backup_count", DEFAULT_EVENTS_BACKUP_COUNT),
            ),
            feed=LiveFeedConfig(
                stale_stream_recovery=kwargs.get("stale_stream_recovery"),
                stale_feed_timeout=kwargs.get("stale_feed_timeout", "auto"),
                stop_event=kwargs.get("stop_event"),
                on_bar_step=kwargs.get("on_bar_step"),
                event_sink=kwargs.get("event_sink"),
                signal_feed=kwargs.get("signal_feed"),
                log_level=kwargs.get("log_level"),
            ),
        )


def _resolve_log_level(log_level: str | None) -> LogLevel | None:
    if log_level is None:
        return None
    if not isinstance(log_level, str) or not log_level.strip():
        raise ValueError(f"log_level must be a non-empty level string or None, got {log_level!r}")
    try:
        return LogLevel(log_level.strip().upper())
    except ValueError as exc:
        valid = ", ".join(str(v) for v in LogLevel.variants())
        raise ValueError(f"Invalid log_level {log_level!r}; expected one of: {valid}") from exc


__all__ = [
    "BuilderFactory",
    "CacheDatabaseConfig",
    "LiveExecutionConfig",
    "LiveFeedConfig",
    "LiveModeLiteral",
    "LiveRuntimeConfig",
    "LiveStateConfig",
    "LiveStrategyConfig",
    "LiveWarmupConfig",
    "OnDisconnectLiteral",
]
