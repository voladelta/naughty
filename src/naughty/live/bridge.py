"""Capability-driven live subscription planning and Nautilus auxiliary bridge DataActor."""

import logging
import math
import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal
lazy import contextlib
lazy import threading
lazy from collections import deque
lazy from collections.abc import Callable, Mapping, Sequence
lazy from dataclasses import asdict, replace
lazy from datetime import datetime
lazy from pathlib import Path

from nautilus_trader.adapters.hyperliquid import HyperliquidAllDexsAssetCtxs
from nautilus_trader.common import DataActor
from nautilus_trader.model import DataType
lazy from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID_CLIENT_ID,
    HyperliquidOpenInterest,
)
lazy from nautilus_trader.common import DataActorConfig
lazy from nautilus_trader.model import (
    AggressorSide,
    Bar,
    BarType,
    CustomData,
    InstrumentId,
    Price,
    Quantity,
)
lazy from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

lazy from naughty.adapters.hyperliquid import (
    canonical_hl_coin,
    parse_all_dex_asset_ctx_entry,
)
lazy from naughty.adapters.hyperliquid_ws import (
    HyperliquidLiveTradeBarStream,
    SynthesizedBar,
    is_sub_minute_timeframe,
)
lazy from naughty.adapters.live_venue import (
    LiveVenueAdapter,
    discover_venue_live_universe,
)
lazy from naughty.adapters.oxarchive import (
    OxArchive,
    OxArchiveLiveLiquidationStream,
)
lazy from naughty.adapters.tradfi import ParquetTradFi, YahooTradFi
lazy from naughty.compiler._primitives import _ceil_grid_ts_ns, normalize_bar_close_ts_ns
lazy from naughty.compiler.protocol import LiveStrategyProtocol
lazy from naughty.expr import parse_timeframe_ns
lazy from naughty.funding import _HOUR_NS, FundingLedgerFSM, floor_hour_ns
lazy from naughty.live.ledger import (
    DEFAULT_EQUITY_COMPACTION_INTERVAL_SECS,
    DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS,
    DEFAULT_EQUITY_RAW_RETENTION_SECS,
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
    LiveLedger,
)
lazy from naughty.live.run_dir import ControlKind, RunDirectory
lazy from naughty.live.sinks import EventBus
lazy from naughty.live.state import (
    _JsonlEventLogger,
    save_strategy_state,
)
lazy from naughty.live.watchdog import LivenessMonitor, SystemdNotifier, require_finite_secs
lazy from naughty.streams import AUX_STREAM_DATA_TYPE, AuxStreamUpdate, LiveAuxPollerProtocol

logger = logging.getLogger(__name__)

_QUOTE_STREAMS: Final[frozenset[str]] = frozenset({"spread", "bid_sz", "ask_sz", "l1_depth_usd"})
_TRADE_STREAMS: Final[frozenset[str]] = frozenset({"buy_vol", "sell_vol", "quote_vol"})
_ASSET_CTX_POLL_STREAMS: Final[frozenset[str]] = frozenset({"oi", "premium"})
_MARK_PRICE_STREAMS: Final[frozenset[str]] = frozenset({"mark_px", "premium"})
_INDEX_PRICE_STREAMS: Final[frozenset[str]] = frozenset({"oracle_px", "premium"})
_LIQUIDATION_STREAMS: Final[frozenset[str]] = frozenset({"liq_buy_usd", "liq_sell_usd"})
_MAX_REF_BAR_QUEUE: Final[int] = 4_096
_FLOW_BUCKET_CAP: Final[int] = 4
_LOG_SAMPLE_INITIAL: Final[int] = 3
_LOG_SAMPLE_EVERY: Final[int] = 50
_HL_POLL_TIMEOUT_SECS: Final[float] = 4.0
_POLL_JOIN_TIMEOUT_SECS: Final[float] = 4.5
_SECRET_ATTR_NAMES: Final[tuple[str, ...]] = (
    "_api_key",
    "api_key",
    "_token",
    "token",
    "_secret",
    "secret",
    "_private_key",
    "private_key",
)
_CREDENTIAL_LABEL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(\b(?:bearer\s+|(?:x-api-key|api[_-]?key|authorization|token|secret|private[_-]?key)\s*[=:]\s*(?:bearer\s+)?))([^\s,&'\";]+)"
)
_CREDENTIAL_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:oxa_[A-Za-z0-9_-]{8,}|0x[0-9a-fA-F]{64})\b"
)


def _redact_poll_error(exc: BaseException, poller: Any) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    for attr in _SECRET_ATTR_NAMES:
        raw = getattr(poller, attr, None)
        if isinstance(raw, str) and raw:
            msg = msg.replace(raw, "<redacted>")
    msg = _CREDENTIAL_LABEL_RE.sub(r"\1<redacted>", msg)
    return _CREDENTIAL_TOKEN_RE.sub("<redacted>", msg)


@dataclass(frozen=True, slots=True)
class _ActiveAuxPoller:
    """Bound custom live-aux poller with its active stream subset and poll interval."""

    poller: LiveAuxPollerProtocol
    streams: frozenset[str]
    interval_secs: float
    source_name: str


def _bind_custom_aux_pollers(
    pollers: Sequence[LiveAuxPollerProtocol],
    required_streams: frozenset[str] | None,
) -> tuple[_ActiveAuxPoller, ...]:
    bound: list[_ActiveAuxPoller] = []
    for poller in pollers:
        poller_streams = frozenset(poller.live_poll_streams())
        active = poller_streams if required_streams is None else (required_streams & poller_streams)
        if not active:
            continue
        source_name = str(getattr(poller, "name", None) or type(poller).__name__)
        raw_interval = poller.live_poll_interval_secs(active)
        if (
            isinstance(raw_interval, bool)
            or not math.isfinite(interval_secs := float(raw_interval))
            or interval_secs <= 0.0
        ):
            raise ValueError(
                f"live_poll_interval_secs() for {source_name!r} must be a positive finite float, "
                f"got {raw_interval!r}"
            )
        bound.append(
            _ActiveAuxPoller(
                poller=poller,
                streams=active,
                interval_secs=interval_secs,
                source_name=source_name,
            )
        )
    return tuple(bound)


_ALL_DEXS_ASSET_CTXS_DATA_TYPE: Final[DataType] = DataType(HyperliquidAllDexsAssetCtxs.__name__)


@dataclass(frozen=True, slots=True)
class LiveSubscriptionPlan:
    """Explicit capability-driven subscription mask for ``_LiveAuxBridgeActor``."""

    quotes: bool = False
    trades: bool = False
    mark_prices: bool = False
    index_prices: bool = False
    funding_rates: bool = True
    asset_ctxs_ws: bool = False
    poll_asset_ctxs: bool = False
    poll_tradfi: bool = False
    liquidations: bool = False
    poll_custom_aux: bool = False
    synthesize_sub_minute_bars: bool = False

    @property
    def needs_poller_thread(self) -> bool:
        return self.poll_asset_ctxs or self.poll_tradfi or self.poll_custom_aux


def venue_supports_live_mark_prices(venue: Any) -> bool:
    """Return ``True`` when ``venue`` can stream perpetual mark prices (excludes spot venues)."""
    if venue is None:
        return False
    market = str(getattr(venue, "market", "")).strip().lower()
    if market == "spot":
        return False
    if market in ("usdm", "coinm"):
        return True
    caps_fn = getattr(venue, "capabilities", None)
    if callable(caps_fn):
        try:
            return "mark_px" in caps_fn().provides_streams
        except Exception:
            return False
    return False


def build_live_subscription_plan(
    required_streams: frozenset[str],
    *,
    min_resolution: str = "bar",
    settle_funding: bool = True,
    has_tradfi_adapters: bool = False,
    has_oxarchive_adapter: bool = False,
    custom_aux_poll_streams: frozenset[str] = frozenset(),
    timeframe: str | None = None,
    has_htf_bars: bool = False,
    supports_asset_ctxs: bool = True,
    supports_sub_minute_synthesis: bool = True,
    live_mtm: bool = False,
) -> LiveSubscriptionPlan:
    """Derive the minimal set of live subscriptions from static strategy capabilities."""
    is_tick = str(min_resolution).strip().lower() == "tick"
    synth_sub_min = bool(
        supports_sub_minute_synthesis
        and timeframe is not None
        and is_sub_minute_timeframe(timeframe)
    )
    needs_trade_flow = bool(required_streams & _TRADE_STREAMS)
    # Sub-minute trade-bar synthesis already computes coin-unit buy_vol/sell_vol and exact USD
    # quote_vol for the base timeframe, so avoid opening a duplicate native trades WS unless tick
    # resolution or HTF bars require native trade-flow aggregation.
    subscribe_trades = is_tick or (needs_trade_flow and (not synth_sub_min or has_htf_bars))
    return LiveSubscriptionPlan(
        quotes=is_tick or bool(required_streams & _QUOTE_STREAMS),
        trades=subscribe_trades,
        mark_prices=bool(required_streams & _MARK_PRICE_STREAMS)
        or bool(settle_funding)
        or bool(live_mtm),
        index_prices=bool(required_streams & _INDEX_PRICE_STREAMS),
        funding_rates=bool(settle_funding) or ("funding" in required_streams),
        asset_ctxs_ws=bool(supports_asset_ctxs and (required_streams & _ASSET_CTX_POLL_STREAMS)),
        poll_asset_ctxs=False,
        poll_tradfi=bool(has_tradfi_adapters),
        liquidations=bool(required_streams & _LIQUIDATION_STREAMS) and bool(has_oxarchive_adapter),
        poll_custom_aux=bool(required_streams & custom_aux_poll_streams),
        synthesize_sub_minute_bars=synth_sub_min,
    )


class _PollPayloadKind(StrEnum):
    """Discriminant for background poller queue items delivered to the Nautilus event loop."""

    AUX = "aux"
    REF_BAR = "ref_bar"
    UNIVERSE_ADD = "universe_add"


@dataclass(frozen=True, slots=True)
class _PollQueueItem:
    """Typed queue message bridging background REST pollers to ``_LiveAuxBridgeActor``."""

    kind: _PollPayloadKind
    symbol: str
    ts_event: int
    aux_values: dict[str, float] = field(default_factory=dict)
    open: float = math.nan
    high: float = math.nan
    low: float = math.nan
    close: float = math.nan
    volume: float = 0.0
    timeframe: str | None = None
    new_symbols: tuple[str, ...] = ()


class _CoalescingPollBuffer:
    """Thread-safe bounded poll buffer coalescing latest ``AUX`` updates per symbol."""

    __slots__ = ("_aux_by_symbol", "_lock", "_ref_bars", "_universe_adds")

    def __init__(self, *, max_ref_bars: int = _MAX_REF_BAR_QUEUE) -> None:
        self._lock = threading.Lock()
        self._aux_by_symbol: dict[str, _PollQueueItem] = {}
        self._ref_bars: deque[_PollQueueItem] = deque(maxlen=max_ref_bars)
        self._universe_adds: list[_PollQueueItem] = []

    def put(self, item: _PollQueueItem) -> None:
        with self._lock:
            if item.kind is _PollPayloadKind.AUX:
                prev = self._aux_by_symbol.get(item.symbol)
                self._aux_by_symbol[item.symbol] = (
                    item
                    if prev is None
                    else _PollQueueItem(
                        kind=_PollPayloadKind.AUX,
                        symbol=item.symbol,
                        ts_event=max(prev.ts_event, item.ts_event),
                        aux_values={**prev.aux_values, **item.aux_values},
                    )
                )
            elif item.kind is _PollPayloadKind.UNIVERSE_ADD:
                self._universe_adds.append(item)
            else:
                self._ref_bars.append(item)

    def has_pending(self) -> bool:
        return len(self) > 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._universe_adds) + len(self._aux_by_symbol) + len(self._ref_bars)

    def drain(self) -> list[_PollQueueItem]:
        with self._lock:
            items = [*self._universe_adds, *self._aux_by_symbol.values(), *self._ref_bars]
            self._universe_adds.clear()
            self._aux_by_symbol.clear()
            self._ref_bars.clear()
            return items


_DEFAULT_FULL_SUB_PLAN: Final[LiveSubscriptionPlan] = LiveSubscriptionPlan(
    quotes=True,
    trades=True,
    mark_prices=True,
    index_prices=True,
    funding_rates=True,
    asset_ctxs_ws=True,
)


@dataclass(frozen=True, slots=True)
class _EquityRetention:
    snapshot_interval_ns: int = round(DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS * 1_000_000_000)
    raw_retention_ns: int | None = DEFAULT_EQUITY_RAW_RETENTION_SECS * 1_000_000_000
    downsample_bucket_ns: int = DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS * 1_000_000_000
    compaction_interval_ns: int = round(DEFAULT_EQUITY_COMPACTION_INTERVAL_SECS * 1_000_000_000)


class _CapitalFlowPhase(StrEnum):
    UNSEEDED = "unseeded"
    TRACKING = "tracking"


class _CapitalFlowTracker:
    """Explicit ``UNSEEDED`` -> ``TRACKING`` detector for external live balance transfers."""

    __slots__ = ("_cash", "_funding", "_phase", "_realized")

    def __init__(self) -> None:
        self._phase: _CapitalFlowPhase = _CapitalFlowPhase.UNSEEDED
        self._cash: float = 0.0
        self._realized: float = 0.0
        self._funding: float = 0.0

    def reset(self) -> None:
        self._phase = _CapitalFlowPhase.UNSEEDED
        self._cash = 0.0
        self._realized = 0.0
        self._funding = 0.0

    def observe(
        self, *, cash: float, realized_pnl: float, funding_pnl: float
    ) -> tuple[float, float] | None:
        """Return ``(inferred_flow, prev_cash)`` when an external deposit/withdrawal occurred."""
        match self._phase:
            case _CapitalFlowPhase.UNSEEDED:
                self._cash = cash
                self._realized = realized_pnl
                self._funding = funding_pnl
                self._phase = _CapitalFlowPhase.TRACKING
                return None
            case _CapitalFlowPhase.TRACKING:
                prev_cash = self._cash
                delta_cash = cash - prev_cash
                tol = max(1.0, 1e-4 * max(abs(prev_cash), abs(cash)))
                if abs(delta_cash) <= tol:
                    # Exchange cash balance has not moved; do not infer a capital flow from
                    # funding/realized-PnL attribution arriving ahead of the venue balance update.
                    return None
                expected_delta = (realized_pnl - self._realized) + (funding_pnl - self._funding)
                inferred_flow = delta_cash - expected_delta
                self._cash = cash
                self._realized = realized_pnl
                self._funding = funding_pnl
                return (inferred_flow, prev_cash) if abs(inferred_flow) > tol else None


def _halt_wins(halt: dict[str, Any], resume: dict[str, Any]) -> bool:
    """A resume can override a halt only when it is demonstrably newer."""
    try:
        halt_at = datetime.fromisoformat(halt["requested_at_utc"])
        resume_at = datetime.fromisoformat(resume["requested_at_utc"])
    except KeyError, TypeError, ValueError:
        return True
    return halt_at.tzinfo is None or resume_at.tzinfo is None or halt_at >= resume_at


@dataclass(frozen=True, slots=True)
class BridgeMarketConfig:
    """Venue, data sources and subscription inputs owned by the bridge."""

    live_venue: LiveVenueAdapter | None = None
    tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...] = ()
    ox_adapter: OxArchive | None = None
    custom_aux_pollers: tuple[LiveAuxPollerProtocol, ...] = ()
    required_streams: frozenset[str] | None = None
    subscription_plan: LiveSubscriptionPlan | None = None
    sub_minute_bar_types: Mapping[str, BarType] | None = None
    trade_bar_stream_factory: Callable[..., Any] | None = None


@dataclass(frozen=True, slots=True)
class BridgeSessionConfig:
    """Identity of the live session the bridge reports under."""

    mode: str = "paper"
    strategy_name: str = ""
    trader_id: str = ""
    timeframe: str = "1m"
    traded_symbols: tuple[str, ...] = ()
    reference_symbols: tuple[str, ...] = ()
    on_disconnect: Literal["restart", "flatten_and_halt"] = "restart"


@dataclass(frozen=True, slots=True)
class BridgeStateConfig:
    """Persistence inputs the bridge restores from and checkpoints to."""

    funding_ledger: FundingLedgerFSM | None = None
    ledger: LiveLedger | None = None
    expected_paper_cash: float | None = None
    strategy_state_path: Path | None = None
    state_root: Path | None = None
    bars_timestamp_on_close: bool | None = None


@dataclass(frozen=True, slots=True)
class BridgeRuntimeConfig:
    """Timing, liveness and universe-refresh knobs for a running bridge."""

    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None
    max_seconds: float | None = None
    stop_callback: Callable[[], None] | None = None
    equity_snapshot_interval_secs: float | None = DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
    equity_raw_retention_secs: float | None = float(DEFAULT_EQUITY_RAW_RETENTION_SECS)
    equity_downsample_bucket_secs: float = float(DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS)
    equity_compaction_interval_secs: float = DEFAULT_EQUITY_COMPACTION_INTERVAL_SECS
    stale_feed_timeout_secs: float | None = None
    systemd_notifier: SystemdNotifier | None = None
    universe_refresh_secs: float | None = None
    universe_exclude: frozenset[str] = frozenset()
    account_address: str | None = None
    vault_address: str | None = None


@dataclass(frozen=True, slots=True)
class LiveBridgeConfig:
    """Single validated configuration object accepted by ``_LiveAuxBridgeActor.configure``."""

    compiled_strategy: LiveStrategyProtocol | None
    event_logger: _JsonlEventLogger | EventBus | None
    symbol_by_inst_id: Mapping[InstrumentId, str] = field(default_factory=dict)
    market: BridgeMarketConfig = field(default_factory=BridgeMarketConfig)
    session: BridgeSessionConfig = field(default_factory=BridgeSessionConfig)
    state: BridgeStateConfig = field(default_factory=BridgeStateConfig)
    runtime: BridgeRuntimeConfig = field(default_factory=BridgeRuntimeConfig)

    def __post_init__(self) -> None:
        if self.session.on_disconnect not in ("restart", "flatten_and_halt"):
            raise ValueError(
                "on_disconnect must be 'restart' or 'flatten_and_halt', "
                f"got {self.session.on_disconnect!r}"
            )
        rt = self.runtime
        require_finite_secs(
            rt.equity_snapshot_interval_secs,
            "equity_snapshot_interval_secs",
            allow_zero=True,
            allow_none=True,
        )
        require_finite_secs(
            rt.equity_raw_retention_secs,
            "equity_raw_retention_secs",
            allow_zero=True,
            allow_none=True,
        )
        require_finite_secs(rt.equity_downsample_bucket_secs, "equity_downsample_bucket_secs")
        require_finite_secs(rt.equity_compaction_interval_secs, "equity_compaction_interval_secs")
        if rt.universe_refresh_secs is not None:
            require_finite_secs(rt.universe_refresh_secs, "universe_refresh_secs", allow_zero=False)
        require_finite_secs(rt.max_seconds, "max_seconds", allow_none=True)


class _ActorBridgeRuntime:
    """Default Nautilus actor boundary: forwards to the owning ``DataActor``."""

    __slots__ = ("_actor",)

    def __init__(self, actor: DataActor) -> None:
        self._actor = actor

    def __getattr__(self, name: str) -> Any:
        return getattr(self._actor, name)


class _BridgeState(StrEnum):
    UNCONFIGURED = "unconfigured"
    CONFIGURED = "configured"
    STARTING = "starting"
    RUNNING = "running"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class _Stopping:
    reason: str


class _LiveAuxBridgeActor(DataActor):
    """Lightweight Nautilus v2 ``DataActor`` bridging live HL/TradFi aux feeds into NaughtyStrategy.

    Runs on the exact same single-threaded Nautilus event loop as the compiled
    ``NaughtyStrategy`` so all ``AuxStreamUpdate`` publishing, funding ledger, and periodic
    state checkpoint operations are 100% thread-safe.
    """

    def __init__(
        self,
        config: DataActorConfig | NautilusStrategyConfig | None = None,
    ) -> None:
        super().__init__(config if config is not None else DataActorConfig())
        self._runtime: Any = _ActorBridgeRuntime(self)
        self._compiled: Any = None
        self._compiled_live: LiveStrategyProtocol | None = None
        self._set_aux_fn: Callable[..., Any] | None = None
        self._update_ref_bar_fn: Callable[..., Any] | None = None
        self._symbol_by_inst_id: dict[InstrumentId, str] = {}
        self._symbol_by_inst_id_str: dict[str, str] = {}
        self._live_venue: LiveVenueAdapter | None = None
        self._universe_refresh_secs: float | None = None
        self._universe_exclude: frozenset[str] = frozenset()
        self._account_address: str | None = None
        self._vault_address: str | None = None
        self._ox: OxArchive | None = None
        self._tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...] = ()
        self._custom_aux_pollers: tuple[_ActiveAuxPoller, ...] = ()
        self._logger: _JsonlEventLogger | EventBus = _JsonlEventLogger(None)
        self._strategy_state_path: Path | None = None
        self._mode: str = "paper"
        self._strategy_name: str = ""
        self._trader_id: str = ""
        self._timeframe: str = "1m"
        self._tf_ns: int = parse_timeframe_ns(self._timeframe)
        self._traded_symbols: tuple[str, ...] = ()
        self._reference_symbols: tuple[str, ...] = ()
        self._coin_to_symbol: dict[str, str] = {}
        self._subscribe_bar_types: tuple[Any, ...] = ()
        self._bar_type_to_tf: dict[Any, str] = {}
        self._htf_tf_specs: tuple[tuple[str, int], ...] = ()
        self._htf_tf_ns_map: dict[str, int] = {}
        self._started_ts_ns: int = 0
        self._sym_started_ts_ns: dict[str, int] = {}
        self._notional_spec_cache: dict[Any, tuple[bool, float]] = {}
        self._bars_timestamp_on_close: bool | None = None
        self._sub_plan: LiveSubscriptionPlan = _DEFAULT_FULL_SUB_PLAN
        self._funding_ledger: FundingLedgerFSM | None = None
        self._ledger: LiveLedger | None = None
        self._expected_paper_cash: float | None = None
        self._last_mark_sync_mono: float = 0.0
        self._latest_marks: dict[str, float] = {}
        self._latest_mark_ts: dict[str, int] = {}
        self._dirty_marks: dict[str, float] = {}
        self._last_price_ts: dict[str, int] = {}
        self._max_mtm_ts_ns: int = -1
        self._last_bar_mtm_flushed_ts_ns: int = -1
        self._capital_flow = _CapitalFlowTracker()
        self._equity_retention = _EquityRetention()
        self._last_equity_snapshot_ts_ns: int | None = None
        self._last_compaction_ts_ns: int | None = None
        self._liveness = LivenessMonitor()
        self._liveness_timer_name: str | None = None
        self.equity_snapshots_compacted: int = 0
        self._on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None
        self._max_seconds: float | None = None
        self._stop_callback: Callable[[], None] | None = None
        self._max_seconds_alert_name: str | None = None
        self._last_cutoff_ts_ns: int = -1
        self._last_bar_ts_seen: int = -1
        self._last_checkpoint_ts_ns: int = -1
        self._last_bar_step_emitted_ts: int = -1
        self._bar_step_seen_syms: set[str] = set()
        self._aux_poll_events: int = 0
        self._bridge_state: _BridgeState | _Stopping = _BridgeState.UNCONFIGURED

        self.quotes_received: int = 0
        self.trades_received: int = 0
        self.bars_received: int = 0
        self.mark_updates: int = 0
        self.index_updates: int = 0
        self.funding_updates: int = 0
        self.aux_updates: int = 0
        self.liquidations_received: int = 0
        self.checkpoints_written: int = 0

        self.last_prices: dict[str, float] = {}
        self.last_aux: dict[str, dict[str, float]] = {}
        self._flow_buckets: dict[str, dict[int, tuple[float, float, float]]] = {}
        self._htf_flow_buckets: dict[tuple[str, str], dict[int, tuple[float, float, float]]] = {}
        self._liq_buckets: dict[str, dict[int, tuple[float, float, float]]] = {}
        self._htf_liq_buckets: dict[tuple[str, str], dict[int, tuple[float, float, float]]] = {}
        self._liq_stream: OxArchiveLiveLiquidationStream | None = None
        self._sub_minute_bar_types: dict[str, BarType] = {}
        self._sub_minute_bar_type_set: frozenset[BarType] = frozenset()
        self._trade_bar_stream: HyperliquidLiveTradeBarStream | None = None
        self._trade_bar_timer_name: str | None = None
        self._control_timer_name: str | None = None
        self._state_root: Path | None = None
        self._on_disconnect: Literal["restart", "flatten_and_halt"] = "restart"
        self._trade_bar_stream_factory: Callable[..., Any] | None = None

        self._poll_queue: _CoalescingPollBuffer = _CoalescingPollBuffer()
        self._stop_event = threading.Event()
        self._poller_thread: threading.Thread | None = None

    @property
    def subscription_plan(self) -> LiveSubscriptionPlan:
        return self._sub_plan

    @property
    def custom_aux_pollers(self) -> tuple[_ActiveAuxPoller, ...]:
        return self._custom_aux_pollers

    @property
    def stale_feed_timeout_secs(self) -> float | None:
        return self._liveness.timeout_secs

    @classmethod
    def with_runtime(cls, runtime: Any, config: Any = None) -> _LiveAuxBridgeActor:
        """Build an actor whose Nautilus boundary is delegated to ``runtime``.

        Used by tests to drive cache, clock and subscriptions with a fake instead of
        subclassing the actor.
        """
        actor = cls(config)
        actor._runtime = runtime
        return actor

    def configure(self, config: LiveBridgeConfig) -> None:
        market = config.market
        session = config.session
        state = config.state
        runtime = config.runtime
        compiled_strategy = config.compiled_strategy
        symbol_by_inst_id = config.symbol_by_inst_id
        event_logger = config.event_logger or _JsonlEventLogger(None)
        live_venue = market.live_venue
        tradfi_adapters = market.tradfi_adapters
        ox_adapter = market.ox_adapter
        custom_aux_pollers = market.custom_aux_pollers
        required_streams = market.required_streams
        subscription_plan = market.subscription_plan
        sub_minute_bar_types = market.sub_minute_bar_types
        trade_bar_stream_factory = market.trade_bar_stream_factory
        mode = session.mode
        strategy_name = session.strategy_name
        trader_id = session.trader_id
        timeframe = session.timeframe
        traded_symbols = session.traded_symbols
        reference_symbols = session.reference_symbols
        on_disconnect = session.on_disconnect
        funding_ledger = state.funding_ledger
        ledger = state.ledger
        expected_paper_cash = state.expected_paper_cash
        strategy_state_path = state.strategy_state_path
        state_root = state.state_root
        bars_timestamp_on_close = state.bars_timestamp_on_close
        on_bar_step = runtime.on_bar_step
        max_seconds = runtime.max_seconds
        stop_callback = runtime.stop_callback
        equity_snapshot_interval_secs = runtime.equity_snapshot_interval_secs
        equity_raw_retention_secs = runtime.equity_raw_retention_secs
        equity_downsample_bucket_secs = runtime.equity_downsample_bucket_secs
        equity_compaction_interval_secs = runtime.equity_compaction_interval_secs
        stale_feed_timeout_secs = runtime.stale_feed_timeout_secs
        systemd_notifier = runtime.systemd_notifier
        universe_refresh_secs = runtime.universe_refresh_secs
        universe_exclude = runtime.universe_exclude
        account_address = runtime.account_address
        vault_address = runtime.vault_address
        if self._bridge_state not in (
            _BridgeState.UNCONFIGURED,
            _BridgeState.CONFIGURED,
            _BridgeState.STOPPED,
        ):
            raise RuntimeError(f"Cannot configure bridge while {self._bridge_state}.")
        if self._poller_thread is not None and self._poller_thread.is_alive():
            raise RuntimeError("Cannot configure bridge while previous poller is still running.")
        # A failed configuration must never be startable with partially replaced inputs.
        self._bridge_state = _BridgeState.UNCONFIGURED
        self._poller_thread = None
        self._liq_stream = None
        self._compiled = compiled_strategy
        self._compiled_live = (
            compiled_strategy if isinstance(compiled_strategy, LiveStrategyProtocol) else None
        )
        self._set_aux_fn = (
            self._compiled_live.naughty_set_aux if self._compiled_live is not None else None
        )
        self._update_ref_bar_fn = (
            self._compiled_live.naughty_update_reference_bar
            if self._compiled_live is not None
            else None
        )
        self._symbol_by_inst_id = dict(symbol_by_inst_id)
        self._symbol_by_inst_id_str = {str(k): v for k, v in symbol_by_inst_id.items()}
        self._live_venue = live_venue
        raw_venue_ts_close = (
            getattr(self._live_venue, "bars_timestamp_on_close", None)
            if self._live_venue is not None
            else None
        )
        self._bars_timestamp_on_close = (
            bars_timestamp_on_close
            if isinstance(bars_timestamp_on_close, bool)
            else (raw_venue_ts_close if isinstance(raw_venue_ts_close, bool) else None)
        )
        self._ox = ox_adapter
        self._tradfi_adapters = tradfi_adapters
        self._logger = event_logger
        self._strategy_state_path = strategy_state_path
        self._state_root = state_root or (
            strategy_state_path.parent if strategy_state_path is not None else None
        )
        self._on_disconnect = on_disconnect
        self._mode = mode
        self._strategy_name = strategy_name
        self._trader_id = trader_id
        self._timeframe = timeframe
        self._tf_ns = parse_timeframe_ns(timeframe)
        self._traded_symbols = traded_symbols
        self._reference_symbols = reference_symbols
        canon_fn = (
            self._live_venue.canonical_symbol if self._live_venue is not None else canonical_hl_coin
        )
        self._coin_to_symbol = {k: sym for sym in traded_symbols for k in (sym, canon_fn(sym))}
        self._funding_ledger = funding_ledger
        self._ledger = ledger
        self._expected_paper_cash = expected_paper_cash
        self._last_mark_sync_mono = 0.0
        self._latest_marks.clear()
        self._latest_mark_ts.clear()
        self._dirty_marks.clear()
        self._last_price_ts.clear()
        self._max_mtm_ts_ns = -1
        self._last_bar_mtm_flushed_ts_ns = -1
        self._capital_flow.reset()
        snap_s = require_finite_secs(
            equity_snapshot_interval_secs,
            "equity_snapshot_interval_secs",
            allow_zero=True,
            allow_none=True,
        )
        raw_s = require_finite_secs(
            equity_raw_retention_secs,
            "equity_raw_retention_secs",
            allow_zero=True,
            allow_none=True,
        )
        bucket_s = require_finite_secs(
            equity_downsample_bucket_secs, "equity_downsample_bucket_secs"
        )
        comp_s = require_finite_secs(
            equity_compaction_interval_secs, "equity_compaction_interval_secs"
        )
        assert bucket_s is not None and comp_s is not None
        self._equity_retention = _EquityRetention(
            snapshot_interval_ns=0 if snap_s is None else round(snap_s * 1_000_000_000),
            raw_retention_ns=None if raw_s is None else round(raw_s * 1_000_000_000),
            downsample_bucket_ns=max(1, round(bucket_s * 1_000_000_000)),
            compaction_interval_ns=max(1, round(comp_s * 1_000_000_000)),
        )
        self._last_equity_snapshot_ts_ns = None
        self._last_compaction_ts_ns = None
        self._liveness = LivenessMonitor(
            timeout_secs=stale_feed_timeout_secs,
            notifier=systemd_notifier,
            now_mono=time.monotonic(),
        )
        self._liveness_timer_name = None
        self.equity_snapshots_compacted = 0
        self._universe_refresh_secs = require_finite_secs(
            universe_refresh_secs, "universe_refresh_secs", allow_zero=False, allow_none=True
        )
        self._universe_exclude = frozenset(universe_exclude)
        self._account_address = account_address.strip() or None if account_address else None
        self._vault_address = vault_address.strip() or None if vault_address else None
        self._on_bar_step = on_bar_step
        self._max_seconds = require_finite_secs(max_seconds, "max_seconds", allow_none=True)
        self._stop_callback = stop_callback
        self._max_seconds_alert_name = None
        self._sub_minute_bar_types = dict(sub_minute_bar_types) if sub_minute_bar_types else {}
        self._sub_minute_bar_type_set = frozenset(self._sub_minute_bar_types.values())
        self._trade_bar_stream = None
        self._trade_bar_timer_name = None
        self._trade_bar_stream_factory = trade_bar_stream_factory

        eff_required_streams: frozenset[str] | None = (
            frozenset(required_streams) if required_streams is not None else None
        )
        plan_obj = getattr(compiled_strategy, "naughty_plan", None)
        if plan_obj is not None and eff_required_streams is None:
            eff_required_streams = frozenset(plan_obj.required_streams)

        self._custom_aux_pollers = _bind_custom_aux_pollers(
            custom_aux_pollers, eff_required_streams
        )
        custom_poll_streams = frozenset().union(
            *(entry.streams for entry in self._custom_aux_pollers)
        )

        self._subscribe_bar_types = tuple(getattr(compiled_strategy, "_subscribe_bar_types", ()))
        self._bar_type_to_tf = {}
        sub_tapes = getattr(getattr(compiled_strategy, "_tape", None), "sub_tapes", ())
        self._htf_tf_specs = tuple(
            (str(sub.timeframe), int(sub.tf_ns))
            for sub in sub_tapes
            if int(sub.tf_ns) != self._tf_ns
        )
        self._htf_tf_ns_map = dict(self._htf_tf_specs)
        self._started_ts_ns = 0
        self._sym_started_ts_ns.clear()
        self._notional_spec_cache.clear()
        self._flow_buckets.clear()
        self._htf_flow_buckets.clear()
        self._liq_buckets.clear()
        self._htf_liq_buckets.clear()
        self._sync_bar_type_to_tf()

        if subscription_plan is not None:
            self._sub_plan = subscription_plan
        elif plan_obj is not None:
            venue_obj = self._live_venue
            supports_live_marks = venue_supports_live_mark_prices(venue_obj)
            eff_settle_funding = (funding_ledger is not None) and (
                venue_obj is None or supports_live_marks
            )
            self._sub_plan = build_live_subscription_plan(
                eff_required_streams or frozenset(),
                min_resolution=getattr(plan_obj, "min_resolution", "bar"),
                settle_funding=eff_settle_funding,
                has_tradfi_adapters=bool(tradfi_adapters),
                has_oxarchive_adapter=ox_adapter is not None,
                custom_aux_poll_streams=custom_poll_streams,
                timeframe=timeframe,
                has_htf_bars=bool(self._htf_tf_specs),
                supports_asset_ctxs=bool(getattr(venue_obj, "supports_asset_ctxs", False)),
                supports_sub_minute_synthesis=bool(
                    getattr(venue_obj, "supports_sub_minute_synthesis", False)
                ),
                live_mtm=ledger is not None and supports_live_marks,
            )
        else:
            self._sub_plan = replace(
                _DEFAULT_FULL_SUB_PLAN,
                poll_tradfi=bool(tradfi_adapters),
                poll_custom_aux=bool(self._custom_aux_pollers),
                synthesize_sub_minute_bars=is_sub_minute_timeframe(timeframe),
            )
        self._bridge_state = _BridgeState.CONFIGURED

    def _log_sampled(self, count: int, event: str, **fields: Any) -> None:
        if count <= _LOG_SAMPLE_INITIAL or count % _LOG_SAMPLE_EVERY == 0:
            self._logger.log(event, **fields)

    def _current_open_quantities(self) -> dict[str, float] | None:
        """Read current strategy-owned open positions from cache; return ``None`` on failure."""
        strat_id = getattr(self._compiled, "strategy_id", None)
        try:
            open_positions = self._runtime.cache.positions_open(strategy_id=strat_id)
        except Exception as exc:
            self._logger.log("positions_cache_warning", error=str(exc))
            return None
        return {
            sym: sq
            for pos in open_positions
            if (sym := self._symbol_by_inst_id.get(pos.instrument_id)) is not None
            and math.isfinite(sq := float(pos.signed_qty))
            and sq != 0.0
        }

    def _audit_startup_account_state(self, ts_event: int) -> None:
        """Eagerly seed live initial capital and warn on foreign shared-account positions."""
        compiled = self._compiled
        if compiled is None:
            return
        valuation = getattr(compiled, "_valuation", None)
        if valuation is None:
            return
        try:
            strat_id = getattr(compiled, "strategy_id", None)
            foreign = valuation.detect_foreign_positions(cache=compiled.cache, strategy_id=strat_id)
            if foreign:
                self._logger.log(
                    "shared_account_positions_warning",
                    count=len(foreign),
                    positions=foreign,
                    isolated=bool(valuation.isolate_positions),
                )
        except Exception:
            pass

        if self._ledger is None or self._mode != "live":
            return
        try:
            if valuation.allocated_capital is not None:
                self._ledger.seed_initial_capital(valuation.allocated_capital, ts_event=ts_event)
                return
            init_eq = float(
                valuation.compute_portfolio_equity(
                    portfolio=compiled.portfolio,
                    cache=compiled.cache,
                    is_live=True,
                    tape=getattr(compiled, "_tape", None),
                    precomp=getattr(compiled, "_precomp", None),
                )
            )
            if math.isfinite(init_eq) and init_eq > 0.0:
                self._ledger.seed_initial_capital(init_eq, ts_event=ts_event)
            cash = float(
                valuation.compute_account_cash_balance(
                    portfolio=compiled.portfolio,
                    cache=compiled.cache,
                )
            )
            if math.isfinite(cash) and cash > 0.0:
                cur_rpnl, _, cur_fund, _ = self._ledger.current_pnl_totals()
                self._capital_flow.observe(cash=cash, realized_pnl=cur_rpnl, funding_pnl=cur_fund)
        except Exception:
            pass

    def _detect_live_capital_flow(
        self,
        *,
        compiled: Any,
        valuation: Any,
        ledger: LiveLedger,
        eff_eq: float,
        ts_event: int,
    ) -> None:
        if self._mode != "live" or getattr(valuation, "allocated_capital", None) is not None:
            return
        try:
            cash = float(
                valuation.compute_account_cash_balance(
                    portfolio=compiled.portfolio,
                    cache=compiled.cache,
                )
            )
        except Exception:
            return
        if not math.isfinite(cash):
            return
        cur_rpnl, _, cur_fund, _ = ledger.current_pnl_totals()
        detected = self._capital_flow.observe(
            cash=cash, realized_pnl=cur_rpnl, funding_pnl=cur_fund
        )
        if detected is None:
            return
        inferred_flow, prev_cash = detected
        try:
            ledger.record_capital_flow(
                ts_event=ts_event,
                amount=inferred_flow,
                source="detected_balance_delta",
                note=f"cash {prev_cash:.2f} -> {cash:.2f}",
            )
        except Exception as exc:
            self._logger.log("ledger_capital_flow_warning", error=str(exc))
        self._logger.log(
            "capital_flow_detected",
            ts_event=ts_event,
            amount=inferred_flow,
            prev_cash=prev_cash,
            new_cash=cash,
        )
        if self._compiled_live is not None:
            self._compiled_live.naughty_notify_capital_flow(
                inferred_flow, equity_before=eff_eq - inferred_flow
            )

    def _maybe_compact_ledger(self, ts_event: int) -> None:
        ledger = self._ledger
        ret = self._equity_retention
        if ledger is None or ret.raw_retention_ns is None:
            return
        if (
            self._last_compaction_ts_ns is not None
            and (ts_event - self._last_compaction_ts_ns) < ret.compaction_interval_ns
        ):
            return
        self._last_compaction_ts_ns = ts_event
        try:
            deleted = ledger.compact_equity_snapshots(
                now_ns=ts_event,
                raw_retention_ns=ret.raw_retention_ns,
                bucket_ns=ret.downsample_bucket_ns,
            )
        except Exception as exc:
            self._logger.log("ledger_compaction_warning", error=str(exc))
            return
        if deleted > 0:
            self.equity_snapshots_compacted += deleted
            self._logger.log(
                "ledger_compacted",
                deleted_rows=deleted,
                raw_retention_secs=ret.raw_retention_ns / 1_000_000_000.0,
                bucket_secs=ret.downsample_bucket_ns / 1_000_000_000.0,
            )

    def _effective_marks(self) -> dict[str, float]:
        if not self._latest_marks:
            return dict(self.last_prices)
        return {
            **self.last_prices,
            **{
                sym: mark_px
                for sym, mark_px in self._latest_marks.items()
                if self._latest_mark_ts.get(sym, 0) >= self._last_price_ts.get(sym, -1)
            },
        }

    def _advance_mtm_ts(self, ts_event: int) -> int:
        eff_ts = max(int(ts_event), self._max_mtm_ts_ns)
        self._max_mtm_ts_ns = eff_ts
        return eff_ts

    def _record_equity_snapshot_and_risk(
        self,
        ts_event: int,
        *,
        force_snapshot: bool = False,
    ) -> None:
        eff_ts = self._advance_mtm_ts(ts_event)
        ledger = self._ledger
        ret = self._equity_retention
        should_record_snapshot = bool(
            ledger is not None
            and (
                force_snapshot
                or ret.snapshot_interval_ns <= 0
                or self._last_equity_snapshot_ts_ns is None
                or (eff_ts - self._last_equity_snapshot_ts_ns) >= ret.snapshot_interval_ns
            )
        )
        compiled = self._compiled
        if compiled is None:
            return
        eval_risk = (
            self._compiled_live.naughty_evaluate_risk_equity
            if self._compiled_live is not None
            else None
        )
        has_risk_guard = (
            eval_risk is not None and getattr(compiled, "_risk_guard", None) is not None
        )
        if not should_record_snapshot and not has_risk_guard:
            return
        valuation = getattr(compiled, "_valuation", None)
        if valuation is None:
            return
        try:
            acct_eq = float(
                valuation.compute_portfolio_equity(
                    portfolio=compiled.portfolio,
                    cache=compiled.cache,
                    is_live=True,
                    tape=getattr(compiled, "_tape", None),
                    precomp=getattr(compiled, "_precomp", None),
                )
            )
        except Exception:
            return
        if not math.isfinite(acct_eq):
            return
        funding_pnl = (
            float(self._funding_ledger.cumulative_funding)
            if self._funding_ledger is not None
            else 0.0
        )
        # Paper sandbox margin balance excludes perp funding, so add FundingLedgerFSM PnL.
        # Live exchange margin balance ALREADY reflects settled funding (never double-count).
        # Isolated allocated_capital valuation already incorporates strategy_funding_pnl.
        add_funding = (
            self._mode == "paper" and getattr(valuation, "allocated_capital", None) is None
        )
        eff_eq = acct_eq + funding_pnl if add_funding else acct_eq
        snapshot_ok = False
        if should_record_snapshot:
            assert ledger is not None
            self._detect_live_capital_flow(
                compiled=compiled,
                valuation=valuation,
                ledger=ledger,
                eff_eq=eff_eq,
                ts_event=eff_ts,
            )
            try:
                ledger.record_equity_snapshot(
                    ts_event=eff_ts,
                    equity=eff_eq,
                    funding_pnl=funding_pnl if self._funding_ledger is not None else None,
                )
                self._last_equity_snapshot_ts_ns = eff_ts
                snapshot_ok = True
            except Exception as exc:
                self._logger.log("ledger_snapshot_warning", error=str(exc))
        if callable(eval_risk):
            with contextlib.suppress(Exception):
                eval_risk(eff_eq, eff_ts)
        if snapshot_ok:
            self._maybe_compact_ledger(eff_ts)

    def _sync_ledger_mtm(
        self,
        ts_event: int,
        *,
        record_snapshot: bool = False,
        force_snapshot: bool = False,
    ) -> None:
        eff_ts = self._advance_mtm_ts(ts_event)
        ledger = self._ledger
        if ledger is not None:
            effective_marks = self._effective_marks()
            if effective_marks:
                self._dirty_marks.clear()
                self._last_mark_sync_mono = time.monotonic()
                try:
                    ledger.update_mark_prices(effective_marks, ts_updated=eff_ts)
                except Exception as exc:
                    self._logger.log("ledger_mtm_warning", error=str(exc))
        if not record_snapshot:
            return
        self._record_equity_snapshot_and_risk(eff_ts, force_snapshot=force_snapshot)

    def _checkpoint_state(self, *, reason: str) -> bool:
        if self._strategy_state_path is None or self._compiled is None:
            return False
        try:
            save_strategy_state(self._strategy_state_path, self._compiled, self._funding_ledger)
            self.checkpoints_written += 1
            self._logger.log("state_checkpoint", reason=reason, seq=self.checkpoints_written)
        except Exception as exc:
            self._logger.log("checkpoint_warning", reason=reason, error=str(exc))
            return False
        return True

    def _resolve_dispatch_ts_ns(self, ts_event: int | None) -> int:
        if ts_event is not None:
            return int(ts_event)
        with contextlib.suppress(RuntimeError):
            if (clock_ts := int(self._runtime.clock.timestamp_ns())) > 0:
                return clock_ts
        return time.time_ns()

    def _dispatch_aux(
        self,
        symbol: str,
        values: dict[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        """Deliver aux values to the compiled strategy and broadcast over Nautilus MessageBus.

        Single-writer / ordering contract:
        - ``NaughtyStrategy`` does not subscribe to ``AUX_STREAM_DATA_TYPE`` by default, so we
          update it synchronously first via ``naughty_set_aux`` before broadcasting.
        - ``publish_data`` then emits ``CustomData(AUX_STREAM_DATA_TYPE, AuxStreamUpdate)``
          synchronously to any external actors or ``ParquetDataCatalog`` recorders on the same
          single-threaded event loop (and if a strategy subclass also subscribes,
          ``naughty_set_aux`` is idempotent within the same turn).
        """
        if self._set_aux_fn is not None:
            if timeframe is not None:
                self._set_aux_fn(symbol, values, timeframe=timeframe, ts_event=ts_event)
            else:
                self._set_aux_fn(symbol, values, ts_event=ts_event)
        if self._runtime.is_running():
            eff_ts = self._resolve_dispatch_ts_ns(ts_event)
            update = AuxStreamUpdate(
                symbol=symbol, ts_event=eff_ts, values=dict(values), timeframe=timeframe
            )
            with contextlib.suppress(RuntimeError):
                self._runtime.publish_data(
                    AUX_STREAM_DATA_TYPE, CustomData(AUX_STREAM_DATA_TYPE, update)
                )
        self.aux_updates += 1

    def _emit_aux(
        self,
        symbol: str,
        values: dict[str, float],
        *,
        ts_event: int | None = None,
        timeframe: str | None = None,
    ) -> None:
        clean: dict[str, float] = {}
        for k, v in values.items():
            if isinstance(v, bool):
                continue
            try:
                fv = float(v)
            except TypeError, ValueError:
                continue
            if math.isfinite(fv):
                clean[k] = fv
        if not clean:
            return
        bucket = self.last_aux.setdefault(symbol, {})
        bucket.update(clean)
        # Synthesize premium only when mark_px or oracle_px actually updated in this event,
        # avoiding overwriting an authoritative exchange premium on unrelated quote/trade ticks.
        if (
            "premium" not in clean
            and ("mark_px" in clean or "oracle_px" in clean)
            and "mark_px" in bucket
            and (oracle := bucket.get("oracle_px", 0.0)) > 0.0
        ):
            prem = (bucket["mark_px"] - oracle) / oracle
            if math.isfinite(prem):
                clean["premium"] = bucket["premium"] = prem
        self._dispatch_aux(symbol, clean, timeframe=timeframe, ts_event=ts_event)

    def _drain_poll_queue(self) -> None:
        for item in self._poll_queue.drain():
            if item.kind is _PollPayloadKind.AUX:
                self._emit_aux(item.symbol, item.aux_values, ts_event=item.ts_event)
                self._aux_poll_events += 1
                self._log_sampled(
                    self._aux_poll_events, "aux_poll", symbol=item.symbol, values=item.aux_values
                )
            elif item.kind is _PollPayloadKind.UNIVERSE_ADD:
                if item.new_symbols:
                    self._apply_new_universe_symbols(item.new_symbols)
            else:
                updated = bool(
                    self._update_ref_bar_fn is not None
                    and self._update_ref_bar_fn(
                        item.symbol,
                        open=item.open,
                        high=item.high,
                        low=item.low,
                        close=item.close,
                        volume=item.volume,
                        ts_event=item.ts_event,
                        timeframe=item.timeframe,
                    )
                )
                if math.isfinite(item.close):
                    self.last_prices[item.symbol] = item.close
                if updated:
                    self.aux_updates += 1
                    self._logger.log(
                        "ref_bar_poll",
                        symbol=item.symbol,
                        close=item.close,
                        ts_event=item.ts_event,
                        timeframe=item.timeframe,
                    )

    @property
    def traded_symbols(self) -> tuple[str, ...]:
        """Current tuple of traded symbols (reflects any dynamically added contracts)."""
        return self._traded_symbols

    def _discover_new_universe_symbols(self) -> tuple[str, ...]:
        """Query the live venue for newly listed symbols not yet in ``self._traded_symbols``."""
        venue = self._live_venue
        if venue is None:
            return ()
        discovered = discover_venue_live_universe(
            venue,
            exclude=self._universe_exclude,
            account_address=self._account_address,
            vault_address=self._vault_address,
        )
        if discovered is None:
            return ()
        known = set(self._traded_symbols)
        return tuple(s for s in discovered if s not in known and s not in self._universe_exclude)

    def _apply_new_universe_symbols(self, new_symbols: Sequence[str]) -> tuple[str, ...]:
        """Hot-register newly listed symbols on the compiled strategy and live bridge."""
        venue = self._live_venue
        if venue is None or not new_symbols:
            return ()
        known = set(self._traded_symbols)
        candidates = [s for s in new_symbols if s not in known and s not in self._universe_exclude]
        if not candidates:
            return ()
        known_iids = set(self._symbol_by_inst_id.keys())
        new_inst_map: dict[str, InstrumentId] = {}
        for sym in candidates:
            iid = InstrumentId.from_str(venue.resolve_instrument_id(sym))
            if iid in known_iids:
                continue
            known_iids.add(iid)
            new_inst_map[sym] = iid
        if not new_inst_map:
            return ()
        added: tuple[str, ...] = (
            tuple(self._compiled_live.naughty_add_symbols(new_inst_map, subscribe=True))
            if self._compiled_live is not None
            else tuple(new_inst_map.keys())
        )
        if not added:
            return ()

        canon_fn = getattr(venue, "canonical_symbol", canonical_hl_coin)
        inst_subs = [
            fn
            for enabled, fn in (
                (self._sub_plan.quotes, self._runtime.subscribe_quotes),
                (self._sub_plan.trades, self._runtime.subscribe_trades),
                (self._sub_plan.mark_prices, self._runtime.subscribe_mark_prices),
                (self._sub_plan.index_prices, self._runtime.subscribe_index_prices),
                (self._sub_plan.funding_rates, self._runtime.subscribe_funding_rates),
            )
            if enabled
        ]
        new_bts: list[BarType] = []
        compiled_bts = set(getattr(self._compiled, "_subscribe_bar_types", ()))
        added_ts = self._resolve_dispatch_ts_ns(None)
        for sym in added:
            iid = new_inst_map[sym]
            self._symbol_by_inst_id[iid] = sym
            self._symbol_by_inst_id_str[str(iid)] = sym
            self._coin_to_symbol[sym] = sym
            self._coin_to_symbol[canon_fn(sym)] = sym
            self._sym_started_ts_ns[sym] = added_ts
            with contextlib.suppress(RuntimeError, AttributeError):
                if self._runtime.cache.instrument(iid) is None:
                    self.request_instrument(iid)
                for subscribe_fn in inst_subs:
                    subscribe_fn(iid)
            new_bts.extend(
                bt
                for bt in compiled_bts
                if bt.instrument_id == iid and bt not in self._subscribe_bar_types
            )

        self._traded_symbols = (*self._traded_symbols, *added)
        if new_bts:
            self._subscribe_bar_types = (*self._subscribe_bar_types, *new_bts)
            self._sync_bar_type_to_tf()
            for bt in new_bts:
                with contextlib.suppress(RuntimeError, AttributeError):
                    self._runtime.subscribe_bars(bt)

        self._logger.log(
            "universe_symbols_added",
            symbols=list(added),
            total_symbols=len(self._traded_symbols),
        )
        return added

    def _sync_bar_type_to_tf(self) -> None:
        sub_tapes = getattr(getattr(self._compiled, "_tape", None), "sub_tapes", ())
        if sub_tapes and isinstance(
            bt_to_feed := getattr(self._compiled, "_bar_type_to_feed", None), Mapping
        ):
            self._bar_type_to_tf = {
                bt: str(sub_tapes[int(tf_idx)].timeframe)
                for bt, (tf_idx, _sym_idx) in bt_to_feed.items()
                if 0 <= int(tf_idx) < len(sub_tapes)
            }

    def poll_universe_once(self) -> tuple[str, ...]:
        """Synchronously discover and hot-add any newly listed venue contracts."""
        new_syms = self._discover_new_universe_symbols()
        if not new_syms:
            return ()
        return self._apply_new_universe_symbols(new_syms)

    def _has_active_poll_sources(self) -> bool:
        has_ctx_poller = self._sub_plan.poll_asset_ctxs and callable(
            getattr(self._live_venue, "fetch_asset_ctxs", None)
        )
        return (
            has_ctx_poller
            or (self._sub_plan.poll_tradfi and bool(self._tradfi_adapters))
            or (self._sub_plan.poll_custom_aux and bool(self._custom_aux_pollers))
            or (self._universe_refresh_secs is not None and self._live_venue is not None)
        )

    def _enqueue_aux_updates(self, updates: Mapping[Any, Mapping[str, float]], ts_ns: int) -> None:
        for sym, vals in updates.items():
            if vals:
                self._poll_queue.put(
                    _PollQueueItem(
                        kind=_PollPayloadKind.AUX,
                        symbol=str(sym),
                        ts_event=ts_ns,
                        aux_values=dict(vals),
                    )
                )

    def _poll_custom_aux_once(self, entry: _ActiveAuxPoller) -> None:
        poll_ts_ns = time.time_ns()
        try:
            updates = entry.poller.poll_live_aux(
                self._traded_symbols,
                entry.streams,
                now_ms=poll_ts_ns // 1_000_000,
            )
        except Exception as exc:
            if not self._stop_event.is_set():
                err_msg = _redact_poll_error(exc, entry.poller)
                self._logger.log("poll_warning", source=entry.source_name, error=err_msg)
            return
        if not self._stop_event.is_set() and updates:
            self._enqueue_aux_updates(updates, poll_ts_ns)

    def _poll_loop(self) -> None:
        """Background daemon polling asset contexts, TradFi feeds, and custom aux pollers."""
        fetch_ctxs_fn = (
            getattr(self._live_venue, "fetch_asset_ctxs", None)
            if self._sub_plan.poll_asset_ctxs
            else None
        )
        if not callable(fetch_ctxs_fn):
            fetch_ctxs_fn = None
        poll_tradfi = self._sub_plan.poll_tradfi and bool(self._tradfi_adapters)
        custom_pollers = self._custom_aux_pollers if self._sub_plan.poll_custom_aux else ()
        universe_iv = (
            self._universe_refresh_secs
            if (self._universe_refresh_secs is not None and self._live_venue is not None)
            else None
        )
        if fetch_ctxs_fn is None and not poll_tradfi and not custom_pollers and universe_iv is None:
            return

        ctx_interval = float(getattr(self._live_venue, "poll_asset_ctx_secs", 60.0))
        tradfi_interval = max(60.0, ctx_interval)
        next_ctx_mono = -math.inf
        next_tradfi_mono = -math.inf
        next_custom_mono = [-math.inf] * len(custom_pollers)
        next_universe_mono = time.monotonic() + universe_iv if universe_iv is not None else math.inf

        while not self._stop_event.is_set():
            deadlines: list[float] = []
            if fetch_ctxs_fn is not None:
                if time.monotonic() >= next_ctx_mono:
                    ts_ns = time.time_ns()
                    try:
                        ctxs = fetch_ctxs_fn(self._traded_symbols, timeout=_HL_POLL_TIMEOUT_SECS)
                        if self._stop_event.is_set():
                            break
                        self._enqueue_aux_updates(ctxs, ts_ns)
                    except Exception as exc:
                        if not self._stop_event.is_set():
                            self._logger.log(
                                "poll_warning", source="venue_asset_ctx", error=str(exc)
                            )
                    next_ctx_mono = time.monotonic() + ctx_interval
                deadlines.append(next_ctx_mono)

            if poll_tradfi and not self._stop_event.is_set():
                if time.monotonic() >= next_tradfi_mono:
                    ts_ns = time.time_ns()
                    for tf_ad in self._tradfi_adapters:
                        if self._stop_event.is_set():
                            break
                        if not isinstance(tf_ad, YahooTradFi):
                            continue
                        try:
                            tf_iv = getattr(tf_ad, "_interval", None)
                            for sym, vals in tf_ad.fetch_latest().items():
                                raw_close = vals.get("close")
                                if raw_close is None or not math.isfinite(
                                    close_v := float(raw_close)
                                ):
                                    continue
                                self._poll_queue.put(
                                    _PollQueueItem(
                                        kind=_PollPayloadKind.REF_BAR,
                                        symbol=sym,
                                        ts_event=int(vals.get("ts_event", ts_ns)),
                                        open=float(vals.get("open", close_v)),
                                        high=float(vals.get("high", close_v)),
                                        low=float(vals.get("low", close_v)),
                                        close=close_v,
                                        volume=float(vals.get("volume", 0.0)),
                                        timeframe=tf_iv,
                                    )
                                )
                        except Exception as exc:
                            if not self._stop_event.is_set():
                                self._logger.log(
                                    "poll_warning", source="yahoo_tradfi", error=str(exc)
                                )
                    next_tradfi_mono = time.monotonic() + tradfi_interval
                deadlines.append(next_tradfi_mono)

            for idx, entry in enumerate(custom_pollers):
                if self._stop_event.is_set():
                    break
                if time.monotonic() >= next_custom_mono[idx]:
                    self._poll_custom_aux_once(entry)
                    next_custom_mono[idx] = time.monotonic() + entry.interval_secs
                deadlines.append(next_custom_mono[idx])

            if universe_iv is not None and not self._stop_event.is_set():
                if time.monotonic() >= next_universe_mono:
                    try:
                        new_syms = self._discover_new_universe_symbols()
                        if new_syms and not self._stop_event.is_set():
                            self._poll_queue.put(
                                _PollQueueItem(
                                    kind=_PollPayloadKind.UNIVERSE_ADD,
                                    symbol="",
                                    ts_event=time.time_ns(),
                                    new_symbols=new_syms,
                                )
                            )
                    except Exception as exc:
                        if not self._stop_event.is_set():
                            self._logger.log(
                                "poll_warning", source="universe_refresh", error=str(exc)
                            )
                    next_universe_mono = time.monotonic() + universe_iv
                deadlines.append(next_universe_mono)

            if self._stop_event.is_set() or not deadlines:
                break
            wait_secs = min(deadlines) - time.monotonic()
            if wait_secs > 0.0:
                self._stop_event.wait(wait_secs)

    @property
    def paper_cache_verified(self) -> bool:
        return self._expected_paper_cash is None

    def _subscribe_on_start(self) -> None:
        if self._expected_paper_cash is not None:
            assert self._ledger is not None
            self._ledger.validate_paper_cache(
                self._runtime.cache,
                strategy_id=self._compiled.strategy_id,
                instruments=self._symbol_by_inst_id,
                expected_cash=self._expected_paper_cash,
            )
            self._expected_paper_cash = None
            self._logger.log("paper_cache_bound")
        self._logger.log(
            "session_start",
            mode=self._mode,
            strategy=self._strategy_name,
            environment=(
                self._live_venue.environment_label if self._live_venue is not None else "mainnet"
            ),
            traded_symbols=list(self._traded_symbols),
            reference_symbols=list(self._reference_symbols),
            subscriptions=asdict(self._sub_plan),
        )
        self._started_ts_ns = self._resolve_dispatch_ts_ns(None)
        self._sym_started_ts_ns = dict.fromkeys(
            self._symbol_by_inst_id.values(), self._started_ts_ns
        )
        self._audit_startup_account_state(self._started_ts_ns)
        inst_subs = [
            fn
            for enabled, fn in (
                (self._sub_plan.quotes, self._runtime.subscribe_quotes),
                (self._sub_plan.trades, self._runtime.subscribe_trades),
                (self._sub_plan.mark_prices, self._runtime.subscribe_mark_prices),
                (self._sub_plan.index_prices, self._runtime.subscribe_index_prices),
                (self._sub_plan.funding_rates, self._runtime.subscribe_funding_rates),
            )
            if enabled
        ]
        for inst_id in self._symbol_by_inst_id:
            if self._runtime.cache.instrument(inst_id) is None:
                self._logger.log("instrument_missing", instrument_id=str(inst_id))
                continue
            for subscribe_fn in inst_subs:
                subscribe_fn(inst_id)
        if self._sub_plan.asset_ctxs_ws and getattr(self._live_venue, "supports_asset_ctxs", False):
            self._runtime.subscribe_data(
                _ALL_DEXS_ASSET_CTXS_DATA_TYPE, client_id=HYPERLIQUID_CLIENT_ID
            )
        for bt in self._subscribe_bar_types:
            self._runtime.subscribe_bars(bt)

    def on_start(self) -> None:
        if self._bridge_state is not _BridgeState.CONFIGURED:
            raise RuntimeError(f"Cannot start bridge while {self._bridge_state}.")
        self._bridge_state = _BridgeState.STARTING
        try:
            self._subscribe_on_start()
            if isinstance(self._bridge_state, _Stopping):
                return
            if self._max_seconds is not None and self._stop_callback is not None:
                alert_name = f"naughty-max-seconds-{self._trader_id}"
                with contextlib.suppress(RuntimeError):
                    self._runtime.clock.set_time_alert_ns(
                        name=alert_name,
                        alert_time_ns=int(self._runtime.clock.timestamp_ns())
                        + max(1, round(self._max_seconds * 1_000_000_000)),
                        callback=self._on_max_seconds_alert,
                    )
                    self._max_seconds_alert_name = alert_name

            if (liveness_iv := self._liveness.timer_interval_secs) is not None:
                liveness_timer = f"naughty-liveness-{self._trader_id}"
                with contextlib.suppress(RuntimeError):
                    self._runtime.clock.set_timer_ns(
                        name=liveness_timer,
                        interval_ns=max(50_000_000, round(liveness_iv * 1_000_000_000)),
                        callback=self._on_liveness_timer,
                    )
                    self._liveness_timer_name = liveness_timer

            if self._state_root is not None:
                control_timer = f"naughty-control-{self._trader_id}"
                with contextlib.suppress(RuntimeError):
                    self._runtime.clock.set_timer_ns(
                        name=control_timer,
                        interval_ns=1_500_000_000,
                        callback=self._on_control_file_timer,
                    )
                    self._control_timer_name = control_timer

            if self._has_active_poll_sources():
                self._stop_event.clear()
                self._poller_thread = threading.Thread(
                    target=self._poll_loop,
                    name=f"naughty-aux-poller-{self._trader_id}",
                    daemon=True,
                )
                self._poller_thread.start()
            if self._sub_plan.liquidations and self._ox is not None and self._traded_symbols:
                coins = list(dict.fromkeys(canonical_hl_coin(s) for s in self._traded_symbols))
                self._liq_stream = self._ox.build_liquidation_stream(
                    coins,
                    on_status=lambda conn_name, msg: self._logger.log(
                        "oxarchive_liq_ws", conn=conn_name, **msg
                    ),
                )
                self._liq_stream.start()
            if self._sub_plan.synthesize_sub_minute_bars and self._sub_minute_bar_types:
                venue_factory = getattr(self._live_venue, "build_trade_bar_stream", None)
                factory = self._trade_bar_stream_factory or (
                    venue_factory if callable(venue_factory) else None
                )
                if factory is not None:
                    synth_coins = list(
                        dict.fromkeys(canonical_hl_coin(s) for s in self._sub_minute_bar_types)
                    )
                    self._trade_bar_stream = factory(
                        synth_coins,
                        timeframe=self._timeframe,
                        on_status=lambda conn_name, msg: self._logger.log(
                            "hl_trades_bar_ws", conn=conn_name, **msg
                        ),
                    )
                if self._trade_bar_stream is not None:
                    self._trade_bar_stream.start()
                    timer_name = f"naughty-synth-bars-{self._trader_id}"
                    poll_ns = max(50_000_000, min(250_000_000, self._tf_ns // 4))
                    with contextlib.suppress(RuntimeError):
                        self._runtime.clock.set_timer_ns(
                            name=timer_name,
                            interval_ns=poll_ns,
                            callback=self._on_synth_bar_timer,
                        )
                        self._trade_bar_timer_name = timer_name
            if isinstance(self._bridge_state, _Stopping):
                return
            self._liveness.start(
                time.monotonic(),
                status=f"Running {self._strategy_name} ({self._timeframe})",
            )
        except BaseException:
            self._bridge_state = _Stopping("start_failure")
            raise
        finally:
            if isinstance(self._bridge_state, _Stopping):
                self._finish_shutdown(self._bridge_state.reason)
            else:
                self._bridge_state = _BridgeState.RUNNING

    @property
    def stale_feed_tripped(self) -> bool:
        return self._liveness.stale_tripped

    @property
    def stale_feed_elapsed_secs(self) -> float:
        return self._liveness.stale_elapsed_secs or 0.0

    @property
    def watchdog_pings_sent(self) -> int:
        return self._liveness.pings_sent

    def _mark_feed_active(self, now_mono: float | None = None) -> None:
        self._liveness.mark_active(time.monotonic() if now_mono is None else float(now_mono))

    def check_liveness(self, now_mono: float | None = None) -> bool:
        """Advance liveness check; returns ``True`` while healthy, ``False`` if stalled/stopped."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        was_tripped = self._liveness.stale_tripped
        status = (
            f"Running {self._strategy_name} ({self._timeframe}) "
            f"bars={self.bars_received} quotes={self.quotes_received}"
        )
        if self._liveness.tick(now, status=status):
            return True
        if not was_tripped and self._liveness.stale_tripped:
            self._logger.log(
                "stale_feed_tripwire",
                elapsed_secs=round(self.stale_feed_elapsed_secs, 3),
                timeout_secs=self._liveness.timeout_secs,
                timeframe=self._timeframe,
                on_disconnect=self._on_disconnect,
                bars_received=self.bars_received,
                quotes_received=self.quotes_received,
                trades_received=self.trades_received,
                aux_updates=self.aux_updates,
                last_bar_ts_seen=self._last_bar_ts_seen,
            )
            if self._on_disconnect == "flatten_and_halt" and self._compiled_live is not None:
                with contextlib.suppress(Exception):
                    self._compiled_live.naughty_halt(reason="stale_feed_disconnect")
                summary: Any = None
                try:
                    summary = self._compiled_live.naughty_emergency_flatten(
                        reason="disconnect_flatten"
                    )
                except Exception as exc:
                    summary = {"error": str(exc)}
                self._logger.log(
                    "disconnect_flatten",
                    severity="critical",
                    elapsed_secs=round(self.stale_feed_elapsed_secs, 3),
                    timeout_secs=self._liveness.timeout_secs,
                    timeframe=self._timeframe,
                    summary=summary,
                )
                self._checkpoint_state(reason="disconnect_flatten")
            if self._stop_callback is not None:
                self._stop_callback()
        return False

    def poll_control_files(self) -> None:
        """Apply ``.halt_request`` / ``.resume_request`` in order, checkpointing before unlink."""
        root = self._state_root
        strategy = self._compiled_live
        if root is None or strategy is None:
            return
        run = RunDirectory(root)
        halt = run.control(ControlKind.HALT).peek()
        resume = run.control(ControlKind.RESUME).peek()
        if halt is not None and (resume is None or _halt_wins(halt, resume)):
            action = "remote_halt"
            strategy.naughty_halt(reason=str(halt.get("reason") or action))
        elif resume is not None:
            action = "remote_resume"
            strategy.naughty_resume(reason=str(resume.get("reason") or action))
        else:
            return

        if not self._checkpoint_state(reason=action):
            return
        try:
            run.acknowledge_controls(halt, resume, halted=action == "remote_halt")
        except OSError as exc:
            self._logger.log("control_ack_warning", reason=action, error=str(exc))

    def _on_control_file_timer(self, _event: Any) -> None:
        if self._bridge_state is _BridgeState.RUNNING:
            self.poll_control_files()

    def _on_liveness_timer(self, _event: Any) -> None:
        if self._bridge_state is _BridgeState.RUNNING:
            self.check_liveness()

    def _build_nautilus_bar(self, bar_type: BarType, sbar: SynthesizedBar) -> Bar:
        inst: Any = None
        with contextlib.suppress(Exception):
            inst = self._runtime.cache.instrument(bar_type.instrument_id)
        make_price = inst.make_price if inst is not None else lambda v: Price(v, 8)
        make_qty = inst.make_qty if inst is not None else lambda v: Quantity(v, 8)
        return Bar(
            bar_type,
            make_price(sbar.open),
            make_price(sbar.high),
            make_price(sbar.low),
            make_price(sbar.close),
            make_qty(sbar.volume),
            sbar.ts_event,
            sbar.ts_event,
        )

    def drain_synthesized_bars(self) -> int:
        """Drain closed sub-minute trade-synthesized bars and dispatch them causally."""
        stream = self._trade_bar_stream
        if stream is None:
            return 0
        bars = stream.drain()
        if not bars:
            return 0
        dispatched = 0
        for sbar in bars:
            sym = self._coin_to_symbol.get(sbar.coin)
            if sym is None:
                continue
            bt = self._sub_minute_bar_types.get(sym)
            if bt is None:
                continue
            self._emit_aux(sym, sbar.aux_dict(), ts_event=sbar.ts_event)
            nbar = self._build_nautilus_bar(bt, sbar)
            self.on_bar(nbar)
            if self._compiled is not None:
                self._compiled.on_bar(nbar)
            dispatched += 1
        return dispatched

    def _on_synth_bar_timer(self, _event: Any) -> None:
        if self._bridge_state is _BridgeState.RUNNING:
            self.drain_synthesized_bars()

    def _on_max_seconds_alert(self, _event: Any) -> None:
        self._max_seconds_alert_name = None
        if self._bridge_state is _BridgeState.RUNNING and self._stop_callback is not None:
            self._stop_callback()

    def on_data(self, data: Any) -> None:
        """Handle native Rust HL WS custom data (``AllDexsAssetCtxs`` / ``OpenInterest``)."""
        if self._poll_queue.has_pending():
            self._drain_poll_queue()
        payload = data.data if isinstance(data, CustomData) else data
        if isinstance(payload, HyperliquidOpenInterest):
            sym = self._symbol_by_inst_id.get(
                payload.instrument_id
            ) or self._symbol_by_inst_id_str.get(str(payload.instrument_id))
            if sym is None:
                return
            try:
                oi_val = float(payload.open_interest)
            except TypeError, ValueError:
                return
            self._mark_feed_active()
            self._emit_aux(sym, {"oi": oi_val}, ts_event=int(payload.ts_event))
            return
        if not isinstance(payload, HyperliquidAllDexsAssetCtxs):
            return
        entries = payload.entries
        if not entries:
            return
        ts_ns = int(payload.ts_event)
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            raw_iid = entry.get("instrument_id")
            if raw_iid is None:
                continue
            iid_str = str(raw_iid)
            sym = self._symbol_by_inst_id_str.get(iid_str)
            if sym is None:
                continue
            entry_dex = entry.get("dex")
            if isinstance(entry_dex, str):
                coin_from_iid = canonical_hl_coin(iid_str)
                if entry_dex:
                    if not coin_from_iid.startswith(f"{entry_dex}:"):
                        continue
                elif ":" in coin_from_iid:
                    continue
            vals = parse_all_dex_asset_ctx_entry(entry)
            if not vals:
                continue
            self._mark_feed_active()
            self._emit_aux(sym, vals, ts_event=ts_ns)
            self._aux_poll_events += 1
            self._log_sampled(self._aux_poll_events, "aux_ws", symbol=sym, values=vals)

    def _record_multi_tf_flow(
        self,
        base_store: dict[str, dict[int, tuple[float, float, float]]],
        htf_store: dict[tuple[str, str], dict[int, tuple[float, float, float]]],
        *,
        sym: str,
        ts_ns: int,
        size: float,
        is_buy: bool,
        notional: float = 0.0,
    ) -> tuple[float, float, float]:
        cur = self._record_flow_bucket(
            base_store.setdefault(sym, {}),
            ts_ns=ts_ns,
            tf_ns=self._tf_ns,
            size=size,
            is_buy=is_buy,
            notional=notional,
        )
        for htf_str, htf_ns in self._htf_tf_specs:
            self._record_flow_bucket(
                htf_store.setdefault((sym, htf_str), {}),
                ts_ns=ts_ns,
                tf_ns=htf_ns,
                size=size,
                is_buy=is_buy,
                notional=notional,
            )
        return cur

    def _drain_liquidation_stream(self) -> None:
        if self._liq_stream is None:
            return
        for tick in self._liq_stream.drain():
            if (sym := self._coin_to_symbol.get(tick.coin)) is None:
                continue
            self.liquidations_received += 1
            # side == "short" -> forced buy (liq_buy_usd); "long" -> forced sell (liq_sell_usd)
            self._record_multi_tf_flow(
                self._liq_buckets,
                self._htf_liq_buckets,
                sym=sym,
                ts_ns=int(tick.ts_ms) * 1_000_000,
                size=float(tick.usd),
                is_buy=tick.side == "short",
            )

    @staticmethod
    def _pop_flow_bucket_up_to(
        buckets: dict[int, tuple[float, float, float]] | None,
        bar_ts: int,
    ) -> tuple[float, float]:
        """Consume all accumulated buckets with ``bucket_close_ns <= bar_ts`` and reset to 0."""
        if not buckets:
            return 0.0, 0.0
        buy_total = sell_total = 0.0
        for b_ts in [k for k in buckets if k <= bar_ts]:
            b_buy, b_sell, _ = buckets.pop(b_ts)
            buy_total += b_buy
            sell_total += b_sell
        return buy_total, sell_total

    def _emit_bar_step(self, ts_event: int) -> None:
        if self._on_bar_step is None or ts_event <= self._last_bar_step_emitted_ts:
            return
        self._last_bar_step_emitted_ts = ts_event
        try:
            self._on_bar_step(ts_event, dict(self.last_prices))
        except Exception as exc:
            self._logger.log("on_bar_step_warning", ts_event=ts_event, error=str(exc))

    def _resolve_event_symbol(self, event: Any) -> str | None:
        if self._poll_queue.has_pending():
            self._drain_poll_queue()
        return self._symbol_by_inst_id.get(event.instrument_id)

    def _record_last_price(self, sym: str, px: float, ts_event: int | None) -> None:
        if ts_event is None:
            self.last_prices[sym] = px
        elif ts_event >= self._last_price_ts.get(sym, -1):
            self.last_prices[sym] = px
            self._last_price_ts[sym] = ts_event

    @staticmethod
    def _to_float(raw: Any) -> float:
        return float(raw.as_double()) if hasattr(raw, "as_double") else float(raw)

    def _update_last_price_from_bar(
        self, sym: str, bar: Any, *, ts_event: int | None = None
    ) -> None:
        if (raw_close := getattr(bar, "close", None)) is None:
            return
        close_px = self._to_float(raw_close)
        if math.isfinite(close_px) and close_px > 0.0:
            self._record_last_price(sym, close_px, ts_event)

    def on_quote(self, quote: Any) -> None:
        if (sym := self._resolve_event_symbol(quote)) is None:
            return
        self._mark_feed_active()
        self.quotes_received += 1
        bid, ask = float(quote.bid_price.as_double()), float(quote.ask_price.as_double())
        bid_sz, ask_sz = float(quote.bid_size.as_double()), float(quote.ask_size.as_double())
        mid = 0.5 * (bid + ask)
        spread = max(0.0, ask - bid)
        depth = (bid_sz + ask_sz) * mid
        ts_ns = int(quote.ts_event)
        self._record_last_price(sym, mid, ts_ns)
        self._emit_aux(
            sym,
            {"spread": spread, "bid_sz": bid_sz, "ask_sz": ask_sz, "l1_depth_usd": depth},
            ts_event=ts_ns,
        )
        self._log_sampled(
            self.quotes_received,
            "quote",
            symbol=sym,
            bid=bid,
            ask=ask,
            spread=spread,
            l1_depth_usd=depth,
        )

    @staticmethod
    def _record_flow_bucket(
        buckets: dict[int, tuple[float, float, float]],
        *,
        ts_ns: int,
        tf_ns: int,
        size: float,
        is_buy: bool,
        notional: float = 0.0,
    ) -> tuple[float, float, float]:
        bucket_close_ns = _ceil_grid_ts_ns(ts_ns, tf_ns)
        prev_buy, prev_sell, prev_qv = buckets.get(bucket_close_ns, (0.0, 0.0, 0.0))
        updated = (
            (prev_buy + size, prev_sell, prev_qv + notional)
            if is_buy
            else (prev_buy, prev_sell + size, prev_qv + notional)
        )
        buckets[bucket_close_ns] = updated
        if len(buckets) > _FLOW_BUCKET_CAP:
            for old_key in sorted(buckets)[:-_FLOW_BUCKET_CAP]:
                del buckets[old_key]
        return updated

    def _normalize_bar_ts(self, bar: Any, *, raw_ts: int, tf_ns: int) -> int:
        raw_ts_init = getattr(bar, "ts_init", None)
        return normalize_bar_close_ts_ns(
            raw_ts,
            tf_ns,
            bars_timestamp_on_close=self._bars_timestamp_on_close,
            ts_init=raw_ts_init if isinstance(raw_ts_init, int) else None,
        )

    def _usd_notional(self, iid: Any, *, price: float, size: float) -> float:
        if not (math.isfinite(price) and math.isfinite(size) and price > 0.0 and size >= 0.0):
            return 0.0
        spec = self._notional_spec_cache.get(iid) if iid is not None else None
        if spec is None and iid is not None:
            inst = None
            with contextlib.suppress(RuntimeError, AttributeError):
                inst = self._runtime.cache.instrument(iid)
            if inst is not None:
                mult = 1.0
                if (raw_mult := getattr(inst, "multiplier", None)) is not None:
                    val = self._to_float(raw_mult)
                    if math.isfinite(val) and val > 0.0:
                        mult = val
                spec = (bool(getattr(inst, "is_inverse", False)), mult)
                self._notional_spec_cache[iid] = spec
        is_inverse, mult = spec if spec is not None else (False, 1.0)
        notional = (size * mult) if is_inverse else (price * size * mult)
        return notional if math.isfinite(notional) else 0.0

    def _resolve_bar_quote_vol(
        self,
        sym: str,
        bar: Any,
        *,
        bucket_qv: float,
        bucket_close_ns: int,
        bar_tf_ns: int,
    ) -> float:
        started_ts = self._sym_started_ts_ns.get(sym, self._started_ts_ns)
        is_partial = started_ts > 0 and (bucket_close_ns - bar_tf_ns) < started_ts
        if not is_partial and bucket_qv > 0.0:
            return bucket_qv
        raw_vol = getattr(bar, "volume", None)
        raw_close = getattr(bar, "close", None)
        if raw_vol is None or raw_close is None:
            return bucket_qv
        bar_type = getattr(bar, "bar_type", None)
        iid = getattr(bar_type, "instrument_id", None)
        fallback_qv = self._usd_notional(
            iid, price=self._to_float(raw_close), size=self._to_float(raw_vol)
        )
        return max(bucket_qv, fallback_qv) if fallback_qv > 0.0 else bucket_qv

    def on_trade(self, trade: Any) -> None:
        if (sym := self._resolve_event_symbol(trade)) is None:
            return
        self._mark_feed_active()
        self.trades_received += 1
        px, sz, ts_ns = (
            float(trade.price.as_double()),
            float(trade.size.as_double()),
            int(trade.ts_event),
        )
        notional = self._usd_notional(getattr(trade, "instrument_id", None), price=px, size=sz)
        cur_buy, cur_sell, cur_qv = self._record_multi_tf_flow(
            self._flow_buckets,
            self._htf_flow_buckets,
            sym=sym,
            ts_ns=ts_ns,
            size=sz,
            is_buy=trade.aggressor_side == AggressorSide.BUY,
            notional=notional,
        )
        self._record_last_price(sym, px, ts_ns)
        if sym not in self._sub_minute_bar_types:
            self._emit_aux(
                sym,
                {"buy_vol": cur_buy, "sell_vol": cur_sell, "quote_vol": cur_qv},
                ts_event=ts_ns,
            )
        self._log_sampled(
            self.trades_received,
            "trade",
            symbol=sym,
            price=px,
            size=sz,
            side=str(trade.aggressor_side),
        )

    def on_mark_price(self, mark_price: Any) -> None:
        if (sym := self._resolve_event_symbol(mark_price)) is None:
            return
        self._mark_feed_active()
        self.mark_updates += 1
        px = float(mark_price.value.as_double())
        ts_ev = int(mark_price.ts_event)
        is_valid_px = math.isfinite(px) and px > 0.0
        if is_valid_px and sym not in self.last_prices:
            self.last_prices[sym] = px
            self._last_price_ts[sym] = ts_ev
        is_fresh_mark = is_valid_px and ts_ev >= self._latest_mark_ts.get(sym, -1)
        if is_fresh_mark:
            self._latest_marks[sym] = px
            self._latest_mark_ts[sym] = ts_ev
            self._advance_mtm_ts(ts_ev)
        self._emit_aux(sym, {"mark_px": px}, ts_event=ts_ev)
        if is_fresh_mark and (self._ledger is not None or self._compiled is not None):
            if self._ledger is not None:
                self._dirty_marks[sym] = px
            now_mono = time.monotonic()
            if (now_mono - self._last_mark_sync_mono) >= 1.0:
                self._last_mark_sync_mono = now_mono
                if self._ledger is not None and self._dirty_marks:
                    batch = dict(self._dirty_marks)
                    self._dirty_marks.clear()
                    with contextlib.suppress(Exception):
                        self._ledger.update_mark_prices(batch, ts_updated=ts_ev)
                self._record_equity_snapshot_and_risk(ts_ev, force_snapshot=False)

    def on_index_price(self, index_price: Any) -> None:
        if (sym := self._resolve_event_symbol(index_price)) is None:
            return
        self._mark_feed_active()
        self.index_updates += 1
        self._emit_aux(
            sym,
            {"oracle_px": float(index_price.value.as_double())},
            ts_event=int(index_price.ts_event),
        )

    def on_funding_rate(self, funding_rate: Any) -> None:
        if (sym := self._resolve_event_symbol(funding_rate)) is None:
            return
        self._mark_feed_active()
        self.funding_updates += 1
        rate, ts_ns = float(funding_rate.rate), int(funding_rate.ts_event)
        self._emit_aux(sym, {"funding": rate}, ts_event=ts_ns)
        if self._funding_ledger is None:
            return
        mark_px = self.last_aux.get(sym, {}).get("mark_px", math.nan)
        if not (math.isfinite(mark_px) and mark_px > 0.0):
            mark_px = self.last_prices.get(sym, math.nan)
        if (
            not (math.isfinite(mark_px) and mark_px > 0.0)
            or (cur_qty := self._current_open_quantities()) is None
        ):
            return
        rec = self._funding_ledger.settle(
            ts_event=floor_hour_ns(ts_ns),
            symbol=sym,
            rate=rate,
            mark_price=mark_px,
            current_qty=cur_qty,
        )
        if rec is not None:
            self._logger.log("funding_settlement", **rec.to_dict())
            if self._compiled_live is not None:
                self._compiled_live.naughty_set_funding_pnl(self._funding_ledger.cumulative_funding)
            if self._ledger is not None:
                try:
                    self._ledger.record_funding(rec)
                except Exception as exc:
                    self._logger.log("ledger_funding_warning", error=str(exc))
                self._sync_ledger_mtm(ts_ns, record_snapshot=True, force_snapshot=True)
            self._checkpoint_state(reason="funding_settlement")

    def on_bar(self, bar: Any) -> None:
        self._drain_poll_queue()
        self._drain_liquidation_stream()
        self.bars_received += 1
        bar_type = getattr(bar, "bar_type", None)
        sym = self._symbol_by_inst_id.get(bar_type.instrument_id) if bar_type is not None else None
        if sym is None:
            return
        self._mark_feed_active()
        raw_bar_ts = int(bar.ts_event)
        is_synth_bar = bar_type in self._sub_minute_bar_type_set
        if (bar_tf := self._bar_type_to_tf.get(bar_type)) is not None and bar_tf != self._timeframe:
            htf_ns = self._htf_tf_ns_map.get(bar_tf, self._tf_ns)
            htf_ts = self._normalize_bar_ts(bar, raw_ts=raw_bar_ts, tf_ns=htf_ns)
            self._handle_htf_bar(sym, bar, bar_tf=bar_tf, bar_ts=htf_ts, bar_tf_ns=htf_ns)
            return
        bar_ts = (
            raw_bar_ts
            if is_synth_bar
            else self._normalize_bar_ts(bar, raw_ts=raw_bar_ts, tf_ns=self._tf_ns)
        )

        # Bridge runs before compiled: a newer base bar_ts means the previous timestamp's
        # rebalance has finished -> checkpoint & emit bar_step before updating last_prices.
        if 0 <= self._last_bar_ts_seen < bar_ts:
            if self._last_bar_ts_seen > self._last_checkpoint_ts_ns:
                if self._last_bar_mtm_flushed_ts_ns < self._last_bar_ts_seen:
                    self._sync_ledger_mtm(self._last_bar_ts_seen, record_snapshot=True)
                    self._last_bar_mtm_flushed_ts_ns = self._last_bar_ts_seen
                self._checkpoint_state(reason="bar_flush")
                self._last_checkpoint_ts_ns = self._last_bar_ts_seen
            self._emit_bar_step(self._last_bar_ts_seen)
            self._bar_step_seen_syms.clear()

        self._update_last_price_from_bar(sym, bar, ts_event=bar_ts)

        # Capture pre-rebalance open quantities on hourly :00 boundaries for delayed funding.
        if (
            self._funding_ledger is not None
            and bar_ts % _HOUR_NS == 0
            and bar_ts > self._last_cutoff_ts_ns
            and (pre_qty := self._current_open_quantities()) is not None
        ):
            if pre_qty:
                self._funding_ledger.record_rebalance_cutoff(bar_ts, pre_qty)
            else:
                self._funding_ledger.advance_clock(bar_ts, pre_qty)
            self._last_cutoff_ts_ns = bar_ts

        if bar_ts >= self._last_bar_ts_seen:
            self._last_bar_ts_seen = bar_ts
            self._bar_step_seen_syms.add(sym)

        bucket_ts = bar_ts if is_synth_bar else _ceil_grid_ts_ns(bar_ts, self._tf_ns)
        base_tf = self._bar_type_to_tf.get(bar_type, self._timeframe)
        if self._sub_plan.trades and not is_synth_bar:
            b_buy, b_sell, bucket_qv = self._flow_buckets.get(sym, {}).get(
                bucket_ts, (0.0, 0.0, 0.0)
            )
            b_qv = self._resolve_bar_quote_vol(
                sym,
                bar,
                bucket_qv=bucket_qv,
                bucket_close_ns=bucket_ts,
                bar_tf_ns=self._tf_ns,
            )
            self._emit_aux(
                sym,
                {"buy_vol": b_buy, "sell_vol": b_sell, "quote_vol": b_qv},
                timeframe=base_tf,
                ts_event=bar_ts,
            )
        if self._sub_plan.liquidations:
            l_buy, l_sell = self._pop_flow_bucket_up_to(self._liq_buckets.get(sym), bucket_ts)
            self._emit_aux(
                sym,
                {"liq_buy_usd": l_buy, "liq_sell_usd": l_sell},
                timeframe=base_tf,
                ts_event=bar_ts,
            )
        if bar_ts == self._last_bar_ts_seen and (
            not self._traded_symbols or len(self._bar_step_seen_syms) >= len(self._traded_symbols)
        ):
            self._emit_bar_step(bar_ts)
            self._sync_ledger_mtm(bar_ts, record_snapshot=True)
            self._last_bar_mtm_flushed_ts_ns = max(self._last_bar_mtm_flushed_ts_ns, bar_ts)

    def _handle_htf_bar(
        self, sym: str, bar: Any, *, bar_tf: str, bar_ts: int, bar_tf_ns: int
    ) -> None:
        self._update_last_price_from_bar(sym, bar, ts_event=bar_ts)
        bucket_ts = _ceil_grid_ts_ns(bar_ts, bar_tf_ns)
        if self._sub_plan.trades:
            b_buy, b_sell, bucket_qv = self._htf_flow_buckets.get((sym, bar_tf), {}).get(
                bucket_ts, (0.0, 0.0, 0.0)
            )
            b_qv = self._resolve_bar_quote_vol(
                sym,
                bar,
                bucket_qv=bucket_qv,
                bucket_close_ns=bucket_ts,
                bar_tf_ns=bar_tf_ns,
            )
            self._dispatch_aux(
                sym,
                {"buy_vol": b_buy, "sell_vol": b_sell, "quote_vol": b_qv},
                timeframe=bar_tf,
                ts_event=bar_ts,
            )
        if self._sub_plan.liquidations:
            l_buy, l_sell = self._pop_flow_bucket_up_to(
                self._htf_liq_buckets.get((sym, bar_tf)), bucket_ts
            )
            self._dispatch_aux(
                sym,
                {"liq_buy_usd": l_buy, "liq_sell_usd": l_sell},
                timeframe=bar_tf,
                ts_event=bar_ts,
            )

    def shutdown(self, *, reason: str = "shutdown") -> None:
        """Idempotently stop background pollers/streams, drain queues, and checkpoint state."""
        state = self._bridge_state
        if isinstance(state, _Stopping) or state is _BridgeState.STOPPED:
            return
        self._bridge_state = _Stopping(reason)
        # A synchronous start hook may request shutdown before handing us its stream.
        # Let on_start unwind first so cleanup owns every acquired resource.
        if state is not _BridgeState.STARTING:
            self._finish_shutdown(reason)

    def _finish_shutdown(self, reason: str) -> None:
        try:
            self._stop_resources(reason)
        finally:
            self._bridge_state = _BridgeState.STOPPED

    def _stop_resources(self, reason: str) -> None:
        self._stop_event.set()
        self._liveness.stop(reason=reason)
        if not self.paper_cache_verified:
            return
        for attr in (
            "_max_seconds_alert_name",
            "_trade_bar_timer_name",
            "_liveness_timer_name",
            "_control_timer_name",
        ):
            if (timer_name := getattr(self, attr)) is not None:
                setattr(self, attr, None)
                with contextlib.suppress(Exception):
                    self._runtime.clock.cancel_timer(timer_name)
        for stream, warn_event in (
            (self._trade_bar_stream, "trade_bar_stream_stop_warning"),
            (self._liq_stream, "liq_stream_stop_warning"),
        ):
            if stream is not None:
                try:
                    stream.stop()
                except Exception as exc:
                    self._logger.log(warn_event, reason=reason, error=str(exc))
        if self._poller_thread is not None and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=_POLL_JOIN_TIMEOUT_SECS)
            if self._poller_thread.is_alive():
                logger.warning(
                    "Background aux poller thread %s did not exit within %.1fs.",
                    self._poller_thread.name,
                    _POLL_JOIN_TIMEOUT_SECS,
                )
        self._drain_poll_queue()
        self._drain_liquidation_stream()
        if self._last_bar_ts_seen >= 0:
            self._emit_bar_step(self._last_bar_ts_seen)
        shutdown_ts = max(self._last_bar_ts_seen, self._max_mtm_ts_ns)
        self._sync_ledger_mtm(
            shutdown_ts if shutdown_ts > 0 else time.time_ns(),
            record_snapshot=True,
            force_snapshot=True,
        )
        self._checkpoint_state(reason=reason)

    def on_stop(self) -> None:
        self.shutdown(reason="stale_feed" if self.stale_feed_tripped else "session_stop")
        ledger = self._funding_ledger
        self._logger.log(
            "session_stop",
            quotes=self.quotes_received,
            trades=self.trades_received,
            bars=self.bars_received,
            aux_updates=self.aux_updates,
            liquidations=self.liquidations_received,
            funding_pnl=ledger.cumulative_funding if ledger is not None else 0.0,
            funding_settlements=ledger.settlement_seq if ledger is not None else 0,
        )


__all__ = [
    "LiveSubscriptionPlan",
    "_CoalescingPollBuffer",
    "_LiveAuxBridgeActor",
    "_PollPayloadKind",
    "_PollQueueItem",
    "build_live_subscription_plan",
    "venue_supports_live_mark_prices",
]
