"""PyO3 ``NaughtyStrategyConfig``, thin ``NaughtyStrategy`` facade, and ``compile_strategy``."""

import contextlib
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any, Protocol, Self, runtime_checkable
lazy import logging
lazy import time
lazy from array import array
lazy from collections import deque
lazy from collections.abc import Callable, Iterable, Mapping, Sequence
lazy from datetime import UTC, datetime

from nautilus_trader.trading import Strategy as NautilusStrategy
from nautilus_trader.trading import StrategyConfig
lazy import numpy as np
lazy import polars as pl
lazy from nautilus_trader.common import TimeEvent
lazy from nautilus_trader.model import (
    Bar,
    BarType,
    ClientOrderId,
    CustomData,
    InstrumentId,
    OmsType,
    OrderAccepted,
    OrderCanceled,
    OrderCancelRejected,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderModifyDenied,
    OrderModifyRejected,
    OrderRejected,
    OrderSide,
    OrderUpdated,
    PositionChanged,
    PositionClosed,
    PositionOpened,
    Price,
    PriceType,
    Quantity,
    StrategyId,
    Venue,
)

lazy from naughty.compiler._primitives import (
    _DIAGNOSTIC_KEYS,
    _EMPTY_FLOAT_MAP,
    _QTY_EPS,
    _bar_ohlcv_tuple,
    _bar_snapshot_from_row,
    _extract_sym_aux_frozen,
    _is_timeframe_boundary,
    _make_external_bar_type,
    _parse_opt_int,
    _require_nonneg_int,
    normalize_bar_close_ts_ns,
)
lazy from naughty.compiler.barrier import BarrierFSM, BarrierPhase, FlushBatch
lazy from naughty.compiler.executor_protocol import (
    ExecutorProtocol,
    ModeAExecutorAdapter,
    ModeBExecutorAdapter,
)
lazy from naughty.compiler.hydration import (
    _AuxStreamCursor,
    _write_ohlcv_row,
    apply_bar_freshness_step,
    hydrate_frames,
    ingest_historical_warmup_bars,
    populate_aux_for_step,
    update_reference_bar,
)
lazy from naughty.compiler.lifecycle import LifecycleContext, LifecycleFSM, LifecycleState
lazy from naughty.compiler.oms_mode_a import _ModeAExecutor
lazy from naughty.compiler.oms_mode_b import _ModeBExecutor
lazy from naughty.compiler.persistence import (
    compute_plan_fingerprint,
    load_strategy_state,
    reconcile_open_state,
    save_strategy_state,
)
lazy from naughty.compiler.precompute import (
    PrecomputedTapeState,
    PrecomputePhase,
    QuantizedOhlcvTuple,
    precompute_backtest_tape,
    sync_precomp_final_state_to_tape,
)
lazy from naughty.compiler.rebalancer import RebalancePhase, RebalancerFSM
lazy from naughty.compiler.recovery import (
    LegStopView,
    LifecycleView,
    ModeAContext,
    ModeBContext,
    RecoveryDecision,
    VenueInstrument,
    VenueOrder,
    VenueSnapshot,
)
lazy from naughty.compiler.risk import RiskGuard, RiskLimits, RiskOnTrip, RiskTripRecord
lazy from naughty.compiler.tape import CompiledTape, _compile_tape
lazy from naughty.compiler.valuation import _PortfolioValuation
lazy from naughty.expr import (
    CompilationError,
    ExprDType,
    FfillLimitInput,
    InvalidExprError,
    parse_timeframe_ns,
    resolve_ffill_limit,
)
lazy from naughty.portfolio import (
    BarHistoryEntry,
    BarSnapshot,
    PortfolioContext,
    PortfolioModel,
    model_history_window,
)
lazy from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    StalePositionPolicy,
    StopCooldown,
    Strategy,
    StrategyMode,
    StrategyPlan,
)
lazy from naughty.streams import AuxStreamUpdate


@dataclass(frozen=True, slots=True)
class PositionState:
    """Read-only snapshot of a tradable lane's open position and lifecycle state."""

    state: LifecycleState = LifecycleState.FLAT_READY
    side: OrderSide | None = None
    filled_qty: float = 0.0
    protected_qty: float = 0.0
    avg_entry_px: float = _NAN
    has_pending_entry: bool = False
    has_pending_exit: bool = False
    has_pending_scale_out: bool = False
    scale_out_done: bool = False
    sl_arm_deferred: bool = False


@runtime_checkable
class StrategyLifecycleObserver(Protocol):
    """Optional fill and position lifecycle hook attached to ``NaughtyStrategy`` in paper/live."""

    def on_order_filled(self, event: OrderFilled, *, strategy: NaughtyStrategy) -> None: ...

    def on_position_opened(self, event: PositionOpened, *, strategy: NaughtyStrategy) -> None: ...

    def on_position_changed(self, event: PositionChanged, *, strategy: NaughtyStrategy) -> None: ...

    def on_position_closed(self, event: PositionClosed, *, strategy: NaughtyStrategy) -> None: ...


class _RuntimePhase(StrEnum):
    """Subscription lifecycle, independent of the trading gate and checkpoint provenance."""

    NEW = "new"
    STARTING = "starting"
    RUNNING = "running"
    STOPPED = "stopped"

    @property
    def started(self) -> bool:
        return self in (_RuntimePhase.STARTING, _RuntimePhase.RUNNING)


class _WarmupSource(StrEnum):
    FRESH = "fresh"
    CHECKPOINT = "checkpoint"


class _RunPhase(StrEnum):
    """Explicit execution, halt, and emergency-flatten FSM state of ``NaughtyStrategy``."""

    ACTIVE = "active"
    HALTED = "halted"
    FLATTENED = "flattened"
    FLATTENED_HALTED = "flattened_halted"
    STOPPED_FLATTENED = "stopped_flattened"
    STOPPED_FLATTENED_HALTED = "stopped_flattened_halted"

    @property
    def halted(self) -> bool:
        return self in (
            _RunPhase.HALTED,
            _RunPhase.FLATTENED_HALTED,
            _RunPhase.STOPPED_FLATTENED_HALTED,
        )

    @property
    def flattened_on_stop(self) -> bool:
        return self in (_RunPhase.STOPPED_FLATTENED, _RunPhase.STOPPED_FLATTENED_HALTED)

    def halt(self) -> _RunPhase:
        if self.halted:
            return self
        if self.flattened_on_stop:
            return _RunPhase.STOPPED_FLATTENED_HALTED
        if self is _RunPhase.FLATTENED:
            return _RunPhase.FLATTENED_HALTED
        return _RunPhase.HALTED

    def flatten(self, *, from_stop: bool) -> _RunPhase:
        if from_stop or self.flattened_on_stop:
            return (
                _RunPhase.STOPPED_FLATTENED_HALTED if self.halted else _RunPhase.STOPPED_FLATTENED
            )
        return _RunPhase.FLATTENED_HALTED if self.halted else _RunPhase.FLATTENED


class _ModeARecoverySink:
    """Apply Mode A recovery decisions through the executor with its step precompute."""

    __slots__ = ("_executor", "_precomp")

    def __init__(self, executor: Any, precomp: Any) -> None:
        self._executor = executor
        self._precomp = precomp

    def apply_recovery(self, decisions: Sequence[RecoveryDecision]) -> None:
        self._executor.apply_recovery(decisions, precomp=self._precomp)


class NaughtyStrategyConfig(StrategyConfig):
    """PyO3-compatible configuration for compiled ``NaughtyStrategy`` instances."""

    timeframe: str
    missing_bar: MissingBarPolicy
    ffill_limit: int | None
    stale_position: StalePositionPolicy
    sync_grace_ms: int
    rebalance_timeout_ms: int
    is_live: bool | None
    risk_limits: RiskLimits | None
    flatten_on_stop: bool
    allocated_capital: float | None
    isolate_positions: bool

    def __new__(
        cls,
        timeframe: str = "1h",
        missing_bar: MissingBarPolicy = "ffill",
        ffill_limit: int | None = None,
        stale_position: StalePositionPolicy = "flatten",
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        is_live: bool | None = None,
        risk_limits: RiskLimits | None = None,
        flatten_on_stop: bool = False,
        allocated_capital: float | None = None,
        isolate_positions: bool = False,
        strategy_id: StrategyId | None = None,
        order_id_tag: str | None = None,
        oms_type: OmsType | None = None,
        manage_contingent_orders: bool = True,
        manage_gtd_expiry: bool = True,
    ) -> Self:
        del (
            timeframe,
            missing_bar,
            ffill_limit,
            stale_position,
            sync_grace_ms,
            rebalance_timeout_ms,
            is_live,
            risk_limits,
            flatten_on_stop,
            allocated_capital,
            isolate_positions,
        )
        return StrategyConfig.__new__(
            cls,
            strategy_id=strategy_id,
            order_id_tag=order_id_tag,
            oms_type=oms_type,
            manage_contingent_orders=manage_contingent_orders,
            manage_gtd_expiry=manage_gtd_expiry,
        )

    def __init__(
        self,
        timeframe: str = "1h",
        missing_bar: MissingBarPolicy = "ffill",
        ffill_limit: int | None = None,
        stale_position: StalePositionPolicy = "flatten",
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        is_live: bool | None = None,
        risk_limits: RiskLimits | None = None,
        flatten_on_stop: bool = False,
        allocated_capital: float | None = None,
        isolate_positions: bool = False,
        strategy_id: StrategyId | None = None,
        order_id_tag: str | None = None,
        oms_type: OmsType | None = None,
        manage_contingent_orders: bool = True,
        manage_gtd_expiry: bool = True,
    ) -> None:
        del strategy_id, order_id_tag, oms_type, manage_contingent_orders, manage_gtd_expiry
        self.timeframe = timeframe
        self.missing_bar = missing_bar
        self.ffill_limit = ffill_limit
        self.stale_position = stale_position
        self.sync_grace_ms = sync_grace_ms
        self.rebalance_timeout_ms = rebalance_timeout_ms
        self.is_live = is_live
        self.risk_limits = risk_limits
        self.flatten_on_stop = flatten_on_stop
        self.allocated_capital = allocated_capital
        self.isolate_positions = isolate_positions


class NaughtyStrategy(NautilusStrategy):
    """Native ``nautilus_trader.trading.Strategy`` executing a compiled ``StrategyPlan``."""

    def __new__(
        cls,
        config: NaughtyStrategyConfig | None = None,
        *args: object,
        **kwargs: object,
    ) -> Self:
        del args, kwargs
        return NautilusStrategy.__new__(cls, config)

    def __init__(
        self,
        config: NaughtyStrategyConfig,
        *,
        strategy_spec: Strategy,
        plan: StrategyPlan,
    ) -> None:
        super().__init__(config)
        if (
            plan.base_timeframe is None
            or plan.instrument_map is None
            or plan.tradable_symbols is None
        ):
            raise CompilationError("NaughtyStrategy requires a fully bound StrategyPlan.")

        self._cfg = config
        self._spec = strategy_spec
        self._plan = plan
        self._missing_bar: MissingBarPolicy = config.missing_bar
        self._ffill_limit: int | None = config.ffill_limit
        self._rebalance_timeout_ns = config.rebalance_timeout_ms * 1_000_000
        self._portfolio_model: PortfolioModel | None = (
            strategy_spec.weights_spec.model if strategy_spec.weights_spec is not None else None
        )
        self._model_history_window: int = (
            model_history_window(self._portfolio_model) if self._portfolio_model is not None else 0
        )

        self._inst_map: dict[str, InstrumentId] = dict(plan.instrument_map)
        self._tradable_symbols: tuple[str, ...] = plan.tradable_symbols
        self._tradable_inst_ids: tuple[InstrumentId, ...] = tuple(
            self._inst_map[s] for s in self._tradable_symbols
        )
        self._tradable_inst_id_strs: tuple[str, ...] = tuple(
            str(iid) for iid in self._tradable_inst_ids
        )
        self._inst_id_to_tradable_idx: dict[InstrumentId, int] = {
            iid: idx for idx, iid in enumerate(self._tradable_inst_ids)
        }
        self._venues: tuple[Venue, ...] = tuple(
            dict.fromkeys(iid.venue for iid in self._tradable_inst_ids)
        )

        self._tape = _compile_tape(plan)
        self._precomp = PrecomputedTapeState()
        self._aux_series: dict[tuple[int, int], _AuxStreamCursor] = {}
        self._live_aux_by_tf_sym: dict[tuple[int | None, int], dict[int, float]] = {}
        self._bar_type_to_feed: dict[BarType, tuple[int, int]] = {}
        self._feed_to_bar_type: dict[tuple[int, int], BarType] = {}
        self._subscribe_bar_types: list[BarType] = []
        self._pre_hydrated_bar_types: set[BarType] = set()
        self._last_ref_bar_ts: dict[tuple[int, int], int] = {}
        self._normalize_bar_ts: bool = False
        self._bars_timestamp_on_close: bool | None = True
        self._exempt_bar_ts_norm_types: frozenset[BarType] = frozenset()
        for tf_i, sub in enumerate(self._tape.sub_tapes):
            for sym_i in sub.sym_indices:
                sym = self._tape.all_symbols[sym_i]
                bt = _make_external_bar_type(self._inst_map[sym], sub.timeframe)
                self._bar_type_to_feed[bt] = (tf_i, sym_i)
                self._feed_to_bar_type[(tf_i, sym_i)] = bt
                self._subscribe_bar_types.append(bt)

        self._every_ns: int | None = (
            parse_timeframe_ns(strategy_spec.weights_spec.every)
            if (
                strategy_spec.weights_spec is not None
                and strategy_spec.weights_spec.every is not None
                and strategy_spec.weights_spec.every != plan.base_timeframe
            )
            else None
        )
        self._diagnostics: dict[str, int] = dict.fromkeys(
            (*_DIAGNOSTIC_KEYS, "universe_drop_exits"), 0
        )
        self._pos_realized_pnl_seen: dict[str, float] = {}
        self._watch_items: tuple[tuple[str, int, bool], ...] = tuple(
            (name, sid, plan.slots[sid].dtype is ExprDType.BOOL)
            for name, sid in plan.watch_slots.items()
        )
        self._watched_cols: dict[str, list[Any]] = (
            {"ts_event": [], "symbol": [], **{name: [] for name, _, _ in self._watch_items}}
            if self._watch_items
            else {}
        )
        self._equity_ts: array[int] = array("q")
        self._equity_vals: array[float] = array("d")
        self._bar_history: dict[str, deque[BarHistoryEntry]] = (
            {sym: deque(maxlen=self._model_history_window) for sym in self._tape.all_symbols}
            if self._model_history_window > 0
            else {}
        )
        self._warmup_source = _WarmupSource.FRESH
        self._loaded_last_flushed_ts = -1
        self._runtime_phase = _RuntimePhase.NEW
        self._last_model_bar_ts: int = -1
        self._last_model_bars: Mapping[str, BarSnapshot] = frozendict()
        self._last_model_aux: Mapping[str, Mapping[str, float]] = frozendict()
        self._observer: StrategyLifecycleObserver | None = None
        self._risk_guard: RiskGuard | None = (
            RiskGuard(config.risk_limits) if config.risk_limits is not None else None
        )
        self._run_phase: _RunPhase = _RunPhase.ACTIVE
        self._halt_reason: str | None = None
        self._order_tca: dict[ClientOrderId, dict[str, Any]] = {}
        self._risk_callback: Callable[[str, dict[str, Any]], None] | None = None
        self._flatten_request_checker: Callable[[], dict[str, Any] | None] | None = None
        self._stop_callback: Callable[[], None] | None = None

        self._build_runtime_wiring(
            is_live=bool(config.is_live) if config.is_live is not None else False,
            tf_sym_indices=tuple(sub.sym_indices for sub in self._tape.sub_tapes),
            base_timeframe=plan.base_timeframe,
        )

    def _build_runtime_wiring(
        self,
        *,
        is_live: bool,
        tf_sym_indices: tuple[tuple[int, ...], ...],
        base_timeframe: str,
    ) -> None:
        """Build (or rebuild) BarrierFSM, LifecycleFSMs, RebalancerFSM, valuation, and OMS."""
        self._barrier = BarrierFSM(
            tf_ns=tuple(sub.tf_ns for sub in self._tape.sub_tapes),
            base_tf_idx=self._tape.base_tf_idx,
            num_symbols=len(self._tape.all_symbols),
            sync_grace_ms=self._cfg.sync_grace_ms,
            is_live=is_live,
            tf_sym_indices=tf_sym_indices,
        )
        runner_mh = (
            self._spec.scale_out_spec.runner_max_hold
            if self._spec.scale_out_spec is not None
            else None
        )
        self._lifecycles: tuple[LifecycleFSM, ...] = tuple(
            LifecycleFSM(
                symbol=sym,
                long_rule=self._spec.long_rule,
                short_rule=self._spec.short_rule,
                max_hold=self._spec.max_hold_spec,
                long_max_hold=self._spec.long_max_hold_spec,
                short_max_hold=self._spec.short_max_hold_spec,
                runner_max_hold=runner_mh,
                session_flatten=self._spec.session_flatten_spec,
                entry_conflict=self._spec.entry_conflict_policy,
            )
            for sym in self._tradable_symbols
        )
        self._order_to_tradable_idx: dict[ClientOrderId, int] = {}
        cooldown_pol = (
            self._spec.stop_loss_spec.cooldown
            if self._spec.stop_loss_spec is not None
            else StopCooldown.NEXT_REBALANCE
        )
        self._rebalancer = RebalancerFSM(
            num_legs=len(self._tradable_symbols),
            cooldown_policy=cooldown_pol,
        )
        self._single_feed: bool = (
            len(self._tape.sub_tapes) == 1
            and len(self._tape.sub_tapes[0].sym_indices) == 1
            and self._tape.base_tf_idx == 0
        )
        self._valuation = _PortfolioValuation(
            inst_map=self._inst_map,
            tradable_symbols=self._tradable_symbols,
            tradable_inst_ids=self._tradable_inst_ids,
            venues=self._venues,
            universe_where_slot=self._plan.universe_where_slot,
            allocated_capital=self._cfg.allocated_capital,
            isolate_positions=self._cfg.isolate_positions,
        )
        if self._runtime_phase.started:
            try:
                self._valuation._strategy_id = self.strategy_id
                self._valuation.init_runtime_caches(cache=self.cache, portfolio=self.portfolio)
            except RuntimeError, AttributeError:
                self._valuation.venue_meta_list = None
        self._mode_a = _ModeAExecutor(
            host=self,
            spec=self._spec,
            plan=self._plan,
            tape=self._tape,
            valuation=self._valuation,
            lifecycles=self._lifecycles,
            tradable_symbols=self._tradable_symbols,
            tradable_inst_ids=self._tradable_inst_ids,
            tradable_inst_id_strs=self._tradable_inst_id_strs,
            inst_id_to_tradable_idx=self._inst_id_to_tradable_idx,
            order_to_tradable_idx=self._order_to_tradable_idx,
            diagnostics=self._diagnostics,
        )
        self._mode_b = _ModeBExecutor(
            host=self,
            spec=self._spec,
            plan=self._plan,
            tape=self._tape,
            valuation=self._valuation,
            rebalancer=self._rebalancer,
            portfolio_model=self._portfolio_model,
            every_ns=self._every_ns,
            rebalance_timeout_ns=self._rebalance_timeout_ns,
            tradable_symbols=self._tradable_symbols,
            tradable_inst_ids=self._tradable_inst_ids,
            diagnostics=self._diagnostics,
            build_ctx_cb=self.naughty_build_portfolio_context,
            timeout_cb=self._on_rebalance_timeout_alert,
            stale_position=self._cfg.stale_position,
            max_stale_bars=resolve_ffill_limit(self._plan.universe_spec.max_stale, base_timeframe),
        )
        self._executor: ExecutorProtocol = (
            ModeAExecutorAdapter(self._mode_a)
            if self._plan.mode is StrategyMode.MODE_A
            else ModeBExecutorAdapter(self._mode_b)
        )

    # --- Public Introspection, Risk & Emergency Flatten Hooks ---

    @property
    def naughty_plan(self) -> StrategyPlan:
        """Return the validated ``StrategyPlan`` compiled into this strategy."""
        return self._plan

    def naughty_plan_fingerprint(self) -> str:
        """Return the deterministic SHA-256 fingerprint of this strategy's AST/slot plan."""
        return compute_plan_fingerprint(
            self._plan,
            self._tape,
            portfolio_model=self._portfolio_model,
            spec=self._spec,
        )

    @property
    def risk_guard(self) -> RiskGuard | None:
        """Expose optional runtime ``RiskGuard`` circuit breaker FSM."""
        return self._risk_guard

    @property
    def flattened_on_stop(self) -> bool:
        """Return ``True`` if ``on_stop()`` executed an emergency flatten."""
        return self._run_phase.flattened_on_stop

    def naughty_set_risk_callback(
        self, callback: Callable[[str, dict[str, Any]], None] | None
    ) -> None:
        """Attach or clear a structured risk/flatten telemetry callback ``(event, fields)``."""
        self._risk_callback = callback

    def naughty_set_stop_callback(self, callback: Callable[[], None] | None) -> None:
        """Attach or clear a stop callback invoked when ``RiskLimits.stop_on_trip=True``."""
        self._stop_callback = callback

    def naughty_set_flatten_request_checker(
        self, checker: Callable[[], dict[str, Any] | None] | None
    ) -> None:
        """Attach a callback checking for external flatten-on-stop control requests."""
        self._flatten_request_checker = checker

    @property
    def is_halted(self) -> bool:
        """Return ``True`` when manually/disconnect halted (reduce-only mode)."""
        return self._run_phase.halted

    @property
    def halt_reason(self) -> str | None:
        """Return the active halt reason if halted, else ``None``."""
        return self._halt_reason

    def naughty_track_order_tca(
        self,
        cid: ClientOrderId,
        *,
        decision_px: float | None,
        reduce_only: bool,
        order_context: str,
        ts_submitted: int | None = None,
    ) -> None:
        """Record submission-time TCA metadata when a live observer is attached."""
        if self._observer is None:
            return
        if len(self._order_tca) >= 4096:
            with contextlib.suppress(StopIteration):
                self._order_tca.pop(next(iter(self._order_tca)))
        eff_px = (
            float(decision_px)
            if decision_px is not None
            and _isfinite(float(decision_px))
            and float(decision_px) > 0.0
            else None
        )
        eff_ts = int(self.clock.timestamp_ns()) if ts_submitted is None else int(ts_submitted)
        self._order_tca[cid] = {
            "decision_px": eff_px,
            "ts_submitted": eff_ts,
            "reduce_only": bool(reduce_only),
            "order_context": str(order_context),
        }

    def submit_order(self, order: Any, *args: Any, **kwargs: Any) -> None:
        """Auto-record submission-time TCA metadata for every live/paper order."""
        if self._observer is not None:
            cid = getattr(order, "client_order_id", None)
            if cid is not None and cid not in self._order_tca:
                reduce_only = bool(getattr(order, "is_reduce_only", False))
                trigger_px = getattr(order, "trigger_price", None)
                if trigger_px is not None:
                    ctx = "stop"
                elif reduce_only:
                    ctx = "exit"
                else:
                    ctx = "entry"
                decision_px: float | None = None
                if trigger_px is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        decision_px = float(trigger_px)
                if decision_px is None:
                    iid = getattr(order, "instrument_id", None)
                    idx = self._inst_id_to_tradable_idx.get(iid) if iid is not None else None
                    if idx is not None:
                        decision_px = self._valuation.latest_mark_price(
                            idx, tape=self._tape, precomp=self._precomp, cache=self.cache
                        )
                self.naughty_track_order_tca(
                    cid,
                    decision_px=decision_px,
                    reduce_only=reduce_only,
                    order_context=ctx,
                )
        super().submit_order(order, *args, **kwargs)

    def naughty_pop_order_tca(self, cid: ClientOrderId) -> dict[str, Any] | None:
        """Read submission-time TCA metadata for ``cid`` (retained across partial fills)."""
        return self._order_tca.get(cid)

    def naughty_emit_operational_event(self, event: str, **fields: Any) -> None:
        """Emit a structured operational event through the strategy's attached event callback."""
        self._emit_risk_event(event, **fields)

    def naughty_halt(self, reason: str = "manual_halt") -> dict[str, Any]:
        """Enter reduce-only halt mode: cancel open entry orders, keep stops/exits active."""
        self._halt_reason = str(reason)
        self._run_phase = self._run_phase.halt()
        self._cancel_open_entry_orders(reason=self._halt_reason)
        summary = {"halted": True, "reason": self._halt_reason}
        self._emit_risk_event("run_halted", **summary)
        return summary

    def naughty_resume(self, reason: str = "manual_resume") -> bool:
        """Clear manual/disconnect halt state so new entries may resume."""
        if self._run_phase is _RunPhase.ACTIVE or self.flattened_on_stop:
            return False
        self._run_phase = _RunPhase.ACTIVE
        self._halt_reason = None
        self._emit_risk_event("run_resumed", reason=str(reason))
        return True

    def _emit_risk_event(self, event: str, **fields: Any) -> None:
        log = logging.getLogger(__name__)
        if event in (
            "risk_breaker_tripped",
            "emergency_flatten",
            "disconnect_flatten",
            "session_error",
        ) or (event in ("order_rejected", "order_denied") and bool(fields.get("reduce_only"))):
            log.error("naughty[%s] %s", event, fields)
        else:
            log.warning("naughty[%s] %s", event, fields)
        if self._risk_callback is not None:
            try:
                self._risk_callback(event, fields)
            except Exception as exc:
                log.warning("risk_callback failed for %s: %s", event, exc)

    # --- OMS port implementations (delegated to Nautilus) ---

    def get_order(self, client_order_id: ClientOrderId) -> Any | None:
        """Return the cached order for ``client_order_id``, or ``None``."""
        return self.cache.order(client_order_id)

    def is_order_open(self, client_order_id: ClientOrderId) -> bool:
        """Return ``True`` while the order is working at the venue."""
        return bool(self.cache.is_order_open(client_order_id))

    def is_order_pending_cancel_local(self, client_order_id: ClientOrderId) -> bool:
        """Return ``True`` when a cancel is already in flight for the order."""
        return bool(self.cache.is_order_pending_cancel_local(client_order_id))

    def net_position(self, instrument_id: InstrumentId) -> Any:
        """Return the signed net position for ``instrument_id`` from the portfolio."""
        return self.portfolio.net_position(instrument_id)

    def instrument(self, instrument_id: InstrumentId) -> Any | None:
        """Return the cached instrument for ``instrument_id``, or ``None``."""
        return self.cache.instrument(instrument_id)

    def mark_price(self, instrument_id: InstrumentId) -> Price | None:
        """Return the latest cached trade price for ``instrument_id``, or ``None``."""
        return self.cache.price(instrument_id, PriceType.LAST)

    def timestamp_ns(self) -> int:
        """Return the current wall-clock timestamp in nanoseconds."""
        return int(self.clock.timestamp_ns())

    def naughty_can_open_positions(self) -> bool:
        """Return ``True`` when neither halt, flatten, nor a tripped risk breaker blocks entry."""
        if self._run_phase is not _RunPhase.ACTIVE:
            return False
        return self._risk_guard is None or not self._risk_guard.is_tripped

    def naughty_risk_max_gross(self) -> float | None:
        """Return active runtime ``RiskLimits.max_gross_leverage`` if configured."""
        return self._risk_guard.limits.max_gross_leverage if self._risk_guard is not None else None

    def naughty_check_new_order(
        self,
        symbol: str,
        *,
        order_notional: float,
        current_gross_notional: float,
        equity: float,
        is_reduce_only: bool = False,
    ) -> bool:
        """Run pre-trade risk gates for a prospective order; reduce-only orders always pass."""
        if is_reduce_only:
            return True
        block_reason: str | None = None
        if self.is_halted:
            block_reason = f"halted:{self._halt_reason or 'manual'}"
        elif self._run_phase is not _RunPhase.ACTIVE:
            block_reason = "flatten_halted"
        elif self._risk_guard is not None:
            block_reason = self._risk_guard.check_new_order(
                order_notional=order_notional,
                current_gross_notional=current_gross_notional,
                equity=equity,
                is_reduce_only=False,
            )
        if block_reason is None:
            return True
        self._diagnostics["risk_blocks"] += 1
        self._emit_risk_event(
            "risk_order_blocked",
            symbol=symbol,
            reason=block_reason,
            order_notional=order_notional,
            current_gross_notional=current_gross_notional,
            equity=equity,
        )
        return False

    def _cancel_order_safe(self, order: Any, *, reason: str) -> None:
        try:
            self.cancel_order(order)
        except Exception as exc:
            self._emit_risk_event(
                "risk_halt_cancel_warning",
                reason=reason,
                client_order_id=str(getattr(order, "client_order_id", "")),
                error=str(exc),
            )

    def _cancel_open_entry_orders(self, *, reason: str) -> None:
        """Cancel working non-reduce-only entry orders while leaving reduce-only exits intact."""
        if self._plan.mode is StrategyMode.MODE_A:
            for idx, lfsm in enumerate(self._lifecycles):
                lctx = lfsm.ctx
                if lctx.state is LifecycleState.ENTRY_WORKING:
                    self._mode_a.cancel_lifecycle_orders(lctx, track_canceling_entry_idx=idx)
                    continue
                for cid in (lctx.entry_order_id, lctx.oco_entry_order_id):
                    if cid is None:
                        continue
                    try:
                        order = self.cache.order(cid)
                    except Exception:
                        order = None
                    if order is not None and not order.is_closed:
                        self._cancel_order_safe(order, reason=reason)
                lctx.entry_order_id = None
                lctx.oco_entry_order_id = None
        else:
            if self._rebalancer.ctx.phase is RebalancePhase.PHASE2_INCREASING:
                self._mode_b._abort_active_rebalance()
            else:
                self._mode_b.cancel_all_exec_tasks()

        try:
            open_orders = self.cache.orders_open(strategy_id=getattr(self, "id", None))
        except Exception:
            return
        for order in open_orders:
            if not bool(getattr(order, "is_reduce_only", False)):
                self._cancel_order_safe(order, reason=reason)

    def _handle_risk_trip(self, trip: RiskTripRecord) -> None:
        self._diagnostics["risk_trips"] += 1
        rg = self._risk_guard
        on_trip = rg.limits.on_trip if rg is not None else RiskOnTrip.FLATTEN_AND_HALT
        self._emit_risk_event(
            "risk_breaker_tripped",
            reason=trip.reason,
            detail=trip.detail,
            ts_event=trip.ts_event,
            equity=trip.equity,
            high_water_mark=trip.high_water_mark,
            daily_anchor_equity=trip.daily_anchor_equity,
            consecutive_rejections=trip.consecutive_rejections,
            on_trip=str(on_trip),
        )
        match on_trip:
            case RiskOnTrip.FLATTEN_AND_HALT:
                self.naughty_emergency_flatten(reason=f"risk_trip:{trip.reason}")
            case RiskOnTrip.HALT:
                self._cancel_open_entry_orders(reason=f"risk_trip:{trip.reason}")
        if rg is not None and rg.limits.stop_on_trip and self._stop_callback is not None:
            self._stop_callback()

    def naughty_evaluate_risk_equity(self, equity: float, ts_event: int) -> RiskTripRecord | None:
        """Evaluate current equity against drawdown and daily-loss kill-switches."""
        rg = self._risk_guard
        if rg is None:
            return None
        trip = rg.evaluate_equity(equity, ts_event)
        if trip is not None:
            self._handle_risk_trip(trip)
        return trip

    def naughty_notify_capital_flow(
        self, amount: float, *, equity_before: float | None = None
    ) -> None:
        """Notify strategy valuation and risk guard of an external deposit/withdrawal."""
        self._valuation.record_capital_flow(amount)
        if self._risk_guard is not None:
            self._risk_guard.adjust_for_capital_flow(amount, equity_before=equity_before)

    def naughty_set_funding_pnl(self, cumulative_funding: float) -> None:
        """Sync cumulative strategy funding PnL into isolated valuation."""
        self._valuation.set_strategy_funding_pnl(cumulative_funding)

    def _submit_emergency_close(
        self, *, idx: int, sym: str, iid: InstrumentId, net_pos: Any, net_f: float, reason: str
    ) -> dict[str, Any] | None:
        is_mode_a = self._plan.mode is StrategyMode.MODE_A
        close_order = (
            self._mode_a._build_checked_reduce_only_market(idx, iid, net_pos, detail=reason)
            if is_mode_a
            else self._mode_b._build_reduce_only_flatten(idx, net_pos, detail=reason)
        )
        cid_str: str | None = None
        if close_order is not None:
            self._valuation.invalidate_step_equity()
            cid = close_order.client_order_id
            cid_str = str(cid)
            if is_mode_a:
                self._order_to_tradable_idx[cid] = idx
                lfsm = self._lifecycles[idx]
                if lfsm.ctx.state is LifecycleState.OPEN_PROTECTED:
                    lfsm.begin_exit(exit_order_id=cid, reverse_to=None)
                else:
                    self._mode_a._stray_flatten_cids[cid] = idx
            else:
                self._mode_b._stale_flatten_cids[idx] = cid
            self.naughty_track_order_tca(
                cid,
                decision_px=self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=self._precomp, cache=self.cache
                ),
                reduce_only=True,
                order_context="flatten",
            )
            self.submit_order(close_order)
        else:
            try:
                self.close_all_positions(iid, reduce_only=True)
            except Exception as exc:
                self._emit_risk_event(
                    "emergency_flatten_close_warning",
                    symbol=sym,
                    reason=reason,
                    is_live=self._barrier.is_live,
                    error=str(exc),
                )
                return None
        return {
            "symbol": sym,
            "instrument_id": str(iid),
            "side": "SELL" if net_f > 0.0 else "BUY",
            "qty": abs(net_f),
            "client_order_id": cid_str,
            "reduce_only": True,
        }

    def naughty_emergency_flatten(
        self, reason: str = "emergency_flatten", *, from_stop: bool = False
    ) -> dict[str, Any]:
        """Cancel open strategy orders and submit ``reduce_only`` market closes for positions."""
        self._run_phase = self._run_phase.flatten(from_stop=from_stop)
        self._diagnostics["emergency_flattens"] += 1
        canceled_symbols: list[str] = []
        submitted_closes: list[dict[str, Any]] = []

        if self._plan.mode is StrategyMode.MODE_B:
            self._mode_b._abort_active_rebalance()

        for idx, (sym, iid) in enumerate(
            zip(self._tradable_symbols, self._tradable_inst_ids, strict=True)
        ):
            if self._plan.mode is StrategyMode.MODE_A:
                self._mode_a.cancel_lifecycle_orders(
                    self._lifecycles[idx].ctx, track_canceling_entry_idx=idx
                )
            try:
                self.cancel_all_orders(iid)
                canceled_symbols.append(sym)
            except Exception as exc:
                self._emit_risk_event(
                    "emergency_flatten_cancel_warning", symbol=sym, reason=reason, error=str(exc)
                )

            try:
                net_pos = self.portfolio.net_position(iid)
                net_f = float(net_pos)
            except Exception:
                continue
            if not _isfinite(net_f) or abs(net_f) <= _QTY_EPS:
                continue

            closed = self._submit_emergency_close(
                idx=idx, sym=sym, iid=iid, net_pos=net_pos, net_f=net_f, reason=reason
            )
            if closed is not None:
                submitted_closes.append(closed)

        summary = {
            "reason": reason,
            "canceled_symbols": canceled_symbols,
            "submitted_closes": submitted_closes,
        }
        self._emit_risk_event("emergency_flatten", **summary)
        return summary

    @property
    def barrier_fsm(self) -> BarrierFSM:
        """Expose ``BarrierFSM`` for state inspection."""
        return self._barrier

    @property
    def lifecycle_fsms(self) -> tuple[LifecycleFSM, ...]:
        """Expose per-symbol Mode A ``LifecycleFSM`` instances."""
        return self._lifecycles

    @property
    def rebalancer_fsm(self) -> RebalancerFSM:
        """Expose Mode B ``RebalancerFSM`` instance."""
        return self._rebalancer

    @property
    def portfolio_model(self) -> PortfolioModel | None:
        """Expose optional Mode B stateful ``PortfolioModel`` instance."""
        return self._portfolio_model

    @property
    def _mode_b_next_flatten_ns(self) -> int | None:
        return self._mode_b.next_flatten_ns

    @_mode_b_next_flatten_ns.setter
    def _mode_b_next_flatten_ns(self, value: int | None) -> None:
        self._mode_b.next_flatten_ns = value

    def naughty_tradable_instruments(self) -> tuple[InstrumentId, ...]:
        """Return compiled tradable instrument IDs in lane order."""
        return self._tradable_inst_ids

    def naughty_tradable_symbols(self) -> tuple[str, ...]:
        """Return compiled tradable symbols in lane order."""
        return self._tradable_symbols

    def naughty_tradable_index(self, instrument_id: InstrumentId) -> int | None:
        """Return the tradable lane index for ``instrument_id``, or ``None`` if untracked."""
        return self._inst_id_to_tradable_idx.get(instrument_id)

    def naughty_risk_limits(self) -> RiskLimits | None:
        """Return active ``RiskLimits`` configured on this strategy, if any."""
        return self._risk_guard.limits if self._risk_guard is not None else None

    def _validate_tradable_idx(self, idx: int) -> None:
        if not (0 <= idx < len(self._tradable_inst_ids)):
            raise IndexError(
                f"Tradable lane index {idx} out of range for "
                f"{len(self._tradable_inst_ids)} tradable symbol(s)."
            )

    def naughty_current_equity(self) -> float:
        """Return live mark-to-market portfolio equity (or last recorded value before start)."""
        try:
            return self._valuation.compute_portfolio_equity(
                portfolio=self.portfolio,
                cache=self.cache,
                is_live=self._barrier.is_live,
                tape=self._tape,
                precomp=self._precomp,
            )
        except RuntimeError:
            return self._equity_vals[-1] if self._equity_vals else 0.0

    def naughty_current_gross_notional(self) -> float:
        """Return current gross notional exposure across all open tradable positions."""
        try:
            return self._valuation.current_gross_notional(
                portfolio=self.portfolio,
                cache=self.cache,
                tape=self._tape,
                precomp=self._precomp,
            )
        except RuntimeError:
            return 0.0

    def naughty_last_watched(self, idx: int) -> dict[str, Any]:
        """Return the current bar's watched expression values for tradable lane ``idx``."""
        self._validate_tradable_idx(idx)
        watch_items = self._watch_items
        if not watch_items:
            return {}
        precomp = self._precomp
        if precomp.active and precomp.row >= 0:
            row = precomp.row
            return {
                name: src_cols[idx][row]
                for (name, _, _), (_, src_cols) in zip(watch_items, precomp.watch_cols, strict=True)
            }
        fbuf = self._tape.fbuf
        bbuf = self._tape.bbuf
        return {
            name: (bool(bbuf[sid, idx]) if is_bool else float(fbuf[sid, idx]))
            for name, sid, is_bool in watch_items
        }

    def naughty_position_state(self, idx: int) -> PositionState:
        """Return a read-only position and lifecycle snapshot for tradable lane ``idx``."""
        self._validate_tradable_idx(idx)
        if self._plan.mode is StrategyMode.MODE_A:
            ctx = self._lifecycles[idx].ctx
            return PositionState(
                state=ctx.state,
                side=ctx.side,
                filled_qty=ctx.filled_qty,
                protected_qty=ctx.protected_qty,
                avg_entry_px=ctx.avg_entry_px,
                has_pending_entry=(
                    ctx.entry_order_id is not None or ctx.oco_entry_order_id is not None
                ),
                has_pending_exit=ctx.exit_order_id is not None,
                has_pending_scale_out=ctx.scale_out_order_id is not None,
                scale_out_done=ctx.scale_out_done,
                sl_arm_deferred=ctx.sl_arm_deferred,
            )
        iid = self._tradable_inst_ids[idx]
        try:
            portfolio = self.portfolio
            cache = self.cache
        except RuntimeError:
            return PositionState()
        if self._cfg.isolate_positions:
            open_pos = cache.positions_open(instrument_id=iid, strategy_id=self.strategy_id)
            net = sum(float(p.signed_qty) for p in open_pos)
        else:
            net = float(portfolio.net_position(iid))
            open_pos = cache.positions_open(instrument_id=iid) if abs(net) > _QTY_EPS else []
        if abs(net) <= _QTY_EPS:
            return PositionState()
        side = OrderSide.BUY if net > 0.0 else OrderSide.SELL
        avg_px = float(open_pos[0].avg_px_open) if open_pos else _NAN
        qty = abs(net)
        return PositionState(
            state=LifecycleState.OPEN_PROTECTED,
            side=side,
            filled_qty=qty,
            protected_qty=qty,
            avg_entry_px=avg_px,
        )

    def naughty_close_position(self, idx: int, *, stop_hit: bool = False) -> bool:
        """Submit a Mode A reduce-only market close for tradable lane ``idx`` if open."""
        if self._plan.mode is not StrategyMode.MODE_A:
            raise ValueError("naughty_close_position() is only supported for Mode A strategies.")
        self._validate_tradable_idx(idx)
        ctx = self._lifecycles[idx].ctx
        if ctx.state is not LifecycleState.OPEN_PROTECTED or ctx.side is None:
            return False
        self._mode_a.close_position(
            idx, reverse_to=None, precomp=self._precomp, is_live=self._barrier.is_live
        )
        if ctx.exit_order_id is None:
            return False
        if stop_hit:
            self._diagnostics["stop_hits"] += 1
        return True

    def naughty_submit_scale_out(
        self, idx: int, *, side: OrderSide, quantity: Quantity
    ) -> ClientOrderId:
        """Submit a guarded Mode A reduce-only market scale-out (or full close) order."""
        if self._plan.mode is not StrategyMode.MODE_A:
            raise ValueError("naughty_submit_scale_out() is only supported for Mode A strategies.")
        self._validate_tradable_idx(idx)
        return self._mode_a.submit_scale_out(
            idx,
            side=side,
            quantity=quantity,
            precomp=self._precomp,
            is_live=self._barrier.is_live,
        )

    def naughty_cancel_order(self, client_order_id: ClientOrderId) -> None:
        """Safely cancel an open or pending order by ``client_order_id``."""
        self._mode_a.safe_cancel_tracked_order(client_order_id)

    def naughty_watched_columns(self) -> dict[str, list[Any]]:
        """Return columnar ``.watch(...)`` telemetry lists (empty dict if no watched records)."""
        if not self._watched_cols or not self._watched_cols["ts_event"]:
            return {}
        return {k: list(v) for k, v in self._watched_cols.items()}

    def naughty_diagnostics(self) -> dict[str, int]:
        """Return execution diagnostic counters."""
        out = dict(self._diagnostics)
        out["late_bars"] = self._barrier.late_bars
        return out

    def naughty_equity_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return mark-to-market ``(ts_event_i64, equity_f64)`` NumPy arrays."""
        if not self._equity_ts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        return (
            np.frombuffer(self._equity_ts, dtype=np.int64).copy(),
            np.frombuffer(self._equity_vals, dtype=np.float64).copy(),
        )

    def _collect_needed_output_slots(self) -> tuple[set[int], set[int]]:
        """Return ``(float_slots, bool_slots)`` read directly during Mode A/B/watch execution."""
        plan = self._plan
        bool_items, float_items = plan._active_mode_a_slots()
        bslots: set[int] = {sid for _, sid in bool_items}
        fslots: set[int] = {sid for _, sid in float_items}
        if plan.weights_slot is not None:
            fslots.add(plan.weights_slot)
        fslots.update(plan.leg_weight_slots.values())
        for _, sid, is_bool in self._watch_items:
            (bslots if is_bool else fslots).add(sid)
        return fslots, bslots

    def naughty_precompute_backtest_tape(
        self,
        quantized_ohlcv_by_sym_tf: Mapping[tuple[str, str], QuantizedOhlcvTuple],
        *,
        cse_cache: dict[Any, Any] | None = None,
    ) -> bool:
        """Causally precompute pure ``CompiledTape`` signals over exact quantized backtest bars."""
        if (
            self._warmup_source is _WarmupSource.CHECKPOINT
            or self._pre_hydrated_bar_types
            or self._cfg.is_live is True
            or not quantized_ohlcv_by_sym_tf
        ):
            return False

        needed_f, needed_b = self._collect_needed_output_slots()
        res = precompute_backtest_tape(
            plan=self._plan,
            tape=self._tape,
            quantized_ohlcv_by_sym_tf=quantized_ohlcv_by_sym_tf,
            missing_bar=self._missing_bar,
            ffill_limit=self._ffill_limit,
            is_live=self._barrier.is_live,
            needed_f=needed_f,
            needed_b=needed_b,
            watch_items=self._watch_items,
            watched_cols=self._watched_cols,
            has_portfolio_model=self._portfolio_model is not None,
            cse_cache=cse_cache,
        )
        if res is None:
            return False
        state, incomplete_ts = res
        self._barrier.set_incomplete_ts(incomplete_ts)
        self._precomp = state
        return True

    def naughty_set_observer(self, observer: StrategyLifecycleObserver | None) -> None:
        """Attach or clear an optional fill/position lifecycle observer (zero overhead if None)."""
        self._observer = observer

    def naughty_set_stage1_universe_override(
        self,
        ts_to_symbols: Mapping[int, frozenset[str]] | None,
    ) -> None:
        """Install or clear an exact pre-computed Stage-1 universe cohort override schedule."""
        self._tape.set_stage1_universe_override(ts_to_symbols)
        if self._precomp.active:
            self._precomp.disable()

    def naughty_set_subscribed_bar_types(self, bar_types: Sequence[BarType]) -> None:
        """Restrict live bar subscriptions and ``BarrierFSM`` expected feeds to ``bar_types``."""
        filtered = list(bar_types)
        self._subscribe_bar_types = filtered
        by_tf: list[set[int]] = [set() for _ in self._tape.sub_tapes]
        for bt in filtered:
            feed = self._bar_type_to_feed.get(bt)
            if feed is not None:
                by_tf[feed[0]].add(feed[1])
        self._barrier.set_tf_sym_indices(tuple(tuple(sorted(s)) for s in by_tf))
        self._precomp.use_standard_barrier()

    def naughty_set_live_bar_timestamp_normalization(
        self,
        *,
        bars_timestamp_on_close: bool | None,
        exempt_bar_types: Iterable[BarType] = (),
    ) -> None:
        """Normalize incoming live/historical native bar ``ts_event`` to exact bar-close UTC ns."""
        self._normalize_bar_ts = True
        self._bars_timestamp_on_close = bars_timestamp_on_close
        self._exempt_bar_ts_norm_types = frozenset(exempt_bar_types)
        self._precomp.use_standard_barrier()

    def _resolve_bar_ts_ns(self, bar: Bar, tf_idx: int) -> int:
        raw_ts = int(bar.ts_event)
        if not self._normalize_bar_ts or bar.bar_type in self._exempt_bar_ts_norm_types:
            return raw_ts
        raw_ts_init = getattr(bar, "ts_init", None)
        return normalize_bar_close_ts_ns(
            raw_ts,
            self._tape.sub_tapes[tf_idx].tf_ns,
            bars_timestamp_on_close=self._bars_timestamp_on_close,
            ts_init=raw_ts_init if isinstance(raw_ts_init, int) else None,
        )

    def naughty_add_symbols(
        self,
        new_instruments: Mapping[str, InstrumentId | str],
        *,
        subscribe: bool = True,
        request_warmup: bool = True,
    ) -> tuple[str, ...]:
        """Hot-add newly listed tradeable contracts to a running strategy without restart.

        Snapshots all indicator buffers, stateful latches, OMS lifecycles, rebalancer
        cooldowns, risk guard, portfolio model, and valuation state, re-compiles the
        strategy tape with the expanded instrument map, restores all existing symbol
        state via lane remapping, and subscribes to bar feeds for the new instruments.

        Returns the tuple of newly added symbol names (empty if all were already known).
        """
        added: dict[str, InstrumentId] = {}
        for sym, raw_iid in new_instruments.items():
            if sym in self._inst_map:
                continue
            added[sym] = (
                raw_iid
                if isinstance(raw_iid, InstrumentId)
                else InstrumentId.from_str(str(raw_iid))
            )
        if not added:
            return ()

        saved_state = self.on_save()
        was_live = self._barrier.is_live
        old_tape = self._tape
        old_bar_history = dict(self._bar_history)
        old_all_symbols = self._tape.all_symbols
        old_live_aux = {
            (tf_i, old_all_symbols[sym_i]): dict(vals)
            for (tf_i, sym_i), vals in self._live_aux_by_tf_sym.items()
            if 0 <= sym_i < len(old_all_symbols)
        }
        old_last_ref_ts = {
            (tf_i, old_all_symbols[sym_i]): ts
            for (tf_i, sym_i), ts in self._last_ref_bar_ts.items()
            if 0 <= sym_i < len(old_all_symbols)
        }
        old_subscribed = set(self._subscribe_bar_types)
        old_tradable_symbols = self._tradable_symbols
        old_tradable_set = set(old_tradable_symbols)
        old_mode_b = self._mode_b
        ref_only = tuple(s for s in self._inst_map if s not in old_tradable_set)
        expanded_inst_map: dict[str, InstrumentId] = {**self._inst_map, **added}

        new_plan = self._spec.inspect(
            timeframe=self._plan.base_timeframe,
            instruments=expanded_inst_map,
            reference_only=ref_only,
        )
        if (
            new_plan.base_timeframe is None
            or new_plan.instrument_map is None
            or new_plan.tradable_symbols is None
        ):
            raise CompilationError("naughty_add_symbols produced an incomplete StrategyPlan.")

        self._plan = new_plan
        self._inst_map = dict(new_plan.instrument_map)
        self._tradable_symbols = new_plan.tradable_symbols
        self._tradable_inst_ids = tuple(self._inst_map[s] for s in self._tradable_symbols)
        self._tradable_inst_id_strs = tuple(str(iid) for iid in self._tradable_inst_ids)
        self._inst_id_to_tradable_idx = {
            iid: idx for idx, iid in enumerate(self._tradable_inst_ids)
        }
        self._venues = tuple(dict.fromkeys(iid.venue for iid in self._tradable_inst_ids))

        self._tape = _compile_tape(new_plan)
        self._precomp = PrecomputedTapeState()
        self._live_aux_by_tf_sym = {}
        for (tf_i, sym), vals in old_live_aux.items():
            new_sym_i = self._tape.sym_to_idx.get(sym)
            if new_sym_i is not None:
                self._live_aux_by_tf_sym[(tf_i, new_sym_i)] = vals
        self._last_ref_bar_ts = {}
        for (tf_i, sym), ts in old_last_ref_ts.items():
            new_sym_i = self._tape.sym_to_idx.get(sym)
            if new_sym_i is not None:
                self._last_ref_bar_ts[(tf_i, new_sym_i)] = ts

        self._bar_type_to_feed = {}
        self._feed_to_bar_type = {}
        all_new_bar_types: list[BarType] = []
        added_bar_types: list[BarType] = []
        added_set = set(added)
        for tf_i, sub in enumerate(self._tape.sub_tapes):
            for sym_i in sub.sym_indices:
                sym = self._tape.all_symbols[sym_i]
                bt = _make_external_bar_type(self._inst_map[sym], sub.timeframe)
                self._bar_type_to_feed[bt] = (tf_i, sym_i)
                self._feed_to_bar_type[(tf_i, sym_i)] = bt
                all_new_bar_types.append(bt)
                if sym in added_set:
                    added_bar_types.append(bt)

        kept_subscribed = [bt for bt in all_new_bar_types if bt in old_subscribed]
        if subscribe:
            kept_subscribed.extend(bt for bt in added_bar_types if bt not in old_subscribed)
        self._subscribe_bar_types = kept_subscribed

        by_tf: list[set[int]] = [set() for _ in self._tape.sub_tapes]
        for bt in self._subscribe_bar_types:
            feed = self._bar_type_to_feed.get(bt)
            if feed is not None:
                by_tf[feed[0]].add(feed[1])
        if self._model_history_window > 0:
            self._bar_history = {
                sym: old_bar_history.get(sym, deque(maxlen=self._model_history_window))
                for sym in self._tape.all_symbols
            }
        self._build_runtime_wiring(
            is_live=was_live,
            tf_sym_indices=tuple(tuple(sorted(s)) for s in by_tf),
            base_timeframe=new_plan.base_timeframe,
        )

        # Explicit remap/transfer mode: restore by symbol and carry shared market data.
        self.on_load(saved_state, transfer_from=old_tape)
        if self._plan.mode is StrategyMode.MODE_B:
            old_mode_b.transfer_inflight_tasks_to(
                self._mode_b,
                old_tradable_symbols=old_tradable_symbols,
                new_tradable_sym_to_idx={s: i for i, s in enumerate(self._tradable_symbols)},
            )

        if self._runtime_phase.started and subscribe:
            for bt in added_bar_types:
                if request_warmup and was_live and bt not in self._pre_hydrated_bar_types:
                    with contextlib.suppress(RuntimeError, AttributeError):
                        self._request_live_warmup_bars(bt)
                with contextlib.suppress(RuntimeError, AttributeError):
                    self.subscribe_bars(bt)

        return tuple(added)

    def naughty_ingest_aux_series(
        self,
        aux_by_sym_tf: Mapping[tuple[str, str], tuple[np.ndarray, Mapping[str, np.ndarray]]],
    ) -> None:
        """Attach pre-indexed backtest auxiliary float64 streams aligned to bar ``ts_event``."""
        if not self._tape.aux_name_to_col:
            return
        tf_to_idx = {sub.timeframe: sub.tf_idx for sub in self._tape.sub_tapes}
        for (sym, tf), (ts_arr, col_map) in aux_by_sym_tf.items():
            sym_i = self._tape.sym_to_idx.get(sym)
            tf_i = tf_to_idx.get(tf)
            if sym_i is None or tf_i is None:
                continue
            mapped = {
                col_i: np.ascontiguousarray(vals, dtype=np.float64)
                for sname, vals in col_map.items()
                if (col_i := self._tape.aux_name_to_col.get(sname)) is not None
            }
            if mapped:
                self._aux_series[(tf_i, sym_i)] = _AuxStreamCursor(
                    ts_event=np.ascontiguousarray(ts_arr, dtype=np.int64),
                    columns=mapped,
                )

    def naughty_set_aux(
        self,
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        """Push causal auxiliary stream snapshot for live/paper evaluation."""
        del ts_event
        if not self._tape.aux_name_to_col:
            return
        sym_i = self._tape.sym_to_idx.get(symbol)
        if sym_i is None:
            return
        tf_i: int | None = None
        if timeframe is not None:
            tf_i = next(
                (sub.tf_idx for sub in self._tape.sub_tapes if sub.timeframe == timeframe), None
            )
            if tf_i is None:
                return
        slot_map = self._live_aux_by_tf_sym.setdefault((tf_i, sym_i), {})
        for sname, raw_v in values.items():
            col_i = self._tape.aux_name_to_col.get(sname)
            if col_i is not None:
                slot_map[col_i] = float(raw_v)

    def _hydrate(
        self, frames: Mapping[str, pl.DataFrame], *, base_timeframe: str, cross_sectional: bool
    ) -> int:
        return hydrate_frames(
            tape=self._tape,
            barrier=self._barrier,
            frames=frames,
            base_timeframe=base_timeframe,
            cross_sectional=cross_sectional,
            missing_bar=self._missing_bar,
            ffill_limit=self._ffill_limit,
            loaded_from_state=self._warmup_source is _WarmupSource.CHECKPOINT,
            loaded_last_flushed_ts=self._loaded_last_flushed_ts,
            live_aux_by_tf_sym=self._live_aux_by_tf_sym,
            last_ref_bar_ts=self._last_ref_bar_ts,
            feed_to_bar_type=self._feed_to_bar_type,
            pre_hydrated_bar_types=self._pre_hydrated_bar_types,
            has_portfolio_model=self._portfolio_model is not None,
            notify_model_cb=self.naughty_notify_portfolio_bar,
        )

    def naughty_hydrate_warmup_frame(
        self, symbol: str, df: pl.DataFrame, *, base_timeframe: str
    ) -> int:
        """Chronologically step historical OHLCV + aux warmup bars through ``CompiledTape``."""
        return self._hydrate({symbol: df}, base_timeframe=base_timeframe, cross_sectional=False)

    def naughty_hydrate_warmup_frames(
        self, frames: Mapping[str, pl.DataFrame], *, base_timeframe: str
    ) -> int:
        """Chronologically hydrate multi-symbol OHLCV + aux warmup bars in cross-sectional order."""
        return self._hydrate(frames, base_timeframe=base_timeframe, cross_sectional=True)

    def naughty_update_reference_bar(
        self,
        symbol: str,
        *,
        open: float,  # noqa: A002 - public OHLCV keyword argument
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
        ts_event: int | None = None,
        timeframe: str | None = None,
    ) -> bool:
        """Causally step one closed reference symbol OHLCV bar into matching sub-tape(s)."""
        return update_reference_bar(
            tape=self._tape,
            aux_series=self._aux_series,
            live_aux_by_tf_sym=self._live_aux_by_tf_sym,
            last_ref_bar_ts=self._last_ref_bar_ts,
            symbol=symbol,
            open_px=open,
            high_px=high,
            low_px=low,
            close_px=close,
            volume=volume,
            ts_event=ts_event,
            timeframe=timeframe,
        )

    # --- Narrow Public Runtime Step API (for live/parity consumers) ---

    def naughty_is_tf_coincident(self, tf_idx: int, batch: FlushBatch) -> bool:
        if batch.present_tf_mask >= 0:
            if (batch.present_tf_mask >> tf_idx) & 1:
                return True
        elif any(k[0] == tf_idx for k in batch.bars):
            return True
        tf_ns = self._tape.sub_tapes[tf_idx].tf_ns
        return _is_timeframe_boundary(batch.ts_event, tf_ns) and bool(
            np.any(self._tape.has_init_bar[tf_idx])
        )

    def naughty_step_timeframe(self, tf_idx: int, batch: FlushBatch) -> None:
        tape = self._tape
        ohlcv_tf = tape.ohlcv[tf_idx]
        ts_ev = batch.ts_event
        tape.ts_box[0] = ts_ev
        bars = batch.bars
        apply_bar_freshness_step(
            tape=tape,
            tf_idx=tf_idx,
            missing_bar=self._missing_bar,
            ffill_limit=self._ffill_limit,
            has_bar_fn=lambda sym_i: (tf_idx, sym_i) in bars,
            on_fresh=lambda sym_i: _write_ohlcv_row(
                tape, tf_idx, sym_i, *bars[(tf_idx, sym_i)], ts_event=ts_ev
            ),
            on_active=(
                (
                    lambda sym_i: populate_aux_for_step(
                        tape=tape,
                        aux_series=self._aux_series,
                        live_aux_by_tf_sym=self._live_aux_by_tf_sym,
                        tf_idx=tf_idx,
                        sym_i=sym_i,
                        ts_event=ts_ev,
                        ohlcv_tf=ohlcv_tf,
                    )
                )
                if tape.aux_name_to_col
                else None
            ),
        )
        tape.sub_tapes[tf_idx].step(tape.fbuf, tape.bbuf, ohlcv_tf, tape.step_active[tf_idx])

    def naughty_notify_portfolio_bar(self, ts_event: int) -> None:
        model = self._portfolio_model
        if model is None:
            return
        has_hist = self._model_history_window > 0
        bar_history = self._bar_history
        bars_snap: dict[str, BarSnapshot] = {}
        aux_snap: dict[str, Mapping[str, float]] = {}

        def _record(sym: str, snap: BarSnapshot, aux_proxy: Mapping[str, float]) -> None:
            bars_snap[sym] = snap
            aux_snap[sym] = aux_proxy
            if has_hist:
                bar_history[sym].append(BarHistoryEntry(ts_event=ts_event, bar=snap, aux=aux_proxy))

        precomp = self._precomp
        if precomp.active and precomp.row >= 0 and precomp.model_base_cols:
            row = precomp.row
            row_has_aux = (
                bool(precomp.model_aux_has_any[row]) if precomp.model_aux_has_any else False
            )
            for col in precomp.model_base_cols:
                if not col.active_col[row]:
                    continue
                snap = BarSnapshot(
                    open=col.open_col[row],
                    high=col.high_col[row],
                    low=col.low_col[row],
                    close=col.close_col[row],
                    volume=col.vol_col[row],
                    is_ffilled=col.ffilled_col[row],
                )
                sym_aux = (
                    {sn: val for sn, cl in col.aux_pairs if _isfinite(val := cl[row])}
                    if row_has_aux
                    else {}
                )
                _record(col.symbol, snap, frozendict(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP)
        else:
            tape = self._tape
            base_idx = tape.base_tf_idx
            ohlcv_base, active_base, ffilled_base, _ = precomp.base_step_arrays(tape)
            aux_cols = tape.aux_name_to_col
            for sym_i in tape.sub_tapes[base_idx].sym_indices:
                if not active_base[sym_i]:
                    continue
                snap = _bar_snapshot_from_row(
                    ohlcv_base, sym_i, is_ffilled=bool(ffilled_base[sym_i])
                )
                _record(
                    tape.all_symbols[sym_i],
                    snap,
                    _extract_sym_aux_frozen(aux_cols, ohlcv_base, sym_i),
                )

        bars_frozen = frozendict(bars_snap)
        aux_frozen = frozendict(aux_snap)
        self._last_model_bar_ts = ts_event
        self._last_model_bars = bars_frozen
        self._last_model_aux = aux_frozen
        model.on_bar(ts_event, bars_frozen, aux_frozen)

    def naughty_build_portfolio_context(
        self,
        ts_event: int,
        *,
        equity: float,
        signed_qtys: np.ndarray | None = None,
        actual_weights: np.ndarray | None = None,
    ) -> PortfolioContext:
        return self._valuation.build_portfolio_context(
            ts_event,
            tape=self._tape,
            precomp=self._precomp,
            equity=equity,
            last_model_bar_ts=self._last_model_bar_ts,
            last_model_bars=self._last_model_bars,
            last_model_aux=self._last_model_aux,
            bar_history=self._bar_history,
            model_history_window=self._model_history_window,
            signed_qtys=signed_qtys,
            actual_weights=actual_weights,
        )

    def naughty_finalize_base_step(self, ts_event: int, *, allow_orders: bool) -> None:
        precomp = self._precomp
        val = self._valuation
        # Ultra-fast flat no-signal path for precomputed Mode A (single- and multi-asset)
        if (
            allow_orders
            and self._risk_guard is None
            and self._run_phase is _RunPhase.ACTIVE
            and precomp.active
            and self._plan.mode is StrategyMode.MODE_A
            and (flat_cash := val.cached_flat_cash) is not None
            and not val.open_inst_ids
        ):
            row = precomp.row
            if row >= 0 and not precomp.any_flat_entry[row] and self._mode_a.is_all_flat_ready():
                if self._watch_items:
                    cols = self._watched_cols
                    ts_col = cols["ts_event"]
                    sym_col = cols["symbol"]
                    for sym_i, sym in enumerate(self._tradable_symbols):
                        ts_col.append(ts_event)
                        sym_col.append(sym)
                        for dst_col, src_cols in precomp.watch_cols:
                            dst_col.append(src_cols[sym_i][row])
                self._equity_ts.append(ts_event)
                self._equity_vals.append(flat_cash)
                return

        if self._portfolio_model is not None:
            self.naughty_notify_portfolio_bar(ts_event)

        if self._watch_items:
            self._record_watched(ts_event)

        if allow_orders:
            if self._risk_guard is not None:
                pre_eq = val.compute_portfolio_equity(
                    portfolio=self.portfolio,
                    cache=self.cache,
                    is_live=self._barrier.is_live,
                    cache_ts_event=ts_event,
                    tape=self._tape,
                    precomp=precomp,
                )
                self.naughty_evaluate_risk_equity(pre_eq, ts_event)
            self._executor.evaluate(ts_event, precomp=precomp, is_live=self._barrier.is_live)

        eq = (
            val.step_equity_val
            if val.step_equity_ts == ts_event
            else val.compute_portfolio_equity(
                portfolio=self.portfolio,
                cache=self.cache,
                is_live=self._barrier.is_live,
                cache_ts_event=ts_event,
                allow_flat_cache=True,
                tape=self._tape,
                precomp=precomp,
            )
        )
        if allow_orders and self._risk_guard is not None:
            self.naughty_evaluate_risk_equity(eq, ts_event)
        self._equity_ts.append(ts_event)
        self._equity_vals.append(eq)

    def naughty_process_flush_batch(self, batch: FlushBatch, *, allow_orders: bool) -> None:
        for htf_idx in self._tape.htf_indices_desc:
            if self.naughty_is_tf_coincident(htf_idx, batch):
                self.naughty_step_timeframe(htf_idx, batch)

        base_idx = self._tape.base_tf_idx
        if not self.naughty_is_tf_coincident(base_idx, batch):
            return
        self.naughty_step_timeframe(base_idx, batch)
        self.naughty_finalize_base_step(batch.ts_event, allow_orders=allow_orders)

    # --- Nautilus Lifecycle & Data Hooks ---

    def on_data(self, data: Any) -> None:
        """Consume causal ``AuxStreamUpdate`` messages (raw or wrapped in ``CustomData``)."""
        payload: Any = data.data if isinstance(data, CustomData) else data
        if isinstance(payload, AuxStreamUpdate):
            self.naughty_set_aux(
                payload.symbol,
                payload.values,
                timeframe=payload.timeframe,
                ts_event=payload.ts_event,
            )

    def _detect_live_clock(self) -> bool:
        if self._cfg.is_live is not None:
            return self._cfg.is_live
        clock_cls_name = type(self.clock).__name__
        if clock_cls_name == "LiveClock":
            return True
        if clock_cls_name == "TestClock":
            return False
        try:
            self.clock.set_time(int(self.clock.timestamp_ns()))
        except ValueError:
            return True
        return False

    def _venue_snapshot(self) -> VenueSnapshot:
        instruments: list[VenueInstrument] = []
        for iid in self._tradable_inst_ids:
            positions = self.cache.positions_open(
                instrument_id=iid, strategy_id=self.strategy_id
            )
            orders = self.cache.orders_open(
                instrument_id=iid, strategy_id=self.strategy_id
            )
            position = positions[0] if positions else None
            instruments.append(
                VenueInstrument(
                    instrument_id=iid,
                    net_position=float(self.portfolio.net_position(iid)),
                    average_entry_px=(
                        float(position.avg_px_open) if position is not None else None
                    ),
                    position_opened_ts_ns=(
                        _parse_opt_int(getattr(position, "ts_opened", None))
                        if position is not None
                        else None
                    ),
                    open_orders=tuple(
                        VenueOrder(
                            client_order_id=order.client_order_id,
                            order_type=order.order_type,
                            reduce_only=bool(order.is_reduce_only),
                        )
                        for order in orders
                    ),
                )
            )
        return VenueSnapshot(tuple(instruments))

    def _mode_a_recovery_context(self) -> ModeAContext:
        return ModeAContext(
            lifecycles=tuple(
                LifecycleView(
                    state=lfsm.ctx.state,
                    side=lfsm.ctx.side,
                    oco_side=lfsm.ctx.oco_side,
                    entry_order_id=lfsm.ctx.entry_order_id,
                    oco_entry_order_id=lfsm.ctx.oco_entry_order_id,
                    sl_order_id=lfsm.ctx.sl_order_id,
                    tp_order_id=lfsm.ctx.tp_order_id,
                    trail_order_id=lfsm.ctx.trail_order_id,
                    exit_order_id=lfsm.ctx.exit_order_id,
                    scale_out_order_id=lfsm.ctx.scale_out_order_id,
                    stop_phase=lfsm.ctx.stop_phase,
                    avg_entry_px=lfsm.ctx.avg_entry_px,
                    session_flatten=lfsm.session_flatten,
                )
                for lfsm in self._lifecycles
            ),
            now_ns=int(self.clock.timestamp_ns()),
        )

    def _mode_b_recovery_context(self) -> ModeBContext:
        ctx = self._rebalancer.ctx
        return ModeBContext(
            phase=ctx.phase,
            pending_p1_ids=frozenset(ctx.pending_p1_ids),
            pending_p2_ids=frozenset(ctx.pending_p2_ids),
            legs=tuple(
                LegStopView(
                    stop_close_order_id=leg.stop_close_order_id,
                    resting_stop_order_id=leg.resting_stop_order_id,
                )
                for leg in ctx.legs
            ),
        )

    def _reconcile_open_state(self) -> None:
        snapshot = self._venue_snapshot()
        if self._plan.mode is StrategyMode.MODE_B:
            reconcile_open_state(
                mode=self._plan.mode,
                snapshot=snapshot,
                mode_b_context=self._mode_b_recovery_context(),
                sink=self._rebalancer,
            )
            return
        reconcile_open_state(
            mode=self._plan.mode,
            snapshot=snapshot,
            mode_a_context=self._mode_a_recovery_context(),
            sink=_ModeARecoverySink(self._mode_a, self._precomp),
        )

    def _resolve_live_now_ns(self) -> int:
        try:
            ts = int(self.clock.timestamp_ns())
        except RuntimeError:
            ts = 0
        return ts if ts > 0 else time.time_ns()

    def _request_live_warmup_bars(self, bt: BarType) -> None:
        feed = self._bar_type_to_feed.get(bt)
        if feed is None:
            self.request_bars(bt)
            return
        sub = self._tape.sub_tapes[feed[0]]
        warmup = int(self._plan.warmup_by_tf.get(sub.timeframe, 0))
        if sub.tf_idx == self._tape.base_tf_idx:
            warmup = max(warmup, self._model_history_window)
        limit = max(warmup + max(5, warmup // 10), 10)
        now_ns = self._resolve_live_now_ns()
        start_ns = max(0, now_ns - limit * sub.tf_ns)
        start_dt = datetime.fromtimestamp(start_ns / 1_000_000_000, tz=UTC)
        self.request_bars(bt, start=start_dt, limit=limit)

    def on_start(self) -> None:
        if self._runtime_phase.started:
            raise RuntimeError(f"Cannot start strategy while {self._runtime_phase}.")
        self._runtime_phase = _RuntimePhase.STARTING
        try:
            self._start_runtime()
        except BaseException:
            self._runtime_phase = _RuntimePhase.STOPPED
            raise

    def _start_runtime(self) -> None:
        is_live = self._detect_live_clock()
        self._barrier.set_live_mode(is_live)
        if is_live:
            self._precomp.disable()
        try:
            self._valuation._strategy_id = self.strategy_id
            self._valuation.init_runtime_caches(cache=self.cache, portfolio=self.portfolio)
        except RuntimeError, AttributeError:
            # Strategy invoked outside a registered Trader (e.g. direct on_start unit tests)
            self._valuation.venue_meta_list = None
        self._reconcile_open_state()
        for bt in self._subscribe_bar_types:
            if self._runtime_phase is not _RuntimePhase.STARTING:
                return
            if is_live and bt not in self._pre_hydrated_bar_types:
                self._request_live_warmup_bars(bt)
            self.subscribe_bars(bt)
        if self._runtime_phase is _RuntimePhase.STARTING:
            self._runtime_phase = _RuntimePhase.RUNNING

    def on_historical_bars(self, bars: Sequence[Bar]) -> None:
        ingest_historical_warmup_bars(
            bars=bars,
            tape=self._tape,
            bar_type_to_feed=self._bar_type_to_feed,
            pre_hydrated_bar_types=self._pre_hydrated_bar_types,
            last_ref_bar_ts=self._last_ref_bar_ts,
            aux_series=self._aux_series,
            live_aux_by_tf_sym=self._live_aux_by_tf_sym,
            loaded_from_state=self._warmup_source is _WarmupSource.CHECKPOINT,
            loaded_last_flushed_ts=self._loaded_last_flushed_ts,
            portfolio_model=self._portfolio_model,
            bar_history=self._bar_history,
            model_history_window=self._model_history_window,
            bar_ts_resolver=self._resolve_bar_ts_ns if self._normalize_bar_ts else None,
        )

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar):
            self.on_historical_bars((data,))

    def on_stop(self) -> None:
        self._runtime_phase = _RuntimePhase.STOPPED
        precomp = self._precomp
        if precomp.phase is PrecomputePhase.COLLECTING:
            self._flush_precomp_ts(precomp.cur_ts, allow_orders=False)
        pending = self._barrier.flush_pending(self.clock)
        if pending is not None:
            self._dispatch_flush_batch(pending, allow_orders=False)
        sync_precomp_final_state_to_tape(precomp, self._tape)
        self._mode_b.cancel_all_timers()
        req = self._flatten_request_checker() if self._flatten_request_checker is not None else None
        if (
            self._cfg.flatten_on_stop and self._run_phase in (_RunPhase.ACTIVE, _RunPhase.HALTED)
        ) or req is not None:
            reason = (
                str(req.get("reason", "flatten_request"))
                if isinstance(req, Mapping)
                else "flatten_on_stop"
            )
            self.naughty_emergency_flatten(reason=reason, from_stop=True)

    def on_reset(self) -> None:
        self._tape.reset()
        self._barrier.reset()
        for lfsm in self._lifecycles:
            lfsm.ctx = LifecycleContext()
        self._order_to_tradable_idx.clear()
        self._executor.reset()
        self._rebalancer.reset()
        if self._risk_guard is not None:
            self._risk_guard.reset()
        self._run_phase = _RunPhase.ACTIVE
        self._halt_reason = None
        self._order_tca.clear()
        self._pos_realized_pnl_seen.clear()
        for k in (*_DIAGNOSTIC_KEYS, "universe_drop_exits"):
            self._diagnostics[k] = 0
        for col in self._watched_cols.values():
            col.clear()
        self._equity_ts = array("q")
        self._equity_vals = array("d")
        self._live_aux_by_tf_sym.clear()
        self._pre_hydrated_bar_types.clear()
        self._last_ref_bar_ts.clear()
        for stream in self._aux_series.values():
            stream.reset()
        for hist in self._bar_history.values():
            hist.clear()
        if self._portfolio_model is not None:
            self._portfolio_model.reset()
        self._mode_b.next_flatten_ns = None
        self._runtime_phase = _RuntimePhase.NEW
        self._warmup_source = _WarmupSource.FRESH
        self._loaded_last_flushed_ts = -1
        self._valuation.reset()
        self._last_model_bar_ts = -1
        self._last_model_bars = frozendict()
        self._last_model_aux = frozendict()
        self._precomp.reset_cursors()

    def on_save(self) -> dict[str, bytes]:
        return save_strategy_state(
            strategy_name=self._plan.strategy_name,
            plan=self._plan,
            tape=self._tape,
            precomp=self._precomp,
            barrier=self._barrier,
            tradable_symbols=self._tradable_symbols,
            lifecycles=self._lifecycles,
            rebalancer=self._rebalancer,
            mode_b_next_flatten_ns=self._mode_b.next_flatten_ns,
            diagnostics=self.naughty_diagnostics(),
            portfolio_model=self._portfolio_model,
            risk_guard=self._risk_guard,
            valuation=self._valuation,
            spec=self._spec,
            halted=self.is_halted,
            halt_reason=self._halt_reason,
        )

    def on_load(
        self, state: dict[str, bytes], *, transfer_from: CompiledTape | None = None
    ) -> None:
        loaded_ok, last_ts, mb_flat_ns, halted, halt_reason = load_strategy_state(
            state,
            plan=self._plan,
            tape=self._tape,
            barrier=self._barrier,
            tradable_symbols=self._tradable_symbols,
            lifecycles=self._lifecycles,
            order_to_tradable_idx=self._order_to_tradable_idx,
            rebalancer=self._rebalancer,
            diagnostics=self._diagnostics,
            portfolio_model=self._portfolio_model,
            risk_guard=self._risk_guard,
            valuation=self._valuation,
            spec=self._spec,
            transfer_from=transfer_from,
        )
        if not loaded_ok:
            return
        self._loaded_last_flushed_ts = last_ts
        self._mode_b.next_flatten_ns = mb_flat_ns
        self._run_phase = _RunPhase.HALTED if halted else _RunPhase.ACTIVE
        self._halt_reason = halt_reason if halted else None
        self._precomp.disable()
        self._valuation.invalidate_equity()
        self._warmup_source = _WarmupSource.CHECKPOINT

    # --- Bar Ingestion & Barrier Dispatch ---

    def _dispatch_flush_batch(self, batch: FlushBatch, *, allow_orders: bool) -> None:
        if self._precomp.active:
            self._process_precomputed_step(batch.ts_event, allow_orders=allow_orders)
        else:
            self.naughty_process_flush_batch(batch, allow_orders=allow_orders)

    def _process_precomputed_step(self, ts_event: int, *, allow_orders: bool) -> None:
        if self._precomp.advance_row(ts_event) is None:
            return
        self.naughty_finalize_base_step(ts_event, allow_orders=allow_orders)

    def _flush_precomp_ts(self, ts_event: int, *, allow_orders: bool) -> None:
        self._precomp.finish_timestamp()
        bctx = self._barrier.ctx
        bctx.last_flushed_ts_event = ts_event
        bctx.phase = BarrierPhase.FLUSHED
        self._process_precomputed_step(ts_event, allow_orders=allow_orders)

    def on_bar(self, bar: Bar) -> None:
        precomp = self._precomp
        phase = precomp.phase
        if phase in (PrecomputePhase.SCHEDULED, PrecomputePhase.COLLECTING):
            if bar.bar_type not in self._bar_type_to_feed:
                return
            ts_event = int(bar.ts_event)
            bctx = self._barrier.ctx
            if bctx.phase is not BarrierPhase.COLLECTING:
                # Flush any partially collected earlier timestamp before advancing or falling back
                if phase is PrecomputePhase.COLLECTING:
                    if ts_event == precomp.cur_ts:
                        if precomp.collect_bar(ts_event):
                            self._flush_precomp_ts(ts_event, allow_orders=True)
                        return
                    if ts_event < precomp.cur_ts:
                        self._barrier.late_bars += 1
                        return
                    self._flush_precomp_ts(precomp.cur_ts, allow_orders=True)

                if ts_event <= bctx.last_flushed_ts_event:
                    self._barrier.late_bars += 1
                    return
                precomp.begin_timestamp(ts_event)
                if precomp.phase is PrecomputePhase.COLLECTING:
                    if precomp.cur_expected == 1:
                        self._flush_precomp_ts(ts_event, allow_orders=True)
                    return

        feed = self._bar_type_to_feed.get(bar.bar_type)
        if feed is None:
            return
        tf_idx, sym_idx = feed
        ts_event = self._resolve_bar_ts_ns(bar, tf_idx)

        if self._single_feed:
            bctx = self._barrier.ctx
            if bctx.phase is not BarrierPhase.COLLECTING:
                if ts_event <= bctx.last_flushed_ts_event:
                    self._barrier.late_bars += 1
                    return
                bctx.last_flushed_ts_event = ts_event
                bctx.phase = BarrierPhase.FLUSHED
                if precomp.active:
                    self._process_precomputed_step(ts_event, allow_orders=True)
                    return
                self._step_single_feed_streaming(
                    ts_event, *_bar_ohlcv_tuple(bar), allow_orders=True
                )
                return

        ohlcv = (_NAN, _NAN, _NAN, _NAN, _NAN) if precomp.active else _bar_ohlcv_tuple(bar)
        batches = self._barrier.on_bar(
            tf_idx=tf_idx,
            sym_idx=sym_idx,
            ts_event=ts_event,
            ohlcv=ohlcv,
            now_ns=int(self.clock.timestamp_ns()),
            clock=self.clock,
            alert_cb=self._on_flush_alert,
        )
        for batch in batches:
            self._dispatch_flush_batch(batch, allow_orders=True)

    def _step_single_feed_streaming(
        self,
        ts_event: int,
        o_v: float,
        h_v: float,
        l_v: float,
        c_v: float,
        vol_v: float,
        *,
        allow_orders: bool,
    ) -> None:
        tape = self._tape
        ohlcv_tf = tape.ohlcv[0]
        active_tf = tape.step_active[0]
        _write_ohlcv_row(
            tape, 0, 0, o_v, h_v, l_v, c_v, vol_v, ts_event=ts_event, clear_missing=True
        )
        if ohlcv_tf.shape[1] > 5:
            ohlcv_tf[0, 5:] = _NAN
            populate_aux_for_step(
                tape=tape,
                aux_series=self._aux_series,
                live_aux_by_tf_sym=self._live_aux_by_tf_sym,
                tf_idx=0,
                sym_i=0,
                ts_event=ts_event,
                ohlcv_tf=ohlcv_tf,
            )
        active_tf[0] = True
        tape.ts_box[0] = ts_event
        tape.sub_tapes[0].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
        self.naughty_finalize_base_step(ts_event, allow_orders=allow_orders)

    def _on_flush_alert(self, event: TimeEvent) -> None:
        batch = self._barrier.on_alert(str(event.name), self.clock)
        if batch is not None:
            self._dispatch_flush_batch(batch, allow_orders=True)

    def _on_rebalance_timeout_alert(self, event: TimeEvent) -> None:
        self._mode_b.on_rebalance_timeout_alert(
            event, precomp=self._precomp, is_live=self._barrier.is_live
        )

    def _record_watched(self, ts_event: int) -> None:
        watch_items = self._watch_items
        if not watch_items:
            return
        cols = self._watched_cols
        ts_col = cols["ts_event"]
        sym_col = cols["symbol"]
        precomp = self._precomp
        if precomp.active and precomp.row >= 0:
            row = precomp.row
            w_cols = precomp.watch_cols
            for sym_i, sym in enumerate(self._tradable_symbols):
                ts_col.append(ts_event)
                sym_col.append(sym)
                for dst_col, src_cols in w_cols:
                    dst_col.append(src_cols[sym_i][row])
            return

        is_live_pub = self._barrier.is_live and self.is_running()
        fbuf = self._tape.fbuf
        bbuf = self._tape.bbuf
        for sym_i, sym in enumerate(self._tradable_symbols):
            ts_col.append(ts_event)
            sym_col.append(sym)
            rec: dict[str, Any] | None = (
                {"ts_event": ts_event, "symbol": sym} if is_live_pub else None
            )
            for w_name, sid, is_bool in watch_items:
                val = bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
                cols[w_name].append(val)
                if rec is not None:
                    rec[w_name] = val
            if rec is not None:
                self.publish_message(f"naughty.watch.{self._plan.strategy_name}", rec)

    # --- Nautilus Order & Position Event Callbacks ---

    def on_order_filled(self, event: OrderFilled) -> None:
        self._valuation.invalidate_equity()
        if self._risk_guard is not None:
            self._risk_guard.on_order_accepted()
        self._executor.on_order_filled(event, precomp=self._precomp, is_live=self._barrier.is_live)
        if (obs := self._observer) is not None:
            obs.on_order_filled(event, strategy=self)

    def _handle_terminal_nonfill_order(
        self,
        cid: ClientOrderId,
        inst_id: InstrumentId,
        *,
        is_rejected: bool = False,
        reason: str = "",
    ) -> None:
        self._executor.on_order_terminal(
            cid,
            inst_id,
            precomp=self._precomp,
            is_live=self._barrier.is_live,
            is_rejected=is_rejected,
            reason=reason,
        )

    def on_order_accepted(self, event: OrderAccepted) -> None:
        if self._risk_guard is not None:
            self._risk_guard.on_order_accepted()
        self._executor.on_order_accepted(event, precomp=self._precomp)

    def on_order_updated(self, event: OrderUpdated) -> None:
        self._executor.on_order_updated(event)

    def _record_order_rejection(
        self,
        event: OrderRejected | OrderDenied | OrderModifyRejected | OrderModifyDenied,
        *,
        event_name: str,
        pop_tca: bool = True,
    ) -> None:
        diag_key = (
            "order_denials"
            if event_name in ("order_denied", "order_modify_denied")
            else "order_rejections"
        )
        self._diagnostics[diag_key] += 1
        cid = event.client_order_id
        tca = self._order_tca.pop(cid, None) if pop_tca else self._order_tca.get(cid)
        reduce_only = bool(tca["reduce_only"]) if tca is not None else False
        order_context = str(tca["order_context"]) if tca is not None else None
        if not reduce_only:
            with contextlib.suppress(RuntimeError, AttributeError):
                ord_obj = self.cache.order(cid)
                if ord_obj is not None:
                    reduce_only = bool(getattr(ord_obj, "is_reduce_only", False))
        idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
        sym = self._tradable_symbols[idx] if idx is not None else str(event.instrument_id)
        reason = str(getattr(event, "reason", ""))
        ts_ev = int(getattr(event, "ts_event", 0))
        self._emit_risk_event(
            event_name,
            severity="critical" if reduce_only else "error",
            symbol=sym,
            client_order_id=str(cid),
            reason=reason,
            reduce_only=reduce_only,
            order_context=order_context,
            ts_event=ts_ev,
        )
        rg = self._risk_guard
        if rg is None:
            return
        trip = rg.on_order_rejected(
            ts_event=ts_ev,
            client_order_id=str(cid),
            reason=reason,
        )
        if trip is not None:
            self._handle_risk_trip(trip)

    def on_order_rejected(self, event: OrderRejected) -> None:
        self._handle_terminal_nonfill_order(
            event.client_order_id,
            event.instrument_id,
            is_rejected=True,
            reason=str(getattr(event, "reason", "")),
        )
        self._record_order_rejection(event, event_name="order_rejected")

    def on_order_denied(self, event: OrderDenied) -> None:
        self._handle_terminal_nonfill_order(
            event.client_order_id,
            event.instrument_id,
            is_rejected=True,
            reason=str(getattr(event, "reason", "")),
        )
        self._record_order_rejection(event, event_name="order_denied")

    def _handle_modify_failed(
        self, event: OrderModifyRejected | OrderModifyDenied, *, event_name: str
    ) -> None:
        self._executor.on_order_modify_failed(event.client_order_id, event.instrument_id)
        self._record_order_rejection(event, event_name=event_name, pop_tca=False)

    def on_order_modify_rejected(self, event: OrderModifyRejected) -> None:
        self._handle_modify_failed(event, event_name="order_modify_rejected")

    def on_order_modify_denied(self, event: OrderModifyDenied) -> None:
        self._handle_modify_failed(event, event_name="order_modify_denied")

    def on_order_canceled(self, event: OrderCanceled) -> None:
        self._order_tca.pop(event.client_order_id, None)
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_order_cancel_rejected(self, event: OrderCancelRejected) -> None:
        self._executor.on_order_cancel_rejected(event.client_order_id, event.instrument_id)

    def on_order_expired(self, event: OrderExpired) -> None:
        self._order_tca.pop(event.client_order_id, None)
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def _record_position_realized_pnl_delta(self, event: Any, *, closed: bool) -> None:
        if self._valuation.allocated_capital is None:
            return
        pos_id = getattr(event, "position_id", None) or getattr(event, "instrument_id", None)
        pos_key = str(pos_id) if pos_id is not None else ""
        raw_rpnl = getattr(event, "realized_pnl", None)
        if raw_rpnl is None:
            if closed and pos_key:
                self._pos_realized_pnl_seen.pop(pos_key, None)
            return
        rpnl = float(raw_rpnl.as_double() if hasattr(raw_rpnl, "as_double") else raw_rpnl)
        if not _isfinite(rpnl):
            return
        if closed:
            prev = self._pos_realized_pnl_seen.pop(pos_key, 0.0) if pos_key else 0.0
        else:
            prev = self._pos_realized_pnl_seen.get(pos_key, 0.0) if pos_key else 0.0
            if pos_key:
                self._pos_realized_pnl_seen[pos_key] = rpnl
        delta = rpnl - prev
        if delta != 0.0 and _isfinite(delta):
            self._valuation.record_strategy_realized_pnl(delta)

    def on_position_opened(self, event: PositionOpened) -> None:
        idx = self._valuation.on_position_opened(event, self._inst_id_to_tradable_idx)
        if idx is not None:
            self._record_position_realized_pnl_delta(event, closed=False)
        if (
            idx is not None
            and self._plan.mode is StrategyMode.MODE_B
            and not _isfinite(self._rebalancer.ctx.legs[idx].rebalance_px)
        ):
            self._rebalancer.ctx.legs[idx].rebalance_px = float(event.avg_px_open)
        if (obs := self._observer) is not None:
            obs.on_position_opened(event, strategy=self)

    def on_position_changed(self, event: PositionChanged) -> None:
        idx = self._valuation.on_position_changed(event, self._inst_id_to_tradable_idx)
        if idx is not None:
            self._record_position_realized_pnl_delta(event, closed=False)
        if self._plan.mode is StrategyMode.MODE_A and idx is not None:
            self._lifecycles[idx].ctx.avg_entry_px = float(event.avg_px_open)
        if (obs := self._observer) is not None:
            obs.on_position_changed(event, strategy=self)

    def on_position_closed(self, event: PositionClosed) -> None:
        idx, is_flat = self._valuation.on_position_closed(
            event, portfolio=self.portfolio, inst_id_to_idx=self._inst_id_to_tradable_idx
        )
        if idx is not None:
            self._record_position_realized_pnl_delta(event, closed=True)
        if (obs := self._observer) is not None:
            obs.on_position_closed(event, strategy=self)
        if self._plan.long_limit_slots or idx is None or not is_flat:
            return
        self._executor.cancel_lifecycle_orders(
            self._lifecycles[idx].ctx, track_canceling_entry_idx=idx
        )
        self._executor.handle_position_flat(
            idx,
            int(event.ts_event),
            precomp=self._precomp,
            is_live=self._barrier.is_live,
        )


def compile_strategy(
    strategy: Strategy,
    *,
    instruments: InstrumentsInput,
    timeframe: str,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    strategy_id: str | None = None,
    is_live: bool | None = None,
    reference_only: Sequence[str] = (),
    risk_limits: RiskLimits | None = None,
    flatten_on_stop: bool = False,
    allocated_capital: float | None = None,
    isolate_positions: bool = False,
    _plan: StrategyPlan | None = None,
) -> NaughtyStrategy:
    """Compile an immutable ``Strategy`` into a native ``NaughtyStrategy``."""
    if not isinstance(strategy, Strategy):
        raise InvalidExprError(
            f"compile_strategy() expects a Strategy instance, got {type(strategy).__name__!r}."
        )
    if missing_bar not in ("ffill", "skip"):
        raise InvalidExprError(f"missing_bar must be 'ffill' or 'skip', got {missing_bar!r}.")
    resolved_ffill_limit = resolve_ffill_limit(ffill_limit, timeframe)
    if stale_position not in ("flatten", "hold"):
        raise InvalidExprError(
            f"stale_position must be 'flatten' or 'hold', got {stale_position!r}."
        )
    _require_nonneg_int(sync_grace_ms, "sync_grace_ms")
    _require_nonneg_int(rebalance_timeout_ms, "rebalance_timeout_ms")
    if is_live is not None and not isinstance(is_live, bool):
        raise InvalidExprError(f"is_live must be bool | None, got {is_live!r}.")
    if risk_limits is not None and not isinstance(risk_limits, RiskLimits):
        raise InvalidExprError(
            f"risk_limits must be RiskLimits | None, got {type(risk_limits).__name__!r}."
        )
    if not isinstance(flatten_on_stop, bool):
        raise InvalidExprError(f"flatten_on_stop must be bool, got {flatten_on_stop!r}.")
    if not isinstance(isolate_positions, bool):
        raise InvalidExprError(f"isolate_positions must be bool, got {isolate_positions!r}.")
    if allocated_capital is not None:
        if (
            isinstance(allocated_capital, bool)
            or not isinstance(allocated_capital, int | float)
            or not _isfinite(float(allocated_capital))
            or float(allocated_capital) <= 0.0
        ):
            raise InvalidExprError(
                f"allocated_capital must be a positive finite float, got {allocated_capital!r}."
            )
        allocated_capital = float(allocated_capital)

    plan = (
        _plan
        if _plan is not None
        else strategy.inspect(
            timeframe=timeframe,
            instruments=instruments,
            reference_only=reference_only,
        )
    )
    oms_type = OmsType.NETTING
    if plan.long_limit_slots and (is_live or len(plan.tradable_symbols or ()) != 1):
        raise CompilationError("A long limit ladder currently requires a single-symbol backtest.")
    resolved_sid: StrategyId | None = None
    if strategy_id is not None:
        if not isinstance(strategy_id, str) or not strategy_id.strip():
            raise InvalidExprError(f"strategy_id must be a non-empty string, got {strategy_id!r}.")
        sid_str = strategy_id if "-" in strategy_id else f"{strategy_id}-001"
        resolved_sid = StrategyId(sid_str)

    cfg = NaughtyStrategyConfig(
        timeframe=timeframe,
        missing_bar=missing_bar,
        ffill_limit=resolved_ffill_limit,
        stale_position=stale_position,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        is_live=is_live,
        risk_limits=risk_limits,
        flatten_on_stop=flatten_on_stop,
        allocated_capital=allocated_capital,
        isolate_positions=isolate_positions,
        strategy_id=resolved_sid,
        oms_type=oms_type,
        manage_contingent_orders=True,
        manage_gtd_expiry=True,
    )
    runtime_cls = strategy.runtime_cls if strategy.runtime_cls is not None else NaughtyStrategy
    return runtime_cls(config=cfg, strategy_spec=strategy, plan=plan)
