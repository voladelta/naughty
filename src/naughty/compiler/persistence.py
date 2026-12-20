"""Strategy state serialization, restoration, and live open-state reconciliation."""

import dataclasses
import hashlib
import math
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol
lazy import base64
lazy import json
lazy from collections.abc import Callable, Mapping
lazy from datetime import UTC, datetime

lazy import numpy as np
lazy from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, OrderType, StrategyId

from naughty.expr import Expr, NaughtyError
lazy from naughty.compiler._primitives import (
    _DIAGNOSTIC_KEYS,
    _QTY_EPS,
    _STATE_BLOB_KEY,
    _decode_opt_float,
    _encode_opt_float,
    _next_flatten_ts_ns,
    _parse_opt_int,
)
lazy from naughty.compiler.barrier import BarrierFSM, BarrierPhase
lazy from naughty.compiler.hydration import sync_timeframe_bridges
lazy from naughty.compiler.invariants import (
    check_mode_a_lifecycle_invariant,
    check_mode_b_rebalancer_invariant,
)
lazy from naughty.compiler.lifecycle import (
    LifecycleContext,
    LifecycleFSM,
    LifecycleState,
    StopPhase,
)
lazy from naughty.compiler.precompute import PrecomputedTapeState, sync_precomp_final_state_to_tape
lazy from naughty.compiler.rebalancer import RebalancePhase, RebalancerFSM
lazy from naughty.compiler.risk import RiskGuard
lazy from naughty.compiler.tape import CompiledTape
lazy from naughty.compiler.valuation import _PortfolioValuation
lazy from naughty.portfolio import PortfolioModel
lazy from naughty.strategy import StrategyMode, StrategyPlan
lazy from naughty.strategy.plan import _ROOT_SLOT_SPECS

# Both constants describe one checkpoint format: the outer envelope and the inner strategy
# state blob. They live together so a format bump is a single change.
STRATEGY_STATE_VERSION: Final[int] = 2
STRATEGY_STATE_ENVELOPE_VERSION: Final[int] = 2


class CheckpointCompatibilityError(NaughtyError, ValueError):
    """Raised when a persisted strategy checkpoint is incompatible with the compiled strategy."""


def _canonicalize_for_hash(val: Any) -> Any:
    """Convert an arbitrary AST/spec field value into a deterministic JSON-serializable form."""
    if val is None or isinstance(val, bool | int | str):
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return "__NaN__"
        if math.isinf(val):
            return "__Inf__" if val > 0 else "__-Inf__"
        return 0.0 if val == 0.0 else val
    if isinstance(val, Enum):
        return [type(val).__qualname__, val.value]
    if isinstance(val, Expr):
        return _canonicalize_expr_shallow(val)
    if isinstance(val, tuple | list):
        return [_canonicalize_for_hash(v) for v in val]
    if isinstance(val, frozenset | set):
        encoded = [_canonicalize_for_hash(v) for v in val]
        encoded.sort(key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False))
        return encoded
    if isinstance(val, Mapping):
        return {
            str(k): _canonicalize_for_hash(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        return {
            "__dc__": type(val).__qualname__,
            **{
                f.name: _canonicalize_for_hash(getattr(val, f.name))
                for f in dataclasses.fields(val)
                if f.compare
            },
        }
    if callable(val):
        mod = getattr(val, "__module__", "")
        qual = getattr(val, "__qualname__", getattr(val, "__name__", type(val).__qualname__))
        return f"fn:{mod}.{qual}"
    return f"{type(val).__qualname__}:{val!r}"


def _canonicalize_expr_shallow(expr: Expr[Any]) -> dict[str, Any]:
    """Serialize one AST node's operator identity & non-Expr parameters deterministically.

    Child ``Expr`` references are omitted because ``SlotSpec.child_slots`` already encodes
    exact DAG wiring.
    """
    fields_out: dict[str, Any] = {}
    if dataclasses.is_dataclass(expr):
        for f in dataclasses.fields(expr):
            if not f.compare:
                continue
            fval = getattr(expr, f.name)
            if isinstance(fval, Expr):
                continue
            if isinstance(fval, tuple) and fval and all(isinstance(x, Expr) for x in fval):
                fields_out[f.name] = f"<exprs:{len(fval)}>"
                continue
            fields_out[f.name] = _canonicalize_for_hash(fval)
    return {
        "op": f"{type(expr).__module__}.{type(expr).__qualname__}",
        "params": fields_out,
    }


def _canonicalize_spec_value(val: Any) -> Any:
    """Deterministically serialize Strategy rule metadata (non-Expr fields) for fingerprinting."""
    if val is None or isinstance(val, bool | int | str):
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return "__nan__"
        if math.isinf(val):
            return "__inf__" if val > 0 else "__-inf__"
        return val
    if isinstance(val, Expr):
        return "__expr__"
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, type):
        return f"{val.__module__}.{val.__qualname__}"
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        type_name = type(val).__qualname__
        out: dict[str, Any] = {"__type__": type_name}
        for f in dataclasses.fields(val):
            if f.name == "portfolio_model":
                continue
            out[f.name] = _canonicalize_spec_value(getattr(val, f.name))
        return out
    if isinstance(val, Mapping):
        return {
            str(k): _canonicalize_spec_value(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(val, tuple | list):
        return [_canonicalize_spec_value(v) for v in val]
    if isinstance(val, set | frozenset):
        items = [_canonicalize_spec_value(v) for v in val]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    return f"{type(val).__module__}.{type(val).__qualname__}"


def compute_plan_fingerprint(
    plan: StrategyPlan,
    tape: CompiledTape,
    *,
    portfolio_model: PortfolioModel | None = None,
    spec: Any = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of the compiled AST/slot plan layout.

    The fingerprint is invariant across process restarts (independent of ``PYTHONHASHSEED``)
    and across dynamic universe symbol additions/removals, while changing whenever strategy
    name, mode, timeframes, aux streams, slot indices/expressions, root slot bindings,
    rule semantics (stop/order/sizing/rebalance/session specs), or portfolio model change.
    """
    slots_payload = [
        [
            slot.slot_id,
            _canonicalize_expr_shallow(slot.expr),
            list(slot.child_slots),
            slot.symbol_scope,
            slot.tf_scope,
            slot.dtype.value,
            bool(slot.is_per_symbol),
            bool(slot.is_cs),
            slot.uni_mask_slot,
        ]
        for slot in plan.slots
    ]
    roots_payload: dict[str, Any] = {
        key: getattr(plan, f"{key}_slot") for _, key in _ROOT_SLOT_SPECS
    }
    roots_payload["leg_weight_slots"] = sorted(plan.leg_weight_slots.items())
    roots_payload["watch_slots"] = sorted(plan.watch_slots.items())

    model_sig: Any = None
    if portfolio_model is not None:
        m_cls = f"{type(portfolio_model).__module__}.{type(portfolio_model).__qualname__}"
        sleeves_raw = getattr(portfolio_model, "sleeves", None)
        if isinstance(sleeves_raw, tuple | list):
            model_sig = {
                "class": m_cls,
                "sleeves": [
                    (
                        str(getattr(s, "name", "")),
                        str(getattr(s, "timeframe", None)),
                        f"{type(getattr(s, 'model', None)).__module__}."
                        f"{type(getattr(s, 'model', None)).__qualname__}",
                    )
                    for s in sleeves_raw
                ],
            }
        else:
            model_sig = {"class": m_cls}

    canonical = {
        "strategy_name": plan.strategy_name,
        "mode": plan.mode.value,
        "base_timeframe": plan.base_timeframe,
        "timeframes": [sub.timeframe for sub in tape.sub_tapes],
        "aux_columns": sorted(tape.aux_name_to_col.items()),
        "entry_conflict": plan.entry_conflict_policy.value,
        "slots": slots_payload,
        "roots": roots_payload,
        "portfolio_model": model_sig,
        "rule_spec": _canonicalize_spec_value(spec) if spec is not None else None,
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


def _validate_2d_array(
    raw: object,
    *,
    field_name: str,
    expected_rows: int,
    expected_cols: int,
) -> list[list[Any]]:
    if not isinstance(raw, list) or len(raw) != expected_rows:
        got_rows = len(raw) if isinstance(raw, list) else type(raw).__name__
        raise CheckpointCompatibilityError(
            f"Checkpoint field {field_name!r} row dimension mismatch: "
            f"expected {expected_rows}, got {got_rows}."
        )
    for r_i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != expected_cols:
            got_cols = len(row) if isinstance(row, list) else type(row).__name__
            raise CheckpointCompatibilityError(
                f"Checkpoint field {field_name!r} row {r_i} column dimension mismatch: "
                f"expected {expected_cols}, got {got_cols}."
            )
    return raw


def _load_2d_array(
    raw: object,
    target: np.ndarray,
    cast_fn: Callable[[Any], Any],
    *,
    field_name: str = "array",
    col_map: tuple[int | None, ...] | None = None,
    saved_cols: int | None = None,
) -> None:
    exp_rows = int(target.shape[0])
    exp_cols = int(saved_cols) if saved_cols is not None else int(target.shape[1])
    rows = _validate_2d_array(
        raw,
        field_name=field_name,
        expected_rows=exp_rows,
        expected_cols=exp_cols,
    )
    if col_map is not None:
        for r_i, row in enumerate(rows):
            for dst_c, src_c in enumerate(col_map):
                if src_c is not None:
                    target[r_i, dst_c] = cast_fn(row[src_c])
        return
    for r_i, row in enumerate(rows):
        for c_i, v in enumerate(row):
            target[r_i, c_i] = cast_fn(v)


# ---------------------------------------------------------------------------
# Checkpoint sections
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class CheckpointContext:
    """Everything a checkpoint section may need, for either save or restore.

    Sections read the components they own from this context. Restore results are written
    back onto it (``last_flushed_ts``, ``halted``, ...) so the caller never unpacks a long
    positional tuple of section-specific values.
    """

    plan: StrategyPlan
    tape: CompiledTape
    barrier: BarrierFSM | None = None
    tradable_symbols: tuple[str, ...] = ()
    lifecycles: tuple[LifecycleFSM, ...] = ()
    rebalancer: RebalancerFSM | None = None
    diagnostics: dict[str, int] | None = None
    portfolio_model: PortfolioModel | None = None
    risk_guard: RiskGuard | None = None
    valuation: _PortfolioValuation | None = None
    order_to_tradable_idx: dict[ClientOrderId, int] | None = None
    # Remapping decisions owned by the envelope codec.
    saved_all_symbols: tuple[str, ...] = ()
    saved_tradable_symbols: tuple[str, ...] = ()
    col_map: tuple[int | None, ...] | None = None
    saved_cols: int | None = None
    tradable_lane_map: tuple[int | None, ...] | None = None
    # Restore results.
    last_flushed_ts: int = -1
    mode_b_next_flatten_ns: int | None = None
    halted: bool = False
    halt_reason: str | None = None
    lifecycle_contexts: Mapping[str, LifecycleContext] = dataclasses.field(default_factory=dict)


class CheckpointSection(Protocol):
    """One stateful component's slice of the strategy checkpoint."""

    name: str

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]: ...

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None: ...

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None: ...


def _required_section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise CheckpointCompatibilityError(f"Missing or invalid checkpoint section {key!r}.")
    return value


def _optional_section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CheckpointCompatibilityError(f"Invalid checkpoint section {key!r}.")
    return value


class BarrierSection:
    """Barrier bookkeeping (last flushed event timestamp)."""

    name = "barrier"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        assert ctx.barrier is not None
        return {"last_flushed_ts_event": ctx.barrier.ctx.last_flushed_ts_event}

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        last_ts = raw.get("last_flushed_ts_event")
        if isinstance(last_ts, bool) or not isinstance(last_ts, int):
            raise CheckpointCompatibilityError("Invalid last_flushed_ts_event in checkpoint.")
        ctx.last_flushed_ts = last_ts

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        assert ctx.barrier is not None
        ctx.barrier.ctx.last_flushed_ts_event = ctx.last_flushed_ts
        if ctx.last_flushed_ts >= 0:
            ctx.barrier.ctx.phase = BarrierPhase.FLUSHED


def _tape_array_specs(
    tape: CompiledTape,
) -> tuple[tuple[str, np.ndarray, Callable[[Any], Any]], ...]:
    return (
        ("prev_close", tape.prev_close, _decode_opt_float),
        ("has_init_bar", tape.has_init_bar, bool),
        ("step_active", tape.step_active, bool),
        ("missing_streak", tape.missing_streak, int),
        ("bar_is_ffilled", tape.bar_is_ffilled, bool),
        ("stale_expired", tape.stale_expired, bool),
        ("active_age", tape.active_age, int),
        ("first_valid_ts_ns", tape.first_valid_ts_ns, int),
        ("valid_bars_seen", tape.valid_bars_seen, int),
    )


class TapeArraysSection:
    """The compiled tape's rolling per-symbol arrays."""

    name = "tape_arrays"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        out: dict[str, Any] = {}
        for field_name, target, _ in _tape_array_specs(ctx.tape):
            if field_name == "prev_close":
                out[field_name] = [
                    [_encode_opt_float(float(v)) for v in row] for row in target.tolist()
                ]
            else:
                out[field_name] = target.tolist()
        return out

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        exp_rows = int(ctx.tape.prev_close.shape[0])
        exp_cols = (
            int(ctx.saved_cols) if ctx.saved_cols is not None else int(ctx.tape.prev_close.shape[1])
        )
        for field_name, _, _ in _tape_array_specs(ctx.tape):
            _validate_2d_array(
                raw.get(field_name),
                field_name=field_name,
                expected_rows=exp_rows,
                expected_cols=exp_cols,
            )

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        for field_name, target_arr, cast_fn in _tape_array_specs(ctx.tape):
            _load_2d_array(
                raw.get(field_name),
                target_arr,
                cast_fn,
                field_name=field_name,
                col_map=ctx.col_map,
                saved_cols=ctx.saved_cols,
            )


class StatefulSlotsSection:
    """Stateful expression slots (latches, cooldowns, session ranges, UDFs, universes)."""

    name = "stateful_slots"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        return ctx.tape.dump_stateful_slots()

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        tape = ctx.tape
        for key, exec_map in (
            ("hold_latches", tape.hold_execs),
            ("cooldown_states", tape.cooldown_execs),
            ("value_when_latches", tape.value_when_execs),
            ("session_range_states", tape.session_range_execs),
            ("udf_states", tape.udf_execs),
            ("universe_select_states", tape.universe_select_execs),
        ):
            section = raw.get(key)
            if not isinstance(section, Mapping) or section.keys() != {str(sid) for sid in exec_map}:
                raise CheckpointCompatibilityError(
                    f"Checkpoint section {key!r} must contain exactly slot_ids {sorted(exec_map)}."
                )

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        try:
            ctx.tape.load_stateful_slots(raw, strict=True, tradable_lane_map=ctx.tradable_lane_map)
        except (ValueError, KeyError, TypeError) as exc:
            raise CheckpointCompatibilityError(str(exc)) from exc
        sync_timeframe_bridges(ctx.tape)


class LifecyclesSection:
    """Mode A per-symbol order/position lifecycles."""

    name = "lifecycles"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        return {
            "lifecycles": {
                sym: lfsm.ctx.to_dict()
                for sym, lfsm in zip(ctx.tradable_symbols, ctx.lifecycles, strict=True)
            }
        }

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        lc_map = raw.get("lifecycles")
        if not isinstance(lc_map, Mapping) or lc_map.keys() != set(ctx.saved_tradable_symbols):
            raise CheckpointCompatibilityError("Invalid checkpoint lifecycles.")
        try:
            ctx.lifecycle_contexts = {
                sym: LifecycleContext.from_dict(lc_map[sym]) for sym in ctx.saved_tradable_symbols
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCompatibilityError(f"Invalid checkpoint lifecycle: {exc}") from exc

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        assert ctx.order_to_tradable_idx is not None
        ctx.order_to_tradable_idx.clear()
        for idx, (sym, lfsm) in enumerate(zip(ctx.tradable_symbols, ctx.lifecycles, strict=True)):
            saved = ctx.lifecycle_contexts.get(sym)
            if saved is None:
                continue
            lfsm.ctx = saved
            for cid in lfsm.ctx.tracked_order_ids():
                ctx.order_to_tradable_idx[cid] = idx


class RebalancerSection:
    """Mode B rebalancer state."""

    name = "rebalancer"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        assert ctx.rebalancer is not None
        return {"rebalancer": ctx.rebalancer.ctx.to_dict()}

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        _required_section(raw, "rebalancer")

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        assert ctx.rebalancer is not None
        ctx.rebalancer.ctx.load_from_dict(
            _required_section(raw, "rebalancer"), lane_map=ctx.tradable_lane_map
        )
        ctx.rebalancer.rebuild_stop_index()


class ModeBFlattenSection:
    """Pending Mode B flatten deadline."""

    name = "mode_b_flatten"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        return {"mode_b_next_flatten_ns": ctx.mode_b_next_flatten_ns}

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        if "mode_b_next_flatten_ns" not in raw:
            raise CheckpointCompatibilityError("Missing mode_b_next_flatten_ns in checkpoint.")
        try:
            ctx.mode_b_next_flatten_ns = _parse_opt_int(raw["mode_b_next_flatten_ns"])
        except (TypeError, ValueError) as exc:
            raise CheckpointCompatibilityError(
                f"Invalid mode_b_next_flatten_ns in checkpoint: {exc}"
            ) from exc

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        return None


class DiagnosticsSection:
    """Runtime diagnostic counters."""

    name = "diagnostics"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        return {"diagnostics": dict(ctx.diagnostics or {})}

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        _required_section(raw, "diagnostics")

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        diag_raw = _required_section(raw, "diagnostics")
        diagnostics = ctx.diagnostics
        if diagnostics is None:
            return
        for k in (*_DIAGNOSTIC_KEYS, "universe_drop_exits"):
            if k in diag_raw:
                diagnostics[k] = int(diag_raw[k])
        if ctx.barrier is not None:
            ctx.barrier.late_bars = diagnostics["late_bars"]


class _OptionalOwnerSection:
    """Base for sections whose payload is required only when the owner is present."""

    name: str = ""
    key: str = ""

    def _owner(self, ctx: CheckpointContext) -> Any:
        raise NotImplementedError

    def _save(self, owner: Any) -> Mapping[str, Any]:
        raise NotImplementedError

    def _load(self, owner: Any, raw: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        owner = self._owner(ctx)
        return {} if owner is None else {self.key: self._save(owner)}

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        if self._owner(ctx) is None:
            _optional_section(raw, self.key)
        else:
            _required_section(raw, self.key)

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        owner = self._owner(ctx)
        if owner is not None:
            self._load(owner, _required_section(raw, self.key))


class PortfolioModelSection(_OptionalOwnerSection):
    name = "portfolio_model"
    key = "portfolio_model"

    def _owner(self, ctx: CheckpointContext) -> Any:
        return ctx.portfolio_model

    def _save(self, owner: Any) -> Mapping[str, Any]:
        return owner.save_state()

    def _load(self, owner: Any, raw: Mapping[str, Any]) -> None:
        owner.load_state(raw)


class RiskGuardSection(_OptionalOwnerSection):
    name = "risk_guard"
    key = "risk_guard"

    def _owner(self, ctx: CheckpointContext) -> Any:
        return ctx.risk_guard

    def _save(self, owner: Any) -> Mapping[str, Any]:
        return owner.to_dict()

    def _load(self, owner: Any, raw: Mapping[str, Any]) -> None:
        owner.load_from_dict(raw)


class ValuationSection(_OptionalOwnerSection):
    name = "valuation"
    key = "valuation"

    def _owner(self, ctx: CheckpointContext) -> Any:
        return ctx.valuation

    def _save(self, owner: Any) -> Mapping[str, Any]:
        return owner.save_state()

    def _load(self, owner: Any, raw: Mapping[str, Any]) -> None:
        owner.load_state(raw)


class HaltSection:
    """Durable manual/disconnect halt flag and reason."""

    name = "halt"

    def save_checkpoint(self, ctx: CheckpointContext) -> Mapping[str, Any]:
        if not ctx.halted:
            return {}
        out: dict[str, Any] = {"halted": True}
        if ctx.halt_reason:
            out["halt_reason"] = str(ctx.halt_reason)
        return out

    def validate_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        halted = raw.get("halted", False)
        if not isinstance(halted, bool):
            raise CheckpointCompatibilityError("Invalid halted flag in checkpoint.")
        raw_reason = raw.get("halt_reason")
        if raw_reason is not None and not isinstance(raw_reason, str):
            raise CheckpointCompatibilityError("Invalid halt_reason in checkpoint.")
        ctx.halted = halted
        ctx.halt_reason = raw_reason if halted and raw_reason else None

    def load_checkpoint(self, raw: Mapping[str, Any], ctx: CheckpointContext) -> None:
        return None


_CHECKPOINT_SECTIONS: Final[tuple[CheckpointSection, ...]] = (
    BarrierSection(),
    TapeArraysSection(),
    StatefulSlotsSection(),
    LifecyclesSection(),
    RebalancerSection(),
    ModeBFlattenSection(),
    DiagnosticsSection(),
    PortfolioModelSection(),
    RiskGuardSection(),
    ValuationSection(),
    HaltSection(),
)


def save_strategy_state(
    *,
    strategy_name: str,
    plan: StrategyPlan,
    tape: CompiledTape,
    precomp: PrecomputedTapeState,
    barrier: BarrierFSM,
    tradable_symbols: tuple[str, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    rebalancer: RebalancerFSM,
    mode_b_next_flatten_ns: int | None,
    diagnostics: dict[str, int],
    portfolio_model: PortfolioModel | None,
    risk_guard: RiskGuard | None = None,
    valuation: _PortfolioValuation | None = None,
    spec: Any = None,
    halted: bool = False,
    halt_reason: str | None = None,
) -> dict[str, bytes]:
    sync_precomp_final_state_to_tape(precomp, tape)
    plan_hash = compute_plan_fingerprint(plan, tape, portfolio_model=portfolio_model, spec=spec)
    ctx = CheckpointContext(
        plan=plan,
        tape=tape,
        barrier=barrier,
        tradable_symbols=tradable_symbols,
        lifecycles=lifecycles,
        rebalancer=rebalancer,
        diagnostics=diagnostics,
        portfolio_model=portfolio_model,
        risk_guard=risk_guard,
        valuation=valuation,
        mode_b_next_flatten_ns=mode_b_next_flatten_ns,
        halted=halted,
        halt_reason=halt_reason,
    )
    payload: dict[str, Any] = {
        "version": STRATEGY_STATE_VERSION,
        "strategy_name": strategy_name,
        "timeframe": plan.base_timeframe,
        "timeframes": [sub.timeframe for sub in tape.sub_tapes],
        "all_symbols": list(tape.all_symbols),
        "tradable_symbols": list(tradable_symbols),
        "plan_hash": plan_hash,
    }
    for section in _CHECKPOINT_SECTIONS:
        payload.update(section.save_checkpoint(ctx))
    return {_STATE_BLOB_KEY: json.dumps(payload, allow_nan=False).encode()}


def _build_symbol_remap(
    saved_symbols: list[str],
    current_symbols: tuple[str, ...],
) -> tuple[int | None, ...]:
    saved_idx = {sym: i for i, sym in enumerate(saved_symbols)}
    return tuple(saved_idx.get(sym) for sym in current_symbols)


def transfer_tape_market_data(source: CompiledTape, target: CompiledTape) -> None:
    """Carry shared-symbol rolling OHLCV columns onto a remapped tape.

    Part of the explicit remap/transfer mode: after a plan rebuild the checkpoint restores
    strategy state by symbol, and this carries the market-data columns the checkpoint does
    not own.
    """
    for tf_i, old_ohlcv in enumerate(source.ohlcv):
        if tf_i >= len(target.ohlcv):
            break
        new_ohlcv = target.ohlcv[tf_i]
        n_cols = min(old_ohlcv.shape[1], new_ohlcv.shape[1])
        for old_sym_i, sym in enumerate(source.all_symbols):
            new_sym_i = target.sym_to_idx.get(sym)
            if new_sym_i is not None:
                new_ohlcv[new_sym_i, :n_cols] = old_ohlcv[old_sym_i, :n_cols]


@dataclasses.dataclass(frozen=True, slots=True)
class PlanCheckpointHeader:
    """Plan identity and symbol remapping decided by the checkpoint envelope."""

    saved_all_symbols: tuple[str, ...]
    saved_tradable_symbols: tuple[str, ...]
    col_map: tuple[int | None, ...] | None
    saved_cols: int | None
    tradable_lane_map: tuple[int | None, ...] | None


@dataclasses.dataclass(frozen=True, slots=True)
class CheckpointEnvelope:
    """One decoded ``strategy_state.json`` envelope."""

    path: Path
    version: int
    strategy_name: str
    timeframe: str
    plan_hash: str
    saved_at_utc: str | None
    strategy_state: Mapping[str, bytes]
    funding_ledger: Mapping[str, Any] | None

    @property
    def naughty_state(self) -> bytes:
        return self.strategy_state[_STATE_BLOB_KEY]


@dataclasses.dataclass(frozen=True, slots=True)
class HaltStatus:
    """Typed halt peek; ``halted`` is ``None`` when the checkpoint is corrupt/unknown."""

    halted: bool | None
    risk_tripped: bool | None
    halt_reason: str | None
    corrupt: bool = False


class StrategyStateEnvelope:
    """The one codec for the strategy checkpoint envelope and its inner state blob."""

    @staticmethod
    def encode(
        saved_bytes: Mapping[str, bytes],
        plan: StrategyPlan,
        funding_ledger: Any = None,
        *,
        plan_hash: str,
        saved_at_utc: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": STRATEGY_STATE_ENVELOPE_VERSION,
            "saved_at_utc": saved_at_utc or datetime.now(tz=UTC).isoformat(),
            "strategy_state_b64": {
                key: base64.b64encode(value).decode("ascii") for key, value in saved_bytes.items()
            },
            "strategy_name": plan.strategy_name,
            "timeframe": plan.base_timeframe,
            "plan_hash": plan_hash,
        }
        if funding_ledger is not None:
            payload["funding_ledger"] = funding_ledger.to_dict()
        return payload

    @classmethod
    def decode(
        cls,
        path: str | Path,
        *,
        expected_strategy_name: str | None = None,
        expected_timeframe: str | None = None,
        expected_plan_hash: str | None = None,
    ) -> CheckpointEnvelope | None:
        """Decode the outer envelope; ``None`` when no checkpoint file exists."""
        p = Path(path)
        if not p.is_file():
            return None
        try:
            payload = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointCompatibilityError(
                f"Corrupt strategy_state.json at {p}: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise CheckpointCompatibilityError(
                f"Invalid strategy_state.json root at {p}: expected JSON object."
            )
        raw_ver = payload.get("version")
        if (
            isinstance(raw_ver, bool)
            or not isinstance(raw_ver, int)
            or raw_ver != STRATEGY_STATE_ENVELOPE_VERSION
        ):
            raise CheckpointCompatibilityError(
                f"Unsupported strategy_state.json version {raw_ver!r} at {p}; "
                f"expected {STRATEGY_STATE_ENVELOPE_VERSION}."
            )
        for field_name, expected in (
            ("strategy_name", expected_strategy_name),
            ("timeframe", expected_timeframe),
            ("plan_hash", expected_plan_hash),
        ):
            actual = payload.get(field_name)
            if (
                not isinstance(actual, str)
                or not actual
                or (expected is not None and actual != expected)
            ):
                raise CheckpointCompatibilityError(
                    f"strategy_state.json {field_name} mismatch at {p}: "
                    f"checkpoint={actual!r}, current={expected!r}."
                )
        raw_b64 = payload.get("strategy_state_b64")
        if not isinstance(raw_b64, Mapping) or not raw_b64.get(_STATE_BLOB_KEY):
            raise CheckpointCompatibilityError(
                f"Missing {_STATE_BLOB_KEY} in strategy_state.json at {p}."
            )
        raw_ledger = payload.get("funding_ledger")
        if "funding_ledger" in payload and not isinstance(raw_ledger, Mapping):
            raise CheckpointCompatibilityError(f"Invalid funding_ledger at {p}.")
        try:
            strategy_state = {
                str(key): base64.b64decode(value, validate=True) for key, value in raw_b64.items()
            }
        except (ValueError, TypeError) as exc:
            raise CheckpointCompatibilityError(f"Invalid checkpoint at {p}: {exc}") from exc
        saved_at = payload.get("saved_at_utc")
        return CheckpointEnvelope(
            path=p,
            version=raw_ver,
            strategy_name=str(payload["strategy_name"]),
            timeframe=str(payload["timeframe"]),
            plan_hash=str(payload["plan_hash"]),
            saved_at_utc=saved_at if isinstance(saved_at, str) else None,
            strategy_state=strategy_state,
            funding_ledger=raw_ledger if isinstance(raw_ledger, Mapping) else None,
        )

    @staticmethod
    def decode_naughty_state(raw_bytes: bytes) -> Mapping[str, Any]:
        """Decode the inner state blob and enforce its format version."""
        try:
            payload = json.loads(raw_bytes.decode())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointCompatibilityError(f"Corrupt strategy checkpoint JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise CheckpointCompatibilityError(
                f"Invalid strategy checkpoint root type: expected object, "
                f"got {type(payload).__name__}."
            )
        raw_ver = payload.get("version")
        if (
            isinstance(raw_ver, bool)
            or not isinstance(raw_ver, int)
            or raw_ver != STRATEGY_STATE_VERSION
        ):
            raise CheckpointCompatibilityError(
                f"Unsupported strategy checkpoint version {raw_ver!r}; "
                f"expected {STRATEGY_STATE_VERSION}."
            )
        return payload

    @classmethod
    def decode_plan_header(
        cls,
        payload: Mapping[str, Any],
        *,
        plan: StrategyPlan,
        tape: CompiledTape,
        tradable_symbols: tuple[str, ...],
        portfolio_model: PortfolioModel | None = None,
        spec: Any = None,
    ) -> PlanCheckpointHeader:
        """Validate plan identity and derive the symbol remapping for this restore."""
        saved_name = payload.get("strategy_name")
        if not isinstance(saved_name, str) or saved_name != plan.strategy_name:
            raise CheckpointCompatibilityError(
                f"Checkpoint strategy_name mismatch: checkpoint has {saved_name!r}, "
                f"current strategy is {plan.strategy_name!r}."
            )
        saved_tf = payload.get("timeframe")
        if saved_tf != plan.base_timeframe:
            raise CheckpointCompatibilityError(
                f"Checkpoint timeframe mismatch: checkpoint has {saved_tf!r}, "
                f"current strategy uses {plan.base_timeframe!r}."
            )
        expected_tfs = [sub.timeframe for sub in tape.sub_tapes]
        saved_tfs = payload.get("timeframes")
        if saved_tfs != expected_tfs:
            raise CheckpointCompatibilityError(
                f"Checkpoint timeframes mismatch: checkpoint has {saved_tfs!r}, "
                f"current strategy uses {expected_tfs!r}."
            )
        expected_hash = compute_plan_fingerprint(
            plan, tape, portfolio_model=portfolio_model, spec=spec
        )
        saved_hash = payload.get("plan_hash")
        if saved_hash != expected_hash:
            raise CheckpointCompatibilityError(
                f"Checkpoint AST/slot plan_hash mismatch for strategy "
                f"{plan.strategy_name!r}: checkpoint={saved_hash!r}, current={expected_hash!r}. "
                "The strategy definition changed since this state_dir was written; "
                "use a fresh state_dir or explicitly reset incompatible state."
            )

        def saved_symbols(key: str) -> list[str]:
            symbols = payload.get(key)
            if (
                not isinstance(symbols, list)
                or not all(isinstance(sym, str) for sym in symbols)
                or len(set(symbols)) != len(symbols)
            ):
                raise CheckpointCompatibilityError(f"Invalid checkpoint symbols for {key}.")
            return symbols

        saved_all_syms = saved_symbols("all_symbols")
        saved_trad_syms = saved_symbols("tradable_symbols")
        if not set(saved_trad_syms).issubset(saved_all_syms):
            raise CheckpointCompatibilityError("Unknown tradable_symbols in checkpoint.")

        col_map: tuple[int | None, ...] | None = None
        saved_cols: int | None = None
        if tuple(saved_all_syms) != tape.all_symbols:
            col_map = _build_symbol_remap(saved_all_syms, tape.all_symbols)
            saved_cols = len(saved_all_syms)

        tradable_lane_map: tuple[int | None, ...] | None = None
        if tuple(saved_trad_syms) != tradable_symbols:
            tradable_lane_map = _build_symbol_remap(saved_trad_syms, tradable_symbols)
        return PlanCheckpointHeader(
            saved_all_symbols=tuple(saved_all_syms),
            saved_tradable_symbols=tuple(saved_trad_syms),
            col_map=col_map,
            saved_cols=saved_cols,
            tradable_lane_map=tradable_lane_map,
        )

    @classmethod
    def peek_halt(cls, path: str | Path) -> HaltStatus | None:
        """Read halt state through the codec; corrupt checkpoints read as unknown."""
        try:
            envelope = cls.decode(path)
            if envelope is None:
                return None
            payload = cls.decode_naughty_state(envelope.naughty_state)
            halted = payload.get("halted", False)
            if not isinstance(halted, bool):
                return HaltStatus(None, None, None, corrupt=True)
            raw_reason = payload.get("halt_reason")
            if raw_reason is not None and not isinstance(raw_reason, str):
                return HaltStatus(None, None, None, corrupt=True)
            risk_guard = payload.get("risk_guard")
            risk_tripped = bool(isinstance(risk_guard, Mapping) and risk_guard.get("tripped"))
        except CheckpointCompatibilityError, ValueError, TypeError, KeyError:
            return HaltStatus(None, None, None, corrupt=True)
        return HaltStatus(halted, risk_tripped, raw_reason or None)


def load_strategy_state(
    state: dict[str, bytes],
    *,
    plan: StrategyPlan,
    tape: CompiledTape,
    barrier: BarrierFSM,
    tradable_symbols: tuple[str, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    order_to_tradable_idx: dict[ClientOrderId, int],
    rebalancer: RebalancerFSM,
    diagnostics: dict[str, int],
    portfolio_model: PortfolioModel | None,
    risk_guard: RiskGuard | None = None,
    valuation: _PortfolioValuation | None = None,
    spec: Any = None,
    transfer_from: CompiledTape | None = None,
) -> tuple[bool, int, int | None, bool, str | None]:
    """Validate and restore persisted strategy state.

    Verifies checkpoint ``version``, ``strategy_name``, ``timeframe``, ``timeframes``,
    ``plan_hash``, and 2D array shapes BEFORE mutating any runtime state, raising
    ``CheckpointCompatibilityError`` on strategy drift or corruption.

    Returns ``(loaded_ok, last_flushed_ts, mode_b_next_flatten_ns, halted, halt_reason)``.
    """
    raw_bytes = state.get(_STATE_BLOB_KEY)
    if raw_bytes is None:
        if state:
            raise CheckpointCompatibilityError(f"Missing checkpoint blob {_STATE_BLOB_KEY!r}.")
        return False, -1, None, False, None
    payload = StrategyStateEnvelope.decode_naughty_state(raw_bytes)
    header = StrategyStateEnvelope.decode_plan_header(
        payload,
        plan=plan,
        tape=tape,
        tradable_symbols=tradable_symbols,
        portfolio_model=portfolio_model,
        spec=spec,
    )
    ctx = CheckpointContext(
        plan=plan,
        tape=tape,
        barrier=barrier,
        tradable_symbols=tradable_symbols,
        lifecycles=lifecycles,
        rebalancer=rebalancer,
        diagnostics=diagnostics,
        portfolio_model=portfolio_model,
        risk_guard=risk_guard,
        valuation=valuation,
        order_to_tradable_idx=order_to_tradable_idx,
        saved_all_symbols=header.saved_all_symbols,
        saved_tradable_symbols=header.saved_tradable_symbols,
        col_map=header.col_map,
        saved_cols=header.saved_cols,
        tradable_lane_map=header.tradable_lane_map,
    )
    for section in _CHECKPOINT_SECTIONS:
        section.validate_checkpoint(payload, ctx)
    for section in _CHECKPOINT_SECTIONS:
        section.load_checkpoint(payload, ctx)
    if transfer_from is not None:
        transfer_tape_market_data(transfer_from, tape)
    return True, ctx.last_flushed_ts, ctx.mode_b_next_flatten_ns, ctx.halted, ctx.halt_reason


def reconcile_open_state(
    *,
    mode: StrategyMode,
    tradable_inst_ids: tuple[InstrumentId, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    order_to_tradable_idx: dict[ClientOrderId, int],
    rebalancer: RebalancerFSM,
    cache: Any,
    portfolio: Any,
    clock: Any,
    strategy_id: StrategyId,
    cancel_order_cb: Callable[[ClientOrderId | None], None] | None = None,
    protect_position_cb: Callable[[int], None] | None = None,
    track_canceling_oco_cb: Callable[[ClientOrderId, int], None] | None = None,
) -> None:
    """Reconcile persisted/fresh OMS FSM state against live venue open positions and orders."""
    if mode is StrategyMode.MODE_B:
        ctx = rebalancer.ctx
        if ctx.phase is not RebalancePhase.IDLE:
            ctx.pending_p1_ids = {cid for cid in ctx.pending_p1_ids if cache.is_order_open(cid)}
            ctx.pending_p2_ids = {cid for cid in ctx.pending_p2_ids if cache.is_order_open(cid)}
            if (ctx.phase is RebalancePhase.PHASE1_REDUCING and not ctx.pending_p1_ids) or (
                ctx.phase is RebalancePhase.PHASE2_INCREASING and not ctx.pending_p2_ids
            ):
                rebalancer.reset_to_idle()
        changed_stops = False
        for leg in ctx.legs:
            if leg.stop_close_order_id is not None and not cache.is_order_open(
                leg.stop_close_order_id
            ):
                leg.stop_close_order_id = None
                changed_stops = True
            if leg.resting_stop_order_id is not None and not cache.is_order_open(
                leg.resting_stop_order_id
            ):
                leg.resting_stop_order_id = None
                leg.resting_stop_px = math.nan
                leg.resting_stop_qty = 0.0
                leg.resting_stop_side = 0
                changed_stops = True
        if changed_stops:
            rebalancer.rebuild_stop_index()
        check_mode_b_rebalancer_invariant(ctx)
        return

    resolved_track_oco = track_canceling_oco_cb or getattr(
        getattr(cancel_order_cb, "__self__", None), "track_canceling_oco_sibling", None
    )
    track_oco_fn = resolved_track_oco if callable(resolved_track_oco) else None

    def _cancel_stale(cid: ClientOrderId, sym_idx: int, *, track_oco: bool) -> None:
        if track_oco and track_oco_fn is not None:
            track_oco_fn(cid, sym_idx)
        if cancel_order_cb is not None:
            cancel_order_cb(cid)

    for idx, iid in enumerate(tradable_inst_ids):
        lfsm = lifecycles[idx]
        lctx = lfsm.ctx
        net_qty = float(portfolio.net_position(iid))
        open_orders = cache.orders_open(instrument_id=iid, strategy_id=strategy_id)
        open_by_cid = {o.client_order_id: o for o in open_orders}

        if abs(net_qty) > _QTY_EPS:
            side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
            open_pos = cache.positions_open(instrument_id=iid, strategy_id=strategy_id)
            avg_px = float(open_pos[0].avg_px_open) if open_pos else lctx.avg_entry_px
            parsed_ts = _parse_opt_int(
                getattr(open_pos[0], "ts_opened", None) if open_pos else None
            )
            opened_ts = (
                parsed_ts if parsed_ts is not None and parsed_ts > 0 else int(clock.timestamp_ns())
            )
            was_entry_working = lctx.state is LifecycleState.ENTRY_WORKING
            recovered_from_exit = False

            if was_entry_working:
                sibling_cid = (
                    lfsm.promote_oco_entry()
                    if (lctx.oco_side is side and lctx.oco_entry_order_id is not None)
                    else lfsm.clear_oco_entry()
                )
                if sibling_cid is not None and sibling_cid in open_by_cid:
                    _cancel_stale(sibling_cid, idx, track_oco=True)
                lctx.opened_ts_event = opened_ts
                lctx.hold_bars_elapsed = 0
                if lfsm._session_flatten is not None and opened_ts > 0:
                    lctx.flatten_deadline_ns = _next_flatten_ts_ns(opened_ts, lfsm._session_flatten)
                lctx.state = LifecycleState.OPEN_PROTECTED
            elif lctx.state in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                lctx.lockout_side = None
                lctx.opened_ts_event = opened_ts
                lctx.state = LifecycleState.OPEN_PROTECTED
            elif lctx.state in (LifecycleState.EXITING, LifecycleState.REVERSING):
                if lctx.exit_order_id is not None and lctx.exit_order_id in open_by_cid:
                    lctx.side = side
                    lctx.filled_qty = abs(net_qty)
                    lctx.avg_entry_px = avg_px
                    order_to_tradable_idx[lctx.exit_order_id] = idx
                    for o in open_orders:
                        if o.client_order_id != lctx.exit_order_id:
                            _cancel_stale(
                                o.client_order_id, idx, track_oco=not bool(o.is_reduce_only)
                            )
                    check_mode_a_lifecycle_invariant(lctx, symbol=lfsm.symbol)
                    continue
                # Exit order disappeared offline while position remains open: recover protection
                lctx.exit_order_id = None
                lctx.pending_reverse_side = None
                lctx.state = LifecycleState.OPEN_PROTECTED
                recovered_from_exit = True

            lctx.side = side
            lctx.filled_qty = abs(net_qty)
            lctx.avg_entry_px = avg_px

            had_sl = lctx.sl_order_id is not None
            had_tp = lctx.tp_order_id is not None
            had_trail = lctx.trail_order_id is not None

            for attr in (
                "entry_order_id",
                "sl_order_id",
                "tp_order_id",
                "trail_order_id",
            ):
                cid = getattr(lctx, attr)
                if cid is not None and cid not in open_by_cid:
                    setattr(lctx, attr, None)
            if (trim := lctx.scale_out_order_id) is not None and trim not in open_by_cid:
                # Keep the checkpoint's runner sizing when the trim disappeared offline.
                lctx.finish_scale_out(trim, filled=True)

            for o in open_orders:
                cid = o.client_order_id
                order_to_tradable_idx[cid] = idx
                if not bool(o.is_reduce_only):
                    if cid != lctx.entry_order_id:
                        _cancel_stale(cid, idx, track_oco=True)
                elif o.order_type is OrderType.STOP_MARKET:
                    lctx.sl_order_id = cid
                elif o.order_type is OrderType.LIMIT:
                    lctx.tp_order_id = cid
                elif o.order_type is OrderType.TRAILING_STOP_MARKET:
                    lctx.trail_order_id = cid

            if lctx.stop_phase is StopPhase.DEFERRED and (
                lctx.sl_order_id is not None or lctx.tp_order_id is not None
            ):
                lctx.arm_deferred_stop()
            lost_protection = (
                (had_sl and lctx.sl_order_id is None)
                or (had_tp and lctx.tp_order_id is None)
                or (had_trail and lctx.trail_order_id is None)
            )
            if (
                was_entry_working or recovered_from_exit or lost_protection
            ) and protect_position_cb is not None:
                protect_position_cb(idx)
        elif lctx.state is LifecycleState.ENTRY_WORKING:
            primary_open = lctx.entry_order_id is not None and lctx.entry_order_id in open_by_cid
            oco_open = (
                lctx.oco_entry_order_id is not None and lctx.oco_entry_order_id in open_by_cid
            )
            if primary_open and oco_open:
                assert lctx.entry_order_id is not None and lctx.oco_entry_order_id is not None
                order_to_tradable_idx[lctx.entry_order_id] = idx
                order_to_tradable_idx[lctx.oco_entry_order_id] = idx
            elif primary_open or oco_open:
                should_cancel = oco_open or lctx.oco_entry_order_id is not None
                if oco_open:
                    lfsm.promote_oco_entry()
                else:
                    lfsm.clear_oco_entry()
                assert lctx.entry_order_id is not None
                order_to_tradable_idx[lctx.entry_order_id] = idx
                if should_cancel and cancel_order_cb is not None:
                    cancel_order_cb(lctx.entry_order_id)
            else:
                if cancel_order_cb is not None:
                    for stale_cid in (lctx.sl_order_id, lctx.tp_order_id, lctx.trail_order_id):
                        if stale_cid is not None and stale_cid in open_by_cid:
                            cancel_order_cb(stale_cid)
                lctx.clear_position_fields()
                lctx.state = LifecycleState.FLAT_READY
        else:
            for o in open_orders:
                _cancel_stale(o.client_order_id, idx, track_oco=not bool(o.is_reduce_only))
            if lctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                lfsm.on_position_flat()

        check_mode_a_lifecycle_invariant(lctx, symbol=lfsm.symbol)
