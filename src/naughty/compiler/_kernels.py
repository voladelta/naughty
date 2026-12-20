"""Single semantic kernels shared by the tape executor and the precompute driver.

Each stateful operator is defined once here as a reducer ``step(state, inputs) ->
(state, outputs)``.  The tape and the vectorized precompute are thin drivers over
these kernels, so prefix parity holds by construction rather than by test.
"""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite as _isfinite
from math import log as _log
from math import nan as _NAN
from typing import Any, Final, Protocol
lazy from collections.abc import Mapping, Sequence

import numpy as np

from naughty.compiler._primitives import _COOLDOWN_NEVER_FIRED, _eval_unary_arr
from naughty.expr import UnaryOp
from naughty.expr.session import _NO_SESSION
lazy from naughty.strategy import DurationSpec


# ---------------------------------------------------------------------------
# unary numeric kernels
# ---------------------------------------------------------------------------
def _safe_scalar_log(x: float) -> float:
    return _log(x) if (_isfinite(x) and x > 0.0) else _NAN


def unary_reference(op: UnaryOp, x: Any) -> Any:
    """The single semantic definition of a unary op on one scalar."""
    match op:
        case UnaryOp.NEG:
            return -x
        case UnaryOp.ABS:
            return abs(x)
        case UnaryOp.LOG:
            return _safe_scalar_log(float(x))
        case UnaryOp.NOT:
            return not x
        case UnaryOp.AS_FLOAT:
            return 1.0 if x else 0.0


# Fast paths are admissible only where a differential proof (edge values included)
# establishes equality with ``unary_reference``.  LOG is excluded: ``np.log``
# returns ``-inf`` at 0.0 and ``inf`` at inf, while the reference returns NaN.
_VECTORIZED_UNARY_PROVEN: Final[frozenset[UnaryOp]] = frozenset(
    {UnaryOp.NEG, UnaryOp.ABS, UnaryOp.NOT, UnaryOp.AS_FLOAT}
)


def unary_arr(op: UnaryOp, src: np.ndarray) -> np.ndarray:
    """Vectorized dispatch for a unary op, gated by the differential proof above."""
    if op in _VECTORIZED_UNARY_PROVEN:
        return _eval_unary_arr(op, src)
    values = (unary_reference(op, float(x)) for x in src.flat)
    return np.fromiter(values, dtype=np.float64, count=src.size).reshape(src.shape)


# ---------------------------------------------------------------------------
# hold
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class HoldState:
    latches: np.ndarray


def hold_init(lanes: int) -> HoldState:
    return HoldState(np.zeros(lanes, dtype=np.bool_))


def hold_step(
    state: HoldState,
    *,
    enter: np.ndarray,
    exit_: np.ndarray,
    active: np.ndarray,
    conflict_enter: bool,
) -> tuple[HoldState, np.ndarray]:
    en = enter & active
    ex = exit_ & active
    nxt = np.where(en & ex, conflict_enter, np.where(en, True, np.where(ex, False, state.latches)))
    latches = np.where(active, nxt, state.latches)
    return HoldState(latches), latches


def hold_final(state: HoldState) -> np.ndarray:
    return state.latches


# ---------------------------------------------------------------------------
# cooldown
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CooldownState:
    step_counts: np.ndarray
    last_fired: np.ndarray


def cooldown_init(lanes: int) -> CooldownState:
    return CooldownState(
        step_counts=np.zeros(lanes, dtype=np.int64),
        last_fired=np.full(lanes, _COOLDOWN_NEVER_FIRED, dtype=np.int64),
    )


def cooldown_step(
    state: CooldownState,
    *,
    src: np.ndarray,
    active: np.ndarray,
    bars: int,
) -> tuple[CooldownState, np.ndarray]:
    t = state.step_counts
    lf = state.last_fired
    fire = active & src & ((lf < 0) | ((t - lf) >= bars))
    new_state = CooldownState(
        step_counts=np.where(active, t + 1, t),
        last_fired=np.where(fire, t, lf),
    )
    return new_state, fire


def cooldown_final(state: CooldownState) -> CooldownState:
    return state


# ---------------------------------------------------------------------------
# value_when
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ValueWhenState:
    latches: np.ndarray


def value_when_init(lanes: int) -> ValueWhenState:
    return ValueWhenState(np.full(lanes, _NAN, dtype=np.float64))


def value_when_step(
    state: ValueWhenState,
    *,
    src: np.ndarray,
    when: np.ndarray,
    reset: np.ndarray | None,
    active: np.ndarray,
) -> tuple[ValueWhenState, np.ndarray]:
    update = active & when & np.isfinite(src)
    do_reset = active & reset if reset is not None else np.zeros(active.shape, dtype=np.bool_)
    event = update | do_reset
    val = np.where(update, src, np.where(do_reset, _NAN, state.latches))
    latches = np.where(event, val, state.latches)
    return ValueWhenState(latches), latches


def value_when_final(state: ValueWhenState) -> np.ndarray:
    return state.latches


# ---------------------------------------------------------------------------
# session_range
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SessionRangeState:
    last_session_ids: np.ndarray
    running_high: np.ndarray
    running_low: np.ndarray


def session_range_init(lanes: int) -> SessionRangeState:
    return SessionRangeState(
        last_session_ids=np.full(lanes, _NO_SESSION, dtype=np.int64),
        running_high=np.full(lanes, _NAN, dtype=np.float64),
        running_low=np.full(lanes, _NAN, dtype=np.float64),
    )


def session_range_step(
    state: SessionRangeState,
    *,
    session_id: int,
    high: np.ndarray,
    low: np.ndarray,
    active: np.ndarray,
) -> tuple[SessionRangeState, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    if session_id == _NO_SESSION:
        return state, None
    changed = active & (state.last_session_ids != session_id)
    run_high = np.where(changed, _NAN, state.running_high)
    run_low = np.where(changed, _NAN, state.running_low)
    hi_in = np.where(active, high, _NAN)
    lo_in = np.where(active, low, _NAN)
    run_high = np.fmax(run_high, hi_in)
    run_low = np.fmin(run_low, lo_in)
    new_state = SessionRangeState(
        last_session_ids=np.where(active, session_id, state.last_session_ids),
        running_high=run_high,
        running_low=run_low,
    )
    # Inactive lanes carry the last running value: both drivers write only on active
    # lanes (or carry), so an inactive-lane NaN would be a two-driver divergence.
    return new_state, (run_high, run_low, 0.5 * (run_high + run_low), run_high - run_low)


def session_range_final(state: SessionRangeState) -> SessionRangeState:
    return state


# ---------------------------------------------------------------------------
# streaming
# ---------------------------------------------------------------------------
class StreamingEvaluator(Protocol):
    """One stateful streaming TA evaluator (EWMA, ADX, rolling stats or UDF)."""

    def update(self, *values: float) -> float: ...

    def save_state(self) -> dict[str, Any]: ...


def streaming_update(evaluator: StreamingEvaluator, values: Sequence[float]) -> float:
    """Advance one streaming evaluator with one step of inputs."""
    if len(values) == 1:
        return float(evaluator.update(float(values[0])))
    return float(evaluator.update(*(float(v) for v in values)))


def streaming_step(
    evaluators: Sequence[StreamingEvaluator],
    inputs: Sequence[np.ndarray],
    active: np.ndarray,
) -> np.ndarray:
    lanes = len(evaluators)
    out = np.full(lanes, _NAN, dtype=np.float64)
    for idx in range(lanes):
        if active[idx]:
            out[idx] = streaming_update(evaluators[idx], [col[idx] for col in inputs])
    return out


def streaming_final(evaluators: Sequence[StreamingEvaluator]) -> list[dict[str, Any]]:
    return [ev.save_state() for ev in evaluators]


# ---------------------------------------------------------------------------
# universe_select
# ---------------------------------------------------------------------------
class UniverseCohortPhase(StrEnum):
    """Explicit lifecycle phase of a ``UniverseSelectExpr`` cohort state machine."""

    UNINITIALIZED = "uninitialized"
    UNDERFILLED = "underfilled"
    LATCHED = "latched"


@dataclass(slots=True)
class UniverseCohortState:
    """Explicit cohort reconstitution state shared by streaming and batch evaluators."""

    phase: UniverseCohortPhase = UniverseCohortPhase.UNINITIALIZED
    bucket_id: int | None = None
    cohort: frozenset[int] = frozenset()

    @property
    def is_active(self) -> bool:
        return self.phase is UniverseCohortPhase.LATCHED

    def copy(self) -> UniverseCohortState:
        return UniverseCohortState(
            phase=self.phase,
            bucket_id=self.bucket_id,
            cohort=self.cohort,
        )

    def reset(self) -> None:
        self.phase = UniverseCohortPhase.UNINITIALIZED
        self.bucket_id = None
        self.cohort = frozenset()

    def should_reconstitute(self, every_ns: int | None, bucket_id: int | None) -> bool:
        return (
            every_ns is None
            or self.phase is not UniverseCohortPhase.LATCHED
            or bucket_id != self.bucket_id
        )

    def apply_reconstitution(
        self,
        eligible: list[int],
        *,
        eff_min_size: int,
        is_ranked: bool,
        by_vals: Any,
        tradable_symbols: tuple[str, ...],
        is_top: bool,
        k: int,
        buffer: int,
        every_ns: int | None,
        bucket_id: int | None,
    ) -> bool:
        """Apply a reconstitution step; return ``True`` when the cohort is latched active."""
        if len(eligible) < eff_min_size:
            self.phase = UniverseCohortPhase.UNDERFILLED
            return False
        if is_ranked:
            assert by_vals is not None
            new_cohort = _select_ranked_cohort(
                eligible,
                by_vals,
                tradable_symbols,
                is_top=is_top,
                k=k,
                buffer=buffer,
                prev_latched=self.cohort,
            )
        else:
            new_cohort = frozenset(eligible)
        self.phase = UniverseCohortPhase.LATCHED
        if every_ns is not None:
            self.bucket_id = bucket_id
        self.cohort = new_cohort
        return True

    def to_payload(
        self,
        tradable_symbols: tuple[str, ...],
        outputs: list[bool],
    ) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "latched_bucket_id": self.bucket_id,
            "latched_symbols": [tradable_symbols[i] for i in sorted(self.cohort)],
            "outputs": outputs,
        }

    @classmethod
    def from_payload(
        cls,
        entry: Mapping[str, object],
        *,
        tradable_sym_to_idx: Mapping[str, int],
        excluded_mask: np.ndarray,
    ) -> UniverseCohortState:
        phase = UniverseCohortPhase(entry.get("phase"))
        bucket_id = entry["latched_bucket_id"]
        if bucket_id is not None and (
            isinstance(bucket_id, bool) or not isinstance(bucket_id, int)
        ):
            raise ValueError("Invalid latched_bucket_id in cohort checkpoint.")
        raw_syms = entry["latched_symbols"]
        if not isinstance(raw_syms, list) or not all(isinstance(sym, str) for sym in raw_syms):
            raise ValueError("Invalid latched_symbols in cohort checkpoint.")
        cohort = frozenset(
            idx
            for sym in raw_syms
            if (idx := tradable_sym_to_idx.get(sym)) is not None and not bool(excluded_mask[idx])
        )
        return cls(phase=phase, bucket_id=bucket_id, cohort=cohort)


def _select_ranked_cohort(
    eligible: list[int],
    by_vals: Any,
    tradable_symbols: tuple[str, ...],
    *,
    is_top: bool,
    k: int,
    buffer: int,
    prev_latched: frozenset[int],
) -> frozenset[int]:
    """Select ``k`` ranked indices from ``eligible`` with deterministic tie-break and hysteresis."""
    if is_top:
        ranked = sorted(eligible, key=lambda i: (-float(by_vals[i]), tradable_symbols[i]))
    else:
        ranked = sorted(eligible, key=lambda i: (float(by_vals[i]), tradable_symbols[i]))
    if len(ranked) <= k:
        return frozenset(ranked)
    if buffer <= 0 or not prev_latched:
        return frozenset(ranked[:k])
    window = ranked[: k + buffer]
    kept = [i for i in window if i in prev_latched]
    if len(kept) >= k:
        return frozenset(kept[:k])
    kept_set = set(kept)
    need = k - len(kept)
    fill = [i for i in ranked if i not in kept_set][:need]
    return frozenset((*kept, *fill))


def _compute_universe_live_mask(
    active_base: np.ndarray,
    stale_base: np.ndarray,
    streak_base: np.ndarray,
    max_stale_bars: int | None,
) -> np.ndarray:
    """Compute per-step live tradability mask (1D ``(u,)`` or 2D ``(t, u)``)."""
    live = active_base & (~stale_base)
    if max_stale_bars is not None:
        live = live & (streak_base <= max_stale_bars)
    return live


def _compute_universe_candidate_mask(
    *,
    active_base: np.ndarray,
    ffilled_base: np.ndarray,
    stale_base: np.ndarray,
    live_base: np.ndarray,
    excluded_mask: np.ndarray,
    htf_fresh_masks: Sequence[np.ndarray],
    min_age_spec: DurationSpec | None,
    valid_bars_base: np.ndarray,
    first_valid_ts_base: np.ndarray,
    ts_ns: int | np.ndarray,
    where_vals: np.ndarray | None,
    by_vals: np.ndarray | None,
) -> np.ndarray:
    """Compute reconstitution candidate eligibility mask (1D ``(u,)`` or 2D ``(t, u)``)."""
    if htf_fresh_masks:
        cand = live_base.copy()
        for htf_ok in htf_fresh_masks:
            cand &= htf_ok
    else:
        cand = active_base & (~stale_base) & (~ffilled_base)

    cand &= ~excluded_mask

    if min_age_spec is not None:
        if min_age_spec.kind.value == "bars":
            assert min_age_spec.bars is not None
            cand &= valid_bars_base >= min_age_spec.bars
        else:
            assert min_age_spec.nanoseconds is not None
            if isinstance(ts_ns, int):
                cand &= (first_valid_ts_base >= 0) & (
                    (ts_ns - first_valid_ts_base) >= min_age_spec.nanoseconds
                )
            else:
                cand &= (valid_bars_base > 0) & (
                    (ts_ns[:, None] - first_valid_ts_base[None, :]) >= min_age_spec.nanoseconds
                )

    if where_vals is not None:
        cand &= where_vals
    if by_vals is not None:
        cand &= np.isfinite(by_vals)
    return cand


@dataclass(frozen=True, slots=True)
class _Stage1OverrideSchedule:
    """Pre-indexed causal Stage-1 universe cohort override schedule."""

    sorted_ts: np.ndarray
    masks_2d: np.ndarray

    def mask_at(self, ts_event: int, num_tradable: int) -> np.ndarray | None:
        if self.sorted_ts.size == 0:
            return np.zeros(num_tradable, dtype=np.bool_)
        row = int(np.searchsorted(self.sorted_ts, ts_event, side="right")) - 1
        if row < 0:
            return np.zeros(num_tradable, dtype=np.bool_)
        return self.masks_2d[row, :num_tradable]


@dataclass(frozen=True, slots=True)
class UniverseSelectConfig:
    num_tradable: int
    is_ranked: bool
    is_top: bool
    k: int
    buffer: int
    eff_min_size: int
    every_ns: int | None
    anchor_ns: int
    min_age_spec: DurationSpec | None
    max_stale_bars: int | None
    tradable_symbols: tuple[str, ...]
    excluded_mask: np.ndarray


@dataclass(frozen=True, slots=True)
class UniverseSelectInputs:
    ts_ev: int
    active_base: np.ndarray
    stale_base: np.ndarray
    streak_base: np.ndarray
    ffilled_base: np.ndarray
    valid_bars_base: np.ndarray
    first_valid_ts_base: np.ndarray
    htf_fresh_masks: tuple[np.ndarray, ...]
    where_vals: np.ndarray | None
    by_vals: np.ndarray | None
    override: _Stage1OverrideSchedule | None


@dataclass(frozen=True, slots=True)
class UniverseSelectState:
    cohort: UniverseCohortState


def universe_select_init() -> UniverseSelectState:
    return UniverseSelectState(UniverseCohortState())


def universe_select_step(
    state: UniverseSelectState,
    inputs: UniverseSelectInputs,
    config: UniverseSelectConfig,
) -> tuple[UniverseSelectState, np.ndarray]:
    u = config.num_tradable
    if u <= 0:
        return state, np.zeros(0, dtype=np.bool_)

    live = _compute_universe_live_mask(
        inputs.active_base,
        inputs.stale_base,
        inputs.streak_base,
        config.max_stale_bars,
    )

    override = inputs.override
    if override is not None:
        ov_mask = override.mask_at(inputs.ts_ev, u)
        assert ov_mask is not None
        return state, ov_mask & live & (~config.excluded_mask)

    every_ns = config.every_ns
    bucket_id = (inputs.ts_ev - config.anchor_ns) // every_ns if every_ns is not None else None
    cohort = state.cohort
    if cohort.should_reconstitute(every_ns, bucket_id):
        cand_mask = _compute_universe_candidate_mask(
            active_base=inputs.active_base,
            ffilled_base=inputs.ffilled_base,
            stale_base=inputs.stale_base,
            live_base=live,
            excluded_mask=config.excluded_mask,
            htf_fresh_masks=inputs.htf_fresh_masks,
            min_age_spec=config.min_age_spec,
            valid_bars_base=inputs.valid_bars_base,
            first_valid_ts_base=inputs.first_valid_ts_base,
            ts_ns=inputs.ts_ev,
            where_vals=inputs.where_vals,
            by_vals=inputs.by_vals,
        )
        eligible = np.flatnonzero(cand_mask).tolist()
        cohort.apply_reconstitution(
            eligible,
            eff_min_size=config.eff_min_size,
            is_ranked=config.is_ranked,
            by_vals=inputs.by_vals,
            tradable_symbols=config.tradable_symbols,
            is_top=config.is_top,
            k=config.k,
            buffer=config.buffer,
            every_ns=every_ns,
            bucket_id=bucket_id,
        )

    out = np.zeros(u, dtype=np.bool_)
    if cohort.is_active:
        for i in cohort.cohort:
            if bool(live[i]):
                out[i] = True
    return state, out


def universe_select_final(state: UniverseSelectState) -> UniverseCohortState:
    return state.cohort
