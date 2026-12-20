"""One executor protocol for the OMS event and recovery path.

The strategy talks to an executor through :class:`ExecutorProtocol` only. Mode A
and Mode B adapters below absorb the signature differences of their concrete
executors, so strategy callbacks stay uniform. Risk, TCA and emergency flatten
remain strategy concerns and are deliberately outside this protocol.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from nautilus_trader.model import (
        ClientOrderId,
        InstrumentId,
        OrderAccepted,
        OrderFilled,
        OrderUpdated,
    )

    from naughty.compiler.lifecycle import LifecycleContext
    from naughty.compiler.oms_mode_a import _ModeAExecutor
    from naughty.compiler.oms_mode_b import _ModeBExecutor
    from naughty.compiler.precompute import PrecomputedTapeState


@runtime_checkable
class ExecutorProtocol(Protocol):
    """Uniform surface for order events and recovery, implemented by both OMS modes."""

    def evaluate(self, ts_event: int, *, precomp: PrecomputedTapeState, is_live: bool) -> None: ...

    def on_order_filled(
        self, event: OrderFilled, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> None: ...

    def on_order_terminal(
        self,
        cid: ClientOrderId,
        inst_id: InstrumentId,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
        is_rejected: bool = False,
        reason: str = "",
    ) -> None: ...

    def on_order_accepted(self, event: OrderAccepted, *, precomp: PrecomputedTapeState) -> None: ...

    def on_order_updated(self, event: OrderUpdated) -> None: ...

    def on_order_modify_failed(self, cid: ClientOrderId, inst_id: InstrumentId) -> None: ...

    def on_order_cancel_rejected(self, cid: ClientOrderId, inst_id: InstrumentId) -> None: ...

    def reset(self) -> None: ...

    def cancel_lifecycle_orders(
        self,
        ctx: LifecycleContext | None = None,
        *,
        track_canceling_entry_idx: int | None = None,
    ) -> None: ...

    def handle_position_flat(
        self,
        idx: int,
        ts_event: int,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None: ...


class ModeAExecutorAdapter:
    """Adapt :class:`_ModeAExecutor` to :class:`ExecutorProtocol`."""

    __slots__ = ("_executor",)

    def __init__(self, executor: _ModeAExecutor) -> None:
        self._executor = executor

    def evaluate(self, ts_event: int, *, precomp: PrecomputedTapeState, is_live: bool) -> None:
        self._executor.evaluate(ts_event, precomp=precomp, is_live=is_live)

    def on_order_filled(
        self, event: OrderFilled, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        self._executor.on_order_filled(event, precomp=precomp, is_live=is_live)

    def on_order_terminal(
        self,
        cid: ClientOrderId,
        inst_id: InstrumentId,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
        is_rejected: bool = False,
        reason: str = "",
    ) -> None:
        del is_rejected
        self._executor.handle_terminal_nonfill(
            cid, inst_id, precomp=precomp, is_live=is_live, reason=reason
        )

    def on_order_accepted(self, event: OrderAccepted, *, precomp: PrecomputedTapeState) -> None:
        self._executor.on_order_accepted(event, precomp=precomp)

    def on_order_updated(self, event: OrderUpdated) -> None:
        self._executor.on_order_updated(event)

    def on_order_modify_failed(self, cid: ClientOrderId, inst_id: InstrumentId) -> None:
        self._executor.on_order_modify_failed(cid, inst_id)

    def on_order_cancel_rejected(self, cid: ClientOrderId, inst_id: InstrumentId) -> None:
        self._executor.on_order_cancel_rejected(cid, inst_id)

    def reset(self) -> None:
        self._executor.reset()

    def cancel_lifecycle_orders(
        self,
        ctx: LifecycleContext | None = None,
        *,
        track_canceling_entry_idx: int | None = None,
    ) -> None:
        if ctx is None:
            return
        self._executor.cancel_lifecycle_orders(
            ctx, track_canceling_entry_idx=track_canceling_entry_idx
        )

    def handle_position_flat(
        self,
        idx: int,
        ts_event: int,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        self._executor.handle_position_flat(idx, ts_event, precomp, is_live)


class ModeBExecutorAdapter:
    """Adapt :class:`_ModeBExecutor` to :class:`ExecutorProtocol`.

    Mode B has no lifecycle contexts: its rebalancer owns order state and reacts
    to terminal events itself, so the lifecycle-only members are no-ops.
    """

    __slots__ = ("_executor",)

    def __init__(self, executor: _ModeBExecutor) -> None:
        self._executor = executor

    def evaluate(self, ts_event: int, *, precomp: PrecomputedTapeState, is_live: bool) -> None:
        self._executor.evaluate(ts_event, precomp=precomp, is_live=is_live)

    def on_order_filled(
        self, event: OrderFilled, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        self._executor.on_order_filled(
            event.client_order_id,
            precomp=precomp,
            is_live=is_live,
            ts_event=int(event.ts_event),
        )

    def on_order_terminal(
        self,
        cid: ClientOrderId,
        inst_id: InstrumentId,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
        is_rejected: bool = False,
        reason: str = "",
    ) -> None:
        del inst_id, reason
        self._executor.on_order_terminal(
            cid, precomp=precomp, is_live=is_live, is_rejected=is_rejected
        )

    def on_order_accepted(self, event: OrderAccepted, *, precomp: PrecomputedTapeState) -> None:
        del event, precomp

    def on_order_updated(self, event: OrderUpdated) -> None:
        del event

    def on_order_modify_failed(self, cid: ClientOrderId, inst_id: InstrumentId) -> None:
        del cid, inst_id

    def on_order_cancel_rejected(self, cid: ClientOrderId, inst_id: InstrumentId) -> None:
        del cid, inst_id

    def reset(self) -> None:
        self._executor.reset()

    def cancel_lifecycle_orders(
        self,
        ctx: LifecycleContext | None = None,
        *,
        track_canceling_entry_idx: int | None = None,
    ) -> None:
        del ctx, track_canceling_entry_idx

    def handle_position_flat(
        self,
        idx: int,
        ts_event: int,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        del idx, ts_event, precomp, is_live
