"""Long limit ladder execution for Mode A OMS lifecycles."""

from math import isfinite as _isfinite
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard

lazy from nautilus_trader.model import ClientOrderId, OrderSide, Price, Quantity

from naughty.compiler._primitives import _QTY_EPS

if TYPE_CHECKING:
    from naughty.compiler.precompute import PrecomputedTapeState


class LadderPort(Protocol):
    """The ladder's own view of the strategy: resolve levels, read state, act on orders.

    Deliberately narrower than any executor: a stub implementing these methods is
    enough to unit-test level resolution, exit syncing, and partial fills.
    """

    def level_slots(self) -> tuple[int, ...]: ...
    def level_value(self, slot: int, precomp: PrecomputedTapeState) -> float: ...
    def resolve_level(
        self, level: float, precomp: PrecomputedTapeState
    ) -> tuple[Price, Quantity] | None: ...
    def take_profit_target(self, precomp: PrecomputedTapeState) -> Price | None: ...
    def enter_signal(self, precomp: PrecomputedTapeState) -> bool: ...
    def allocation(self, precomp: PrecomputedTapeState) -> float: ...
    def max_gross(self) -> float: ...
    def net_position(self) -> float: ...
    def order(self, cid: ClientOrderId) -> Any | None: ...
    def is_open(self, cid: ClientOrderId | None) -> TypeGuard[ClientOrderId]: ...
    def is_fully_filled(self, cid: ClientOrderId) -> bool: ...
    def make_qty(self, qty: float) -> Quantity: ...
    def submit_limit(
        self,
        *,
        side: OrderSide,
        quantity: Quantity,
        price: Price,
        reduce_only: bool = False,
    ) -> ClientOrderId: ...
    def modify(
        self,
        cid: ClientOrderId,
        *,
        quantity: Quantity | None = None,
        price: Price | None = None,
    ) -> bool: ...
    def cancel(self, cid: ClientOrderId | None) -> None: ...


class _LongLimitLadder:
    """Working-bid ladder with one shared dynamic limit exit for the filled position."""

    __slots__ = ("_entries", "_exit_id", "_pending", "_port", "_target")

    def __init__(self, port: LadderPort, num_levels: int) -> None:
        self._port = port
        self._entries: list[ClientOrderId | None] = [None] * num_levels
        self._exit_id: ClientOrderId | None = None
        self._target: Price | None = None
        self._pending: dict[ClientOrderId, tuple[Quantity | None, Price | None]] = {}

    def reset(self) -> None:
        self._entries[:] = [None] * len(self._entries)
        self._exit_id = None
        self._target = None
        self._pending.clear()

    def _is_inflight(self, cid: ClientOrderId | None) -> bool:
        if cid is None:
            return False
        order = self._port.order(cid)
        return order is not None and not order.is_closed

    def _request_modify(
        self, cid: ClientOrderId, *, quantity: Quantity | None, price: Price | None
    ) -> bool:
        request = (quantity, price)
        if self._pending.get(cid) == request:
            return False
        if not self._port.modify(cid, quantity=quantity, price=price):
            return False
        self._pending[cid] = request
        return True

    def evaluate(self, precomp: PrecomputedTapeState) -> None:
        port = self._port
        self._target = port.take_profit_target(precomp)
        if port.net_position() > _QTY_EPS:
            self.sync_exit()
            return
        if not port.enter_signal(precomp):
            return
        allocation = port.allocation(precomp)
        if not _isfinite(allocation) or allocation <= 0.0:
            return
        if allocation * len(self._entries) > port.max_gross() + _QTY_EPS:
            raise ValueError("Sum of ladder level allocations exceeds the gross exposure limit.")
        for i, slot in enumerate(port.level_slots()):
            level = port.level_value(slot, precomp)
            if not _isfinite(level) or level <= 0.0:
                continue
            resolved = port.resolve_level(level, precomp)
            if resolved is None:
                continue
            price, quantity = resolved
            cid = self._entries[i]
            if port.is_open(cid):
                self._request_modify(cid, quantity=quantity, price=price)
                continue
            if self._is_inflight(cid):
                continue
            self._entries[i] = port.submit_limit(
                side=OrderSide.BUY, quantity=quantity, price=price
            )

    def on_order_filled(self, cid: ClientOrderId) -> None:
        if self._port.is_fully_filled(cid):
            self.forget(cid)
        self.sync_exit()

    def on_order_accepted(self, cid: ClientOrderId) -> None:
        if cid == self._exit_id:
            self.sync_exit()

    def on_order_updated(self, cid: ClientOrderId) -> None:
        self._pending.pop(cid, None)

    def on_order_modify_failed(self, cid: ClientOrderId) -> None:
        self._pending.pop(cid, None)
        if (cid in self._entries or cid == self._exit_id) and self._port.is_open(cid):
            self._port.cancel(cid)

    def forget(self, cid: ClientOrderId) -> None:
        self._pending.pop(cid, None)
        if cid == self._exit_id:
            self._exit_id = None
        elif cid in self._entries:
            self._entries[self._entries.index(cid)] = None

    def sync_exit(self) -> None:
        port = self._port
        net_qty = port.net_position()
        cid = self._exit_id
        if net_qty <= _QTY_EPS:
            if port.is_open(cid):
                port.cancel(cid)
            return
        if self._target is None:
            return
        if port.is_open(cid):
            order = port.order(cid)
            filled = float(order.filled_qty) if order is not None else 0.0
            self._request_modify(
                cid, quantity=port.make_qty(net_qty + filled), price=self._target
            )
            return
        if self._is_inflight(cid):
            return
        self._exit_id = port.submit_limit(
            side=OrderSide.SELL,
            quantity=port.make_qty(net_qty),
            price=self._target,
            reduce_only=True,
        )
