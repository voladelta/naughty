"""Contract tests for the narrow OMS ports and unit tests for the limit ladder.

The in-memory gateway/read model here replace the Nautilus simulator for tests
that only need to assert observable port effects. ``test_stateful_oms.py`` keeps
the full simulator for end-to-end OMS behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import pytest

from naughty.compiler.oms_ladder import LadderPort, _LongLimitLadder

if TYPE_CHECKING:
    from naughty.compiler._primitives import (
        ClockPort,
        OrderGateway,
        PositionReadModel,
        RiskGate,
    )


@dataclass
class _FakeOrder:
    client_order_id: str
    is_closed: bool = False
    filled_qty: float = 0.0


@dataclass
class _InMemoryGateway:
    """Minimal OrderGateway: records every submission/amend/cancel."""

    submitted: list[Any] = field(default_factory=list)
    modified: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    open_ids: set[str] = field(default_factory=set)
    pending_cancel: set[str] = field(default_factory=set)
    orders: dict[str, _FakeOrder] = field(default_factory=dict)
    strategy_id: str = "SIM-001"
    order_factory: Any = None
    _seq: int = 0

    def submit_order(self, order: Any) -> None:
        self.submitted.append(order)
        self.open_ids.add(order.client_order_id)
        self.orders[order.client_order_id] = order

    def cancel_order(self, client_order_id: str) -> None:
        self.cancelled.append(client_order_id)
        self.open_ids.discard(client_order_id)
        if client_order_id in self.orders:
            self.orders[client_order_id].is_closed = True

    def modify_order(
        self,
        client_order_id: str,
        quantity: Any = None,
        price: Any = None,
        trigger_price: Any = None,
    ) -> None:
        self.modified.append(
            (
                client_order_id,
                {"quantity": quantity, "price": price, "trigger_price": trigger_price},
            )
        )

    def get_order(self, client_order_id: str) -> _FakeOrder | None:
        return self.orders.get(client_order_id)

    def is_order_open(self, client_order_id: str) -> bool:
        return client_order_id in self.open_ids

    def is_order_pending_cancel_local(self, client_order_id: str) -> bool:
        return client_order_id in self.pending_cancel


@dataclass
class _InMemoryReadModel:
    """Minimal PositionReadModel with a cache-like instrument/price lookup."""

    positions: dict[str, float] = field(default_factory=dict)
    instruments: dict[str, Any] = field(default_factory=dict)
    prices: dict[Any, Any] = field(default_factory=dict)
    portfolio: Any = None

    @property
    def cache(self) -> _InMemoryReadModel:
        return self

    def instrument(self, instrument_id: Any) -> Any | None:
        return self.instruments.get(instrument_id)

    def mark_price(self, instrument_id: Any) -> Any | None:
        return self.prices.get(instrument_id)

    def net_position(self, instrument_id: Any) -> float:
        return self.positions.get(instrument_id, 0.0)


@dataclass
class _StubClock:
    now_ns: int = 42
    clock: Any = None

    def timestamp_ns(self) -> int:
        return self.now_ns


@dataclass
class _StubRiskGate:
    allow: bool = True
    max_gross: float | None = None
    checked: list[tuple[str, float]] = field(default_factory=list)

    def naughty_can_open_positions(self) -> bool:
        return self.allow

    def naughty_risk_max_gross(self) -> float | None:
        return self.max_gross

    def naughty_check_new_order(
        self,
        symbol: str,
        *,
        order_notional: float,
        current_gross_notional: float,
        equity: float,
        is_reduce_only: bool = False,
    ) -> bool:
        self.checked.append((symbol, order_notional))
        return self.allow or is_reduce_only


def _submit_one(gateway: OrderGateway) -> str:
    order = _FakeOrder(client_order_id="O-1")
    gateway.submit_order(order)
    return order.client_order_id


def test_order_gateway_records_submissions_and_returns_ids() -> None:
    gateway = _InMemoryGateway()
    cid = _submit_one(cast("OrderGateway", gateway))
    assert cid == "O-1"
    assert [o.client_order_id for o in gateway.submitted] == ["O-1"]
    assert gateway.is_order_open(cid)
    gateway.modify_order(cid, price=101.0)
    assert gateway.modified == [(cid, {"quantity": None, "price": 101.0, "trigger_price": None})]
    gateway.cancel_order(cid)
    assert gateway.cancelled == [cid]
    assert not gateway.is_order_open(cid)


def test_position_read_model_returns_positions_instruments_and_marks() -> None:
    model = cast("PositionReadModel", _InMemoryReadModel(
        positions={"BTCUSDT": 2.5},
        instruments={"BTCUSDT": "BTC-PERP"},
        prices={"BTCUSDT": 101_000.0},
    ))
    btc = cast("Any", "BTCUSDT")
    assert model.net_position(btc) == 2.5
    assert model.net_position(cast("Any", "ETHUSDT")) == 0.0
    assert model.instrument(btc) == "BTC-PERP"
    assert model.mark_price(btc) == 101_000.0


def test_clock_port_reports_timestamp() -> None:
    clock: ClockPort = _StubClock(now_ns=123)
    assert clock.timestamp_ns() == 123


def test_risk_gate_returns_allow_or_deny() -> None:
    gate: RiskGate = _StubRiskGate(allow=False)
    assert not gate.naughty_can_open_positions()
    assert not gate.naughty_check_new_order(
        "BTCUSDT", order_notional=10.0, current_gross_notional=1.0, equity=100.0
    )
    assert gate.naughty_check_new_order(
        "BTCUSDT",
        order_notional=10.0,
        current_gross_notional=1.0,
        equity=100.0,
        is_reduce_only=True,
    )
    assert gate.naughty_risk_max_gross() is None


class _StubLadderPort:
    """Records ladder actions; returns pre-programmed level resolutions."""

    def __init__(self, levels: dict[int, float], prices: dict[float, float]) -> None:
        self.levels = levels
        self.prices = prices
        self.position = 0.0
        self.target: float | None = 110.0
        self.enter = True
        self.alloc = 0.1
        self.gross = 1.0
        self.orders: dict[str, _FakeOrder] = {}
        self.submitted: list[tuple[str, float, float, bool]] = []
        self.modified: list[tuple[str, float | None, float | None]] = []
        self.cancelled: list[str] = []
        self.qty_requests: list[float] = []
        self._seq = 0

    def level_slots(self) -> tuple[int, ...]:
        return tuple(self.levels)

    def level_value(self, slot: int, precomp: Any) -> float:
        return self.levels[slot]

    def resolve_level(self, level: float, precomp: Any) -> Any:
        if level not in self.prices:
            return None
        return level, self.prices[level]

    def take_profit_target(self, precomp: Any) -> float | None:
        return self.target

    def enter_signal(self, precomp: Any) -> bool:
        return self.enter

    def allocation(self, precomp: Any) -> float:
        return self.alloc

    def max_gross(self) -> float:
        return self.gross

    def net_position(self) -> float:
        return self.position

    def order(self, cid: Any) -> Any:
        return self.orders.get(cid)

    def is_open(self, cid: Any) -> Any:
        return cid is not None and cid in self.orders and not self.orders[cid].is_closed

    def is_fully_filled(self, cid: Any) -> bool:
        order = self.orders.get(cid)
        return order is None or order.filled_qty >= 1.0

    def make_qty(self, qty: float) -> Any:
        self.qty_requests.append(qty)
        return qty

    def submit_limit(
        self, *, side: Any, quantity: Any, price: Any, reduce_only: bool = False
    ) -> Any:
        self._seq += 1
        cid = f"O-{self._seq}"
        self.orders[cid] = _FakeOrder(client_order_id=cid)
        self.submitted.append((side.name, quantity, price, reduce_only))
        return cid

    def modify(
        self, cid: Any, *, quantity: Any = None, price: Any = None
    ) -> bool:
        self.modified.append((cid, quantity, price))
        return True

    def cancel(self, cid: Any) -> None:
        if cid is not None:
            self.cancelled.append(cid)
            if cid in self.orders:
                self.orders[cid].is_closed = True


def _make_ladder(
    levels: dict[int, float], prices: dict[float, float]
) -> tuple[Any, _StubLadderPort]:
    port = _StubLadderPort(levels, prices)
    ladder_port: LadderPort = cast("LadderPort", port)
    ladder = _LongLimitLadder(ladder_port, len(levels))
    return ladder, port


def test_ladder_resolves_each_level_and_resubmits_while_open() -> None:
    ladder, port = _make_ladder({0: 99.0, 1: 98.0}, {99.0: 10.0, 98.0: 20.0})
    ladder.evaluate(precomp=None)

    assert [(qty, px) for _, qty, px, _ in port.submitted] == [(10.0, 99.0), (20.0, 98.0)]
    assert [cid for cid, _, _ in port.modified] == []

    ladder.evaluate(precomp=None)

    assert len(port.submitted) == 2
    assert [(qty, px) for _, qty, px in port.modified] == [(10.0, 99.0), (20.0, 98.0)]


def test_ladder_skips_levels_without_a_resolution_or_signal() -> None:
    ladder, port = _make_ladder({0: 99.0}, {})
    ladder.evaluate(precomp=None)
    assert port.submitted == []

    ladder, port = _make_ladder({0: 99.0}, {99.0: 10.0})
    port.enter = False
    ladder.evaluate(precomp=None)
    assert port.submitted == []


def test_ladder_rejects_allocations_above_gross_limit() -> None:
    ladder, port = _make_ladder({0: 99.0, 1: 98.0}, {99.0: 10.0, 98.0: 20.0})
    port.alloc = 0.6
    port.gross = 1.0
    with pytest.raises(ValueError, match="gross exposure limit"):
        ladder.evaluate(precomp=None)


def test_ladder_syncs_exit_to_total_position_including_filled_qty() -> None:
    ladder, port = _make_ladder({0: 99.0}, {99.0: 10.0})
    ladder.evaluate(precomp=None)
    entry_cid = next(iter(port.orders))
    port.orders[entry_cid].filled_qty = 1.0

    port.position = 5.0
    ladder.evaluate(precomp=None)

    sells = [s for s in port.submitted if s[0] == "SELL"]
    assert sells == [("SELL", 5.0, 110.0, True)]

    exit_order = port.orders["O-2"]
    exit_order.filled_qty = 2.0
    ladder.sync_exit()
    assert port.modified[-1] == ("O-2", 7.0, 110.0)


def test_ladder_cancels_exit_when_flat_and_forgets_filled_entries() -> None:
    ladder, port = _make_ladder({0: 99.0}, {99.0: 10.0})
    ladder.evaluate(precomp=None)
    cid = next(iter(port.orders))
    port.position = 3.0
    ladder.sync_exit()
    exit_cid = "O-2"

    port.position = 0.0
    ladder.sync_exit()
    assert port.cancelled == [exit_cid]

    port.orders[cid].filled_qty = 1.0
    ladder.on_order_filled(cid)
    port.orders[cid].is_closed = True
    ladder.evaluate(precomp=None)
    assert len(port.submitted) == 3  # one new entry bid after the fill was forgotten


def test_ladder_pending_modify_is_deduplicated_until_updated() -> None:
    ladder, port = _make_ladder({0: 99.0}, {99.0: 10.0})
    ladder.evaluate(precomp=None)
    ladder.evaluate(precomp=None)
    ladder.evaluate(precomp=None)
    assert len(port.modified) == 1

    ladder.on_order_updated("O-1")
    ladder.evaluate(precomp=None)
    assert len(port.modified) == 2
