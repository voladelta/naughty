"""Contract tests for the narrow OMS ports and unit tests for the limit ladder.

The in-memory gateway/read model here replace the Nautilus simulator for tests
that only need to assert observable port effects. ``test_stateful_oms.py`` keeps
the full simulator for end-to-end OMS behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import pytest
from nautilus_trader.common import Clock, OrderFactory
from nautilus_trader.model import ClientOrderId, InstrumentId, StrategyId, TraderId

import naughty as nt
from conftest import make_hl_instrument
from naughty.compiler import compile_strategy
from naughty.compiler.oms_ladder import LadderPort, _LongLimitLadder
from naughty.compiler.oms_mode_a import _ModeAExecutor
from naughty.compiler.oms_mode_b import _ModeBExecutor
from naughty.compiler.recovery import CancelOrder

if TYPE_CHECKING:
    from naughty.compiler._primitives import (
        ClockPort,
        OrderGateway,
        PositionReadModel,
        RiskGate,
    )


@dataclass
class _FakeOrder:
    client_order_id: Any
    is_closed: bool = False
    filled_qty: float = 0.0


@dataclass
class _InMemoryGateway:
    """Minimal OrderGateway: records every submission/amend/cancel."""

    submitted: list[Any] = field(default_factory=list)
    modified: list[tuple[Any, dict[str, Any]]] = field(default_factory=list)
    cancelled: list[Any] = field(default_factory=list)
    open_ids: set[Any] = field(default_factory=set)
    pending_cancel: set[Any] = field(default_factory=set)
    orders: dict[Any, _FakeOrder] = field(default_factory=dict)
    strategy_id: str = "SIM-001"
    order_factory: Any = None
    _seq: int = 0

    def submit_order(self, order: Any) -> None:
        self.submitted.append(order)
        self.open_ids.add(order.client_order_id)
        self.orders[order.client_order_id] = order

    def cancel_order(self, client_order_id: Any) -> None:
        self.cancelled.append(client_order_id)
        self.open_ids.discard(client_order_id)
        if client_order_id in self.orders:
            self.orders[client_order_id].is_closed = True

    def modify_order(
        self,
        client_order_id: Any,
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

    def get_order(self, client_order_id: Any) -> _FakeOrder | None:
        return self.orders.get(client_order_id)

    def is_order_open(self, client_order_id: Any) -> bool:
        return client_order_id in self.open_ids

    def is_order_pending_cancel_local(self, client_order_id: Any) -> bool:
        return client_order_id in self.pending_cancel


@dataclass
class _InMemoryReadModel:
    """Minimal PositionReadModel with a cache-like instrument/price lookup."""

    positions: dict[Any, float] = field(default_factory=dict)
    instruments: dict[Any, Any] = field(default_factory=dict)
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


class _PortHost:
    """Executor host assembled only from the narrow in-memory ports."""

    def __init__(self) -> None:
        self.gateway = _InMemoryGateway()
        self.read_model = _InMemoryReadModel()
        self.clock_port = _StubClock()
        self.risk = _StubRiskGate()
        self.order_factory = OrderFactory(
            TraderId("PORT-001"), StrategyId("PORT-STRAT-001"), Clock.new_test()
        )
        self.tracked_tca: list[tuple[Any, float, bool]] = []
        self.closed_positions: list[tuple[Any, bool]] = []

    @property
    def cache(self) -> _InMemoryReadModel:
        return self.read_model

    @property
    def clock(self) -> _StubClock:
        return self.clock_port

    def timestamp_ns(self) -> int:
        return self.clock_port.timestamp_ns()

    def submit_order(self, order: Any) -> None:
        self.gateway.submit_order(order)

    def cancel_order(self, client_order_id: Any) -> None:
        self.gateway.cancel_order(client_order_id)

    def modify_order(self, *args: Any, **kwargs: Any) -> None:
        self.gateway.modify_order(*args, **kwargs)

    def get_order(self, client_order_id: Any) -> Any:
        return self.gateway.get_order(client_order_id)

    def is_order_open(self, client_order_id: Any) -> bool:
        return self.gateway.is_order_open(client_order_id)

    def is_order_pending_cancel_local(self, client_order_id: Any) -> bool:
        return self.gateway.is_order_pending_cancel_local(client_order_id)

    def net_position(self, instrument_id: Any) -> float:
        return self.read_model.net_position(instrument_id)

    def cancel_all_orders(self, instrument_id: Any) -> None:
        del instrument_id
        for cid in list(self.gateway.open_ids):
            self.gateway.cancel_order(cid)

    def close_all_positions(self, instrument_id: Any, reduce_only: bool = False) -> None:
        self.closed_positions.append((instrument_id, reduce_only))

    def naughty_can_open_positions(self) -> bool:
        return self.risk.naughty_can_open_positions()

    def naughty_risk_max_gross(self) -> float | None:
        return self.risk.naughty_risk_max_gross()

    def naughty_check_new_order(self, *args: Any, **kwargs: Any) -> bool:
        return self.risk.naughty_check_new_order(*args, **kwargs)

    def naughty_track_order_tca(
        self, client_order_id: Any, *, decision_px: float, reduce_only: bool, order_context: str
    ) -> None:
        del order_context
        self.tracked_tca.append((client_order_id, decision_px, reduce_only))


def _compile(mode_a: bool) -> Any:
    inst = make_hl_instrument("BTC")
    builder = nt.Strategy("port_probe").use(nt.Hyperliquid(hip3=False))
    if mode_a:
        builder = (
            builder.long(enter=nt.close > 100.0, exit=nt.close < 99.0)
            .size(risk_pct=0.02, max_gross=1.0)
            .stop_loss(pct=0.04)
        )
    else:
        builder = builder.weights(nt.close * 0.0 + 1.0)
    return compile_strategy(builder, instruments={"BTC": inst.id}, timeframe="1h")


def test_mode_a_executor_cancels_through_the_in_memory_gateway() -> None:
    compiled = _compile(mode_a=True)
    host = _PortHost()
    cid = ClientOrderId("O-PORT-1")
    host.gateway.open_ids.add(cid)
    host.gateway.orders[cid] = _FakeOrder(client_order_id=cid)
    executor = _ModeAExecutor(
        host=cast("Any", host),
        spec=compiled._spec,
        plan=compiled._plan,
        tape=compiled._tape,
        valuation=compiled._valuation,
        lifecycles=(),
        tradable_symbols=compiled._tradable_symbols,
        tradable_inst_ids=compiled._tradable_inst_ids,
        tradable_inst_id_strs=compiled._tradable_inst_id_strs,
        inst_id_to_tradable_idx={},
        order_to_tradable_idx={},
        diagnostics={},
    )

    executor.apply_recovery(
        [CancelOrder(inst_idx=0, client_order_id=cid)], precomp=cast("Any", None)
    )

    assert host.gateway.cancelled == [cid]
    assert not host.gateway.is_order_open(cid)


def test_mode_b_executor_submits_reduce_only_flatten_through_ports() -> None:
    compiled = _compile(mode_a=False)
    host = _PortHost()
    iid: InstrumentId = compiled._tradable_inst_ids[0]
    host.read_model.instruments[iid] = make_hl_instrument("BTC")
    host.read_model.positions[iid] = 2.0
    stale_cid = ClientOrderId("O-STALE-1")
    host.gateway.open_ids.add(stale_cid)
    host.gateway.orders[stale_cid] = _FakeOrder(client_order_id=stale_cid)
    built: list[Any] = []
    executor = _ModeBExecutor(
        host=cast("Any", host),
        spec=compiled._spec,
        plan=compiled._plan,
        tape=compiled._tape,
        valuation=compiled._valuation,
        rebalancer=compiled._rebalancer,
        portfolio_model=None,
        every_ns=None,
        rebalance_timeout_ns=0,
        tradable_symbols=compiled._tradable_symbols,
        tradable_inst_ids=compiled._tradable_inst_ids,
        diagnostics={"flattens": 0},
        build_ctx_cb=cast("Any", lambda **_kwargs: None),
        timeout_cb=lambda _event: None,
    )

    submitted = executor._submit_reduce_only_flatten(
        0,
        2.0,
        detail="port test",
        diag_key="flattens",
        on_built=built.append,
    )

    assert submitted
    assert host.gateway.cancelled == [stale_cid]
    order = host.gateway.submitted[-1]
    assert order.is_reduce_only
    assert str(order.instrument_id) == str(iid)
    assert built == [order.client_order_id]
    assert host.tracked_tca[0][0] == order.client_order_id
    assert host.tracked_tca[0][2] is True
