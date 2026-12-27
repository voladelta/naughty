"""Tests for Binance kline flow, batched subscriptions, filtered instruments, and keepalive."""

from __future__ import annotations

import socket
import time
from typing import TYPE_CHECKING, Any

import pytest
from nautilus_trader.adapters.binance import BinanceBar, BinanceInstrumentProviderConfig
from nautilus_trader.model import Bar, CustomData, InstrumentId, Price, Quantity

import naughty as nt
from naughty import buy_vol, close, sell_vol, stream
from naughty.funding import FundingLedgerFSM
from naughty.live.bridge import (
    _binance_bar_data_type,
    _LiveAuxBridgeActor,
    build_live_subscription_plan,
)
from naughty.live.service import render_systemd_unit
from naughty.live.state import _JsonlEventLogger
from naughty.live.watchdog import DEFAULT_WATCHDOG_SECS, StartupKeepalive, SystemdNotifier

if TYPE_CHECKING:
    from pathlib import Path

_DAY_NS = 86_400 * 1_000_000_000
_T0_NS = 1_767_225_600_000_000_000  # 2026-01-01T00:00:00Z


class _FakeClock:
    def __init__(self, now_ns: int = _T0_NS) -> None:
        self._now = now_ns

    def timestamp_ns(self) -> int:
        return self._now

    def set_timer_ns(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_time_alert_ns(self, *args: Any, **kwargs: Any) -> None:
        pass

    def cancel_timer(self, *args: Any, **kwargs: Any) -> None:
        pass

    def cancel_time_alert(self, *args: Any, **kwargs: Any) -> None:
        pass


class _FakeCache:
    def __init__(self, present: set[InstrumentId]) -> None:
        self._present = set(present)

    def instrument(self, iid: InstrumentId) -> object | None:
        return object() if iid in self._present else None

    def accounts_total(self) -> list[Any]:
        return []

    def positions_open(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []


class _RecordingBridge(_LiveAuxBridgeActor):
    def __init__(self) -> None:
        super().__init__()
        self._fake_clock = _FakeClock()
        self._fake_cache = _FakeCache(set())
        self.calls: list[tuple[str, Any]] = []

    @property
    def clock(self) -> Any:
        return self._fake_clock

    @property
    def cache(self) -> Any:
        return self._fake_cache

    def subscribe_quotes(self, target: Any, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("quotes", target))

    def subscribe_trades(self, target: Any, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("trades", target))

    def subscribe_mark_prices(self, target: Any, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("mark_prices", target))

    def subscribe_index_prices(self, target: Any, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("index_prices", target))

    def subscribe_funding_rates(self, target: Any, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("funding_rates", target))

    def subscribe_bars(self, target: Any, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("bars", target))

    def subscribe_data(
        self, data_type: Any, client_id: Any = None, *args: Any, **kwargs: Any
    ) -> None:
        self.calls.append(("data", (data_type, client_id)))

    def request_instrument(self, iid: InstrumentId, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("request_instrument", iid))


def test_subscription_plan_uses_bar_trade_flow_instead_of_aggtrade_for_binance_futures() -> None:
    assert nt.Binance(market="usdm").supports_bar_trade_flow is True
    assert nt.Binance(market="coinm").supports_bar_trade_flow is True
    assert nt.Binance(market="spot").supports_bar_trade_flow is False

    # Bar-resolution strategy on Binance Futures uses kline BinanceBar, NOT @aggTrade.
    plan_bar = build_live_subscription_plan(
        frozenset({"buy_vol", "sell_vol", "quote_vol"}),
        min_resolution="bar",
        timeframe="1d",
        supports_asset_ctxs=False,
        supports_sub_minute_synthesis=False,
        supports_bar_trade_flow=True,
        live_mtm=True,
    )
    assert plan_bar.bar_trade_flow is True
    assert plan_bar.trades is False
    assert plan_bar.mark_prices is True

    # Tick-resolution strategies still subscribe to live trades.
    plan_tick = build_live_subscription_plan(
        frozenset({"buy_vol"}),
        min_resolution="tick",
        timeframe="1m",
        supports_asset_ctxs=False,
        supports_sub_minute_synthesis=False,
        supports_bar_trade_flow=True,
    )
    assert plan_tick.bar_trade_flow is False
    assert plan_tick.trades is True

    # Venues without bar-native taker flow still use trade aggregation.
    plan_hl = build_live_subscription_plan(
        frozenset({"buy_vol", "sell_vol", "quote_vol"}),
        min_resolution="bar",
        timeframe="1d",
        supports_asset_ctxs=True,
        supports_sub_minute_synthesis=False,
        supports_bar_trade_flow=False,
    )
    assert plan_hl.bar_trade_flow is False
    assert plan_hl.trades is True


def test_binance_client_configs_filter_instrument_ids_by_default() -> None:
    venue = nt.Binance(market="usdm")
    btc = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
    eth = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")

    data_cfg = venue.build_data_client_config(instrument_ids=(btc, eth, btc))
    assert data_cfg.instrument_provider is not None
    assert data_cfg.instrument_provider.load_all is False
    assert list(data_cfg.instrument_provider.load_ids) == [
        "BTCUSDT-PERP.BINANCE",
        "ETHUSDT-PERP.BINANCE",
    ]

    exec_cfg = venue.build_live_exec_config(symbols=("BTCUSDT", "ETHUSDT"))
    assert exec_cfg.instrument_provider is not None
    assert exec_cfg.instrument_provider.load_all is False
    assert list(exec_cfg.instrument_provider.load_ids) == [
        "BTCUSDT-PERP.BINANCE",
        "ETHUSDT-PERP.BINANCE",
    ]

    explicit = BinanceInstrumentProviderConfig(load_all=True)
    override_cfg = venue.build_data_client_config(
        instrument_provider=explicit,
        instrument_ids=(btc,),
    )
    assert override_cfg.instrument_provider is not None
    assert override_cfg.instrument_provider.load_all is True


def test_bridge_binance_bar_flow_batches_subscriptions_and_injects_aux_before_dispatch(
    tmp_path: Path,
) -> None:
    btc_iid = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
    eth_iid = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
    sol_iid = InstrumentId.from_str("SOLUSDT-PERP.BINANCE")

    strat = (
        nt.Strategy("bn_kline_flow_test")
        .long(enter=(buy_vol > sell_vol) & (stream("quote_vol") > 1_000.0) & (close > 0.0))
        .size(qty=1.0)
    )
    inst_map = {"BTCUSDT": btc_iid, "ETHUSDT": eth_iid}
    compiled = strat.compile(timeframe="1d", instruments=inst_map)
    bts = tuple(compiled._subscribe_bar_types)
    assert len(bts) == 2

    compiled.naughty_set_subscribed_bar_types(bts, bridge_forwarded=True)
    # Compiled strategy must not double-subscribe when bridge forwards BinanceBar.
    compiled_subs: list[Any] = []
    compiled.subscribe_bars = compiled_subs.append  # type: ignore[method-assign]
    compiled._detect_live_clock = lambda: True  # type: ignore[method-assign]
    compiled._pre_hydrated_bar_types.update(bts)
    compiled._reconcile_open_state = lambda: None  # type: ignore[method-assign]
    compiled.on_start()
    assert compiled_subs == []

    forwarded_bars: list[tuple[Bar, dict[str, float], dict[int, float]]] = []

    def _spy_on_bar(bar: Bar) -> None:
        sym = "BTCUSDT" if bar.bar_type.instrument_id == btc_iid else "ETHUSDT"
        feed = compiled._bar_type_to_feed[bar.bar_type]
        aux_snapshot = dict(bridge.last_aux.get(sym, {}))
        compiled_aux = dict(compiled._live_aux_by_tf_sym.get(feed, {}))
        forwarded_bars.append((bar, aux_snapshot, compiled_aux))

    compiled.on_bar = _spy_on_bar  # type: ignore[method-assign]

    venue = nt.Binance(market="usdm")
    bridge = _RecordingBridge()
    bridge._fake_cache = _FakeCache({btc_iid, eth_iid, sol_iid})
    with _JsonlEventLogger(tmp_path / "events.jsonl") as ev_log:
        bridge.configure(
            compiled_strategy=compiled,
            symbol_by_inst_id={btc_iid: "BTCUSDT", eth_iid: "ETHUSDT"},
            live_venue=venue,
            event_logger=ev_log,
            mode="paper",
            strategy_name=strat.name,
            trader_id="BN-FLOW-001",
            timeframe="1d",
            traded_symbols=("BTCUSDT", "ETHUSDT"),
            reference_symbols=(),
            funding_ledger=FundingLedgerFSM(),
            bars_timestamp_on_close=True,
        )
        assert bridge.subscription_plan.bar_trade_flow is True
        assert bridge.subscription_plan.trades is False

        bridge.on_start()

        # Batched subscriptions (1 call per stream kind, zero trades subscription).
        kinds = [k for k, _ in bridge.calls]
        assert "trades" not in kinds
        assert kinds.count("mark_prices") == 1
        assert kinds.count("funding_rates") == 1
        assert kinds.count("bars") == 1
        bars_arg = dict(bridge.calls)["bars"]
        assert isinstance(bars_arg, list) and len(bars_arg) == 2

        data_subs = [payload for kind, payload in bridge.calls if kind == "data"]
        assert len(data_subs) == 2
        for dt, client_id in data_subs:
            assert dt.type_name == "BinanceBar"
            assert client_id is None

        btc_bt = next(bt for bt in bts if bt.instrument_id == btc_iid)
        close_ts = _T0_NS + _DAY_NS - 1_000_000  # 23:59:59.999Z like Binance kline close

        # Core Bar arrives first -> bridge waits for paired BinanceBar.
        raw_bar = Bar(
            btc_bt,
            Price.from_str("100.0"),
            Price.from_str("110.0"),
            Price.from_str("95.0"),
            Price.from_str("105.0"),
            Quantity.from_str("50.0"),
            close_ts,
            close_ts,
        )
        bridge.on_bar(raw_bar)
        assert bridge.bars_received == 0
        assert forwarded_bars == []

        # Paired BinanceBar arrives next -> injects exact flow aux, then dispatches!
        bbar = BinanceBar.from_dict(
            {
                "type": "BinanceBar",
                "bar_type": str(btc_bt),
                "open": "100.0",
                "high": "110.0",
                "low": "95.0",
                "close": "105.0",
                "volume": "50.0",
                "quote_volume": "5250.0",
                "count": 42,
                "taker_buy_base_volume": "32.5",
                "taker_buy_quote_volume": "3412.5",
                "ts_event": close_ts,
                "ts_init": close_ts,
            }
        )
        bridge.on_data(CustomData(_binance_bar_data_type(btc_bt), bbar))
        assert bridge.bars_received == 1
        assert len(forwarded_bars) == 1
        dispatched_bar, aux_at_dispatch, compiled_aux = forwarded_bars[0]
        assert dispatched_bar.bar_type == btc_bt
        assert aux_at_dispatch["buy_vol"] == pytest.approx(32.5)
        assert aux_at_dispatch["sell_vol"] == pytest.approx(17.5)
        assert aux_at_dispatch["quote_vol"] == pytest.approx(5250.0)
        col_map = compiled._tape.aux_name_to_col
        assert compiled_aux[col_map["buy_vol"]] == pytest.approx(32.5)
        assert compiled_aux[col_map["sell_vol"]] == pytest.approx(17.5)
        assert compiled_aux[col_map["quote_vol"]] == pytest.approx(5250.0)

        # Dynamic universe hot-add also registers BinanceBar custom data subscription.
        bridge.calls.clear()
        added = bridge._apply_new_universe_symbols(("SOLUSDT",))
        assert added == ("SOLUSDT",)
        sol_data_subs = [payload for kind, payload in bridge.calls if kind == "data"]
        assert len(sol_data_subs) == 1
        assert sol_data_subs[0][0].type_name == "BinanceBar"
        assert sol_data_subs[0][0].metadata["instrument_id"] == str(sol_iid)
        assert sol_data_subs[0][1] is None

        bridge.shutdown()


def test_systemd_notify_extend_timeout_and_startup_keepalive(tmp_path: Path) -> None:
    sock_path = tmp_path / "notify.sock"
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(str(sock_path))
    sock.settimeout(0.5)
    try:
        notifier = SystemdNotifier(notify_socket=str(sock_path), from_env=False)
        with pytest.raises(ValueError, match="usec"):
            notifier.notify_extend_timeout(0)

        keepalive = StartupKeepalive(
            notifier,
            status="Starting demo...",
            interval_secs=1.0,
            extend_secs=120.0,
        )
        keepalive.start()
        keepalive.set_status("Hydrating warmup...")
        time.sleep(0.05)
        keepalive.stop()
        keepalive.stop()  # idempotent

        msgs: list[str] = []
        while True:
            try:
                msgs.append(sock.recv(4096).decode("utf-8"))
            except TimeoutError:
                break

        assert len(msgs) >= 2
        assert "EXTEND_TIMEOUT_USEC=120000000" in msgs[0]
        assert "STATUS=Starting demo..." in msgs[0]
        assert any("STATUS=Hydrating warmup..." in m for m in msgs)
    finally:
        sock.close()

    assert DEFAULT_WATCHDOG_SECS == 180
    unit = render_systemd_unit(
        name="bn-v2",
        mode="paper",
        strategy_name="master_binance",
        exec_start="/usr/bin/python3 -m naughty run paper strat.py",
        working_dir=tmp_path,
    )
    assert "Type=notify" in unit
    assert "NotifyAccess=all" in unit
    assert "TimeoutStartSec=600" in unit
    assert "WatchdogSec=180s" in unit
