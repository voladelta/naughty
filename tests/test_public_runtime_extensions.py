"""Tests for stateful indicators, arm_on_close, run(observer=...), and public runtime API."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np
import polars as pl
import pytest
from nautilus_trader.model import OrderFilled, OrderSide

import naughty as nt
from naughty.compiler import NaughtyStrategy, PositionState
from naughty.compiler.persistence import _canonicalize_expr_shallow, _canonicalize_spec_value
from naughty.strategy.plan import _collect_by_timeframes
from naughty.ta import close, vwma


@nt.indicator(stateful=True)
@dataclass(slots=True)
class _RunningBand:
    scale: float
    value: float = field(default=math.nan, init=False)

    def update(self, c: float) -> float:
        if not math.isfinite(c):
            return math.nan
        if math.isnan(self.value):
            self.value = c
        else:
            self.value = self.value * (1.0 - self.scale) + c * self.scale
        return self.value

    def reset(self) -> None:
        self.value = math.nan

    def save_state(self) -> dict[str, float]:
        return {"value": self.value}

    def load_state(self, state: dict[str, float]) -> None:
        self.value = state["value"]


@nt.indicator(stateful=True, position_aware=True)
@dataclass(slots=True)
class _HeldClearLatch:
    value: float = field(default=0.0, init=False)
    pending: float = field(default=0.0, init=False)
    _pos_reader: Callable[[], PositionState] = field(default=PositionState, init=False, repr=False)

    def bind_position(self, reader: Callable[[], PositionState]) -> None:
        self._pos_reader = reader

    def update(self, candidate: float) -> float:
        self.value = candidate if candidate > 0.0 else self.pending
        pos = self._pos_reader()
        held = pos.side == OrderSide.BUY and pos.filled_qty > 0.0
        self.pending = 0.0 if held else self.value
        return self.value

    def reset(self) -> None:
        self.value = self.pending = 0.0

    def save_state(self) -> dict[str, float]:
        return {"value": self.value, "pending": self.pending}

    def load_state(self, state: dict[str, float]) -> None:
        self.value = state["value"]
        self.pending = state["pending"]


def _make_bars(
    o: list[float], h: list[float], lo: list[float], c: list[float]
) -> pl.DataFrame:
    n = len(c)
    t0 = 1_704_067_200_000_000_000
    hour_ns = 3_600_000_000_000
    return pl.DataFrame(
        {
            "ts_event": np.arange(n, dtype=np.int64) * hour_ns + t0,
            "open": np.array(o, dtype=np.float64),
            "high": np.array(h, dtype=np.float64),
            "low": np.array(lo, dtype=np.float64),
            "close": np.array(c, dtype=np.float64),
            "volume": np.full(n, 1000.0, dtype=np.float64),
        }
    )


def test_stateful_indicator_parity_and_pickle() -> None:
    expr = _RunningBand(close, scale=0.25)
    unpickled = pickle.loads(pickle.dumps(expr))
    assert unpickled.cse_key() == expr.cse_key()
    assert unpickled.stateful is True
    assert unpickled.position_aware is False

    c = [100.0 + (i % 7) - 3.0 for i in range(40)]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    strat = (
        nt.Strategy("stateful_band")
        .long(enter=close > expr, exit=close < expr)
        .size(pct_equity=0.5)
    )
    report = nt.verify_parity(strat, data={"BTCUSDT": df}, timeframe="1h", restart_bar=20)
    assert report.passed


def test_position_aware_stateful_indicator_clears_when_held() -> None:
    c = [100.0] * 10
    o = list(c)
    h = list(c)
    lo = list(c)
    # Bar 3: candidate=1.0 arms latch; Bar 4: enters long; Bar 5: latch clears while held
    c[3] = 105.0
    h[3] = 105.0
    df = _make_bars(o, h, lo, c)

    latch = _HeldClearLatch(nt.when(close > 102.0, 1.0).otherwise(0.0))
    strat = (
        nt.Strategy("pos_aware")
        .long(enter=latch > 0.0)
        .size(pct_equity=0.5)
        .watch(latch=latch)
    )
    res = nt.run(
        strat, data={"BTCUSDT": df}, timeframe="1h", capital=10_000.0, venue="BINANCE_PERP"
    )
    vals = res.watched().get_column("latch").to_list()
    assert vals[3] == 1.0
    assert vals[4] == 1.0
    # Once long fill occurs on bar 4, pending clears so bar 5 drops to 0.0
    assert vals[5] == 0.0


def test_stop_loss_arm_on_close_defers_fill_bar_stop() -> None:
    with pytest.raises(nt.InvalidExprError, match="arm_on_close"):
        nt.Strategy("bad").long(enter=close > 0.0).size(pct_equity=0.5).stop_loss(
            offset=2.0, dynamic=False, arm_on_close=True
        )

    n = 12
    o = [100.0] * n
    h = [100.0] * n
    lo = [100.0] * n
    c = [100.0] * n
    # Bar 4: signal closes at 105 -> resting limit entry at 104 submitted for bar 5
    c[4], h[4] = 105.0, 105.0
    # Bar 5 (fill bar): dips to 98 (fills 104; would hit SL=102 if armed), closes at 104
    o[5], h[5], lo[5], c[5] = 105.0, 105.0, 98.0, 104.0
    # Bar 6: armed SL at 102 is hit when low drops to 101
    o[6], h[6], lo[6], c[6] = 104.0, 104.0, 101.0, 102.0
    df = _make_bars(o, h, lo, c)

    strat = (
        nt.Strategy("arm_on_close_test")
        .long(enter=close.crosses_above(102.0), order=nt.Order.limit(at=close - 1.0))
        .size(pct_equity=0.5)
        .stop_loss(offset=2.0, dynamic=True, arm_on_close=True)
    )
    res = nt.run(
        strat, data={"BTCUSDT": df}, timeframe="1h", capital=10_000.0, venue="BINANCE_PERP"
    )
    t0 = 1_704_067_200_000_000_000
    hour_ns = 3_600_000_000_000
    trade = res.trades().row(0, named=True)
    assert trade["is_closed"] is True
    assert (int(trade["ts_opened"]) - t0) // hour_ns == 5
    # Must NOT have stopped out on fill bar 5; must stop out on bar 6
    assert (int(trade["ts_closed"]) - t0) // hour_ns == 6


def test_run_observer_and_public_runtime_api() -> None:
    fills: list[OrderFilled] = []

    class _Observer:
        def on_order_filled(self, event: OrderFilled, *, strategy: NaughtyStrategy) -> None:
            fills.append(event)

        def on_position_opened(self, event: Any, *, strategy: NaughtyStrategy) -> None:
            pass

        def on_position_changed(self, event: Any, *, strategy: NaughtyStrategy) -> None:
            pass

        def on_position_closed(self, event: Any, *, strategy: NaughtyStrategy) -> None:
            pass

    class _TrimRuntime(NaughtyStrategy):
        def naughty_finalize_base_step(self, ts_event: int, *, allow_orders: bool) -> None:
            super().naughty_finalize_base_step(ts_event, allow_orders=allow_orders)
            if not allow_orders:
                return
            assert self.naughty_current_equity() > 0.0
            assert self.naughty_current_gross_notional() >= 0.0
            assert self.naughty_risk_limits() is None
            for idx, iid in enumerate(self.naughty_tradable_instruments()):
                assert self.naughty_tradable_index(iid) == idx
                assert self.naughty_tradable_symbols()[idx] == "BTCUSDT"
                pos = self.naughty_position_state(idx)
                if pos.side != OrderSide.BUY or pos.has_pending_exit or pos.has_pending_scale_out:
                    continue
                watched = self.naughty_last_watched(idx)
                if watched["trim"]:
                    inst = self.cache.instrument(iid)
                    assert inst is not None
                    self.naughty_submit_scale_out(
                        idx, side=OrderSide.SELL, quantity=inst.make_qty(pos.filled_qty * 0.5)
                    )
                elif watched["stop"]:
                    self.naughty_close_position(idx, stop_hit=True)

    c = [100.0, 100.0, 105.0, 105.0, 110.0, 105.0, 90.0, 90.0, 90.0]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    strat = (
        nt.Strategy("public_rt")
        .with_runtime(_TrimRuntime)
        .long(enter=close.crosses_above(102.0))
        .size(pct_equity=0.5)
        .watch(trim=close > 108.0, stop=close < 95.0)
    )
    res = nt.run(
        strat,
        data={"BTCUSDT": df},
        timeframe="1h",
        capital=10_000.0,
        venue="BINANCE_PERP",
        observer=_Observer(),
    )
    assert len(fills) >= 3  # entry + scale-out + stop close
    assert res.metrics["stop_hit_rate"] > 0.0


def test_plan_fingerprint_omits_legacy_default_fields() -> None:
    """Default runtime_cls/arm_on_close/stateful fields do not break pre-0.14.9 fingerprints."""

    @nt.indicator(window=3)
    def _legacy_udf(arr: Any) -> float:
        return float(arr[-1])

    class _RtA(NaughtyStrategy):
        pass

    class _RtB(NaughtyStrategy):
        pass

    base = (
        nt.Strategy("fp_compat")
        .long(enter=close > _legacy_udf(close))
        .size(pct_equity=0.5)
        .stop_loss(pct=0.02)
    )
    spec_payload = _canonicalize_spec_value(base)
    assert "runtime_cls" not in spec_payload
    assert "arm_on_close" not in spec_payload["stop_loss_spec"]

    udf_expr = _legacy_udf(close)
    expr_payload = _canonicalize_expr_shallow(udf_expr)
    assert "stateful" not in expr_payload["params"]
    assert "position_aware" not in expr_payload["params"]

    fp_a = _canonicalize_spec_value(base.with_runtime(_RtA))["runtime_cls"]
    fp_b = _canonicalize_spec_value(base.with_runtime(_RtB))["runtime_cls"]
    assert fp_a != fp_b


def test_position_aware_universe_filter_bypasses_stage1_pruning() -> None:
    """Position-aware universe filters must not be pruned by Stage-1 without a position reader."""

    @nt.indicator(stateful=True, position_aware=True)
    @dataclass(slots=True)
    class _RequireReader:
        value: float = field(default=0.0, init=False)
        _pos_reader: Callable[[], PositionState] | None = field(
            default=None, init=False, repr=False
        )

        def bind_position(self, reader: Callable[[], PositionState]) -> None:
            self._pos_reader = reader

        def update(self, c: float) -> float:
            if self._pos_reader is None:
                msg = "position reader not bound"
                raise RuntimeError(msg)
            self.value = 1.0 if c > 0.0 else 0.0
            return self.value

        def reset(self) -> None:
            self.value = 0.0

        def save_state(self) -> dict[str, float]:
            return {"value": self.value}

        def load_state(self, state: dict[str, float]) -> None:
            self.value = state["value"]

    c = [100.0, 100.0, 105.0, 106.0, 107.0, 108.0]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    strat = (
        nt.Strategy("pos_aware_uni")
        .universe(nt.Universe(where=_RequireReader(close) > 0.5))
        .long(enter=close > 104.0)
        .size(pct_equity=0.5)
    )
    res = nt.run(
        strat,
        data={"BTCUSDT": df, "ETHUSDT": df},
        timeframe="1h",
        capital=10_000.0,
        venue="BINANCE_PERP",
    )
    assert len(res.trades()) >= 2


def test_symbol_bound_position_aware_indicator_reads_bound_symbol() -> None:
    """A symbol-bound position_aware indicator on a non-zero tradable index reads its own symbol."""
    btc_c = [100.0] * 10
    eth_c = [100.0, 100.0, 100.0, 105.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    btc_df = _make_bars(btc_c, [x + 1.0 for x in btc_c], [x - 1.0 for x in btc_c], btc_c)
    eth_df = _make_bars(eth_c, [x + 1.0 for x in eth_c], [x - 1.0 for x in eth_c], eth_c)

    eth_close = close.on("ETHUSDT")
    eth_latch = _HeldClearLatch(nt.when(eth_close > 102.0, 1.0).otherwise(0.0))
    # Only ETHUSDT enters long (BTCUSDT stays flat), so if eth_latch wrongly read BTCUSDT
    # (index 0), it would never clear on bar 5.
    strat = (
        nt.Strategy("sym_bound_pos")
        .long(enter=close > 102.0)
        .size(pct_equity=0.25)
        .watch(eth_latch=eth_latch)
    )
    res = nt.run(
        strat,
        data={"BTCUSDT": btc_df, "ETHUSDT": eth_df},
        timeframe="1h",
        capital=10_000.0,
        venue="BINANCE_PERP",
    )
    eth_rows = res.watched().filter(pl.col("symbol") == "ETHUSDT")
    vals = eth_rows.get_column("eth_latch").to_list()
    assert vals[3] == 1.0
    assert vals[4] == 1.0
    assert vals[5] == 0.0


def test_clock_driven_position_aware_indicator_tracks_holding_bars() -> None:
    """Clock-driven position_aware indicators track each tradable symbol's position."""

    @nt.indicator(stateful=True, position_aware=True)
    @dataclass(slots=True)
    class _SessionHoldBars:
        value: float = field(default=0.0, init=False)
        _pos_reader: Callable[[], PositionState] = field(
            default=PositionState, init=False, repr=False
        )

        def bind_position(self, reader: Callable[[], PositionState]) -> None:
            self._pos_reader = reader

        def update(self, active: float) -> float:
            pos = self._pos_reader()
            if pos.side == OrderSide.BUY and pos.filled_qty > 0.0 and active > 0.5:
                self.value += 1.0
            else:
                self.value = 0.0
            return self.value

        def reset(self) -> None:
            self.value = 0.0

        def save_state(self) -> dict[str, float]:
            return {"value": self.value}

        def load_state(self, state: dict[str, float]) -> None:
            self.value = state["value"]

    c = [100.0, 100.0, 105.0, 105.0, 105.0, 105.0, 105.0, 105.0]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    held_bars = _SessionHoldBars(
        nt.when(nt.in_session("UTC", "00:00", "23:59"), 1.0).otherwise(0.0)
    )
    strat = (
        nt.Strategy("clock_pos_aware")
        .long(enter=close.crosses_above(102.0), exit=held_bars >= 2.0)
        .size(pct_equity=0.5)
    )
    res = nt.run(
        strat,
        data={"BTCUSDT": df},
        timeframe="1h",
        capital=10_000.0,
        venue="BINANCE_PERP",
    )
    trades = res.trades()
    assert len(trades) == 1
    assert trades["is_closed"][0] is True


def test_htf_clock_position_aware_exit_with_bound_filter_updates_all_symbols() -> None:
    """An HTF clock-driven position_aware exit registers all tradable symbols on that HTF."""

    @nt.indicator(stateful=True, position_aware=True)
    @dataclass(slots=True)
    class _HtfHoldBars:
        value: float = field(default=0.0, init=False)
        _pos_reader: Callable[[], PositionState] = field(
            default=PositionState, init=False, repr=False
        )

        def bind_position(self, reader: Callable[[], PositionState]) -> None:
            self._pos_reader = reader

        def update(self, active: float) -> float:
            pos = self._pos_reader()
            if pos.side == OrderSide.BUY and pos.filled_qty > 0.0 and active > 0.5:
                self.value += 1.0
            else:
                self.value = 0.0
            return self.value

        def reset(self) -> None:
            self.value = 0.0

        def save_state(self) -> dict[str, float]:
            return {"value": self.value}

        def load_state(self, state: dict[str, float]) -> None:
            self.value = state["value"]

    n = 24
    btc_c = [100.0] * n
    eth_c = [100.0] * 6 + [105.0] * (n - 6)
    btc_df = _make_bars(btc_c, [x + 1.0 for x in btc_c], [x - 1.0 for x in btc_c], btc_c)
    eth_df = _make_bars(eth_c, [x + 1.0 for x in eth_c], [x - 1.0 for x in eth_c], eth_c)

    htf_hold = _HtfHoldBars(
        nt.when(nt.in_session("UTC", "00:00", "23:59"), 1.0).otherwise(0.0)
    ).tf("4h")
    btc_filter = close.on("BTCUSDT").tf("4h") > 50.0
    strat = (
        nt.Strategy("htf_clock_pos")
        .long(enter=nt.all_of(close.crosses_above(102.0), btc_filter), exit=htf_hold >= 1.0)
        .size(pct_equity=0.5)
    )
    res = nt.run(
        strat,
        data={"BTCUSDT": btc_df, "ETHUSDT": eth_df},
        timeframe="1h",
        capital=10_000.0,
        venue="BINANCE_PERP",
    )
    trades = res.trades()
    assert len(trades) >= 1
    assert trades["is_closed"][0] is True


def test_position_aware_preserves_has_unbound_leaves_and_on_validation() -> None:
    """position_aware does not falsely report unbound leaves for bound/clock expressions."""
    bound_multi = _HeldClearLatch(close.on("BTCUSDT") - close.on("ETHUSDT"))
    assert bound_multi.has_unbound_leaves() is False
    with pytest.raises(nt.InvalidExprError, match="Cannot rebind already fully bound"):
        bound_multi.on("SOLUSDT")

    clock_expr = _HeldClearLatch(
        nt.when(nt.in_session("UTC", "00:00", "23:59"), 1.0).otherwise(0.0)
    )
    assert clock_expr.has_unbound_leaves() is False
    # Mode B dict weights accept clock-driven position_aware expressions without error.
    strat = nt.Strategy("mode_b_clock_pos").weights({"BTCUSDT": clock_expr})
    plan = strat.inspect(timeframe="1h", instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"})
    assert plan.leg_weight_slots["BTCUSDT"] is not None


def test_collect_by_timeframes_includes_clock_position_aware_htf() -> None:
    """Universe.by HTF freshness tracking includes clock-only position_aware indicators."""
    clock_htf = _HeldClearLatch(
        nt.when(nt.in_session("UTC", "00:00", "23:59"), 1.0).otherwise(0.0)
    ).tf("4h")
    assert _collect_by_timeframes(clock_htf) == ("4h",)


def test_mode_b_position_aware_weight_sees_open_position() -> None:
    """Mode B position_aware indicators read live portfolio positions instead of Mode A ctx."""

    @nt.indicator(stateful=True, position_aware=True)
    @dataclass(slots=True)
    class _FlattenAfterHeld:
        value: float = field(default=0.5, init=False)
        _pos_reader: Callable[[], PositionState] = field(
            default=PositionState, init=False, repr=False
        )

        def bind_position(self, reader: Callable[[], PositionState]) -> None:
            self._pos_reader = reader

        def update(self, active: float) -> float:
            pos = self._pos_reader()
            held = pos.side == OrderSide.BUY and pos.filled_qty > 0.0
            self.value = 0.0 if held else (0.5 if active > 0.5 else 0.0)
            return self.value

        def reset(self) -> None:
            self.value = 0.5

        def save_state(self) -> dict[str, float]:
            return {"value": self.value}

        def load_state(self, state: dict[str, float]) -> None:
            self.value = state["value"]

    c = [100.0] * 10
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    w = _FlattenAfterHeld(nt.when(nt.in_session("UTC", "00:00", "23:59"), 1.0).otherwise(0.0))
    strat = nt.Strategy("mode_b_pos_toggle").weights({"BTCUSDT": w}).watch(w=w)
    res = nt.run(
        strat,
        data={"BTCUSDT": df},
        timeframe="1h",
        capital=10_000.0,
        venue="BINANCE_PERP",
    )
    vals = res.watched().get_column("w").to_list()
    assert 0.5 in vals
    assert 0.0 in vals


def test_vwma_keeps_unbound_volume_for_per_symbol_position_aware_source() -> None:
    """vwma on a per-symbol position_aware source with one bound ref keeps volume unbound."""
    clock_pos = _HeldClearLatch(
        nt.when(nt.in_session("UTC", "00:00", "23:59"), 1.0).otherwise(0.0)
    )
    expr = vwma(clock_pos + close.on("BTCUSDT"), 3)
    assert expr.has_unbound_leaves() is True








