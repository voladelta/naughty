"""Tests for @stateful_indicator, arm_on_close, run(observer=...), and public runtime API."""

import json
import math
import pickle
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
import pytest
from nautilus_trader.model import ContingencyType, OrderFilled, OrderSide, Quantity

import naughty as nt
from naughty.compiler import NaughtyStrategy
from naughty.compiler.invariants import OmsInvariantError, check_mode_a_lifecycle_invariant
from naughty.compiler.lifecycle import LifecycleContext, LifecycleState
from naughty.compiler.persistence import _canonicalize_expr_shallow, _canonicalize_spec_value
from naughty.compiler.tape import _decode_udf_state, _encode_udf_state
from naughty.live.parity import _plan_has_iir_indicator
from naughty.ta import close, high, low


@nt.stateful_indicator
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


@nt.stateful_indicator(warmup="period")
@dataclass(slots=True)
class _NanCheckpointIndicator:
    period: int
    value: float = field(default=math.nan, init=False)
    seen: int = field(default=0, init=False)
    peak: float = field(default=math.inf, init=False)

    def update(self, c: float) -> float:
        self.seen += 1
        if self.seen < self.period:
            self.value = math.nan
        else:
            self.value = c
            self.peak = min(self.peak, c)
        return self.value

    def reset(self) -> None:
        self.value = math.nan
        self.seen = 0
        self.peak = math.inf

    def save_state(self) -> dict[str, Any]:
        return {"value": self.value, "seen": self.seen, "peak": self.peak}

    def load_state(self, state: dict[str, Any]) -> None:
        self.value = float(state["value"])
        self.seen = int(state["seen"])
        self.peak = float(state["peak"])


def _make_bars(o: list[float], h: list[float], lo: list[float], c: list[float]) -> pl.DataFrame:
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


def test_stateful_indicator_parity_iir_and_pickle() -> None:
    expr = _RunningBand(close, scale=0.25)
    unpickled = pickle.loads(pickle.dumps(expr))
    assert unpickled.cse_key() == expr.cse_key()
    assert unpickled.stateful is True

    c = [100.0 + (i % 7) - 3.0 for i in range(40)]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    strat = (
        nt.Strategy("stateful_band")
        .long(enter=close > expr, exit=close < expr)
        .size(pct_equity=0.5)
    )
    assert _plan_has_iir_indicator(strat.inspect(timeframe="1h", symbol="BTCUSDT")) is True
    report = nt.verify_parity(strat, data={"BTCUSDT": df}, timeframe="1h", restart_bar=20)
    assert report.passed


def test_stateful_indicator_nan_inf_checkpoint_serialization() -> None:
    """Checkpoint save/load must round-trip NaN/Inf values under allow_nan=False."""
    expr = _NanCheckpointIndicator(close, period=15)
    c = [100.0 + float(i) for i in range(25)]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    strat = nt.Strategy("nan_ckpt").long(enter=close > expr, exit=close < expr).size(pct_equity=0.5)
    # restart_bar=5 checkpoints while value=NaN and peak=+Inf
    report = nt.verify_parity(
        strat, data={"BTCUSDT": df}, timeframe="1h", warmup_bars=3, restart_bar=5
    )
    assert report.passed


def test_stateful_indicator_validation_and_signature_binding() -> None:
    # Plain @nt.indicator() still requires window
    with pytest.raises(TypeError):
        nt.indicator()  # ty: ignore[missing-argument]

    # Plain function rejected by @nt.stateful_indicator
    with pytest.raises(nt.InvalidExprError, match="must be a class"):
        nt.stateful_indicator(lambda x: x)  # ty: ignore[invalid-argument-type]

    # Missing required protocol methods / value attribute rejected at decoration time
    class _MissingReset:
        value: float = math.nan

        def update(self, c: float) -> float:
            return c

        def save_state(self) -> dict[str, Any]:
            return {}

        def load_state(self, state: dict[str, Any]) -> None:
            del state

    with pytest.raises(nt.InvalidExprError, match="reset"):
        nt.stateful_indicator(_MissingReset)

    class _MissingValue:
        def update(self, c: float) -> float:
            return c

        def reset(self) -> None:
            pass

        def save_state(self) -> dict[str, Any]:
            return {}

        def load_state(self, state: dict[str, Any]) -> None:
            del state

    with pytest.raises(nt.InvalidExprError, match="value"):
        nt.stateful_indicator(_MissingValue)

    # Overlapping parameter names between update() and __init__() rejected
    @dataclass
    class _Overlap:
        x: float
        value: float = math.nan

        def update(self, x: float) -> float:
            return x

        def reset(self) -> None:
            pass

        def save_state(self) -> dict[str, Any]:
            return {}

        def load_state(self, state: dict[str, Any]) -> None:
            del state

    with pytest.raises(nt.InvalidExprError, match="overlapping parameter names"):
        nt.stateful_indicator(_Overlap)

    # Default parameter on update() + required parameter on __init__() works cleanly
    @nt.stateful_indicator
    @dataclass
    class _DefaultUpd:
        alpha: float
        value: float = field(default=math.nan, init=False)

        def update(self, a: float, b: float = 0.0) -> float:
            self.value = (a + b) * self.alpha
            return self.value

        def reset(self) -> None:
            self.value = math.nan

        def save_state(self) -> dict[str, float]:
            return {"value": self.value}

        def load_state(self, state: dict[str, float]) -> None:
            self.value = state["value"]

    ok_expr = _DefaultUpd(high, low, alpha=0.5)
    assert len(ok_expr.inputs) == 2
    assert ok_expr.params == (("alpha", 0.5),)

    # Scalar passed to update() arg raises InvalidExprError instead of routing to __init__
    with pytest.raises(nt.InvalidExprError):
        _DefaultUpd(1.0, alpha=0.5)

    # Expr passed to __init__() arg raises InvalidExprError
    with pytest.raises(nt.InvalidExprError):
        _DefaultUpd(high, low, alpha=close)


def test_arm_on_close_explicit_lifecycle_ouo_and_fallback() -> None:
    # 1. LifecycleContext serialization + invariant check for sl_arm_deferred
    ctx = LifecycleContext(
        state=LifecycleState.OPEN_PROTECTED,
        side=OrderSide.BUY,
        filled_qty=1.0,
        protected_qty=0.0,
        avg_entry_px=100.0,
        sl_arm_deferred=True,
    )
    check_mode_a_lifecycle_invariant(ctx, symbol="BTCUSDT")
    restored = LifecycleContext.from_dict(ctx.to_dict())
    assert restored.sl_arm_deferred is True

    bad_flat = LifecycleContext(state=LifecycleState.FLAT_READY, sl_arm_deferred=True)
    with pytest.raises(OmsInvariantError, match="sl_arm_deferred"):
        check_mode_a_lifecycle_invariant(bad_flat, symbol="BTCUSDT")

    # 2. Fill-bar deferral prevents fill-bar stopout AND preserves OUO [sl, tp] linking
    c = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    o = list(c)
    h = [101.0] * len(c)
    lo = [99.0] * len(c)
    c[2] = 102.0
    o[3] = 102.0
    lo[3] = 95.0
    h[3] = 103.0
    c[3] = 102.0
    lo[4] = 95.0
    df = _make_bars(o, h, lo, c)

    ouo_orders: list[Any] = []

    class _OuOCapture(NaughtyStrategy):
        def submit_order_list(self, order_list: Any, *args: Any, **kwargs: Any) -> None:
            ouo_orders.append(order_list)
            super().submit_order_list(order_list, *args, **kwargs)

    strat = (
        nt.Strategy("arm_on_close_ouo")
        .with_runtime(_OuOCapture)
        .long(enter=close > 101.0, exit=close < 50.0)
        .size(pct_equity=0.5)
        .stop_loss(at=close - 2.0, dynamic=True, arm_on_close=True)
        .take_profit(at=close + 10.0)
    )
    res = nt.run(strat, data={"BTCUSDT": df}, timeframe="1h")
    trades = res.trades()
    assert len(trades) == 1
    assert trades["ts_opened"][0] < trades["ts_closed"][0]
    assert any(all(o.contingency_type == ContingencyType.OUO for o in ol) for ol in ouo_orders)


def test_run_observer_validation_and_hooks() -> None:
    c = [100.0, 100.0, 105.0, 105.0, 95.0, 95.0]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    strat = (
        nt.Strategy("obs_test").long(enter=close > 102.0, exit=close < 98.0).size(pct_equity=0.5)
    )

    with pytest.raises(TypeError, match="StrategyLifecycleObserver"):
        nt.run(
            strat,
            data={"BTCUSDT": df},
            timeframe="1h",
            observer=object(),  # ty: ignore[invalid-argument-type]
        )

    fills: list[OrderFilled] = []

    class _Recorder:
        def on_order_filled(self, event: OrderFilled, *, strategy: NaughtyStrategy) -> None:
            del strategy
            fills.append(event)

        def on_position_opened(self, event: Any, *, strategy: NaughtyStrategy) -> None:
            del event, strategy

        def on_position_changed(self, event: Any, *, strategy: NaughtyStrategy) -> None:
            del event, strategy

        def on_position_closed(self, event: Any, *, strategy: NaughtyStrategy) -> None:
            del event, strategy

    res = nt.run(strat, data={"BTCUSDT": df}, timeframe="1h", observer=_Recorder())
    assert len(res.trades()) == 1
    assert len(fills) >= 2


def test_public_runtime_api_guards_and_scale_out() -> None:
    checks: dict[str, Any] = {
        "watched_keys": None,
        "close_when_flat": None,
        "equity_positive": False,
        "pos_state": None,
        "scale_out_resized": False,
    }

    class _GuardedRuntime(NaughtyStrategy):
        def naughty_finalize_base_step(self, ts_event: int, *, allow_orders: bool = True) -> None:
            # Read watched BEFORE super() records telemetry — must still be fresh & exclude ts/sym
            w = self.naughty_last_watched(0)
            if checks["watched_keys"] is None:
                checks["watched_keys"] = set(w.keys())
            super().naughty_finalize_base_step(ts_event, allow_orders=allow_orders)
            if self.naughty_current_equity() > 0.0:
                checks["equity_positive"] = True
            pos = self.naughty_position_state(0)
            if pos.state is LifecycleState.FLAT_READY and checks["close_when_flat"] is None:
                checks["close_when_flat"] = self.naughty_close_position(0, stop_hit=True)
            if (
                checks["pos_state"] is not None
                and pos.scale_out_done
                and pos.protected_qty < checks["pos_state"].filled_qty
            ):
                checks["scale_out_resized"] = True
            if (
                allow_orders
                and pos.state is LifecycleState.OPEN_PROTECTED
                and pos.side == OrderSide.BUY
                and not pos.scale_out_done
                and not pos.has_pending_scale_out
            ):
                checks["pos_state"] = pos
                iid = self.naughty_tradable_instruments()[0]
                inst = self.cache.instrument(iid)
                assert inst is not None
                half = inst.make_qty(pos.filled_qty * 0.5)
                self.naughty_submit_scale_out(0, side=OrderSide.SELL, quantity=half)
                after = self.naughty_position_state(0)
                assert (
                    after.has_pending_scale_out or after.scale_out_done
                ) and after.protected_qty < pos.filled_qty

    c = [100.0, 100.0, 105.0, 106.0, 107.0, 108.0, 90.0, 90.0]
    df = _make_bars(c, [x + 1.0 for x in c], [x - 1.0 for x in c], c)
    strat = (
        nt.Strategy("public_api_guards")
        .with_runtime(_GuardedRuntime)
        .long(enter=close > 102.0, exit=close < 95.0)
        .size(pct_equity=0.5)
        .stop_loss(pct=0.05)
        .watch(c_val=close)
    )
    res = nt.run(strat, data={"BTCUSDT": df}, timeframe="1h")
    assert len(res.trades()) >= 1
    assert checks["watched_keys"] == {"c_val"}
    assert checks["close_when_flat"] is False
    assert checks["equity_positive"] is True
    assert checks["pos_state"] is not None
    assert checks["pos_state"].state is LifecycleState.OPEN_PROTECTED
    assert checks["scale_out_resized"] is True


def test_public_runtime_api_bounds_and_mode_b_guards() -> None:
    strat = nt.Strategy("mode_b_guards").weights(nt.when(close > 0.0, 0.5).otherwise(0.0))
    compiled = strat.compile(timeframe="1h", instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"})

    # Unregistered Mode B position_state returns flat without crashing
    unreg = compiled.naughty_position_state(0)
    assert unreg.state is LifecycleState.FLAT_READY
    assert unreg.side is None
    assert unreg.filled_qty == 0.0
    assert math.isnan(unreg.avg_entry_px)

    # Out-of-bounds indices raise IndexError
    with pytest.raises(IndexError):
        compiled.naughty_position_state(1)
    with pytest.raises(IndexError):
        compiled.naughty_last_watched(-1)

    # Mode A mutators reject Mode B strategies
    with pytest.raises(ValueError, match="Mode A"):
        compiled.naughty_close_position(0)
    with pytest.raises(ValueError, match="Mode A"):
        compiled.naughty_submit_scale_out(0, side=OrderSide.SELL, quantity=Quantity.from_str("1"))


def test_canonical_plan_fingerprint_hashes_all_spec_fields() -> None:
    base_strat = (
        nt.Strategy("fp_compat")
        .long(enter=close > 100.0, exit=close < 99.0)
        .size(pct_equity=0.5)
        .stop_loss(pct=0.02)
    )
    canon_strat = _canonicalize_spec_value(base_strat)
    assert "runtime_cls" in canon_strat
    assert "arm_on_close" in canon_strat["stop_loss_spec"]

    @nt.indicator(window=3)
    def _plain_udf(arr: np.ndarray) -> float:
        return float(arr[-1])

    udf_canon = _canonicalize_expr_shallow(_plain_udf(close))
    assert udf_canon["params"]["stateful"] is False

    class _CustomRT(NaughtyStrategy):
        pass

    custom_canon = _canonicalize_spec_value(base_strat.with_runtime(_CustomRT))
    assert custom_canon["runtime_cls"] != canon_strat["runtime_cls"]
    assert custom_canon != canon_strat


def test_stateful_indicator_optional_update_default_and_lossless_state_encoding() -> None:
    """Optional update() defaults, kw-only rejection, and lossless UDF state encoding."""

    @nt.stateful_indicator
    @dataclass(slots=True)
    class _OptionalWeight:
        value: float = field(default=math.nan, init=False)

        def update(self, x: float, weight: float = 2.0) -> float:
            self.value = x * weight
            return self.value

        def reset(self) -> None:
            self.value = math.nan

        def save_state(self) -> dict[str, Any]:
            return {"value": self.value}

        def load_state(self, state: dict[str, Any]) -> None:
            self.value = float(state["value"])

    expr = _OptionalWeight(close)
    assert len(expr.inputs) == 2

    with pytest.raises(nt.InvalidExprError, match="keyword-only"):

        @nt.stateful_indicator
        class _KwOnlyUpdate:
            value: float = math.nan

            def update(self, x: float, *, y: float) -> float:
                return x + y

            def reset(self) -> None:
                pass

            def save_state(self) -> dict[str, Any]:
                return {}

            def load_state(self, state: dict[str, Any]) -> None:
                pass

    with pytest.raises(nt.InvalidExprError, match="configuration parameters must be named"):

        @nt.stateful_indicator
        class _VarPosInit:
            value: float = math.nan

            def __init__(self, *args: float) -> None:
                self.args = args

            def update(self, x: float) -> float:
                return x

            def reset(self) -> None:
                pass

            def save_state(self) -> dict[str, Any]:
                return {}

            def load_state(self, state: dict[str, Any]) -> None:
                pass

    raw = {
        "nan": math.nan,
        "np_nan": np.float32(np.nan),
        "np_inf": np.float32(np.inf),
        "np_fin": np.float32(1.5),
        "inf": math.inf,
        "ninf": -math.inf,
        "literal_str": "__naughty_nan__",
        "escaped": {"__naughty_nonfinite__": "nan"},
    }
    encoded = json.loads(json.dumps(_encode_udf_state(raw), allow_nan=False))
    decoded = _decode_udf_state(encoded)
    assert math.isnan(decoded["nan"])
    assert math.isnan(decoded["np_nan"])
    assert math.isinf(decoded["np_inf"]) and decoded["np_inf"] > 0
    assert decoded["np_fin"] == pytest.approx(1.5)
    assert math.isinf(decoded["inf"]) and decoded["inf"] > 0
    assert math.isinf(decoded["ninf"]) and decoded["ninf"] < 0
    assert decoded["literal_str"] == "__naughty_nan__"
    assert decoded["escaped"] == {"__naughty_nonfinite__": "nan"}


def test_streams_and_oxarchive_do_not_eagerly_import_polars() -> None:
    """Importing live/adapter modules must not eagerly load Polars on Python 3.15."""
    code = (
        "import sys\n"
        "import naughty\n"
        "import naughty.streams\n"
        "import naughty.live.node\n"
        "import naughty.live.service\n"
        "import naughty.adapters.hyperliquid\n"
        "import naughty.adapters.oxarchive\n"
        "import naughty.adapters.oxarchive.adapter\n"
        "import naughty.adapters.oxarchive.cache\n"
        "assert 'polars' not in sys.modules, 'polars was eagerly imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
