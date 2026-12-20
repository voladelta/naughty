"""Compiler causality and incremental execution invariants."""

import math

import numpy as np
import pytest

import naughty as nt
from naughty.compiler._kernels import (
    _VECTORIZED_UNARY_PROVEN,
    cooldown_init,
    cooldown_step,
    hold_init,
    hold_step,
    session_range_init,
    session_range_step,
    unary_arr,
    unary_reference,
    value_when_init,
    value_when_step,
)
from naughty.compiler._primitives import _eval_unary_arr, _make_streaming_evaluator
from naughty.compiler.precompute import (
    _eval_session_range_batch,
    _eval_streaming_batch,
    _eval_value_when_batch,
    _partition_median_1d,
)
from naughty.compiler.tape import UnaryOp, _StreamingExec, _tape_unary_arr
from naughty.ta.nodes import RetExpr, RetVolExpr, RollingOp, RollingStatExpr


@pytest.mark.parametrize(
    ("expr", "prices", "threshold"),
    [
        (RollingStatExpr(nt.close, RollingOp.SUM, 3), [100.1, 100.2, 100.3, 100.3, 100.3], 300.9),
        (RollingStatExpr(nt.close, RollingOp.STD, 3), [100.0, 100.02, 100.01], 0.01),
        (RollingStatExpr(nt.close, RollingOp.ZSCORE, 3), [100.05, 100.07, 100.06], 0.0),
        (RollingStatExpr(nt.close, RollingOp.MEDIAN, 2), [1e308, 1e308], 1e308),
        (RetExpr(nt.close, log=True), [100.0, 101.0, 99.0, 102.0], 0.0),
        (RetVolExpr(nt.close, 3), [100.0, 101.0, 99.0, 102.0, 100.0], 0.02),
    ],
    ids=["sum", "std", "zscore", "median", "log-return", "return-volatility"],
)
def test_future_gap_preserves_rolling_signals_and_tape_values(expr, prices, threshold):
    def batch(values):
        data = np.asarray(values)[:, None]
        active = np.ones_like(data, dtype=bool)
        result, _ = _eval_streaming_batch(expr, [data], active, True, len(data), 1)
        return result[:, 0]

    executor = _StreamingExec(1, (0,), True, None, (), (_make_streaming_evaluator(expr),))
    floats = np.zeros((2, 1))
    flags = np.zeros_like(floats, dtype=bool)
    incremental = []
    for price in prices:
        floats[0, 0] = price
        executor.step(floats, flags, np.empty((1, 5)), np.array([True]))
        incremental.append(floats[1, 0])

    prefix = batch(prices)
    extended = batch([*prices, np.nan])[:-1]
    np.testing.assert_array_equal(prefix > threshold, extended > threshold)
    np.testing.assert_array_equal(prefix, incremental)
    np.testing.assert_array_equal(extended, incremental)


def test_compacted_even_median_preserves_large_and_subnormal_values():

    tiny = np.nextafter(0.0, 1.0)
    for value in (1e308, -1e308, tiny):
        with np.errstate(over="raise"):
            actual = _partition_median_1d(np.array([value, value]), 2)
        np.testing.assert_array_equal(actual, [value])


def test_unary_log_matches_scalar_tape_exactly():

    prices = np.array([[0.0, -1.0, np.inf], [1.01, 100.07, 1e308]])
    expected = [[np.nan] * 3, [math.log(x) for x in prices[1]]]
    np.testing.assert_array_equal(_tape_unary_arr(UnaryOp.LOG, prices), expected)


def test_hold_kernel_conflict_policy_and_inactive_lanes():

    state = hold_init(1)
    _, out = hold_step(
        state,
        enter=np.array([True]),
        exit_=np.array([True]),
        active=np.array([True]),
        conflict_enter=True,
    )
    assert out.tolist() == [True]

    state = hold_init(1)
    state, _ = hold_step(
        state,
        enter=np.array([True]),
        exit_=np.array([False]),
        active=np.array([True]),
        conflict_enter=False,
    )
    state, out = hold_step(
        state,
        enter=np.array([False]),
        exit_=np.array([False]),
        active=np.array([False]),
        conflict_enter=False,
    )
    assert out.tolist() == [True]  # an inactive lane keeps its latch
    _, out = hold_step(
        state,
        enter=np.array([False]),
        exit_=np.array([True]),
        active=np.array([True]),
        conflict_enter=False,
    )
    assert out.tolist() == [False]


def test_cooldown_kernel_rearms_after_bars_and_skips_inactive_steps():

    state = cooldown_init(1)
    fired = []
    for active in (True, False, True, True, True):
        state, out = cooldown_step(state, src=np.array([True]), active=np.array([active]), bars=2)
        fired.append(bool(out[0]))
    assert fired == [True, False, False, True, False]


def test_value_when_kernel_reset_precedence_and_finite_gate():

    state = value_when_init(1)
    state, out = value_when_step(
        state, src=np.array([5.0]), when=np.array([True]), reset=None, active=np.array([True])
    )
    assert out.tolist() == [5.0]
    state, out = value_when_step(
        state, src=np.array([np.inf]), when=np.array([True]), reset=None, active=np.array([True])
    )
    assert out.tolist() == [5.0]  # a non-finite source never latches
    state, out = value_when_step(
        state,
        src=np.array([7.0]),
        when=np.array([True]),
        reset=np.array([True]),
        active=np.array([True]),
    )
    assert out.tolist() == [7.0]  # when wins over reset on the same step
    _, out = value_when_step(
        state,
        src=np.array([9.0]),
        when=np.array([False]),
        reset=np.array([True]),
        active=np.array([True]),
    )
    assert np.isnan(out[0])


def test_session_range_kernel_rollover_resets_and_inactive_preserves():

    state = session_range_init(1)
    state, out = session_range_step(
        state, session_id=1, high=np.array([10.0]), low=np.array([5.0]), active=np.array([True])
    )
    assert out is not None
    assert out[0].tolist() == [10.0]
    state, out = session_range_step(
        state, session_id=1, high=np.array([12.0]), low=np.array([4.0]), active=np.array([True])
    )
    assert out is not None
    assert out[0].tolist() == [12.0]
    assert out[3].tolist() == [8.0]
    state, out = session_range_step(
        state, session_id=1, high=np.array([1.0]), low=np.array([100.0]), active=np.array([False])
    )
    assert out is not None
    assert out[0].tolist() == [12.0]  # inactive lanes carry their running state
    assert out[1].tolist() == [4.0]
    _, out = session_range_step(
        state, session_id=1, high=np.array([1.0]), low=np.array([100.0]), active=np.array([True])
    )
    assert out is not None
    assert out[0].tolist() == [12.0]
    assert out[1].tolist() == [4.0]
    _, out = session_range_step(
        state, session_id=2, high=np.array([3.0]), low=np.array([2.0]), active=np.array([True])
    )
    assert out is not None
    assert out[0].tolist() == [3.0]
    assert out[1].tolist() == [2.0]


def test_value_when_batch_matches_kernel_step_by_step() -> None:
    rng = np.random.default_rng(7)
    t_tf, lanes = 40, 4
    src = rng.normal(size=(t_tf, lanes))
    src[rng.random((t_tf, lanes)) < 0.3] = np.nan
    when = rng.random((t_tf, lanes)) < 0.5
    reset = rng.random((t_tf, lanes)) < 0.2
    l_act = rng.random((t_tf, lanes)) < 0.7
    for all_act in (True, False):
        for reset_arr in (None, reset):
            res, final = _eval_value_when_batch(
                src, when, reset_arr, l_act, all_act, t_tf, lanes
            )
            state = value_when_init(lanes)
            expected = np.empty((t_tf, lanes), dtype=np.float64)
            for t in range(t_tf):
                active = np.ones(lanes, dtype=np.bool_) if all_act else l_act[t]
                state, expected[t] = value_when_step(
                    state,
                    src=src[t],
                    when=when[t],
                    reset=reset_arr[t] if reset_arr is not None else None,
                    active=active,
                )
            np.testing.assert_array_equal(res, expected)
            np.testing.assert_array_equal(final, expected[-1])


def test_session_range_batch_matches_kernel_across_inactive_session_gaps() -> None:
    rng = np.random.default_rng(11)
    t_tf, lanes = 30, 3
    # Sessions change, and whole stretches are _NO_SESSION (overnight gaps).
    sess_ids = np.array([1, 1, 1, 2, 2, -1_000_000_000, 2, 2, 1, 1] * 3, dtype=np.int64)
    high = rng.normal(100.0, 3.0, size=(t_tf, lanes))
    low = high - rng.random((t_tf, lanes)) * 4.0
    high[rng.random((t_tf, lanes)) < 0.2] = np.nan
    low[rng.random((t_tf, lanes)) < 0.2] = np.nan
    l_act = rng.random((t_tf, lanes)) < 0.65
    for all_act in (True, False):
        m_arr, final = _eval_session_range_batch(
            sess_ids, high, low, l_act, all_act, t_tf, lanes
        )
        state = session_range_init(lanes)
        expected = np.full((4, t_tf, lanes), np.nan)
        for t in range(t_tf):
            active = np.ones(lanes, dtype=np.bool_) if all_act else l_act[t]
            state, out = session_range_step(
                state,
                session_id=int(sess_ids[t]),
                high=high[t],
                low=low[t],
                active=active,
            )
            # No session or no output: the driver carries the current running values.
            hi, lo = state.running_high, state.running_low
            expected[:, t, :] = (
                out if out is not None else (hi, lo, 0.5 * (hi + lo), hi - lo)
            )
        np.testing.assert_array_equal(m_arr, expected)
        np.testing.assert_array_equal(final.running_high, state.running_high)
        np.testing.assert_array_equal(final.running_low, state.running_low)
        np.testing.assert_array_equal(final.last_session_ids, state.last_session_ids)


_EDGE_UNARY_INPUTS = np.array(
    [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, np.nextafter(0.0, 1.0), 1e308, -1e308]
)


@pytest.mark.parametrize("op", sorted(_VECTORIZED_UNARY_PROVEN, key=lambda o: o.value))
def test_proven_unary_fast_path_matches_reference_over_edge_values(op):

    src = np.array([True, False]) if op is UnaryOp.NOT else _EDGE_UNARY_INPUTS
    expected = np.array([unary_reference(op, x.item()) for x in src])
    np.testing.assert_array_equal(_eval_unary_arr(op, src), expected)


def test_log_edge_cases_follow_the_reference_kernel():

    src = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1e-320, 1.0, 1e308])
    expected = np.array(
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, math.log(1e-320), 0.0, math.log(1e308)]
    )
    np.testing.assert_array_equal(unary_arr(UnaryOp.LOG, src), expected)
    np.testing.assert_array_equal(_tape_unary_arr(UnaryOp.LOG, src), expected)
    # LOG stays off the vectorized fast path until equality is proven, not observed.
    assert UnaryOp.LOG not in _VECTORIZED_UNARY_PROVEN
