"""Compiler causality and incremental execution invariants."""

import math

import numpy as np
import pytest

import naughty as nt
from naughty.compiler._primitives import _make_streaming_evaluator
from naughty.compiler.precompute import _eval_streaming_batch, _partition_median_1d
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
