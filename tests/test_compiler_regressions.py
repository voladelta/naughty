"""Regression checks for compiler behavior."""

from datetime import UTC, datetime
from unittest.mock import Mock

import numpy as np
import pytest

import naughty as nt
from naughty.compiler.precompute import _eval_streaming_batch
from naughty.compiler.tape import _StreamingExec
from naughty.compiler.valuation import _PortfolioValuation, _VenueEquityMeta
from naughty.expr.clock import in_session
from naughty.expr.session import _NO_SESSION, SessionRangeNode
from naughty.ta.nodes import RollingBetaExpr
from naughty.ta.streaming import StreamingRollingBeta


@pytest.mark.parametrize(
    ("zone", "opening", "start"),
    [
        ("America/New_York", datetime(2026, 3, 8, 7, tzinfo=UTC), "03:00"),
        ("UTC", datetime(2026, 1, 1, tzinfo=UTC), "00:00"),
        ("UTC", datetime(1970, 1, 1, tzinfo=UTC), "00:00"),
    ],
)
def test_session_does_not_round_a_close_into_the_next_second(zone, opening, start):
    boundary = int(opening.timestamp()) * 1_000_000_000
    times = [boundary - 1, boundary, boundary + 1]
    clock = in_session(zone, start, "04:00")
    session = SessionRangeNode(zone, start, "04:00")
    assert [clock.evaluate_ts_ns(t) for t in times] == [False, True, True]
    np.testing.assert_array_equal(clock.evaluate_ts_ns_array(np.array(times)), [False, True, True])
    anchor = boundary // 86_400_000_000_000
    expected = [_NO_SESSION, anchor, anchor]
    assert [session.evaluate_session_id_ns(t) for t in times] == expected
    np.testing.assert_array_equal(session.evaluate_session_id_ns_array(np.array(times)), expected)


@pytest.mark.parametrize(("x_offset", "y_offset"), [(1e16, 0.0), (0.0, 1e16)])
@pytest.mark.parametrize("window", [2, 4])
def test_rolling_beta_preserves_slope_under_large_translation(window, x_offset, y_offset):
    beta = StreamingRollingBeta(window)
    outputs = [beta.update(y_offset + i, x_offset + i) for i in range(0, 20, 2)]
    np.testing.assert_array_equal(outputs[window - 1 :], np.ones(11 - window))


def test_rolling_beta_returns_to_zero_when_dependent_variable_flattens():
    beta = StreamingRollingBeta(2)
    beta.update(1e16, 0.0)
    beta.update(1e16 + 2, 2.0)
    beta.update(1e16 + 4, 4.0)
    assert beta.update(1e16 + 4, 6.0) == 0.0
    assert beta.update(1e16 + 6, 8.0) == 1.0


@pytest.mark.parametrize("window", [2, 4, 17])
def test_beta_batch_and_tape_match_shifted_windows_across_steps_and_flat_runs(window):
    rng = np.random.default_rng(44)
    x, y = 2.0 * rng.integers(0, 21, (2, 200))
    x[20:50] += 1e10
    y[70:100] += 1e16
    x[120:140] = 2.0
    y[160:180] = 6.0

    # All samples are integers, so compute the OLS ratio exactly before division.
    expected = np.full(len(x), np.nan)
    for end in range(window, len(x) + 1):
        xs = [int(v) for v in x[end - window : end]]
        ys = [int(v) for v in y[end - window : end]]
        variance = window * sum(v * v for v in xs) - sum(xs) ** 2
        if variance:
            cross = sum(a * b for a, b in zip(xs, ys, strict=True))
            expected[end - 1] = (window * cross - sum(xs) * sum(ys)) / variance

    expr = RollingBetaExpr(nt.close, nt.high, window)
    active = np.ones((len(x), 1), dtype=bool)
    batch, _ = _eval_streaming_batch(expr, [y[:, None], x[:, None]], active, True, len(x), 1)
    np.testing.assert_allclose(batch[:, 0], expected, rtol=1e-10, atol=1e-10)

    executor = _StreamingExec(2, (0, 1), True, None, (), (StreamingRollingBeta.from_expr(expr),))
    floats = np.zeros((3, 1))
    flags = np.zeros_like(floats, dtype=bool)
    tape = []
    for i in range(len(x)):
        floats[0, 0], floats[1, 0] = y[i], x[i]
        executor.step(floats, flags, np.empty((1, 5)), active[i])
        tape.append(floats[2, 0])
    np.testing.assert_array_equal(tape, batch[:, 0])


@pytest.mark.parametrize("scale", [1e-220, 1e220, 1e308])
def test_beta_recovers_when_squared_spread_is_outside_float_range(scale):
    beta = StreamingRollingBeta(2)
    with np.errstate(all="raise"):
        outputs = [beta.update(-v, v) for v in (-scale, scale, 0.0, 1.0)]
    np.testing.assert_array_equal(outputs, [np.nan, -1.0, -1.0, -1.0])


def test_flat_cash_reuses_second_balance_until_equity_changes():
    valuation = _PortfolioValuation(
        inst_map={}, tradable_symbols=(), tradable_inst_ids=(), venues=()
    )
    valuation.venue_meta_list = [_VenueEquityMeta(Mock(), Mock(), False)]
    portfolio = Mock()
    balance = portfolio.account.return_value.balance_total.return_value
    balance.as_double.side_effect = [12, 0, 17, 21, 22]

    def equity(*, live=False):
        return valuation.compute_portfolio_equity(
            portfolio=portfolio, cache=None, is_live=live, allow_flat_cache=True
        )

    assert equity() == 12
    assert equity() == 0
    assert equity() == 0
    assert equity(live=True) == 17
    valuation.record_capital_flow(21)
    assert equity() == 21
    assert equity() == 22
    assert equity() == 22
