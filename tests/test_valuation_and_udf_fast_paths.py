"""Parity checks for dispatch-local marks and bulk rolling UDFs."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

import naughty as nt
from naughty.compiler.precompute import _eval_streaming_batch
from naughty.compiler.strategy import NaughtyStrategy
from naughty.compiler.valuation import _PortfolioValuation, _VenueEquityMeta
from naughty.strategy import StrategyMode
from naughty.ta import StreamingUdf, UdfExpr


@pytest.mark.parametrize("live", [False, True])
def test_equity_scope_and_invalidation(live: bool) -> None:
    val = _PortfolioValuation(inst_map={}, tradable_symbols=(), tradable_inst_ids=(), venues=())
    quote = Mock()
    val.venue_meta_list = [_VenueEquityMeta(Mock(), quote, False)]
    val.open_inst_ids.add(Mock())
    portfolio = Mock()
    money = Mock()
    portfolio.equity.return_value = {quote: money}
    money.as_double.return_value = 10.0

    def equity() -> float:
        return val.compute_portfolio_equity(portfolio=portfolio, cache=None, is_live=live)

    def evaluate(*args: Any, **kwargs: Any) -> None:
        assert equity() == equity() == 10.0
        assert portfolio.equity.call_count == (2 if live else 1)
        val.invalidate_step_equity()
        money.as_double.return_value = 11.0
        assert equity() == 11.0
        val.set_strategy_funding_pnl(1.0)
        money.as_double.return_value = 12.0
        assert equity() == 12.0
        val.record_capital_flow(1.0)
        money.as_double.return_value = 13.0

    strategy: Any = SimpleNamespace(
        _valuation=val,
        _run_phase=None,
        _precomp=SimpleNamespace(active=False),
        _plan=SimpleNamespace(mode=StrategyMode.MODE_B),
        _barrier=SimpleNamespace(is_live=live),
        _risk_guard=None,
        _portfolio_model=None,
        _watch_items=(),
        _equity_ts=[],
        _equity_vals=[],
        _mode_b=SimpleNamespace(evaluate=evaluate),
        _tape=None,
        portfolio=portfolio,
        cache=None,
    )
    NaughtyStrategy.naughty_finalize_base_step(strategy, 123, allow_orders=True)
    assert strategy._equity_vals == [13.0]
    money.as_double.return_value = 14.0
    assert equity() == 14.0

    # Retrying a timestamp cannot reuse the previous dispatch's closing mark.
    def abort(*args: Any, **kwargs: Any) -> None:
        assert equity() == 14.0
        raise RuntimeError("abort")

    strategy._mode_b.evaluate = abort
    with pytest.raises(RuntimeError, match="abort"):
        NaughtyStrategy.naughty_finalize_base_step(strategy, 123, allow_orders=True)
    money.as_double.return_value = 15.0
    assert equity() == 15.0


@pytest.mark.parametrize("inputs", [1, 2, 3])
@pytest.mark.parametrize(("window", "warmup"), [(1, 1), (5, 2), (3, 7), (2049, 2049)])
def test_udf_precompute_matches_stream_and_checkpoint(
    inputs: int, window: int, warmup: int
) -> None:
    def indicator(*views: np.ndarray, scale: float) -> float:
        assert all(not view.flags.writeable for view in views)
        if views[0][-1] % 17 == 0:
            return np.inf
        return scale * sum(float(v[0] + v[-1]) for v in views)

    expr = UdfExpr(
        indicator, (nt.close,) * inputs, (("scale", 0.75),), window, warmup, min_periods=1
    )
    n = window * 2 + 45
    xs = [np.arange(n * 2, dtype=float).reshape(n, 2) + i for i in range(inputs)]
    xs[-1][::19] = np.inf
    xs[0][-1, 0] = np.nan
    active = np.ones((n, 2), dtype=bool)
    active[::3, 1] = False
    result, states = _eval_streaming_batch(expr, xs, active, False, n, 2)
    for lane in range(2):
        ev = StreamingUdf.from_expr(expr)
        history: list[list[float]] = [[] for _ in range(inputs)]
        expected = np.full(n, np.nan)
        for t in np.flatnonzero(active[:, lane]):
            values = [x[t, lane] for x in xs]
            if np.isfinite(values).all():
                for buf, v in zip(history, values, strict=True):
                    buf.append(v)
                if len(history[0]) >= warmup and values[0] % 17:
                    expected[t] = 0.75 * sum(
                        buf[max(0, len(buf) - window)] + buf[-1] for buf in history
                    )
            ev.update(*values)
        np.testing.assert_array_equal(result[:, lane], expected)
        assert states[lane] == ev.save_state()
        restored = StreamingUdf.from_expr(expr)
        restored.load_state(states[lane])
        np.testing.assert_equal(
            restored.update(*range(1, inputs + 1)), ev.update(*range(1, inputs + 1))
        )
