"""Declarative position-policy DSL behavioral tests (Mode C / OrderPlan)."""

from typing import Any

import polars as pl
import pytest

import naughty as nt
from conftest import HOUR_NS, T0_NS


def _bars(closes: list[float], *, start_ns: int = T0_NS, step_ns: int = HOUR_NS) -> pl.DataFrame:
    rows = []
    for i, c in enumerate(closes):
        ts = start_ns + (i + 1) * step_ns
        hi = max(c + 1.0, c * 1.01)
        lo = min(c - 1.0, c * 0.99)
        rows.append(
            {"ts_event": ts, "open": c, "high": hi, "low": lo, "close": c, "volume": 1000.0}
        )
    return pl.DataFrame(rows)


def test_policy_backtest_entry_action_once_and_trade_accounting() -> None:
    p = nt.policy
    plan = p.order_plan(
        state=[],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=p.bar.close * 1.01,
                qty=p.wallet.balance * 0.10 / p.bar.close,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.02),
                qty=p.pos.qty,
            ),
        ],
    )
    strat = nt.Strategy("policy_backtest").policy(plan)
    df = _bars([100.0, 100.0, 101.0, 102.0, 103.0])
    res = nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) == 1
    assert float(trades["realized_pnl"][0]) > 0.0
    assert float(trades["qty"][0]) == pytest.approx(100.0)


def test_policy_ladder_runs_and_is_projected() -> None:
    p = nt.policy
    base_qty = p.wallet.balance * 0.05 / p.bar.close
    plan = p.order_plan(
        state=[],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=p.bar.close * 1.01,
                qty=base_qty,
                min_notional=1.0,
            ),
            p.Ladder.create(
                "grid",
                side="buy",
                max_levels=2,
                when=p.pos.is_long & (p.pos.entry_notional < p.wallet.balance),
                price=lambda a, level: a.avg_entry * (0.98 if level == 1 else 0.96),
                qty=lambda a, px, level: a.qty,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.05),
                qty=p.pos.qty,
            ),
        ],
    )
    strat = nt.Strategy("policy_ladder").policy(plan)
    df = _bars([100.0, 100.0, 97.0, 94.0, 95.0, 98.0, 102.0, 110.0])
    res = nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) >= 1
    assert float(trades["realized_pnl"][0]) > 0.0
    assert float(trades["qty"][0]) > 100.0


def test_policy_resting_limit_entry() -> None:
    p = nt.policy
    trail = p.trailing_extrema("tr")
    plan = p.order_plan(
        state=[trail],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=99.0,
                qty=10.0,
                min_notional=1.0,
            ),
            p.Action.once(
                "exit",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long & (p.bar.close > p.pos.avg_entry_px * 1.05),
                qty=p.pos.qty,
            ),
        ],
    )
    strat = nt.Strategy("policy_resting").policy(plan)
    df = _bars([100.0, 100.0, 98.0, 100.0, 106.0])
    res = nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) == 1
    assert float(trades["avg_px_open"][0]) == pytest.approx(99.0)
    assert float(trades["realized_pnl"][0]) > 0.0


def test_policy_resting_buy_and_reduce_only_exit_coexist_and_flatten_invalidates_grid() -> None:
    p = nt.policy
    plan = p.order_plan(
        state=[],
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat & (p.bar.close > 0.0),
                price=p.bar.close * 1.01,
                qty=1.0,
                min_notional=1.0,
            ),
            p.Slot.limit_or_market(
                "grid",
                side="buy",
                when=p.pos.is_long,
                price=90.0,
                qty=1.0,
                min_notional=1.0,
            ),
            p.Slot.limit_or_market(
                "tp",
                side="sell",
                reduce_only=True,
                when=p.pos.is_long,
                price=105.0,
                qty=p.pos.qty,
                min_notional=1.0,
            ),
        ],
    )

    class Obs:
        def __init__(self) -> None:
            self.fills: list[tuple[bool, float]] = []

        def on_order_filled(self, event: Any, *, strategy: Any) -> None:
            del strategy
            self.fills.append((bool(event.is_buy), float(event.last_px.as_double())))

        def on_position_opened(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_changed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_closed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    strat = nt.Strategy("policy_coexist").policy(plan)
    df = _bars([100.0, 100.0, 100.0])
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 2)
        .then(pl.lit(106.0))
        .otherwise(pl.col("high"))
        .alias("high")
    )
    df = pl.concat(
        [
            df,
            pl.DataFrame(
                [
                    {
                        "ts_event": int(df["ts_event"][-1]) + HOUR_NS,
                        "open": 50.0,
                        "high": 50.0,
                        "low": 50.0,
                        "close": 50.0,
                        "volume": 1000.0,
                    }
                ]
            ),
        ]
    )
    obs = Obs()
    nt.run(
        strat,
        data={"BTC": df},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
        observer=obs,
    )
    assert any((not is_buy and px == pytest.approx(105.0)) for is_buy, px in obs.fills)
    assert not any(is_buy and px == pytest.approx(90.0) for is_buy, px in obs.fills)


def test_policy_action_min_notional_and_noop_blocks() -> None:
    p = nt.policy
    plan = p.order_plan(
        min_notional=100.0,
        slots=[
            p.Action.once(
                "tiny",
                side="buy",
                when=p.pos.is_flat,
                qty=0.01,
                blocks=("entry",),
            ),
            p.Action.once(
                "zero",
                side="buy",
                when=p.pos.is_long,
                qty=0.0,
                blocks=("entry2",),
            ),
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close * 1.01,
                qty=10.0,
                min_notional=1.0,
            ),
            p.Slot.limit_or_market(
                "entry2",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close * 1.02,
                qty=10.0,
                min_notional=1.0,
            ),
        ],
    )
    strat = nt.Strategy("policy_action_min").policy(plan)
    res = nt.run(
        strat,
        data={"BTC": _bars([100.0, 100.0, 100.0])},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
    )
    trades = res.trades()
    assert len(trades) == 1
    assert float(trades["qty"][0]) == pytest.approx(20.0)


def test_policy_moving_limit_replaces_after_cancel_ack() -> None:
    p = nt.policy
    plan = p.order_plan(
        min_notional=1.0,
        slots=[
            p.Slot.limit_or_market(
                "entry",
                side="buy",
                when=p.pos.is_flat,
                price=p.bar.close - 5.0,
                qty=1.0,
            )
        ],
    )
    strat = nt.Strategy("policy_moving_limit").policy(plan)

    class Obs:
        def __init__(self) -> None:
            self.fills: list[tuple[bool, float]] = []

        def on_order_filled(self, event: Any, *, strategy: Any) -> None:
            del strategy
            self.fills.append((bool(event.is_buy), float(event.last_px.as_double())))

        def on_position_opened(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_changed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def on_position_closed(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    base = 1_704_067_200_000_000_000
    rows = []
    for i, (o, h, low, c) in enumerate(
        [(100.0, 101.0, 99.0, 100.0), (97.0, 98.0, 96.0, 97.0), (94.0, 96.0, 91.0, 94.0)]
    ):
        rows.append(
            {
                "ts_event": base + (i + 1) * HOUR_NS,
                "open": o,
                "high": h,
                "low": low,
                "close": c,
                "volume": 1000.0,
            }
        )
    obs = Obs()
    nt.run(
        strat,
        data={"BTC": pl.DataFrame(rows)},
        symbol="BTC",
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=100_000.0,
        observer=obs,
    )
    assert obs.fills == [(True, 92.0)]
