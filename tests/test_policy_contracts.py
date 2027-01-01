"""Mode C replay and parity contracts through the actual order engine."""

from typing import Any

import polars as pl
lazy import pytest

import naughty as nt
from conftest import HOUR_NS, T0_NS
from naughty.compiler.policy import PolicyStrategy
from naughty.expr import ExprDType

p = nt.policy


def _counter() -> nt.Strategy:
    count = p.StateVar("count", on_bar=p.state_ref("count", ExprDType.FLOAT, prev=True) + 1)
    return nt.Strategy("counter").policy(
        p.order_plan(
            state=[count],
            slots=[
                p.Action.once(
                    "entry", side="buy", when=p.state_ref("count", ExprDType.FLOAT) == 7, qty=1
                ),
                p.Slot.limit_or_market(
                    "exit",
                    side="sell",
                    reduce_only=True,
                    price=105,
                    qty=p.pos.qty,
                    when=p.pos.is_long,
                ),
            ],
        )
    )


def _bars() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts_event": [T0_NS + i * HOUR_NS for i in range(1, 15)],
            "open": [100.0] * 14,
            "high": [100.0] * 12 + [106.0] * 2,
            "low": [100.0] * 14,
            "close": [100.0] * 14,
            "volume": [100.0] * 14,
        }
    )


def test_policy_parity_open_position_and_resting_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    fills = []
    original = PolicyStrategy._handle_policy_fill

    def record(self: PolicyStrategy, event: Any) -> None:
        fills.append((event.ts_event - T0_NS) // HOUR_NS)
        original(self, event)

    monkeypatch.setattr(PolicyStrategy, "_handle_policy_fill", record)
    report = nt.verify_parity(
        _counter(), data={"BTC": _bars()}, timeframe="1h", warmup_bars=5, restart_bar=10
    )
    assert report.passed, report.summary()
    assert fills == [7, 13] * 3


def test_policy_parity_catches_equal_counts_with_different_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PolicyStrategy, "_queue_policy_warmup", lambda *_: None)
    report = nt.verify_parity(
        _counter(), data={"BTC": _bars()}, timeframe="1h", warmup_bars=5, restart_bar=10
    )
    assert report.batch_trades == report.hydrated_trades == 1
    assert not report.passed
    assert any("policy fill[0]" in message for message in report.mismatches)


def test_partial_close_preserves_exact_remaining_lots() -> None:
    plan = p.order_plan(
        slots=[
            p.Action.once("entry", when=p.pos.is_flat, side="buy", qty=3.056963),
            p.Action.once(
                "partial",
                when=p.pos.qty > 1,
                side="sell",
                reduce_only=True,
                qty=2.919108,
            ),
            p.Action.once(
                "exit",
                when=p.pos.is_long & (p.pos.qty < 1),
                side="sell",
                reduce_only=True,
                qty=p.pos.qty,
            ),
        ]
    )
    s = nt.Strategy("partial_close").policy(plan)
    result = nt.run(
        s,
        data={"BTC": _bars().head(4)},
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=100_000,
    )
    assert result.trades()["ts_closed"][0] == T0_NS + 3 * HOUR_NS


def test_policy_parity_hydrates_at_venue_precision() -> None:
    peak = p.running_peak("peak", p.bar.high, on="bar")
    strategy = nt.Strategy("precision").policy(
        p.order_plan(
            state=[peak],
            slots=[p.Action.once("entry", side="buy", when=False, qty=1)],
        )
    )
    bars = _bars().with_columns(pl.Series("high", [110.1234567891] + [106.0] * 13))
    report = nt.verify_parity(
        strategy, data={"BTC": bars}, timeframe="1h", warmup_bars=5, restart_bar=10
    )
    assert report.passed, report.summary()
