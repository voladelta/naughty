"""Synthetic two-asset walk-forward example. One continuous engine owns cash and shares."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
lazy from collections.abc import Mapping

import numpy as np
import polars as pl

import naughty as nt

if TYPE_CHECKING:
    from naughty.portfolio import BarSnapshot, PortfolioContext

TIMEFRAME = "1d"
FOLD = 20


class ReserveModel:
    """Refit the risk budget at fold boundaries using only the preceding fold."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.high = 0.0
        self.reduced = False
        self.budget = 0.60
        self.history: list[float] = []

    def on_bar(
        self, ts_event: int, bars: Mapping[str, BarSnapshot], aux: Mapping[str, Mapping[str, float]]
    ) -> None:
        if len(self.history) == FOLD:
            volatility = np.std(np.diff(np.log(self.history)), ddof=1) * np.sqrt(252)
            self.budget = float(np.clip(0.12 / max(volatility, 0.01), 0.30, 0.70))
            self.history.clear()
        self.history.append(bars["RISK"].close)

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        if ctx.equity <= 0:
            return {"RISK": 0.0, "RESERVE": 0.0}
        self.high = max(self.high, ctx.equity)
        drawdown = 1 - ctx.equity / self.high
        if drawdown >= 0.08:
            self.reduced = True
        elif drawdown <= 0.04:
            self.reduced = False

        # Move at most ten percentage points from filled inventory toward the new budget.
        held = ctx.positions.get("RISK", 0.0) * ctx.close["RISK"] / ctx.equity
        target = self.budget * (0.5 if self.reduced else 1.0)
        risk = float(np.clip(held + np.clip(target - held, -0.10, 0.10), 0.0, 0.80))
        # Separate reserve asset, leaving 10% unallocated for operating cash before costs.
        return {"RISK": risk, "RESERVE": 0.90 - risk}

    def save_state(self) -> dict[str, Any]:
        return {
            "high": self.high,
            "reduced": self.reduced,
            "budget": self.budget,
            "history": self.history.copy(),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.high, self.reduced = state["high"], state["reduced"]
        self.budget, self.history = state["budget"], list(state["history"])


strategy = nt.Strategy("reserve_rotation").weights(model=ReserveModel(), drift=0.005)


def synthetic_panel() -> dict[str, pl.DataFrame]:
    t = np.arange(6 * FOLD)
    dates = [datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=int(i)) for i in t]
    risk = np.interp(t, [0, 20, 38, 75, 119], [100, 110, 83, 145, 160]) + np.sin(t)
    return {
        symbol: pl.DataFrame(
            {
                "timestamp": dates,
                "open": px,
                "high": px + 0.1,
                "low": px - 0.1,
                "close": px,
                "volume": np.full(len(t), 100000),
            }
        )
        for symbol, px in {"RISK": risk, "RESERVE": 100 + 0.02 * t}.items()
    }


if __name__ == "__main__":
    plan = strategy.inspect(
        timeframe=TIMEFRAME, instruments={"RISK": "RISK.EQUITY", "RESERVE": "RESERVE.EQUITY"}
    )
    assert set(plan.traded_symbols) == {"RISK", "RESERVE"} and not plan.warnings
    result = nt.run(
        strategy,
        data=synthetic_panel(),
        venue="EQUITY",
        timeframe=TIMEFRAME,
        capital=100000,
        fees=nt.Fees(taker=0.0005),
    )
    # Score contiguous folds without resetting the account or model at a boundary.
    equity = result.equity_curve()["equity"].to_numpy()
    endpoints = np.r_[100000, equity[FOLD - 1 :: FOLD]]
    print("Fold returns", endpoints[1:] / endpoints[:-1] - 1)
    print(result.summary())
