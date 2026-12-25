"""Typed protocols for the compiled ``NaughtyStrategy`` runtime contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from naughty.strategy import StrategyPlan


@runtime_checkable
class BacktestStrategyProtocol(Protocol):
    """Contract between ``BacktestSession`` and a compiled ``NaughtyStrategy``."""

    def naughty_ingest_aux_series(
        self,
        aux_by_sym_tf: Mapping[tuple[str, str], tuple[np.ndarray, Mapping[str, np.ndarray]]],
    ) -> None: ...

    def naughty_precompute_backtest_tape(
        self,
        quantized_ohlcv_by_sym_tf: Mapping[tuple[str, str], Any],
        *,
        cse_cache: dict[Any, Any] | None = None,
    ) -> bool: ...

    def naughty_equity_arrays(self) -> tuple[np.ndarray, np.ndarray]: ...

    def naughty_watched_columns(self) -> dict[str, list[Any]]: ...

    def naughty_diagnostics(self) -> dict[str, int]: ...


@runtime_checkable
class LiveStrategyProtocol(Protocol):
    """Contract between the live bridge/state/ledger and a compiled ``NaughtyStrategy``."""

    @property
    def naughty_plan(self) -> StrategyPlan: ...

    def naughty_plan_fingerprint(self) -> str: ...

    def on_save(self) -> dict[str, bytes]: ...

    def naughty_set_aux(
        self,
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None: ...

    def naughty_update_reference_bar(
        self,
        symbol: str,
        *,
        open: float,  # noqa: A002 - matches NaughtyStrategy public OHLCV keyword argument
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
        ts_event: int | None = None,
        timeframe: str | None = None,
    ) -> bool: ...

    def naughty_notify_capital_flow(
        self, amount: float, *, equity_before: float | None = None
    ) -> None: ...

    def naughty_evaluate_risk_equity(self, equity: float, ts_event: int) -> Any: ...

    def naughty_add_symbols(
        self,
        new_instruments: Mapping[str, Any],
        *,
        subscribe: bool = True,
        request_warmup: bool = True,
    ) -> tuple[str, ...]: ...

    def naughty_halt(self, reason: str = "manual_halt") -> dict[str, Any]: ...

    def naughty_emergency_flatten(self, *, reason: str = "emergency_flatten") -> dict[str, Any]: ...

    def naughty_resume(self, reason: str = "manual_resume") -> bool: ...

    def naughty_set_funding_pnl(self, cumulative_funding: float) -> None: ...

    def naughty_pop_order_tca(self, cid: Any) -> dict[str, Any] | None: ...
