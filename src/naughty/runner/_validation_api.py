"""Documented runner-side interface consumed by :mod:`naughty.validation`.

``naughty.validation`` orchestrates the runner (walk-forward re-runs backtests, MCPT
re-runs sessions, stress tests re-run with scaled fees), so it necessarily reaches into
runner internals. This module is the single reviewed boundary for that reach: every
symbol is re-exported from its owning module under a stable public name.

The dependency direction is one-way. Runner modules may import only the leaf
:mod:`naughty.validation.stats` from the validation package; they must never import
``naughty.validation.runner`` or ``naughty.validation.permute``. See
``docs/adr/0001-runner-validation-seam.md``.
"""

lazy from naughty.runner.data import _parse_time_bound_ns as parse_time_bound_ns
lazy from naughty.runner.data import _PreparedDataset as PreparedDataset
lazy from naughty.runner.results import _build_equity_df as build_equity_df
lazy from naughty.runner.results import _compute_return_metrics as compute_return_metrics
lazy from naughty.runner.results import _step_returns as step_returns
lazy from naughty.runner.session import _ReusableBacktestSession as ReusableBacktestSession
lazy from naughty.runner.session import execute_nautilus_backtest
lazy from naughty.runner.sweep import _dispatch_pool_chunks as dispatch_pool_chunks
lazy from naughty.runner.sweep import _prepare_grid_and_dataset as prepare_grid_and_dataset
lazy from naughty.runner.sweep import _resolve_worker_count as resolve_worker_count
lazy from naughty.runner.sweep import _run_prepared_items as run_prepared_items
lazy from naughty.runner.sweep import _SweepIndexedItem as SweepIndexedItem
lazy from naughty.runner.sweep import _SweepSharedConfig as SweepSharedConfig
lazy from naughty.runner.sweep import _validate_exec_args as validate_exec_args

__all__ = [
    "PreparedDataset",
    "ReusableBacktestSession",
    "SweepIndexedItem",
    "SweepSharedConfig",
    "build_equity_df",
    "compute_return_metrics",
    "dispatch_pool_chunks",
    "execute_nautilus_backtest",
    "parse_time_bound_ns",
    "prepare_grid_and_dataset",
    "resolve_worker_count",
    "run_prepared_items",
    "step_returns",
    "validate_exec_args",
]
