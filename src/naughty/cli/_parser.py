"""Argument parser construction for the ``naughty`` CLI."""

import argparse
import sys
from typing import TYPE_CHECKING, Any
lazy from collections.abc import Sequence

from naughty.cli._backtest_cmd import _cmd_backtest, _cmd_sweep, _cmd_validate
from naughty.cli._init_cmd import _cmd_init
from naughty.cli._live_cmd import (
    _cmd_flatten,
    _cmd_halt,
    _cmd_logs,
    _cmd_ops_schema,
    _cmd_ops_serve,
    _cmd_ops_sql,
    _cmd_ps,
    _cmd_report,
    _cmd_resume,
    _cmd_run_dry,
    _cmd_run_session,
    _cmd_stop,
)
from naughty.live._defaults import (
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
    DEFAULT_EVENTS_BACKUP_COUNT,
    DEFAULT_EVENTS_MAX_BYTES,
    DEFAULT_OPS_HOST,
    DEFAULT_OPS_POLL_SECS,
    DEFAULT_OPS_PORT,
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_TIMEOUT_MS,
    DEFAULT_WATCHDOG_SECS,
)
lazy import naughty as nt

if TYPE_CHECKING:
    from naughty.cli._common import _CommandHandler, _SubParsersAction


def _add_subparser(
    subparsers: _SubParsersAction,
    name: str,
    *,
    help_text: str,
    epilog: str,
    description: str | None = None,
    handler: _CommandHandler | None = None,
    with_target: bool = False,
    with_param: bool = True,
    aliases: Sequence[str] = (),
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        name,
        aliases=aliases,
        help=help_text,
        description=description,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    if with_target:
        parser.add_argument(
            "target",
            help="Strategy target: `path/to/strategy.py[:attr]` or `package.module[:attr]`.",
        )
        parser.add_argument("-t", "--timeframe", help="Bar timeframe (e.g. `1m`, `3m`, `1h`).")
        parser.add_argument("-s", "--symbol", help="Primary traded symbol (e.g. `BTC`).")
        parser.add_argument(
            "--symbols",
            action="append",
            help="Comma-separated or repeatable list of traded symbols.",
        )
        if with_param:
            parser.add_argument(
                "--param",
                action="append",
                metavar="KEY=VALUE",
                help="Override a `@nt.strategy` parameter (repeatable).",
            )
    if handler is not None:
        parser.add_argument("-q", "--quiet", action="store_true", help="Suppress human output.")
        parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
        parser.add_argument(
            "--debug",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Show full Python tracebacks on errors (or set `NAUGHTY_DEBUG=1`).",
        )
        parser.set_defaults(handler=handler)
    return parser


def _add_backtest_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-d",
        "--data",
        help="Path to OHLCV `.parquet`/`.csv` file or directory of per-symbol files.",
    )
    parser.add_argument("--start", help="Backtest start ISO date/timestamp.")
    parser.add_argument("--end", help="Backtest end ISO date/timestamp.")
    parser.add_argument(
        "--duration",
        help="Wall-clock backtest window duration (e.g. `24h`, `7d`, `1d12h`).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Starting capital in quote currency (default: `100000.0`).",
    )
    parser.add_argument(
        "--venue",
        help=(
            "Venue preset (e.g. `HYPERLIQUID_PERP`, `HYPERLIQUID_HIP3`, `BINANCE_PERP`, `EQUITY`)."
        ),
    )


def _add_tearsheet_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tearsheet",
        metavar="PATH",
        help=(
            "Write a quant tearsheet to `PATH` (infers uPlot `.html`, `.md`, or `.txt` from "
            "extension; pass `-` to print to stdout)."
        ),
    )
    parser.add_argument(
        "--tearsheet-format",
        choices=("auto", "html", "markdown", "terminal"),
        default="auto",
        help=(
            "Tearsheet output format (default: `auto` from file extension, or `terminal` for `-`)."
        ),
    )
    parser.add_argument(
        "--theme",
        choices=("auto", "dark", "light"),
        default="auto",
        help="HTML tearsheet color theme (default: `auto` following system preference).",
    )


def _add_live_session_flags(
    parser: argparse.ArgumentParser,
    default_trader_id: str,
    *,
    with_capital: bool = False,
) -> None:
    if with_capital:
        parser.add_argument(
            "--capital",
            type=float,
            default=100_000.0,
            help="Sandbox starting capital (default: `100000.0`).",
        )
    parser.add_argument(
        "--venue",
        help=(
            "Live/paper venue override (e.g. `hyperliquid`, `binance`, `binance_spot`, "
            "`binance_coinm`, `okx`, `bybit`, `kraken`, `dydx`, `deribit`)."
        ),
    )
    parser.add_argument(
        "--name",
        help=(
            "Managed run slug (default: sanitized `<strategy>-<mode>`); implies default state dir."
        ),
    )
    parser.add_argument(
        "--state-dir",
        help=(
            "Directory for `ledger.db`, `run.json`, `state.json`, "
            "`strategy_state.json`, and `events.jsonl`."
        ),
    )
    parser.add_argument(
        "--service",
        action="store_true",
        help="Enable and start a persistent systemd user unit with restart on failure.",
    )
    parser.add_argument(
        "--env-file",
        metavar="PATH",
        help="Optional `EnvironmentFile=` path for `--service` (recommended for live secrets).",
    )
    parser.add_argument(
        "--max-seconds", type=float, help="Optional session duration limit in seconds."
    )
    parser.add_argument(
        "--hydrate-warmup",
        action="store_true",
        help="Hydrate indicator warmup bars from attached adapters before start.",
    )
    parser.add_argument(
        "--warmup-minutes",
        type=int,
        default=90,
        help="Lookback minutes for warmup hydration (default: `90`).",
    )
    parser.add_argument(
        "--warmup-bars", type=int, help="Explicit warmup bar count override for hydration."
    )
    parser.add_argument(
        "--trader-id", help=f"Custom Nautilus TraderId (default: `{default_trader_id}`)."
    )
    parser.add_argument(
        "--redis-cache",
        action="store_true",
        help=(
            "Persist execution state (account, open positions, working orders) in Redis so paper "
            "and live sessions survive restarts (defaults to `127.0.0.1:6379` with no auth; "
            "optional `REDIS_HOST`, `REDIS_PORT`, `REDIS_USERNAME`, `REDIS_PASSWORD` env vars)."
        ),
    )
    parser.add_argument(
        "--redis-host",
        metavar="HOST",
        help=(
            "Redis cache host (implies `--redis-cache`; overrides `REDIS_HOST`, "
            "default `127.0.0.1`)."
        ),
    )
    parser.add_argument(
        "--redis-port",
        type=int,
        metavar="PORT",
        help="Redis cache port (implies `--redis-cache`; overrides `REDIS_PORT`, default `6379`).",
    )
    parser.add_argument(
        "--redis-ssl",
        action="store_true",
        help="Enable TLS/SSL for the Redis execution cache (implies `--redis-cache`).",
    )
    parser.add_argument(
        "--universe-refresh-secs",
        type=float,
        metavar="SEC",
        help=(
            "Dynamic universe polling interval in seconds to hot-add new listings without "
            "restart (`0` disables; default: `300` for dynamic universes)."
        ),
    )
    parser.add_argument(
        "--no-settle-funding",
        action="store_true",
        help="Disable hourly perpetual funding ledger settlement.",
    )
    parser.add_argument(
        "--flatten-on-stop",
        action="store_true",
        help="Cancel open orders and submit reduce-only market closes on graceful shutdown.",
    )
    parser.add_argument(
        "--on-disconnect",
        choices=("restart", "flatten_and_halt"),
        default="restart",
        help=(
            "Action when stale-feed tripwire fires: `restart` (default) or "
            "`flatten_and_halt` (best-effort flatten + persist halted state)."
        ),
    )
    parser.add_argument(
        "--webhook",
        metavar="URL",
        help=(
            "Optional webhook URL for foreground runs (cannot be combined with `--service`; "
            "for fleet alerting use `naughty ops serve`)."
        ),
    )
    parser.add_argument(
        "--max-drawdown-pct",
        type=float,
        help="Hard max peak-to-trough drawdown circuit breaker in `(0, 1]` (e.g. `0.10` = 10%%).",
    )
    parser.add_argument(
        "--max-daily-loss-pct",
        type=float,
        help="Hard max UTC daily loss circuit breaker in `(0, 1]` (e.g. `0.05` = 5%%).",
    )
    parser.add_argument(
        "--max-daily-loss-usd",
        type=float,
        help="Hard max UTC daily dollar loss circuit breaker (`> 0`).",
    )
    parser.add_argument(
        "--max-order-notional-usd",
        type=float,
        help="Hard per-order fat-finger notional cap in USD (`> 0`).",
    )
    parser.add_argument(
        "--max-gross-leverage",
        type=float,
        help="Hard gross leverage cap (`gross_notional / equity`, `> 0`).",
    )
    parser.add_argument(
        "--max-consecutive-rejections",
        type=int,
        help="Trip risk circuit breaker after N consecutive order rejections (`>= 1`).",
    )
    parser.add_argument(
        "--risk-on-trip",
        choices=("flatten_and_halt", "halt"),
        default="flatten_and_halt",
        help="Action when a risk breaker trips (default: `flatten_and_halt`).",
    )
    parser.add_argument(
        "--stop-on-trip",
        action="store_true",
        help="Stop the node automatically after a risk circuit breaker trips.",
    )
    parser.add_argument(
        "--allocated-capital",
        type=float,
        help="Dedicated strategy capital budget in USD for shared-account equity isolation.",
    )
    parser.add_argument(
        "--isolate-positions",
        action="store_true",
        help="Restrict equity/gross valuation to this strategy's tradable instruments.",
    )
    parser.add_argument(
        "--watchdog-secs",
        type=float,
        default=float(DEFAULT_WATCHDOG_SECS),
        metavar="SEC",
        help=(
            f"Systemd `WatchdogSec=` timeout for `--service` units in seconds "
            f"(default: `{DEFAULT_WATCHDOG_SECS}`; `0` disables watchdog and uses `Type=simple`)."
        ),
    )
    parser.add_argument(
        "--stale-feed-timeout",
        default="auto",
        metavar="SPEC",
        help=(
            "Stale market-data liveness tripwire timeout (seconds or duration like `3m`, "
            "`auto` to scale from subscriptions/timeframe, or `off`/`0` to disable; "
            "default: `auto`)."
        ),
    )
    parser.add_argument(
        "--equity-snapshot-interval",
        default=f"{int(DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS)}s",
        metavar="SPEC",
        help=(
            "Minimum interval between bar-flush `equity_snapshots` rows in `ledger.db` "
            "(seconds or duration like `60s`/`5m`, or `0`/`off` for every bar; default: `60s`)."
        ),
    )
    parser.add_argument(
        "--events-max-mb",
        type=float,
        default=DEFAULT_EVENTS_MAX_BYTES / (1024 * 1024),
        metavar="MB",
        help="Rotate `events.jsonl` after this size in MiB (default: `10`; `0` disables rotation).",
    )
    parser.add_argument(
        "--events-backups",
        type=int,
        default=DEFAULT_EVENTS_BACKUP_COUNT,
        metavar="N",
        help=(
            "Rotated `events.jsonl.<N>` backups to retain "
            f"(default: `{DEFAULT_EVENTS_BACKUP_COUNT}`)."
        ),
    )


class _LazyVersionAction(argparse.Action):
    """Resolve ``nt.__version__`` only when ``-V``/``--version`` is passed."""

    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str = "show program's version number and exit",  # noqa: A002 - argparse.Action API
    ) -> None:
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            default=default,
            nargs=0,
            help=help,
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del namespace, values, option_string
        sys.stdout.write(f"{parser.prog} {nt.__version__}\n")
        parser.exit()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="naughty",
        description="Declarative quantitative trading DSL CLI for NautilusTrader.",
        epilog=(
            "Examples:\n"
            "  `naughty init my-quant-project`\n"
            "  `naughty backtest strategies/ema_cross.py`\n"
            "  `naughty backtest strategies/ema_cross.py --param fast=9 --param slow=21`\n"
            "  `naughty backtest strategies/ema_cross.py --validate`\n"
            "  `naughty sweep strategies/ema_cross.py --where 'fast < slow' --validate`\n"
            "  `naughty validate strategies/ema_cross.py --stress --walk-forward`\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --service`\n"
            "  `naughty ps`\n"
            "  `naughty logs ema_cross-paper -f`\n"
            "  `naughty report ema_cross-paper --duration 24h`\n"
            "  `naughty stop ema_cross-paper --clean`\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action=_LazyVersionAction)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show full Python tracebacks on errors (or set `NAUGHTY_DEBUG=1`).",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    init_p = _add_subparser(
        subparsers,
        "init",
        help_text="Scaffold a `uv`-managed naughty project with a starter strategy.",
        description=(
            "Create a ready-to-run `uv` project with `AGENTS.md`, "
            "`README.md`, and a classical EMA crossover starter in `strategies/ema_cross.py`."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty init my-bot`\n"
            "  `naughty init`                 # prompts for folder name in interactive terminals\n"
            "  `naughty init . --force`       # initialize inside the current directory\n"
        ),
        handler=_cmd_init,
    )
    init_p.add_argument(
        "folder", nargs="?", help="Target folder to create (prompts interactively when omitted)."
    )
    init_p.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Allow initializing into a non-empty directory and overwriting template files.",
    )
    init_p.add_argument(
        "--no-input",
        action="store_true",
        help="Disable interactive prompts (fail fast if folder is omitted).",
    )

    bt_p = _add_subparser(
        subparsers,
        "backtest",
        help_text="Run a historical backtest on a naughty strategy file or module.",
        description="Load a naughty strategy target and execute a deterministic Nautilus backtest.",
        epilog=(
            "Examples:\n"
            "  `naughty backtest strategies/ema_cross.py`\n"
            "  `naughty backtest strategies/ema_cross.py --param fast=9 --param slow=21`\n"
            "  `naughty backtest strategies/ema_cross.py --data data/btc_1h.parquet --symbol BTC`\n"
            "  `naughty backtest strategies/ema_cross.py --duration 7d --validate`\n"
            "  `naughty backtest strategies/ema_cross.py --diagnose --json`\n"
        ),
        handler=_cmd_backtest,
        with_target=True,
    )
    _add_backtest_common_flags(bt_p)
    _add_tearsheet_flags(bt_p)
    bt_p.add_argument(
        "--chart",
        action="store_true",
        help="Print a terminal Braille equity/drawdown chart and full quant tearsheet to stdout.",
    )
    bt_p.add_argument(
        "--diagnose", action="store_true", help="Print detailed execution and OMS diagnostics."
    )
    bt_p.add_argument(
        "--validate",
        action="store_true",
        help="Run Layer-1 statistical validation (PSR, DSR, Bootstrap, Trade MC, Stability).",
    )
    bt_p.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="Trial count for DSR adjustment with `--validate` (default: `1`).",
    )
    bt_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for `--validate` bootstrap/Monte Carlo checks (default: `42`).",
    )

    sweep_p = _add_subparser(
        subparsers,
        "sweep",
        help_text="Run a parallel parameter-grid sweep on a `@nt.strategy` template.",
        description=(
            "Expand a `@nt.strategy` template's parameter grid, execute parallel backtests via "
            "`nt.sweep(...)`, rank results, and optionally run sweep-level DSR/PBO/Plateau checks."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty sweep strategies/ema_cross.py`\n"
            "  `naughty sweep strategies/ema_cross.py --where 'fast < slow' --sort-by sharpe`\n"
            "  `naughty sweep strategies/ema_cross.py --validate --export sweep.csv`\n"
            "  `naughty sweep strategies/ema_cross.py:ema_cross --tearsheet best.html --json`\n"
        ),
        handler=_cmd_sweep,
        with_target=True,
        with_param=False,
    )
    _add_backtest_common_flags(sweep_p)
    sweep_p.add_argument(
        "--where",
        metavar="EXPR",
        help="Safe boolean filter expression over parameter names (e.g. `'fast < slow'`).",
    )
    sweep_p.add_argument(
        "--max-workers",
        type=int,
        help="Maximum parallel worker processes (default: automatic).",
    )
    sweep_p.add_argument(
        "--sort-by",
        default="sharpe",
        help="Metric column to rank sweep combinations by (default: `sharpe`).",
    )
    sweep_p.add_argument(
        "--ascending",
        action="store_true",
        help="Sort ascending instead of maximizing `--sort-by`.",
    )
    sweep_p.add_argument(
        "--top",
        type=int,
        default=20,
        help="Maximum ranked rows to print (default: `20`; `0` = all).",
    )
    sweep_p.add_argument(
        "--export",
        metavar="PATH",
        help="Export full ranked sweep table to `.csv` or `.parquet`.",
    )
    sweep_p.add_argument(
        "--export-returns",
        metavar="PATH",
        help=(
            "Opt-in export of timestamped net returns and provenance metadata for every "
            "candidate (including losers) to `.parquet` or `.csv`."
        ),
    )
    sweep_p.add_argument(
        "--include-ledger",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "Include prior exported return ledger(s) (`.parquet`/`.csv`, repeatable) when "
            "scoring `--validate` or writing `--export-returns`."
        ),
    )
    sweep_p.add_argument(
        "--validate",
        action="store_true",
        help=(
            "Run sweep-level overfitting checks "
            "(`grid.dsr()`, `grid.rademacher()`, `grid.pbo()`, `grid.plateau()`)."
        ),
    )
    sweep_p.add_argument(
        "--rademacher-metric",
        choices=("sharpe", "mean_return"),
        default="sharpe",
        help="Rademacher complexity metric with `--validate` (default: `sharpe`).",
    )
    sweep_p.add_argument(
        "--rademacher-draws",
        type=int,
        default=10_000,
        help=(
            "Monte Carlo sign draws for Rademacher complexity with `--validate` (default: `10000`)."
        ),
    )
    sweep_p.add_argument(
        "--pbo-partitions",
        type=int,
        default=16,
        help="Even partition count >= 4 for CSCV/PBO with `--validate` (default: `16`).",
    )
    sweep_p.add_argument(
        "--pbo-metric",
        choices=("sharpe", "total_return"),
        default="sharpe",
        help="CSCV/PBO scoring metric with `--validate` (default: `sharpe`).",
    )
    sweep_p.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level in `(0, 1)` for DSR with `--validate` (default: `0.95`).",
    )
    sweep_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CSCV/PBO combination sampling (default: `42`).",
    )
    _add_tearsheet_flags(sweep_p)

    val_p = _add_subparser(
        subparsers,
        "validate",
        help_text="Run Layer-1 & Layer-2 statistical validation (PSR/DSR/MCPT/WFA/Stress).",
        description=(
            "Run statistical validation from `naughty.validation` on a strategy or `@nt.strategy` "
            "template. Defaults to the Layer-1 bundle (`PSR`, `DSR`, `Bootstrap`, `Trade MC`, "
            "`Stability`) when no Layer-2 flag (`--mcpt`, `--walk-forward`, `--stress`) is given."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty validate strategies/ema_cross.py`\n"
            "  `naughty validate strategies/ema_cross.py --n-trials 20 --json`\n"
            "  `naughty validate strategies/ema_cross.py --mcpt --n-perms 100`\n"
            "  `naughty validate strategies/ema_cross.py:ema_cross --walk-forward --n-splits 5`\n"
            "  `naughty validate strategies/ema_cross.py --stress --multipliers 1,1.5,2,3`\n"
            "  `naughty validate strategies/ema_cross.py --all --n-perms 50`\n"
        ),
        handler=_cmd_validate,
        with_target=True,
    )
    _add_backtest_common_flags(val_p)
    val_p.add_argument(
        "--template",
        action="store_true",
        help="Target the module's `@nt.strategy` template for grid-optimizing MCPT / WFA.",
    )
    val_p.add_argument(
        "--report",
        action="store_true",
        help=(
            "Run Layer-1 bundle (PSR, DSR, Bootstrap, Trade MC, Stability); "
            "default if no Layer-2 flag."
        ),
    )
    val_p.add_argument(
        "--mcpt",
        action="store_true",
        help="Run Timothy Masters' Monte Carlo Permutation Test (`nt.mcpt`).",
    )
    val_p.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run rolling or anchored Walk-Forward Analysis (`nt.walk_forward`).",
    )
    val_p.add_argument(
        "--stress",
        action="store_true",
        help="Run fee & slippage multiplier stress test (`nt.stress_test`).",
    )
    val_p.add_argument(
        "--all",
        action="store_true",
        help="Run Layer-1 report plus MCPT, Walk-Forward, and Cost Stress.",
    )
    val_p.add_argument(
        "--metric",
        default="sharpe",
        help="Objective metric for MCPT, Walk-Forward, and Stress (default: `sharpe`).",
    )
    val_p.add_argument(
        "--where",
        metavar="EXPR",
        help="Safe boolean filter expression for `@nt.strategy` grids in MCPT / WFA.",
    )
    val_p.add_argument(
        "--max-workers",
        type=int,
        help="Maximum parallel workers for MCPT / Walk-Forward (default: automatic).",
    )
    val_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Bootstrap, Trade MC, and MCPT (default: `42`).",
    )
    val_p.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level in `(0, 1)` for PSR, DSR, and Bootstrap (default: `0.95`).",
    )
    val_p.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="Trial count for DSR multiple-testing adjustment (default: `1`).",
    )
    val_p.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Number of block bootstrap resamples (default: `1000`).",
    )
    val_p.add_argument(
        "--n-sims",
        type=int,
        default=1000,
        help="Number of trade-order Monte Carlo shuffles (default: `1000`).",
    )
    val_p.add_argument(
        "--n-blocks",
        type=int,
        default=6,
        help="Number of sub-period LOBO stability blocks (default: `6`).",
    )
    val_p.add_argument(
        "--benchmark-sharpe",
        type=float,
        default=0.0,
        help="Annualized benchmark Sharpe ratio for PSR (default: `0.0`).",
    )
    val_p.add_argument(
        "--n-perms",
        type=int,
        default=200,
        help="Number of bar permutations for `--mcpt` (default: `200`).",
    )
    val_p.add_argument(
        "--oos-start",
        help="Optional ISO date/timestamp splitting in-sample vs permuted OOS bars for `--mcpt`.",
    )
    val_p.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Leading unpermuted bars for `--mcpt` (default: `0`).",
    )
    val_p.add_argument(
        "--no-permute-volume",
        action="store_true",
        help="Keep bar volume unpermuted during `--mcpt`.",
    )
    val_p.add_argument(
        "--permute-aux",
        action="store_true",
        help="Also permute auxiliary streams during `--mcpt`.",
    )
    val_p.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of chronological folds for `--walk-forward` (default: `5`).",
    )
    val_p.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="In-sample training fraction in `(0, 1)` for `--walk-forward` (default: `0.7`).",
    )
    val_p.add_argument(
        "--anchored",
        action="store_true",
        help="Use expanding anchored training windows instead of rolling for `--walk-forward`.",
    )
    val_p.add_argument(
        "--embargo-bars",
        type=int,
        default=0,
        help="Embargo gap bars between train and test folds for `--walk-forward` (default: `0`).",
    )
    val_p.add_argument(
        "--warmup-bars",
        type=int,
        default=0,
        help="Indicator warmup bars prepended before each OOS test fold (default: `0`).",
    )
    val_p.add_argument(
        "--multipliers",
        default="1.0,1.5,2.0,3.0",
        help="Comma-separated cost multipliers for `--stress` (default: `1.0,1.5,2.0,3.0`).",
    )

    run_p = _add_subparser(
        subparsers,
        "run",
        help_text="Run a strategy in `dry`, `paper`, `signal-feed`, or `live` mode.",
        description=(
            "Validate or run a naughty strategy:\n"
            "  `dry`         - inspect a trusted Python target and compile when bound\n"
            "  `paper`       - live exchange feeds (`--venue`) + Nautilus Sandbox execution\n"
            "  `signal-feed` - paper session broadcasting desired positions to `trade-gw` over WS\n"
            "  `live`        - real exchange execution "
            "(requires venue credentials + `--confirm-live`)"
        ),
        epilog=(
            "Examples:\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run dry strategies/ema_cross.py --verify-parity`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60`\n"
            "  `naughty run paper strategies/ema_cross.py --venue binance --symbol BTCUSDT`\n"
            "  `naughty run signal-feed strategies/ema_cross.py --symbol BTC -t 1m --port 8765`\n"
            "  `naughty run live strategies/ema_cross.py --symbol BTC -t 1m --confirm-live`\n"
        ),
    )
    run_p.set_defaults(help_parser=run_p)
    run_sub = run_p.add_subparsers(dest="mode", metavar="{dry,paper,signal-feed,live}")

    dry_p = _add_subparser(
        run_sub,
        "dry",
        help_text="Inspect a strategy and compile when symbols are bound.",
        description=(
            "Imports and executes the target Python module. Review unfamiliar code first. "
            "The dry-run engine sends no live orders. An unbound universe skips compilation. "
            "Supply --symbol or the full --symbols pool after discovery."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run dry strategies/ema_cross.py --verify-parity --json`\n"
        ),
        handler=_cmd_run_dry,
        with_target=True,
    )
    dry_p.add_argument("-d", "--data", help="Data path used with `--verify-parity`.")
    dry_p.add_argument(
        "--verify-parity",
        action="store_true",
        help="Check batch/hydrated/checkpoint parity. Check whether trade comparison ran.",
    )

    paper_p = _add_subparser(
        run_sub,
        "paper",
        help_text="Paper trade against live exchange feeds + Nautilus Sandbox.",
        epilog=(
            "Examples:\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60`\n"
            "  `naughty run paper strategies/ema_cross.py --venue binance --symbol BTCUSDT`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC --state-dir state/paper`\n"
        ),
        handler=_cmd_run_session,
        with_target=True,
    )
    _add_live_session_flags(paper_p, "NAUGHTY-PAPER", with_capital=True)

    sf_p = _add_subparser(
        run_sub,
        "signal-feed",
        help_text="Broadcast paper desired positions to `trade-gw` over a local WebSocket.",
        description=(
            "Run a paper session against live exchange feeds + Nautilus Sandbox while "
            "broadcasting `desired_position` intents to `trade-gw`. "
            "Set `NAUGHTY_SIGNAL_AUTH_TOKEN` (or `--env-file` with `--service`) for bearer auth."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty run signal-feed strategies/ema_cross.py --symbol BTC -t 1m --port 8765`\n"
            "  `naughty run signal-feed strategies/ema_cross.py --symbol BTC "
            "--port 8765 --service`\n"
        ),
        handler=_cmd_run_session,
        with_target=True,
    )
    sf_p.add_argument(
        "--host", default="127.0.0.1", help="WebSocket bind host (default: `127.0.0.1`)."
    )
    sf_p.add_argument(
        "--port", type=int, default=8765, help="WebSocket bind port (default: `8765`)."
    )
    sf_p.add_argument(
        "--account", help="Optional target account name (default: routed by `trade-gw`)."
    )
    sf_p.add_argument(
        "--advertise-url",
        help="Optional `ws://` or `wss://` URL embedded in the `trade-gw` import token.",
    )
    sf_p.add_argument(
        "--exec-style",
        choices=("market", "passive_join", "chase_limit"),
        default="market",
        help="Execution style hint embedded in the import token (default: `market`).",
    )
    sf_p.add_argument(
        "--disconnect-flatten-after-ms",
        type=int,
        default=30_000,
        help="`trade-gw` disconnect-flatten safety timeout in ms (default: `30000`).",
    )
    sf_p.add_argument(
        "--max-notional-usd",
        type=float,
        help="Optional per-symbol max notional USD cap included in target intents.",
    )
    sf_p.add_argument(
        "--symbol-map",
        action="append",
        metavar="SRC=DST",
        help="Map strategy symbol `SRC` to wire symbol `DST` (repeatable).",
    )
    sf_p.add_argument(
        "--no-announce",
        action="store_true",
        help="Suppress printing the `naughty-import:v1` token on start.",
    )
    _add_live_session_flags(sf_p, "NAUGHTY-SIGNAL", with_capital=True)

    live_p = _add_subparser(
        run_sub,
        "live",
        help_text="Trade live with real capital (requires venue credentials + `--confirm-live`).",
        description=(
            "Trade with real capital. Verify the signer and account before --confirm-live. "
            "An attached Hyperliquid adapter key takes precedence over environment variables."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty run live strategies/ema_cross.py --symbol BTC -t 1m --confirm-live`\n"
            "  `naughty run live strategies/ema_cross.py --venue binance --symbol BTCUSDT "
            "--confirm-live`\n"
            "  `naughty run live strategies/ema_cross.py --symbol BTC --state-dir state/live "
            "--confirm-live`\n"
        ),
        handler=_cmd_run_session,
        with_target=True,
    )
    _add_live_session_flags(live_p, "NAUGHTY-LIVE")
    live_p.add_argument("--account-address", help="Optional Hyperliquid account address.")
    live_p.add_argument("--vault-address", help="Optional Hyperliquid vault address.")
    live_p.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required explicit confirmation to route real orders.",
    )

    ps_p = _add_subparser(
        subparsers,
        "ps",
        aliases=("list",),
        help_text="List managed runs under the runs root (surfacing RUNNING and STALE runs).",
        description=(
            "Inspect all run directories under `default_runs_root()` (or `--runs-dir`) via "
            "`inspect_run_status`, surfacing active `RUNNING` and crashed `STALE` runs first."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty ps`\n"
            "  `naughty list`\n"
            "  `naughty ps --status running,stale`\n"
            "  `naughty ps --runs-dir /path/to/runs --json`\n"
        ),
        handler=_cmd_ps,
    )
    ps_p.add_argument(
        "--status",
        action="append",
        metavar="STATUS",
        help=(
            "Filter by status (`running`, `stale`, `stopped`, `unknown`, or `all`; "
            "comma-separated or repeatable)."
        ),
    )
    ps_p.add_argument(
        "--runs-dir",
        metavar="DIR",
        help="Override runs root directory (default: `NAUGHTY_RUNS_DIR` or XDG data runs dir).",
    )

    logs_p = _add_subparser(
        subparsers,
        "logs",
        help_text="Inspect or tail `events.jsonl` or `journalctl --user` logs for a run.",
        description=(
            "Read or follow structured `<state_dir>/events.jsonl` logs or systemd user journal "
            "(`journalctl --user -u naughty-<name>.service`) for a managed run."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty logs ema_cross-paper`\n"
            "  `naughty logs ema_cross-paper -n 100 -f`\n"
            "  `naughty logs ema_cross-paper --event poll_warning --since 1h`\n"
            "  `naughty logs ema_cross-paper --source journal -f`\n"
            "  `naughty logs /path/to/state_dir --raw --lines 0`\n"
        ),
        handler=_cmd_logs,
    )
    logs_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    logs_p.add_argument(
        "-n",
        "--lines",
        type=int,
        default=50,
        help="Number of trailing log lines to display (default: `50`; `0` = all).",
    )
    logs_p.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Follow new log lines continuously until interrupted.",
    )
    logs_p.add_argument(
        "--source",
        choices=("auto", "events", "journal"),
        default="auto",
        help=(
            "Log source: `auto` (prefer non-empty `events.jsonl`, else systemd journal), "
            "`events`, or `journal` (default: `auto`)."
        ),
    )
    logs_p.add_argument(
        "--event",
        action="append",
        metavar="NAME",
        help="Filter `events.jsonl` records by event name (comma-separated or repeatable).",
    )
    logs_p.add_argument(
        "--since",
        help="Show logs since duration (e.g. `30m`, `24h`, `7d`) or ISO-8601 timestamp.",
    )
    logs_p.add_argument(
        "--raw",
        action="store_true",
        help="Print raw JSONL lines from `events.jsonl` without formatting.",
    )

    stop_p = _add_subparser(
        subparsers,
        "stop",
        help_text="Stop a running `systemd` service or PID-backed paper/live run.",
        description=(
            "Stop a managed run by name or `state_dir` path. Stops the `systemd --user` unit when "
            "service-backed, or sends `SIGTERM` to the locked PID. Shutdown can close positions "
            "if --flatten-on-stop was set or a .flatten_request is pending."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty stop ema_cross-paper`\n"
            "  `naughty stop ema_cross-paper --clean`\n"
            "  `naughty stop /path/to/state_dir --timeout 10 --force`\n"
        ),
        handler=_cmd_stop,
    )
    stop_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    stop_p.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Seconds to wait for graceful `SIGTERM` shutdown (default: `15.0`).",
    )
    stop_p.add_argument(
        "--force",
        action="store_true",
        help="Send `SIGKILL` if the process does not exit within `--timeout`.",
    )
    stop_p.add_argument(
        "--clean",
        "--remove-service",
        dest="clean",
        action="store_true",
        help="Disable and delete the systemd `.service` unit while preserving `state_dir` data.",
    )
    stop_p.add_argument(
        "--flatten",
        action="store_true",
        help="Request emergency flatten (cancel open orders + reduce-only closes) before stopping.",
    )

    halt_p = _add_subparser(
        subparsers,
        "halt",
        help_text="Request reduce-only halt. Inactive runs exit 1 and retain any queued resume.",
        epilog="Examples:\n  `naughty halt ema_cross-live --reason manual_pause`\n",
        handler=_cmd_halt,
    )
    halt_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    halt_p.add_argument(
        "--reason",
        default="cli_halt",
        help="Audit reason recorded in `.halt_request` and `events.jsonl`.",
    )

    resume_p = _add_subparser(
        subparsers,
        "resume",
        help_text="Request new entries to resume. Inactive runs queue this request for restart.",
        epilog="Examples:\n  `naughty resume ema_cross-live`\n",
        handler=_cmd_resume,
    )
    resume_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    resume_p.add_argument(
        "--reason",
        default="cli_resume",
        help="Audit reason recorded in `.resume_request` and `events.jsonl`.",
    )

    ops_p = _add_subparser(
        subparsers,
        "ops",
        help_text="Fleet operations HTTP daemon, LLM ledger schema, and read-only SQL queries.",
        epilog=(
            "Examples:\n"
            "  `naughty ops serve --port 8790`\n"
            "  `naughty ops schema`\n"
            '  `naughty ops sql ema_cross-live "SELECT * FROM v_execution_tca"`\n'
        ),
    )
    ops_p.set_defaults(help_parser=ops_p)
    ops_sub = ops_p.add_subparsers(dest="ops_cmd", metavar="{serve,schema,sql}")

    ops_serve_p = _add_subparser(
        ops_sub,
        "serve",
        help_text="Run the fleet operations HTTP server, Prometheus `/metrics`, and alert watcher.",
        epilog="Examples:\n  `naughty ops serve --host 127.0.0.1 --port 8790 --allow-control`\n",
        handler=_cmd_ops_serve,
    )
    ops_serve_p.add_argument(
        "--host",
        default=DEFAULT_OPS_HOST,
        help=f"Bind host (default: `{DEFAULT_OPS_HOST}`).",
    )
    ops_serve_p.add_argument(
        "--port",
        type=int,
        default=DEFAULT_OPS_PORT,
        help=f"Bind port (default: `{DEFAULT_OPS_PORT}`).",
    )
    ops_serve_p.add_argument(
        "--runs-dir",
        metavar="DIR",
        help="Override runs root directory (default: `NAUGHTY_RUNS_DIR` or XDG data runs dir).",
    )
    ops_serve_p.add_argument(
        "--allow-control",
        action="store_true",
        help="Enable `/halt`, `/resume`, `/flatten` routes (requires `NAUGHTY_OPS_CONTROL_TOKEN`).",
    )
    ops_serve_p.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_OPS_POLL_SECS,
        help=f"Background watcher poll interval in seconds (default: `{DEFAULT_OPS_POLL_SECS}`).",
    )

    _add_subparser(
        ops_sub,
        "schema",
        help_text="Print the LLM-ready SQLite ledger schema & TCA/PnL views prompt.",
        epilog="Examples:\n  `naughty ops schema`\n",
        handler=_cmd_ops_schema,
    )

    ops_sql_p = _add_subparser(
        ops_sub,
        "sql",
        help_text="Execute a C-sandboxed read-only SQL query against a run's `ledger.db`.",
        epilog='Examples:\n  `naughty ops sql ema_cross-live "SELECT * FROM v_daily_pnl"`\n',
        handler=_cmd_ops_sql,
    )
    ops_sql_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    ops_sql_p.add_argument("sql", help="Single read-only SQL SELECT/PRAGMA statement.")
    ops_sql_p.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_SQL_MAX_ROWS,
        help=f"Maximum rows to return (default: `{DEFAULT_SQL_MAX_ROWS}`).",
    )
    ops_sql_p.add_argument(
        "--timeout-ms",
        type=int,
        default=DEFAULT_SQL_TIMEOUT_MS,
        help=f"Query deadline in milliseconds (default: `{DEFAULT_SQL_TIMEOUT_MS}`).",
    )

    flatten_p = _add_subparser(
        subparsers,
        "flatten",
        help_text="Emergency flatten a running session (cancel open orders + reduce-only closes).",
        description=(
            "Write a flatten request and stop a running managed session so "
            "`NaughtyStrategy.on_stop()` cancels all open orders and submits `reduce_only` "
            "market closes before disconnecting. Exits 1 if flattening is unconfirmed. "
            "Verify broker orders and positions independently."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty flatten ema_cross-live`\n"
            "  `naughty flatten /path/to/state_dir --timeout 20`\n"
            "  `naughty flatten ema_cross-live --clean --json`\n"
        ),
        handler=_cmd_flatten,
    )
    flatten_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    flatten_p.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Seconds to wait for graceful flatten + shutdown (default: `15.0`).",
    )
    flatten_p.add_argument(
        "--force",
        action="store_true",
        help="Send `SIGKILL` if the process does not exit within `--timeout`.",
    )
    flatten_p.add_argument(
        "--clean",
        "--remove-service",
        dest="clean",
        action="store_true",
        help="Disable and delete the systemd `.service` unit while preserving `state_dir` data.",
    )
    flatten_p.add_argument(
        "--reason",
        default="cli_flatten",
        help="Audit reason recorded in `.flatten_request` and `events.jsonl`.",
    )

    report_p = _add_subparser(
        subparsers,
        "report",
        help_text="Display live/stopped PnL summary, open positions, closed trades, and fills.",
        description=(
            "Read a run's SQLite WAL ledger (`<state_dir>/ledger.db`) concurrently without "
            "blocking live execution and render summary, positions, closed trades, and fills "
            "tables."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty report ema_cross-paper`\n"
            "  `naughty report ema_cross-paper --duration 24h`\n"
            "  `naughty report /path/to/state_dir --section trades --limit 50`\n"
            "  `naughty report /path/to/state_dir --section fills --limit 20`\n"
            "  `naughty report ema_cross-paper --export-csv ./out_csv --json`\n"
        ),
        handler=_cmd_report,
    )
    report_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    report_p.add_argument(
        "--duration",
        help="Trailing wall-clock duration window (e.g. `1h`, `24h`, `7d`, `1d12h`).",
    )
    report_p.add_argument(
        "--section",
        choices=("all", "summary", "positions", "trades", "fills"),
        default="all",
        help="Output section to render (default: `all`).",
    )
    report_p.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum closed trades or fills to display (default: `20`; `0` = all).",
    )
    report_p.add_argument(
        "--export-csv",
        metavar="DIR",
        help=(
            "Export `summary.csv`, `positions.csv`, `trades.csv`, `fills.csv`, "
            "and `equity.csv` to `DIR`."
        ),
    )
    return parser
