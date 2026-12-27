"""Live, paper, service, ops, report, and log CLI commands."""

import contextlib
import os
import sys
from enum import StrEnum
lazy import argparse
lazy import json
lazy import signal
lazy import threading
lazy import time
lazy from collections.abc import Generator, Mapping, Sequence
lazy from dataclasses import asdict
lazy from datetime import UTC, datetime
lazy from pathlib import Path
lazy from typing import Any, Literal

lazy from nautilus_trader.infrastructure import RedisCacheConfig

from naughty.live._defaults import (
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
    DEFAULT_EVENTS_BACKUP_COUNT,
    DEFAULT_EVENTS_MAX_BYTES,
)
lazy import naughty as nt
lazy import naughty.cli as _cli_pkg
lazy from naughty.adapters.base import AdapterError
lazy from naughty.adapters.hyperliquid import resolve_hl_instrument_id
lazy from naughty.adapters.live_venue import resolve_live_venue
lazy from naughty.cli._common import (
    _ANSI_BOLD,
    _ANSI_CYAN,
    _ANSI_DIM,
    _ANSI_GREEN,
    _ANSI_YELLOW,
    CliError,
    _parse_cli_duration_ns,
    _print_error,
    _print_json,
    _resolve_service_target_spec,
    _sanitize_json_value,
    _style,
    _use_color,
    _validate_nonneg_int,
    _validate_port,
    _validate_positive_float,
    _validate_positive_int,
)
lazy from naughty.cli._loader import (
    _load_command_target,
    _parse_symbol_map,
    _resolve_cli_data,
)
lazy from naughty.compiler.risk import RiskLimits
lazy from naughty.expr import InvalidExprError, parse_wall_duration_ns
lazy from naughty.live.ledger import (
    LEDGER_FILENAME,
    LiveLedgerReader,
    ledger_schema_prompt,
)
lazy from naughty.live.ops import (
    OpsServer,
    ops_config_from_env,
)
lazy from naughty.live.report import (
    ReportSection,
    build_fleet_snapshot,
    build_run_report,
    fleet_to_json_payload,
    format_event_line,
    format_fleet_table,
    format_run_report,
    render_table,
    report_to_json_payload,
)
lazy from naughty.live.service import (
    LogSource,
    RunStatus,
    build_service_exec_start,
    default_run_name,
    default_runs_root,
    flatten_run,
    follow_events_log,
    halt_run,
    inspect_run_status,
    install_and_start_service,
    read_events_log,
    resolve_log_source,
    resolve_run_dir,
    resume_run,
    sanitize_run_name,
    stop_run,
    stream_journal_logs,
    unit_name_for_run,
)
lazy from naughty.live.sinks import WebhookSink
lazy from naughty.live.watchdog import (
    require_finite_secs,
    resolve_equity_snapshot_interval_secs,
    resolve_stale_feed_timeout_secs,
)


@contextlib.contextmanager
def _graceful_shutdown_guard() -> Generator[threading.Event]:
    """Two-stage ``SIGINT``/``SIGTERM`` guard (first signal sets stop_event; second force-exits)."""
    stop_event = threading.Event()
    previous: list[tuple[int, Any]] = []

    def _handle_signal(signum: int, _frame: Any) -> None:
        if not stop_event.is_set():
            stop_event.set()
            if signum == signal.SIGINT:
                sys.stderr.write(
                    _style(
                        "\nStopping gracefully... (press Ctrl-C again to force exit)\n",
                        _ANSI_YELLOW,
                        stream=sys.stderr,
                    )
                )
                sys.stderr.flush()
            return
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
            if sig is not None:
                with contextlib.suppress(ValueError, OSError):
                    prev = signal.getsignal(sig)
                    signal.signal(sig, _handle_signal)
                    previous.append((sig, prev))

    try:
        yield stop_event
    finally:
        for sig, prev in previous:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, prev)


class _DryRunStatus(StrEnum):
    OK = "ok"
    UNBOUND = "unbound"
    FAILED = "failed"


def _dry_run_instruments(
    traded_symbols: Sequence[str],
    reference_symbols: Sequence[str],
) -> dict[str, str]:
    inst_map = {
        sym: sym if "." in sym else resolve_hl_instrument_id(sym, hip3=":" in sym)
        for sym in traded_symbols
    }
    for sym in reference_symbols:
        inst_map.setdefault(sym, sym if "." in sym else f"{sym}.TRADFI")
    return inst_map


def _cmd_run_dry(args: argparse.Namespace) -> int:
    loaded, timeframe, symbol, symbols = _load_command_target(args, fallback_timeframe="1h")
    strat = loaded.strategy
    plan = strat.inspect(timeframe=timeframe)
    traded = list(symbols or ())
    if symbol and symbol not in traded:
        traded.insert(0, symbol)
    legs = strat.weights_spec.legs if strat.weights_spec is not None else None
    if legs:
        fixed = [sym for sym, _ in legs]
        if traded and set(traded) != set(fixed):
            raise CliError(f"Expected the fixed portfolio legs {fixed}.", exit_code=2)
        traded = fixed
    elif not traded:
        traded = list(plan.traded_symbols)

    data = None
    if args.verify_parity:
        data = _resolve_cli_data(args.data, loaded)
        if data is None:
            raise CliError(
                "--verify-parity requires an explicit dataset.",
                hint="Pass a per-symbol directory or file via --data.",
                exit_code=2,
            )
        if not traded and isinstance(data, Mapping):
            traded = [sym for sym in data if sym not in plan.reference_symbols]
        if not traded:
            raise CliError(
                "Parity requires a bound universe.",
                hint="Pass --symbol, --symbols or a directory of per-symbol datasets.",
                exit_code=2,
            )

    if traded:
        # Inspect and compile the same pool. Passing symbol= here narrows it to one asset.
        refs = sorted((plan.referenced_symbols - set(traded)) | set(plan.reference_symbols))
        inst_map = _dry_run_instruments(traded, refs)
        plan = strat.inspect(timeframe=timeframe, instruments=inst_map, reference_only=refs)
        strat.compile(instruments=inst_map, timeframe=timeframe, reference_only=refs)
    warnings = list(plan.warnings)
    if not traded:
        warnings.append(
            "Universe unbound. Compilation skipped. Supply --symbol or --symbols after discovery."
        )

    parity_payload: dict[str, Any] | None = None
    if data is not None:
        if isinstance(data, Mapping):
            parity_data = data
        elif len(traded) == 1:
            parity_data = {traded[0]: data}
        else:
            raise CliError("Portfolio parity requires per-symbol data.", exit_code=2)
        if set(parity_data) != set(traded) | set(plan.referenced_symbols):
            raise CliError("Parity data must match the traded and reference symbols.", exit_code=2)
        report = nt.verify_parity(
            strat, data=parity_data, timeframe=timeframe, reference_only=plan.reference_symbols
        )
        parity_payload = {
            "passed": report.passed,
            "trade_parity_checked": report.trade_parity_checked,
            "batch_trades": report.batch_trades,
            "hydrated_trades": report.hydrated_trades,
            "warmup_trades_skipped": report.warmup_trades_skipped,
            "compared_bars": report.compared_bars,
            "max_abs_diff": report.max_abs_diff,
            "mismatches": list(report.mismatches),
        }
        if not report.passed and not args.json:
            _print_error(f"Dry-run parity check failed: {report.mismatches}")
            return 1

    if parity_payload is not None and not parity_payload["passed"]:
        status = _DryRunStatus.FAILED
    else:
        status = _DryRunStatus.OK if traded else _DryRunStatus.UNBOUND
    payload: dict[str, Any] = {
        "mode": "dry",
        "status": status.value,
        "strategy": plan.strategy_name,
        "strategy_mode": plan.mode.value,
        "timeframe": timeframe,
        "min_resolution": plan.min_resolution,
        "warmup_by_tf": dict(plan.warmup_by_tf),
        "traded_symbols": list(plan.traded_symbols),
        "reference_symbols": list(plan.reference_symbols),
        "required_streams": sorted(plan.required_streams),
        "adapters": [type(a).__name__ for a in strat.adapters],
        "warnings": warnings,
        "compile": "ok" if traded else "skipped",
    }
    if parity_payload is not None:
        payload["parity"] = parity_payload

    rc = 1 if status is _DryRunStatus.FAILED else 0
    if args.json:
        _print_json(payload)
        return rc
    if args.quiet:
        return rc

    header = (
        _style("Dry run OK:", f"{_ANSI_BOLD}{_ANSI_GREEN}") if traded else "Unbound inspection:"
    )
    print(f"{header} {plan.strategy_name}")
    for label, key, always in (
        ("mode", "strategy_mode", True),
        ("timeframe", "timeframe", True),
        ("min_resolution", "min_resolution", True),
        ("warmup_by_tf", "warmup_by_tf", True),
        ("traded_symbols", "traded_symbols", True),
        ("reference_symbols", "reference_symbols", False),
        ("required_streams", "required_streams", False),
        ("adapters", "adapters", False),
    ):
        if always or payload[key]:
            print(f"  {f'{label}:':<18} {payload[key]}")
    if warnings:
        print(_style("  warnings:", _ANSI_YELLOW))
        for warn in warnings:
            print(f"    - {warn}")
    if parity_payload is not None:
        skipped = parity_payload["warmup_trades_skipped"]
        passed_label = (
            _style("PASSED", f"{_ANSI_BOLD}{_ANSI_GREEN}")
            if parity_payload["trade_parity_checked"]
            else _style(
                f"Trade comparison skipped ({skipped} warmup trades)",
                _ANSI_YELLOW,
            )
        )
        print(f"  parity:            {passed_label} ({parity_payload['compared_bars']} bars)")
    return 0


def _resolve_redis_port(raw_port: int | None, *, read_env: bool) -> int | None:
    if raw_port is not None:
        port = _validate_port(raw_port, "--redis-port")
        if port == 0:
            raise CliError("--redis-port must be between 1 and 65535, got 0.", exit_code=2)
        return port
    if read_env and (env_port := os.environ.get("REDIS_PORT", "").strip()):
        try:
            parsed = int(env_port)
        except ValueError as exc:
            raise CliError(
                f"Invalid REDIS_PORT {env_port!r}: expected an integer.", exit_code=2
            ) from exc
        port = _validate_port(parsed, "REDIS_PORT")
        if port == 0:
            raise CliError("REDIS_PORT must be between 1 and 65535, got 0.", exit_code=2)
        return port
    return 6379 if read_env else None


def _cmd_run_session(args: argparse.Namespace) -> int:
    is_live = args.mode == "live"
    is_signal_feed = args.mode == "signal-feed"
    capital = 0.0
    if is_live:
        if not args.confirm_live:
            raise CliError(
                "Refusing to start live trading without --confirm-live.",
                hint=(
                    "Live mode places real orders with real capital. Set your venue credentials "
                    "in your environment (e.g. `HL_PRIVATE_KEY` or `BINANCE_API_KEY` / "
                    "`BINANCE_API_SECRET`) and pass `--confirm-live`, or use `naughty run paper` "
                    "for simulated execution."
                ),
                exit_code=2,
            )
    else:
        capital = _validate_positive_float(args.capital, "--capital")

    venue_name: str | None = None
    if args.venue is not None:
        venue_name = str(args.venue).strip()
        if not venue_name:
            raise CliError("--venue must be a non-empty venue name.", exit_code=2)
        try:
            probe_venue = resolve_live_venue(venue_name)
        except (AdapterError, TypeError, ValueError) as exc:
            raise CliError(str(exc), exit_code=2) from exc
        close_probe = getattr(probe_venue, "close", None)
        if callable(close_probe):
            close_probe()

    signal_symbol_map: dict[str, str] | None = None
    signal_max_notional_usd: float | None = None
    signal_port = 8765
    signal_disconnect_ms = 30_000
    if is_signal_feed:
        signal_port = _validate_port(args.port)
        signal_disconnect_ms = _validate_nonneg_int(
            args.disconnect_flatten_after_ms, "--disconnect-flatten-after-ms"
        )
        if args.max_notional_usd is not None:
            signal_max_notional_usd = _validate_positive_float(
                args.max_notional_usd, "--max-notional-usd"
            )
        signal_symbol_map = _parse_symbol_map(args.symbol_map)

    max_seconds = (
        _validate_positive_float(args.max_seconds, "--max-seconds")
        if args.max_seconds is not None
        else None
    )
    warmup_minutes = _validate_positive_int(args.warmup_minutes, "--warmup-minutes")
    warmup_bars = (
        _validate_positive_int(args.warmup_bars, "--warmup-bars")
        if args.warmup_bars is not None
        else None
    )
    allocated_capital = (
        _validate_positive_float(args.allocated_capital, "--allocated-capital")
        if args.allocated_capital is not None
        else None
    )
    isolate_positions = bool(args.isolate_positions)
    flatten_on_stop = bool(args.flatten_on_stop)
    risk_limits: RiskLimits | None = None
    if any(
        val is not None
        for val in (
            args.max_drawdown_pct,
            args.max_daily_loss_pct,
            args.max_daily_loss_usd,
            args.max_order_notional_usd,
            args.max_gross_leverage,
            args.max_consecutive_rejections,
        )
    ):
        try:
            risk_limits = RiskLimits(
                max_drawdown_pct=args.max_drawdown_pct,
                max_daily_loss_pct=args.max_daily_loss_pct,
                max_daily_loss_usd=args.max_daily_loss_usd,
                max_order_notional_usd=args.max_order_notional_usd,
                max_gross_leverage=args.max_gross_leverage,
                max_consecutive_rejections=args.max_consecutive_rejections,
                on_trip=args.risk_on_trip,
                stop_on_trip=bool(args.stop_on_trip),
            )
        except InvalidExprError as exc:
            raise CliError(str(exc), exit_code=2) from exc
    try:
        wd_val = require_finite_secs(args.watchdog_secs, "--watchdog-secs", allow_zero=True)
        ev_mb = require_finite_secs(args.events_max_mb, "--events-max-mb", allow_zero=True)
        equity_snapshot_interval_secs = resolve_equity_snapshot_interval_secs(
            args.equity_snapshot_interval
        )
        universe_refresh_secs = (
            require_finite_secs(
                args.universe_refresh_secs, "--universe-refresh-secs", allow_zero=True
            )
            if args.universe_refresh_secs is not None
            else None
        )
    except ValueError as exc:
        raise CliError(str(exc), exit_code=2) from exc
    watchdog_sec: float | None = wd_val if wd_val else None
    events_max_bytes: int | None = max(1, round(ev_mb * 1024 * 1024)) if ev_mb else None
    events_backup_count = _validate_nonneg_int(args.events_backups, "--events-backups")

    stale_feed_spec = str(args.stale_feed_timeout).strip()
    loaded, timeframe, symbol, symbols = _load_command_target(args, fallback_timeframe="1m")
    try:
        resolve_stale_feed_timeout_secs(
            stale_feed_spec,
            timeframe=timeframe,
            has_continuous_feed=False,
        )
    except ValueError as exc:
        raise CliError(str(exc), exit_code=2) from exc

    if args.env_file is not None and not args.service:
        raise CliError(
            "--env-file can only be used together with --service.",
            hint="Pass --service to install a systemd user unit with EnvironmentFile=.",
            exit_code=2,
        )
    if getattr(args, "webhook", None) is not None and args.service:
        raise CliError(
            "--webhook cannot be combined with --service (webhook URLs may contain secrets).",
            hint=(
                "Run `naughty ops serve --service --env-file ops.env` for fleet alerting, "
                "or pass webhook credentials via --env-file."
            ),
            exit_code=2,
        )

    env_file_path: Path | None = None
    if args.env_file is not None:
        env_candidate = Path(args.env_file).expanduser()
        if not env_candidate.is_file():
            raise CliError(
                f"Environment file not found: {env_candidate}",
                hint="Pass an existing file path to --env-file (e.g. ~/.config/naughty/live.env).",
                exit_code=2,
            )
        env_file_path = env_candidate.resolve()

    try:
        run_name = (
            sanitize_run_name(args.name)
            if args.name is not None
            else default_run_name(loaded.strategy.name, args.mode)
        )
    except ValueError as exc:
        raise CliError(str(exc), exit_code=2) from exc

    cli_redis_host: str | None = None
    if args.redis_host is not None:
        cli_redis_host = str(args.redis_host).strip()
        if not cli_redis_host:
            raise CliError("--redis-host must be a non-empty hostname or IP.", exit_code=2)
    cli_redis_port = _resolve_redis_port(args.redis_port, read_env=False)
    redis_ssl = bool(args.redis_ssl)
    redis_enabled = bool(
        args.redis_cache or cli_redis_host is not None or cli_redis_port is not None or redis_ssl
    )

    default_trader_id = (
        "NAUGHTY-LIVE" if is_live else ("NAUGHTY-SIGNAL" if is_signal_feed else "NAUGHTY-PAPER")
    )
    if args.trader_id is not None:
        eff_trader_id = str(args.trader_id).strip()
        if not eff_trader_id:
            raise CliError("--trader-id must be non-empty.", exit_code=2)
    elif redis_enabled and (args.service or args.name is not None):
        eff_trader_id = f"NAUGHTY-{run_name.upper()}"
    else:
        eff_trader_id = default_trader_id
    if "-" not in eff_trader_id:
        raise CliError(
            f"Invalid --trader-id {eff_trader_id!r}: Nautilus TraderId must contain a hyphen '-'.",
            hint="Use a hyphenated identifier such as `PAPER-001` or `AP-MASTER-BN`.",
            exit_code=2,
        )

    resolved_state_dir: Path | None
    if args.state_dir is not None:
        resolved_state_dir = Path(args.state_dir).expanduser().resolve()
    elif args.service or args.name is not None:
        resolved_state_dir = default_runs_root() / run_name
    else:
        resolved_state_dir = None

    manifest_symbols: tuple[str, ...] = tuple(
        dict.fromkeys([*([] if symbol is None else [symbol]), *(symbols or ())])
    )

    if args.service:
        assert resolved_state_dir is not None
        service_target = _resolve_service_target_spec(args.target)
        signal_service_kwargs: dict[str, Any] = (
            {
                "signal_host": args.host if args.host != "127.0.0.1" else None,
                "signal_port": signal_port if signal_port != 8765 else None,
                "signal_account": args.account,
                "signal_advertise_url": args.advertise_url,
                "signal_exec_style": args.exec_style if args.exec_style != "market" else None,
                "signal_disconnect_flatten_after_ms": (
                    signal_disconnect_ms if signal_disconnect_ms != 30_000 else None
                ),
                "signal_max_notional_usd": signal_max_notional_usd,
                "signal_symbol_map": args.symbol_map,
                "signal_no_announce": bool(args.no_announce),
            }
            if is_signal_feed
            else {}
        )
        default_events_mb = DEFAULT_EVENTS_MAX_BYTES / (1024 * 1024)
        exec_start = build_service_exec_start(
            mode=args.mode,
            target=service_target,
            state_dir=resolved_state_dir,
            name=run_name,
            timeframe=timeframe,
            venue=venue_name,
            symbol=symbol,
            symbols=symbols,
            params=args.param,
            capital=capital if not is_live else None,
            max_seconds=max_seconds,
            hydrate_warmup=bool(args.hydrate_warmup),
            warmup_minutes=warmup_minutes if args.warmup_minutes != 90 else None,
            warmup_bars=warmup_bars,
            trader_id=eff_trader_id if (args.trader_id is not None or redis_enabled) else None,
            redis_cache=redis_enabled,
            redis_host=cli_redis_host,
            redis_port=cli_redis_port,
            redis_ssl=redis_ssl,
            universe_refresh_secs=universe_refresh_secs,
            no_settle_funding=bool(args.no_settle_funding),
            stale_feed_timeout=stale_feed_spec if stale_feed_spec.lower() != "auto" else None,
            equity_snapshot_interval=(
                str(args.equity_snapshot_interval).strip()
                if equity_snapshot_interval_secs != DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
                else None
            ),
            events_max_mb=(ev_mb if ev_mb != default_events_mb else None),
            events_backups=(
                events_backup_count if events_backup_count != DEFAULT_EVENTS_BACKUP_COUNT else None
            ),
            account_address=getattr(args, "account_address", None),
            vault_address=getattr(args, "vault_address", None),
            confirm_live=bool(getattr(args, "confirm_live", False)),
            risk_limits=risk_limits,
            flatten_on_stop=flatten_on_stop,
            on_disconnect=str(getattr(args, "on_disconnect", "restart")),
            allocated_capital=allocated_capital,
            isolate_positions=isolate_positions,
            **signal_service_kwargs,
        )
        install_res = install_and_start_service(
            name=run_name,
            mode=args.mode,
            strategy_name=loaded.strategy.name,
            target=service_target,
            timeframe=timeframe,
            symbols=manifest_symbols,
            state_dir=resolved_state_dir,
            exec_start=exec_start,
            env_file=env_file_path,
            watchdog_sec=watchdog_sec,
            command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER,
        )
        if args.json:
            _print_json(
                {
                    "action": "service_started",
                    "name": install_res.name,
                    "mode": args.mode,
                    "strategy": loaded.strategy.name,
                    "unit_name": install_res.unit_name,
                    "unit_path": str(install_res.unit_path),
                    "state_dir": str(install_res.state_dir),
                    "manifest_path": str(install_res.manifest_path),
                    "env_file": str(install_res.env_file) if install_res.env_file else None,
                }
            )
            return 0
        if not args.quiet:
            print(
                f"{_style('Started service:', f'{_ANSI_BOLD}{_ANSI_GREEN}')} "
                f"{install_res.unit_name}"
            )
            print(f"  name:      {install_res.name}")
            print(f"  unit:      {install_res.unit_path}")
            print(f"  state_dir: {install_res.state_dir}")
            if install_res.env_file is not None:
                print(f"  env_file:  {install_res.env_file}")
            elif is_live:
                note = _style("note:", f"{_ANSI_BOLD}{_ANSI_YELLOW}", stream=sys.stderr)
                print(
                    f"{note} Live credentials (e.g. HL_PRIVATE_KEY / BINANCE_API_SECRET) are never "
                    f"written inline in {install_res.unit_name}. Pass --env-file <path> or import "
                    "them into your systemd user environment.",
                    file=sys.stderr,
                )
            print(f"  report:    naughty report {install_res.name}")
            print(f"  logs:      naughty logs {install_res.name}")
            print(f"  stop:      naughty stop {install_res.name}")
        return 0

    webhook_url = getattr(args, "webhook", None)
    event_sink = WebhookSink(str(webhook_url)) if webhook_url else None

    cache_database_config: RedisCacheConfig | None = None
    if redis_enabled:
        eff_redis_host = cli_redis_host or os.environ.get("REDIS_HOST", "").strip() or "127.0.0.1"
        eff_redis_port = _resolve_redis_port(cli_redis_port, read_env=True)
        eff_redis_username = os.environ.get("REDIS_USERNAME", "").strip() or None
        eff_redis_password = os.environ.get("REDIS_PASSWORD") or None
        cache_database_config = RedisCacheConfig(
            host=eff_redis_host,
            port=eff_redis_port,
            username=eff_redis_username,
            password=eff_redis_password,
            ssl=redis_ssl,
        )

    common_kwargs: dict[str, Any] = {
        "timeframe": timeframe,
        "venue": venue_name,
        "symbol": symbol,
        "symbols": symbols,
        "universe_refresh_secs": universe_refresh_secs,
        "settle_funding": not bool(args.no_settle_funding),
        "state_dir": resolved_state_dir,
        "max_seconds": max_seconds,
        "hydrate_warmup": bool(args.hydrate_warmup),
        "warmup_minutes": warmup_minutes,
        "warmup_bars": warmup_bars,
        "risk_limits": risk_limits,
        "flatten_on_stop": flatten_on_stop,
        "on_disconnect": str(getattr(args, "on_disconnect", "restart")),
        "event_sink": event_sink,
        "allocated_capital": allocated_capital,
        "isolate_positions": isolate_positions,
        "stale_feed_timeout": stale_feed_spec,
        "equity_snapshot_interval_secs": equity_snapshot_interval_secs,
        "events_max_bytes": events_max_bytes,
        "events_backup_count": events_backup_count,
    }
    if cache_database_config is not None:
        common_kwargs["cache_database_config"] = cache_database_config
    if resolved_state_dir is not None:
        common_kwargs["run_name"] = run_name
        common_kwargs["_manifest_target"] = _resolve_service_target_spec(args.target)

    with _graceful_shutdown_guard() as stop_event:
        if is_live:
            live_res = nt.live(
                loaded.strategy,
                **common_kwargs,
                trader_id=eff_trader_id,
                account_address=args.account_address,
                vault_address=args.vault_address,
                confirm_live=True,
                stop_event=stop_event,
            )
        elif is_signal_feed:
            auth_token = os.environ.get("NAUGHTY_SIGNAL_AUTH_TOKEN") or None
            live_res = nt.signal_feed(
                loaded.strategy,
                host=args.host,
                port=signal_port,
                account=args.account,
                auth_token=auth_token,
                symbol_map=signal_symbol_map,
                max_notional_usd=signal_max_notional_usd,
                advertise_url=args.advertise_url,
                exec_style=args.exec_style,
                disconnect_flatten_after_ms=signal_disconnect_ms,
                announce=not bool(args.no_announce or args.json or args.quiet),
                **common_kwargs,
                capital=capital,
                fee_model=loaded.fee_model,
                trader_id=eff_trader_id,
                stop_event=stop_event,
            )
        else:
            live_res = nt.paper(
                loaded.strategy,
                **common_kwargs,
                capital=capital,
                fee_model=loaded.fee_model,
                trader_id=eff_trader_id,
                stop_event=stop_event,
            )

    if args.json:
        _print_json(asdict(live_res))
    elif not args.quiet:
        print(live_res.summary())
        if live_res.state_path is not None:
            print(f"State saved to {live_res.state_path}")
    return 0


def _resolve_run_dir_cli(target: str, *, hint: str) -> Path:
    try:
        return resolve_run_dir(target)
    except FileNotFoundError as exc:
        raise CliError(str(exc), hint=hint, exit_code=2) from exc


def _cmd_stop(args: argparse.Namespace) -> int:
    timeout = _validate_positive_float(args.timeout, "--timeout")
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty run --name/--service` or a valid --state-dir path.",
    )

    res = stop_run(
        state_dir,
        timeout=timeout,
        force=bool(args.force),
        clean=bool(args.clean),
        flatten=bool(args.flatten),
        command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER,
    )
    if args.json:
        _print_json(
            {
                "name": res.name,
                "state_dir": str(res.state_dir),
                "previous_status": res.previous_status.value,
                "status": res.status.value,
                "stopped_via": res.stopped_via,
                "pid": res.pid,
                "unit_name": res.unit_name,
                "cleaned": res.cleaned,
                "removed_unit_path": str(res.removed_unit_path) if res.removed_unit_path else None,
                "flatten_requested": res.flatten_requested,
            }
        )
        return 0
    if args.quiet:
        return 0

    label = (
        _style("Already stopped:", _ANSI_CYAN)
        if res.stopped_via == "already_stopped"
        else _style("Stopped:", f"{_ANSI_BOLD}{_ANSI_GREEN}")
    )
    suffix = " [flatten requested]" if res.flatten_requested else ""
    print(f"{label} {res.name} (via {res.stopped_via}){suffix}")
    if res.removed_unit_path is not None:
        print(f"  removed unit: {res.removed_unit_path}")
    print(f"  state_dir:    {res.state_dir} (preserved for `naughty report`)")
    return 0


def _cmd_halt_or_resume(args: argparse.Namespace, *, action: Literal["halt", "resume"]) -> int:
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty run --name/--service` or a valid --state-dir path.",
    )
    fn = halt_run if action == "halt" else resume_run
    res = fn(state_dir, reason=str(args.reason), command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER)
    if args.json:
        _print_json(
            {
                "name": res.name,
                "state_dir": str(res.state_dir),
                "status": res.status.value,
                "action": res.action,
                "reason": res.reason,
                "request_written": res.request_written,
            }
        )
        return 0 if res.request_written else 1
    if not args.quiet:
        if not res.request_written:
            print(
                f"{_style('Not running:', f'{_ANSI_BOLD}{_ANSI_YELLOW}')} "
                f"{res.name} (status={res.status.value})"
            )
        elif action == "halt":
            print(
                f"{_style('Halt requested:', f'{_ANSI_BOLD}{_ANSI_YELLOW}')} "
                f"{res.name} (reduce-only mode; reason={res.reason})"
            )
        else:
            print(
                f"{_style('Resume requested:', f'{_ANSI_BOLD}{_ANSI_GREEN}')} "
                f"{res.name} (reason={res.reason})"
            )
    return 0 if res.request_written else 1


def _cmd_halt(args: argparse.Namespace) -> int:
    return _cmd_halt_or_resume(args, action="halt")


def _cmd_resume(args: argparse.Namespace) -> int:
    return _cmd_halt_or_resume(args, action="resume")


def _cmd_ops_serve(args: argparse.Namespace) -> int:
    poll_secs = _validate_positive_float(args.poll_interval, "--poll-interval")
    port = _validate_port(args.port)
    cfg = ops_config_from_env(
        runs_dir=args.runs_dir,
        host=str(args.host),
        port=port,
        allow_control=bool(args.allow_control),
        poll_interval_secs=poll_secs,
    )
    server = OpsServer(cfg)
    server.serve_forever()
    return 0


def _cmd_ops_schema(args: argparse.Namespace) -> int:
    prompt = ledger_schema_prompt()
    if args.json:
        _print_json({"prompt": prompt})
        return 0
    print(prompt)
    return 0


def _cmd_ops_sql(args: argparse.Namespace) -> int:
    max_rows = _validate_positive_int(args.max_rows, "--max-rows")
    timeout_ms = _validate_positive_int(args.timeout_ms, "--timeout-ms")
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name or a state_dir containing ledger.db.",
    )
    db_path = state_dir / LEDGER_FILENAME
    if not db_path.is_file():
        raise CliError(
            f"Ledger not found: {db_path}",
            hint="Verify the run has started and created ledger.db.",
            exit_code=1,
        )
    try:
        with LiveLedgerReader(db_path) as rdr:
            res = rdr.query_sql(args.sql, max_rows=max_rows, timeout_ms=timeout_ms)
    except (ValueError, PermissionError, TimeoutError) as exc:
        raise CliError(str(exc), exit_code=2) from exc
    if args.json:
        _print_json(
            {
                "columns": list(res.columns),
                "rows": [list(r) for r in res.rows],
                "row_count": len(res.rows),
                "truncated": res.truncated,
                "elapsed_ms": res.elapsed_ms,
            }
        )
        return 0
    if not res.columns:
        return 0
    print(
        render_table(
            list(res.columns),
            [["" if v is None else str(v) for v in row] for row in res.rows],
        )
    )
    if res.truncated:
        print(f"(truncated at {len(res.rows)} rows; pass --max-rows to adjust)")
    return 0


def _cmd_flatten(args: argparse.Namespace) -> int:
    timeout = _validate_positive_float(args.timeout, "--timeout")
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty run --name/--service` or a valid --state-dir path.",
    )
    res = flatten_run(
        state_dir,
        timeout=timeout,
        force=bool(args.force),
        clean=bool(args.clean),
        reason=str(args.reason),
        command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER,
    )
    if args.json:
        _print_json(
            {
                "name": res.name,
                "state_dir": str(res.state_dir),
                "previous_status": res.previous_status.value,
                "status": res.status.value,
                "stopped_via": res.stopped_via,
                "flattened": res.flattened,
                "reason": res.reason,
                "pid": res.pid,
                "unit_name": res.unit_name,
                "cleaned": res.cleaned,
                "removed_unit_path": str(res.removed_unit_path) if res.removed_unit_path else None,
                "ledger_open_positions": res.ledger_open_positions,
            }
        )
        return 0 if res.flattened else 1
    if not args.quiet:
        if res.ledger_open_positions is None:
            print("Ledger unavailable. Verify broker positions and orders.", file=sys.stderr)
        if res.stopped_via == "not_running":
            label = _style("Not running:", f"{_ANSI_BOLD}{_ANSI_YELLOW}")
            print(
                f"{label} {res.name} "
                f"(status={res.status.value}, ledger_open_positions={res.ledger_open_positions})"
            )
            if res.ledger_open_positions:
                print(
                    "  hint: Run is not active; close remaining exchange positions manually or "
                    "restart with `--flatten-on-stop`.",
                    file=sys.stderr,
                )
        elif res.flattened:
            label = _style("Flattened & stopped:", f"{_ANSI_BOLD}{_ANSI_GREEN}")
            print(f"{label} {res.name} (via {res.stopped_via}, reason={res.reason})")
        else:
            label = _style("Stopped (flatten unconfirmed):", f"{_ANSI_BOLD}{_ANSI_YELLOW}")
            print(
                f"{label} {res.name} "
                f"(via {res.stopped_via}, ledger_open_positions={res.ledger_open_positions})"
            )
        if res.removed_unit_path is not None:
            print(f"  removed unit: {res.removed_unit_path}")
        print(f"  state_dir:    {res.state_dir} (preserved for `naughty report`)")
    return 0 if res.flattened else 1


def _cmd_report(args: argparse.Namespace) -> int:
    limit = _validate_nonneg_int(args.limit, "--limit")
    duration_ns = (
        _parse_cli_duration_ns(args.duration, "--duration") if args.duration is not None else None
    )
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name or a state_dir containing ledger.db.",
    )

    db_path = state_dir / LEDGER_FILENAME
    if not db_path.is_file():
        raise CliError(
            f"No ledger database found at {db_path}.",
            hint="Ensure the run was started with --state-dir, --name, or --service.",
            exit_code=1,
        )

    section: ReportSection = args.section
    data = build_run_report(
        state_dir,
        duration_spec=args.duration,
        duration_ns=duration_ns,
        export_csv_dir=args.export_csv,
        command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER,
    )
    if args.json:
        _print_json(report_to_json_payload(data, section=section, limit=limit))
        return 0
    if args.quiet:
        return 0
    print(format_run_report(data, section=section, limit=limit, stream=sys.stdout))
    return 0


def _parse_status_filter(raw_items: Sequence[str] | None) -> tuple[RunStatus, ...] | None:
    if not raw_items:
        return None
    valid = {s.value: s for s in RunStatus}
    chosen: list[RunStatus] = []
    for entry in raw_items:
        for tok in entry.split(","):
            key = tok.strip().lower()
            if not key:
                continue
            if key == "all":
                return None
            status = valid.get(key)
            if status is None:
                choices = ", ".join(sorted(valid))
                raise CliError(
                    f"Invalid --status value {tok!r} (expected one of: {choices}).",
                    hint=f"Pass one or more of {choices} (e.g. `--status running,stale`).",
                    exit_code=2,
                )
            if status not in chosen:
                chosen.append(status)
    return tuple(chosen) or None


def _parse_event_filter(raw_items: Sequence[str] | None) -> tuple[str, ...] | None:
    if not raw_items:
        return None
    events = tuple(
        dict.fromkeys(ev for entry in raw_items for tok in entry.split(",") if (ev := tok.strip()))
    )
    return events or None


def _parse_logs_since(raw: str | None) -> tuple[int | None, str | None]:
    """Parse ``--since`` -> ``(events_since_ns, journalctl_since_arg)``."""
    if raw is None:
        return None, None
    text = raw.strip()
    if not text:
        raise CliError("--since cannot be empty.", exit_code=2)
    with contextlib.suppress(InvalidExprError):
        dur_ns = parse_wall_duration_ns(text)
        cutoff_ns = max(0, time.time_ns() - dur_ns)
        dt_utc = datetime.fromtimestamp(cutoff_ns / 1_000_000_000.0, tz=UTC)
        return cutoff_ns, dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    with contextlib.suppress(ValueError):
        dt = datetime.fromisoformat(text)
        dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        delta = dt_utc - datetime(1970, 1, 1, tzinfo=UTC)
        cutoff_ns = (
            delta.days * 86_400 + delta.seconds
        ) * 1_000_000_000 + delta.microseconds * 1_000
        return cutoff_ns, dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    return None, text


def _cmd_ps(args: argparse.Namespace) -> int:
    status_filter = _parse_status_filter(args.status)
    runs_dir: Path | None = None
    if args.runs_dir is not None:
        candidate = Path(args.runs_dir).expanduser()
        if candidate.exists() and not candidate.is_dir():
            raise CliError(
                f"--runs-dir path exists and is not a directory: {candidate}",
                exit_code=2,
            )
        runs_dir = candidate

    runs_root, entries = build_fleet_snapshot(
        runs_root=runs_dir,
        command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER,
        statuses=status_filter,
    )
    if args.json:
        _print_json(fleet_to_json_payload(runs_root, entries))
        return 0
    if args.quiet:
        return 0
    print(
        format_fleet_table(
            runs_root,
            entries,
            stream=sys.stdout,
            status_filter=status_filter,
        )
    )
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    lines = _validate_nonneg_int(args.lines, "--lines")
    event_filter = _parse_event_filter(args.event)
    since_ns, journal_since = _parse_logs_since(args.since)
    source_arg: LogSource = args.source

    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty ps` or a valid --state-dir path.",
    )
    inspection = inspect_run_status(state_dir, command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER)
    resolved_source, events_path, unit_name = resolve_log_source(inspection, source=source_arg)

    if resolved_source == "journal":
        if event_filter:
            raise CliError(
                "--event filtering is only supported for `events.jsonl` logs.",
                hint="Pass `--source events` to filter structured JSONL events.",
                exit_code=2,
            )
        if args.raw:
            raise CliError(
                "--raw is only supported for `events.jsonl` logs.",
                hint="Pass `--source events --raw` or omit `--raw` for `journalctl --user` output.",
                exit_code=2,
            )
        eff_unit = unit_name or unit_name_for_run(inspection.name)
        if args.follow:

            def _emit_journal(line: str) -> None:
                if not args.quiet:
                    print(line, flush=True)

            stream_journal_logs(
                eff_unit,
                lines=lines,
                follow=True,
                since=journal_since,
                output_json=bool(args.json),
                on_line=_emit_journal,
                command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER,
            )
            return 0

        res = stream_journal_logs(
            eff_unit,
            lines=lines,
            follow=False,
            since=journal_since,
            output_json=bool(args.json),
            command_runner=_cli_pkg._SERVICE_COMMAND_RUNNER,
        )
        if args.json:
            entries: list[dict[str, Any]] = []
            for ln in res.stdout.splitlines():
                stripped = ln.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    entries.append({"raw": ln})
                else:
                    entries.append(
                        dict(parsed) if isinstance(parsed, Mapping) else {"value": parsed}
                    )
            _print_json(
                {
                    "name": inspection.name,
                    "status": inspection.status.value,
                    "state_dir": str(inspection.state_dir),
                    "source": "journal",
                    "unit_name": eff_unit,
                    "entries": entries,
                }
            )
            return 0
        if args.quiet:
            return 0
        if res.stdout:
            sys.stdout.write(res.stdout if res.stdout.endswith("\n") else f"{res.stdout}\n")
        else:
            print(_style(f"(no journal entries for {eff_unit})", _ANSI_DIM))
        return 0

    if args.since is not None and since_ns is None:
        raise CliError(
            f"Invalid --since value {args.since!r} for `events.jsonl` logs.",
            hint="Use a wall-clock duration like '30m', '24h', '7d' or an ISO-8601 timestamp.",
            exit_code=2,
        )
    if events_path is None or not events_path.is_file():
        raise CliError(
            f"Events log file not found: {events_path}",
            hint=(
                "Pass `--source journal` to inspect `journalctl --user` logs for a "
                "service-backed run."
            ),
            exit_code=1,
        )

    color = _use_color(sys.stdout)
    if args.follow:

        def _emit_event(raw: str, parsed: dict[str, Any] | None) -> None:
            if args.quiet:
                return
            if args.json:
                payload = parsed if parsed is not None else {"raw": raw}
                print(json.dumps(_sanitize_json_value(payload), allow_nan=False), flush=True)
            elif args.raw:
                print(raw, flush=True)
            else:
                print(format_event_line(raw, parsed, color=color), flush=True)

        follow_events_log(
            events_path,
            on_record=_emit_event,
            lines=lines,
            events=event_filter,
            since_ns=since_ns,
            stop_event=_cli_pkg._LOGS_FOLLOW_STOP_EVENT,
        )
        return 0

    records, total_matched = read_events_log(
        events_path,
        lines=lines,
        events=event_filter,
        since_ns=since_ns,
    )
    if args.json:
        _print_json(
            {
                "name": inspection.name,
                "status": inspection.status.value,
                "state_dir": str(inspection.state_dir),
                "source": "events",
                "path": str(events_path),
                "total_matched": total_matched,
                "events": [
                    parsed if parsed is not None else {"raw": raw} for raw, parsed in records
                ],
            }
        )
        return 0
    if args.quiet:
        return 0
    if not records:
        print(_style(f"(no matching events in {events_path})", _ANSI_DIM))
        return 0
    for raw, parsed in records:
        print(raw if args.raw else format_event_line(raw, parsed, color=color))
    return 0
