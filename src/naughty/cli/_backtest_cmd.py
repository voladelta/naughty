"""``naughty backtest``, ``naughty sweep``, and ``naughty validate`` commands."""

import sys
lazy import argparse
lazy import math
lazy from collections.abc import Callable, Sequence
lazy from pathlib import Path
lazy from typing import Any, Final

lazy import naughty as nt
lazy from naughty.cli._common import (
    _ANSI_BOLD,
    _CONVENTIONAL_STRATEGY_NAMES,
    CliError,
    LoadedTarget,
    _compile_where_predicate,
    _parse_cli_duration_ns,
    _parse_multipliers_arg,
    _print_json,
    _split_target_spec,
    _StrategyTemplate,
    _style,
    _use_color,
    _validate_even_int,
    _validate_finite_float,
    _validate_nonneg_int,
    _validate_open_unit_float,
    _validate_positive_float,
    _validate_positive_int,
)
lazy from naughty.cli._loader import (
    _discover_fee_model,
    _discover_strategy_in_module,
    _discover_template_in_module,
    _extract_module_defaults,
    _import_target_module,
    _instantiate_strategy_obj,
    _load_command_target,
    _load_template_target,
    _LoadedTemplate,
    _parse_params,
    _resolve_cli_data,
    _resolve_target_scope,
    _sample_template_strategy,
)
lazy from naughty.expr import InvalidExprError
lazy from naughty.live.report import CellAlign, render_table, supports_unicode
lazy from naughty.runner.results import ReturnLedger
lazy from naughty.strategy import Strategy, StrategyTemplate
lazy from naughty.validation.stats import _MINIMIZED_METRICS


def _validate_backtest_window(args: argparse.Namespace) -> float:
    capital = _validate_positive_float(args.capital, "--capital")
    if args.duration is not None:
        if args.start is not None and args.end is not None:
            raise CliError(
                "Cannot combine --start, --end, and --duration; pass at most two.",
                hint=(
                    "Use --start + --end, --start + --duration, --end + --duration, "
                    "or --duration alone."
                ),
                exit_code=2,
            )
        _parse_cli_duration_ns(args.duration, "--duration")
    return capital


def _render_tearsheet_args(res: Any, args: argparse.Namespace) -> tuple[Path | None, str | None]:
    if not args.tearsheet:
        return None, None
    if args.tearsheet == "-":
        return (
            None,
            res.tearsheet(None, format=args.tearsheet_format, theme=args.theme),
        )
    return (
        res.tearsheet(args.tearsheet, format=args.tearsheet_format, theme=args.theme),
        None,
    )


def _cmd_backtest(args: argparse.Namespace) -> int:
    capital = _validate_backtest_window(args)
    n_trials = _validate_positive_int(args.n_trials, "--n-trials") if args.validate else 1
    loaded, timeframe, symbol, symbols = _load_command_target(args, fallback_timeframe="1h")
    res = nt.run(
        loaded.strategy,
        data=_resolve_cli_data(args.data, loaded),
        timeframe=timeframe,
        symbol=symbol,
        symbols=symbols,
        start=args.start,
        end=args.end,
        duration=args.duration,
        capital=capital,
        venue=args.venue,
        fee_model=loaded.fee_model,
    )
    tearsheet_path, tearsheet_stdout = _render_tearsheet_args(res, args)
    val_report = res.validate(n_trials=n_trials, seed=args.seed) if args.validate else None

    if args.json:
        payload: dict[str, Any] = {
            "strategy": res.strategy_name,
            "timeframe": res.timeframe,
            "initial_capital": res.initial_capital,
            "final_equity": res.final_equity,
            "metrics": dict(res.metrics),
            "diagnostics": res.diagnose(),
            "tearsheet": str(tearsheet_path) if tearsheet_path is not None else None,
        }
        if val_report is not None:
            payload["validation"] = val_report.to_dict()
        _print_json(payload)
    elif not args.quiet:
        if tearsheet_stdout is not None:
            print(tearsheet_stdout)
        elif args.chart:
            print(res.tearsheet(None, format="terminal"))
        else:
            print(res.summary())
        if args.diagnose:
            print(_style("\nDiagnostics:", _ANSI_BOLD))
            for key, value in res.diagnose().items():
                print(f"  {key}: {value}")
        if val_report is not None:
            print(f"\n{val_report.summary()}")
        if tearsheet_path is not None:
            print(f"Tearsheet written to {tearsheet_path}")
    return 0


_SWEEP_DISPLAY_METRICS: Final[tuple[tuple[str, str, Callable[[Any], str]], ...]] = (
    ("total_return", "return", lambda v: f"{float(v) * 100.0:+.2f}%"),
    ("sharpe", "sharpe", lambda v: f"{float(v):+.3f}"),
    ("max_drawdown", "max_dd", lambda v: f"{float(v) * 100.0:.2f}%"),
    ("win_rate", "win_rate", lambda v: f"{float(v) * 100.0:.1f}%"),
    ("trade_count", "trades", lambda v: f"{int(v)}"),
    ("final_equity", "final_eq", lambda v: f"{float(v):,.2f}"),
)


def _format_sweep_cell(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:g}" if math.isfinite(val) else "nan"
    return str(val)


def _format_sweep_table(df: Any, *, param_cols: Sequence[str], sort_by: str, top: int) -> str:
    shown = df if top == 0 else df.head(top)
    metric_specs = list(_SWEEP_DISPLAY_METRICS)
    displayed_keys = {k for k, _, _ in metric_specs}
    if sort_by not in displayed_keys and sort_by not in param_cols and sort_by in df.columns:
        metric_specs.insert(0, (sort_by, sort_by, _format_sweep_cell))

    headers = ["#", *param_cols, *(label for _, label, _ in metric_specs)]
    alignments: list[CellAlign] = ["right", *("right",) * (len(param_cols) + len(metric_specs))]
    rows: list[list[str]] = []
    for rank, row in enumerate(shown.iter_rows(named=True), start=1):
        cells = [str(rank), *(_format_sweep_cell(row.get(col)) for col in param_cols)]
        for col_key, _, fmt in metric_specs:
            val = row.get(col_key)
            cells.append("n/a" if val is None else fmt(val))
        rows.append(cells)

    return render_table(
        headers,
        rows,
        alignments=alignments,
        unicode=supports_unicode(sys.stdout),
        color=_use_color(sys.stdout),
    )


def _resolve_tabular_path(
    raw: str | None,
    flag: str,
    *,
    must_exist: bool = False,
) -> Path | None:
    if raw is None:
        return None
    path = Path(raw).expanduser()
    if path.suffix.lower() not in {".csv", ".parquet"}:
        raise CliError(
            f"Unsupported {flag} format {path.suffix!r} for {path}.",
            hint="Use a `.csv` or `.parquet` file path.",
            exit_code=2,
        )
    if must_exist and not path.is_file():
        raise CliError(
            f"Included return ledger file not found: {path}.",
            hint=f"Verify the path passed to `{flag}`.",
            exit_code=2,
        )
    return path


def _cmd_sweep(args: argparse.Namespace) -> int:
    capital = _validate_backtest_window(args)
    max_workers = (
        _validate_positive_int(args.max_workers, "--max-workers")
        if args.max_workers is not None
        else None
    )
    top = _validate_nonneg_int(args.top, "--top")
    where_fn = _compile_where_predicate(args.where) if args.where is not None else None
    pbo_partitions = (
        _validate_even_int(args.pbo_partitions, "--pbo-partitions", minimum=4)
        if args.validate
        else 16
    )
    rademacher_draws = (
        _validate_positive_int(args.rademacher_draws, "--rademacher-draws")
        if args.validate
        else 10_000
    )
    confidence = (
        _validate_open_unit_float(args.confidence, "--confidence") if args.validate else 0.95
    )

    export_path = _resolve_tabular_path(args.export, "--export")
    export_returns_path = _resolve_tabular_path(args.export_returns, "--export-returns")
    prior_ledger: ReturnLedger | None = None
    if args.include_ledger:
        inc_paths = [
            p
            for raw_inc in args.include_ledger
            if (p := _resolve_tabular_path(raw_inc, "--include-ledger", must_exist=True))
            is not None
        ]
        try:
            prior_ledger = ReturnLedger.load(*inc_paths)
        except (InvalidExprError, OSError) as exc:
            raise CliError(
                f"Failed to load --include-ledger archive: {exc}",
                hint="Pass return ledgers exported via `--export-returns` or `ReturnLedger.save`.",
                exit_code=2,
            ) from exc

    loaded = _load_template_target(args.target)
    timeframe, symbol, symbols = _resolve_target_scope(args, loaded, fallback_timeframe="1h")
    grid = nt.sweep(
        loaded.template,
        data=_resolve_cli_data(args.data, loaded),
        timeframe=timeframe,
        where=where_fn,
        max_workers=max_workers,
        symbol=symbol,
        symbols=symbols,
        start=args.start,
        end=args.end,
        duration=args.duration,
        capital=capital,
        venue=args.venue,
        fee_model=loaded.fee_model,
    )

    sort_by: str = args.sort_by
    should_max = False if args.ascending else (sort_by not in _MINIMIZED_METRICS)
    df = grid.to_polars(sort_by=sort_by, descending=should_max)
    param_cols = list(grid.results[0].params) if grid.results else []
    best_res = grid.best(sort_by, maximize=should_max) if grid.results else None

    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        if export_path.suffix.lower() == ".csv":
            df.write_csv(export_path)
        else:
            df.write_parquet(export_path)

    active_ledger: ReturnLedger | None = None
    if prior_ledger is not None or export_returns_path is not None:
        cur_ledger = grid.to_ledger()
        active_ledger = (prior_ledger + cur_ledger) if prior_ledger is not None else cur_ledger
        if export_returns_path is not None:
            active_ledger.save(export_returns_path)

    tearsheet_path: Path | None = None
    tearsheet_stdout: str | None = None
    if best_res is not None:
        tearsheet_path, tearsheet_stdout = _render_tearsheet_args(best_res, args)

    val_dsr: Any = None
    val_rad: Any = None
    val_pbo: Any = None
    val_plateau: Any = None
    if args.validate and grid.results:
        val_plateau = grid.plateau(sort_by, maximize=should_max)
        target: ReturnLedger | nt.SweepResult = (
            active_ledger if (prior_ledger is not None and active_ledger is not None) else grid
        )
        if isinstance(target, ReturnLedger):
            led_metric = (
                "total_return"
                if sort_by in {"total_return", "cagr", "final_equity", "net_pnl"}
                else "sharpe"
            )
            val_dsr = target.dsr(metric=led_metric, confidence=confidence)
        else:
            val_dsr = target.dsr(sort_by, maximize=should_max, confidence=confidence)
        val_rad = target.rademacher(
            metric=args.rademacher_metric,
            n_draws=rademacher_draws,
            seed=args.seed,
        )
        if len(target) >= 2:
            val_pbo = target.pbo(
                n_partitions=pbo_partitions,
                metric=args.pbo_metric,
                seed=args.seed,
            )

    if args.json:
        payload: dict[str, Any] = {
            "template": grid.template_name,
            "timeframe": timeframe,
            "count": len(grid),
            "sort_by": sort_by,
            "descending": should_max,
            "best": (
                {
                    "params": dict(best_res.params),
                    "final_equity": best_res.final_equity,
                    "metrics": dict(best_res.metrics),
                }
                if best_res is not None
                else None
            ),
            "results": df.to_dicts(),
            "export": str(export_path) if export_path is not None else None,
            "export_returns": (
                str(export_returns_path) if export_returns_path is not None else None
            ),
            "tearsheet": str(tearsheet_path) if tearsheet_path is not None else None,
        }
        if prior_ledger is not None and active_ledger is not None:
            payload["ledger_count"] = len(active_ledger)
        if args.validate:
            payload["validation"] = (
                {
                    "dsr": val_dsr.to_dict(),
                    "rademacher": val_rad.to_dict(),
                    "pbo": val_pbo.to_dict() if val_pbo is not None else None,
                    "plateau": val_plateau.to_dict(),
                }
                if grid.results
                else None
            )
        _print_json(payload)
    elif not args.quiet:
        if not grid.results:
            print(f"Sweep {grid.template_name!r} produced 0 results.")
        else:
            shown_count = len(grid) if top == 0 else min(top, len(grid))
            title = _style(
                f"Sweep: {grid.template_name} ({len(grid)} combinations, showing top "
                f"{shown_count} by {sort_by})",
                _ANSI_BOLD,
            )
            print(title)
            print(_format_sweep_table(df, param_cols=param_cols, sort_by=sort_by, top=top))
            if best_res is not None:
                print(f"Best params: {best_res.params}")
        if val_dsr is not None:
            print(f"\n{val_dsr.summary()}")
        if val_rad is not None:
            print(f"\n{val_rad.summary()}")
        if val_pbo is not None:
            print(f"\n{val_pbo.summary()}")
        elif args.validate and grid.results:
            print("\nCSCV/PBO skipped: requires at least 2 sweep variants.")
        if val_plateau is not None:
            print(f"\n{val_plateau.summary()}")
        if tearsheet_stdout is not None:
            print(f"\n{tearsheet_stdout}")
        if export_path is not None:
            print(f"Sweep results written to {export_path}")
        if export_returns_path is not None:
            print(f"Candidate returns ledger written to {export_returns_path}")
        if tearsheet_path is not None:
            print(f"Best tearsheet written to {tearsheet_path}")
    return 0


def _load_validation_target(
    args: argparse.Namespace,
) -> tuple[
    LoadedTarget | _LoadedTemplate,
    Strategy | _StrategyTemplate,
    Callable[[], Strategy],
]:
    params = _parse_params(args.param)
    if params and args.template:
        raise CliError(
            "Cannot combine --param with --template.",
            hint=(
                "Use --param to evaluate a single concrete strategy, "
                "or --template for grid optimization."
            ),
            exit_code=2,
        )
    if params and args.where is not None:
        raise CliError(
            "Cannot combine --param with --where.",
            hint="--where filters `@nt.strategy` template grids; omit --param when using --where.",
            exit_code=2,
        )

    path_or_mod, attr_name = _split_target_spec(args.target)
    module = _import_target_module(path_or_mod)
    default_tf, default_sym, default_syms, default_data, load_data_fn = _extract_module_defaults(
        module
    )

    explicit_template = (
        not params
        and attr_name is not None
        and isinstance(getattr(module, attr_name, None), StrategyTemplate)
    )
    prefer_template = bool(args.template or explicit_template or args.where is not None)
    if prefer_template:
        resolved_attr, tmpl = _discover_template_in_module(module, attr_name)
        sample_strat = _sample_template_strategy(tmpl)
        fee_model = (
            _discover_fee_model(module, sample_strat, {}) if sample_strat is not None else None
        )
        loaded_tmpl = _LoadedTemplate(
            template=tmpl,
            module_name=module.__name__,
            attr_name=resolved_attr,
            default_timeframe=default_tf,
            default_symbol=default_sym,
            default_symbols=default_syms,
            default_data=default_data,
            load_data_fn=load_data_fn,
            fee_model=fee_model,
            has_adapters=bool(sample_strat.adapters) if sample_strat is not None else False,
        )
        return (
            loaded_tmpl,
            tmpl,
            lambda: _instantiate_strategy_obj(tmpl, resolved_attr, {}),
        )

    # Without --param or --template, if the module exposes only a StrategyTemplate (and no
    # concrete Strategy), keep the template for Layer-2 grid optimization while instantiating
    # defaults lazily for Layer-1 / --stress.
    if not params and attr_name is None:
        pub = {k: v for k, v in vars(module).items() if not k.startswith("_")}
        has_concrete = any(
            isinstance(getattr(module, name, None), Strategy)
            for name in _CONVENTIONAL_STRATEGY_NAMES
        ) or any(isinstance(v, Strategy) for v in pub.values())
        templates = [(k, v) for k, v in pub.items() if isinstance(v, StrategyTemplate)]
        if not has_concrete and len(templates) == 1:
            resolved_attr, tmpl = templates[0]
            sample_strat = _sample_template_strategy(tmpl)
            fee_model = (
                _discover_fee_model(module, sample_strat, {}) if sample_strat is not None else None
            )
            loaded_tmpl = _LoadedTemplate(
                template=tmpl,
                module_name=module.__name__,
                attr_name=resolved_attr,
                default_timeframe=default_tf,
                default_symbol=default_sym,
                default_symbols=default_syms,
                default_data=default_data,
                load_data_fn=load_data_fn,
                fee_model=fee_model,
                has_adapters=bool(sample_strat.adapters) if sample_strat is not None else False,
            )
            return (
                loaded_tmpl,
                tmpl,
                lambda: _instantiate_strategy_obj(tmpl, resolved_attr, {}),
            )

    resolved_attr, strat = _discover_strategy_in_module(module, attr_name, params)
    loaded_strat = LoadedTarget(
        strategy=strat,
        module_name=module.__name__,
        attr_name=resolved_attr,
        default_timeframe=default_tf,
        default_symbol=default_sym,
        default_symbols=default_syms,
        default_data=default_data,
        load_data_fn=load_data_fn,
        fee_model=_discover_fee_model(module, strat, params),
    )
    return loaded_strat, strat, lambda: strat


def _cmd_validate(args: argparse.Namespace) -> int:
    capital = _validate_backtest_window(args)
    run_mcpt = bool(args.mcpt or args.all)
    run_wfa = bool(args.walk_forward or args.all)
    run_stress = bool(args.stress or args.all)
    run_report = bool(args.report or args.all or not (run_mcpt or run_wfa or run_stress))

    max_workers = (
        _validate_positive_int(args.max_workers, "--max-workers")
        if args.max_workers is not None
        else None
    )
    where_fn = _compile_where_predicate(args.where) if args.where is not None else None
    confidence = _validate_open_unit_float(args.confidence, "--confidence")
    n_trials = _validate_positive_int(args.n_trials, "--n-trials")
    n_boot = _validate_positive_int(args.n_boot, "--n-boot")
    n_sims = _validate_positive_int(args.n_sims, "--n-sims")
    n_blocks = _validate_positive_int(args.n_blocks, "--n-blocks")
    benchmark_sharpe = _validate_finite_float(args.benchmark_sharpe, "--benchmark-sharpe")
    n_perms = _validate_positive_int(args.n_perms, "--n-perms")
    start_index = _validate_nonneg_int(args.start_index, "--start-index")
    if args.oos_start is not None and start_index > 0:
        raise CliError(
            "Cannot combine --oos-start with --start-index > 0.",
            hint="Use --oos-start for out-of-sample MCPT or --start-index for leading warmup bars.",
            exit_code=2,
        )
    n_splits = _validate_positive_int(args.n_splits, "--n-splits")
    train_ratio = _validate_open_unit_float(args.train_ratio, "--train-ratio")
    embargo_bars = _validate_nonneg_int(args.embargo_bars, "--embargo-bars")
    warmup_bars = _validate_nonneg_int(args.warmup_bars, "--warmup-bars")
    multipliers = _parse_multipliers_arg(args.multipliers)

    loaded, eval_target, get_concrete = _load_validation_target(args)
    timeframe, symbol, symbols = _resolve_target_scope(args, loaded, fallback_timeframe="1h")
    data = _resolve_cli_data(args.data, loaded)

    common_kw: dict[str, Any] = {
        "data": data,
        "timeframe": timeframe,
        "symbol": symbol,
        "symbols": symbols,
        "start": args.start,
        "end": args.end,
        "duration": args.duration,
        "capital": capital,
        "venue": args.venue,
    }

    concrete_strat: Strategy | None = None
    if run_report or run_stress:
        concrete_strat = get_concrete()

    checks: list[str] = []
    sections: list[str] = []
    payload: dict[str, Any] = {
        "strategy": eval_target.name,
        "timeframe": timeframe,
        "checks": checks,
    }

    if run_report:
        assert concrete_strat is not None
        bt_res = nt.run(concrete_strat, **common_kw, fee_model=loaded.fee_model)
        report = bt_res.validate(
            n_trials=n_trials,
            n_boot=n_boot,
            n_sims=n_sims,
            n_blocks=n_blocks,
            confidence=confidence,
            benchmark_sharpe=benchmark_sharpe,
            seed=args.seed,
        )
        checks.append("report")
        payload["report"] = report.to_dict()
        sections.append(report.summary())

    if run_mcpt:
        mcpt_res = nt.mcpt(
            eval_target,
            **common_kw,
            n_perms=n_perms,
            metric=args.metric,
            seed=args.seed,
            where=where_fn,
            start_index=start_index,
            oos_start=args.oos_start,
            permute_volume=not bool(args.no_permute_volume),
            permute_aux=bool(args.permute_aux),
            max_workers=max_workers,
            fee_model=loaded.fee_model,
        )
        checks.append("mcpt")
        payload["mcpt"] = mcpt_res.to_dict()
        sections.append(mcpt_res.summary())

    if run_wfa:
        wf_res = nt.walk_forward(
            eval_target,
            **common_kw,
            n_splits=n_splits,
            train_ratio=train_ratio,
            anchored=bool(args.anchored),
            embargo_bars=embargo_bars,
            warmup_bars=warmup_bars,
            metric=args.metric,
            where=where_fn,
            max_workers=max_workers,
            fee_model=loaded.fee_model,
        )
        checks.append("walk_forward")
        payload["walk_forward"] = wf_res.to_dict()
        sections.append(wf_res.summary())

    if run_stress:
        assert concrete_strat is not None
        stress_res = nt.stress_test(
            concrete_strat,
            **common_kw,
            multipliers=multipliers,
            metric=args.metric,
        )
        checks.append("stress")
        payload["stress"] = stress_res.to_dict()
        sections.append(stress_res.summary())

    if args.json:
        _print_json(payload)
    elif not args.quiet:
        print("\n\n".join(sections))
    return 0
