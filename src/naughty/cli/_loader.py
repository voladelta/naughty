"""Strategy/template target discovery, parameter parsing, and CLI data resolution."""

import contextlib
import sys
from dataclasses import dataclass
lazy import argparse
lazy import hashlib
lazy import importlib
lazy import importlib.util
lazy import inspect
lazy import json
lazy import math
lazy from collections.abc import Callable, Generator, Mapping, Sequence
lazy from pathlib import Path
lazy from types import ModuleType
lazy from typing import Any

lazy from nautilus_trader.execution import FeeModel

lazy from naughty.cli._common import (
    _CONVENTIONAL_STRATEGY_NAMES,
    _LITERAL_PARAMS,
    CliError,
    LoadedTarget,
    _FeeModel,
    _is_file_target,
    _split_target_spec,
    _StrategyTemplate,
)
lazy from naughty.runner.data import _DATA_FILE_SUFFIXES
lazy from naughty.strategy import Strategy, StrategyTemplate


def _parse_param_value(raw: str) -> Any:
    if (lowered := raw.lower()) in _LITERAL_PARAMS:
        return _LITERAL_PARAMS[lowered]
    with contextlib.suppress(ValueError):
        return int(raw)
    with contextlib.suppress(ValueError):
        if math.isfinite(val := float(raw)):
            return val
    if raw.startswith(("[", "{", '"')):
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(raw)
    return raw


def _parse_params(raw_params: Sequence[str] | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in raw_params or ():
        if "=" not in item:
            raise CliError(
                f"Invalid --param value {item!r}.",
                hint="Pass parameters as KEY=VALUE (e.g. `--param fast=12 --param slow=26`).",
                exit_code=2,
            )
        key, val = item.split("=", 1)
        key = key.strip()
        if not key.isidentifier():
            raise CliError(
                f"Invalid parameter name {key!r} in --param {item!r}.",
                hint="Parameter names must be valid Python identifiers.",
                exit_code=2,
            )
        parsed[key] = _parse_param_value(val.strip())
    return parsed


def _parse_symbol_map(raw_items: Sequence[str] | None) -> dict[str, str] | None:
    if not raw_items:
        return None
    mapping: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise CliError(
                f"Invalid --symbol-map value {item!r}.",
                hint="Pass symbol mappings as SRC=DST (e.g. `--symbol-map BTC=BTCUSDT`).",
                exit_code=2,
            )
        src, dst = (part.strip() for part in item.split("=", 1))
        if not src or not dst:
            raise CliError(
                f"Invalid --symbol-map value {item!r}; "
                "both source and wire symbol must be non-empty.",
                exit_code=2,
            )
        mapping[src] = dst
    return mapping


def _parse_symbols_arg(raw_symbols: Sequence[str] | None) -> tuple[str, ...] | None:
    if not raw_symbols:
        return None
    syms = tuple(
        dict.fromkeys(
            sym for entry in raw_symbols for token in entry.split(",") if (sym := token.strip())
        )
    )
    return syms or None


@contextlib.contextmanager
def _temporary_sys_path(*entries: str) -> Generator[None]:
    """Prepend missing paths to ``sys.path`` for the duration of a module import."""
    added: list[str] = []
    for entry in entries:
        if entry not in sys.path:
            sys.path.insert(0, entry)
            added.append(entry)
    try:
        yield
    finally:
        for entry in added:
            with contextlib.suppress(ValueError):
                sys.path.remove(entry)


def _import_target_module(path_or_module: str) -> ModuleType:
    candidate, is_path = _is_file_target(path_or_module)
    if candidate.is_dir() and (is_path or not (candidate / "__init__.py").is_file()):
        raise CliError(
            f"Strategy target is a directory, not a Python file: {candidate}",
            hint="Point to a strategy file (e.g. `strategies/ema_cross.py`).",
            exit_code=2,
        )
    if not is_path:
        with _temporary_sys_path(str(Path.cwd())):
            try:
                return importlib.import_module(path_or_module)
            except Exception as exc:
                raise CliError(
                    f"Failed to import module {path_or_module!r}: {exc}",
                    hint=(
                        "Pass a .py file path (e.g. `strategies/ema_cross.py`) "
                        "or an importable module."
                    ),
                ) from exc

    if not candidate.is_file():
        raise CliError(
            f"Strategy file not found: {candidate}",
            hint="Check the file path or run `naughty init` to create a starter strategy.",
            exit_code=2,
        )
    resolved = candidate.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    module_name = f"_naughty_cli_target_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise CliError(f"Unable to load Python module from {resolved}", exit_code=2)

    with _temporary_sys_path(str(Path.cwd()), str(resolved.parent)):
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            raise CliError(
                f"Failed to import {resolved}: {exc}",
                hint="Run with --debug to inspect the full traceback.",
            ) from exc
        return module


def _instantiate_strategy_obj(obj: Any, attr_name: str, params: Mapping[str, Any]) -> Strategy:
    if isinstance(obj, Strategy):
        if params:
            raise CliError(
                f"Target {attr_name!r} is already a concrete Strategy and cannot accept --param.",
                hint=(
                    "Point to a @nt.strategy template or factory function "
                    "(e.g. `file.py:ema_cross`)."
                ),
                exit_code=2,
            )
        return obj
    if isinstance(obj, StrategyTemplate) or callable(obj):
        try:
            built = obj(**params)
        except TypeError as exc:
            raise CliError(
                f"Invalid parameters for {attr_name!r}: {exc}",
                hint="Check the function signature of your @nt.strategy template.",
                exit_code=2,
            ) from exc
        if not isinstance(built, Strategy):
            raise CliError(
                f"Target {attr_name!r} returned {type(built).__name__!r}; "
                "expected naughty.Strategy."
            )
        return built
    raise CliError(
        f"Target attribute {attr_name!r} has unsupported type {type(obj).__name__!r}.",
        hint=(
            "Expose an `nt.Strategy`, `@nt.strategy` template, or callable returning `nt.Strategy`."
        ),
    )


def _discover_module_templates(
    module: ModuleType,
) -> tuple[dict[str, Any], list[tuple[str, _StrategyTemplate]]]:
    pub = {k: v for k, v in vars(module).items() if not k.startswith("_")}
    templates = [(k, v) for k, v in pub.items() if isinstance(v, StrategyTemplate)]
    return pub, templates


def _discover_strategy_in_module(
    module: ModuleType,
    attr_name: str | None,
    params: Mapping[str, Any],
) -> tuple[str, Strategy]:
    if attr_name is not None:
        if not hasattr(module, attr_name):
            raise CliError(
                f"Attribute {attr_name!r} not found in module {module.__name__!r}.",
                hint="Check the attribute name after `:` in your target path.",
                exit_code=2,
            )
        return attr_name, _instantiate_strategy_obj(getattr(module, attr_name), attr_name, params)

    pub, templates = _discover_module_templates(module)

    if params:
        if len(templates) == 1:
            name, obj = templates[0]
            return name, _instantiate_strategy_obj(obj, name, params)
        if callable(factory := getattr(module, "build_strategy", None)):
            return "build_strategy", _instantiate_strategy_obj(factory, "build_strategy", params)
        if len(templates) > 1:
            names = ", ".join(n for n, _ in templates)
            raise CliError(
                f"Multiple @nt.strategy templates found ({names}).",
                hint="Specify one explicitly as `path.py:<name>` when passing --param.",
                exit_code=2,
            )

    for name in _CONVENTIONAL_STRATEGY_NAMES:
        if hasattr(module, name):
            return name, _instantiate_strategy_obj(getattr(module, name), name, params)

    strategies = [(k, v) for k, v in pub.items() if isinstance(v, Strategy)]
    for matches, label in ((strategies, "Strategy"), (templates, "StrategyTemplate")):
        if len(matches) == 1:
            name, obj = matches[0]
            return name, _instantiate_strategy_obj(obj, name, params)
        if len(matches) > 1:
            names = ", ".join(n for n, _ in matches)
            raise CliError(
                f"Multiple {label} objects found ({names}).",
                hint="Specify one explicitly as `path.py:<name>`.",
                exit_code=2,
            )

    raise CliError(
        "No naughty Strategy or @nt.strategy template found in target module.",
        hint="Expose `strategy = nt.Strategy(...)` or specify `path.py:<attr>`.",
        exit_code=2,
    )


def _str_attr(module: ModuleType, name: str) -> str | None:
    val = getattr(module, name, None)
    return val if isinstance(val, str) and val.strip() else None


def _invoke_build_fee_model(
    factory: Callable[..., Any],
    *,
    strategy: Strategy,
    params: Mapping[str, Any],
) -> Any:
    try:
        sig = inspect.signature(factory)
    except TypeError, ValueError:
        return factory()

    kw_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    has_var_kw = False
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif name == "strategy" and param.kind is inspect.Parameter.POSITIONAL_ONLY:
            pos_args.append(strategy)
        elif param.kind in kw_kinds:
            if name == "strategy":
                kw_args["strategy"] = strategy
            elif name in params:
                kw_args[name] = params[name]
    if has_var_kw:
        kw_args = {**params, **kw_args}
    return factory(*pos_args, **kw_args)


def _discover_fee_model(
    module: ModuleType,
    strategy: Strategy,
    params: Mapping[str, Any],
) -> FeeModel | None:
    raw_factory = getattr(module, "build_fee_model", None)
    raw_model = getattr(module, "FEE_MODEL", None)
    if raw_factory is None and raw_model is None:
        return None

    if raw_factory is not None:
        if not callable(raw_factory):
            raise CliError(
                f"Module attribute 'build_fee_model' must be callable, "
                f"got {type(raw_factory).__name__!r}.",
                hint="Define `def build_fee_model(strategy, **params) -> FeeModel | None`.",
                exit_code=2,
            )
        try:
            built = _invoke_build_fee_model(raw_factory, strategy=strategy, params=params)
        except TypeError as exc:
            raise CliError(
                f"Failed to invoke 'build_fee_model': {exc}",
                hint=(
                    "Accept optional `strategy` and/or `**params` in `build_fee_model(...)`, "
                    "returning a Nautilus `FeeModel` or `None`."
                ),
                exit_code=2,
            ) from exc
        if built is None:
            return None
        if not isinstance(built, FeeModel):
            raise CliError(
                f"build_fee_model() returned {type(built).__name__!r}; "
                "expected Nautilus FeeModel or None.",
                hint="Return a `FeeModel` (such as `nt.TieredFeeModel`) or `None`.",
                exit_code=2,
            )
        return built

    if not isinstance(raw_model, FeeModel):
        raise CliError(
            f"Module attribute 'FEE_MODEL' must be a Nautilus FeeModel instance, "
            f"got {type(raw_model).__name__!r}.",
            hint="Set `FEE_MODEL = nt.TieredFeeModel(...)` or another Nautilus `FeeModel`.",
            exit_code=2,
        )
    return raw_model


@dataclass(frozen=True, slots=True)
class _LoadedTemplate:
    """Resolved ``@nt.strategy`` template plus module-level defaults discovered by the CLI."""

    template: _StrategyTemplate
    module_name: str
    attr_name: str
    default_timeframe: str | None = None
    default_symbol: str | None = None
    default_symbols: tuple[str, ...] | None = None
    default_data: Any = None
    load_data_fn: Callable[[], Any] | None = None
    fee_model: _FeeModel | None = None
    has_adapters: bool = False


type _ModuleDefaults = tuple[
    str | None, str | None, tuple[str, ...] | None, Any, Callable[[], Any] | None
]


def _extract_module_defaults(module: ModuleType) -> _ModuleDefaults:
    raw_syms = getattr(module, "SYMBOLS", None)
    default_syms = (
        tuple(raw_syms)
        if isinstance(raw_syms, list | tuple) and all(isinstance(s, str) for s in raw_syms)
        else None
    )
    raw_loader = getattr(module, "load_data", None)
    return (
        _str_attr(module, "TIMEFRAME"),
        _str_attr(module, "SYMBOL"),
        default_syms,
        getattr(module, "DATA", None),
        raw_loader if callable(raw_loader) else None,
    )


def _discover_template_in_module(
    module: ModuleType,
    attr_name: str | None,
) -> tuple[str, _StrategyTemplate]:
    if attr_name is not None:
        if not hasattr(module, attr_name):
            raise CliError(
                f"Attribute {attr_name!r} not found in module {module.__name__!r}.",
                hint="Check the attribute name after `:` in your target path.",
                exit_code=2,
            )
        obj = getattr(module, attr_name)
        if not isinstance(obj, StrategyTemplate):
            raise CliError(
                f"Target {attr_name!r} has type {type(obj).__name__!r}; "
                "expected a `@nt.strategy` StrategyTemplate.",
                hint=(
                    "Decorate your strategy function with `@nt.strategy` "
                    "or point to `path.py:<template>`."
                ),
                exit_code=2,
            )
        return attr_name, obj

    _, templates = _discover_module_templates(module)
    if len(templates) == 1:
        return templates[0]
    if len(templates) > 1:
        names = ", ".join(n for n, _ in templates)
        raise CliError(
            f"Multiple @nt.strategy templates found ({names}).",
            hint="Specify one explicitly as `path.py:<name>`.",
            exit_code=2,
        )
    raise CliError(
        "No `@nt.strategy` StrategyTemplate found in target module.",
        hint=(
            "Decorate a parameterized function with `@nt.strategy` or specify `path.py:<template>`."
        ),
        exit_code=2,
    )


def _sample_template_strategy(template: _StrategyTemplate) -> Strategy | None:
    raw_callable: Any = template
    try:
        built: Any = raw_callable()
        if isinstance(built, Strategy):
            return built
    except TypeError:
        pass
    for _, strat in template.expand_grid():
        return strat
    return None


def _load_strategy_target(target: str, params: Mapping[str, Any]) -> LoadedTarget:
    path_or_mod, attr_name = _split_target_spec(target)
    module = _import_target_module(path_or_mod)
    resolved_attr, strat = _discover_strategy_in_module(module, attr_name, params)
    return _build_strategy_target(
        module, resolved_attr, strat, _extract_module_defaults(module), params
    )


def _build_strategy_target(
    module: ModuleType,
    resolved_attr: str,
    strat: Strategy,
    defaults: _ModuleDefaults,
    params: Mapping[str, Any],
) -> LoadedTarget:
    default_tf, default_sym, default_syms, default_data, load_data_fn = defaults
    return LoadedTarget(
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


def _load_template_target(target: str) -> _LoadedTemplate:
    path_or_mod, attr_name = _split_target_spec(target)
    module = _import_target_module(path_or_mod)
    resolved_attr, template = _discover_template_in_module(module, attr_name)
    return _build_template_target(module, resolved_attr, template, _extract_module_defaults(module))


def _build_template_target(
    module: ModuleType,
    resolved_attr: str,
    template: _StrategyTemplate,
    defaults: _ModuleDefaults,
) -> _LoadedTemplate:
    default_tf, default_sym, default_syms, default_data, load_data_fn = defaults
    sample_strat = _sample_template_strategy(template)
    fee_model = _discover_fee_model(module, sample_strat, {}) if sample_strat is not None else None
    return _LoadedTemplate(
        template=template,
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


def _resolve_target_scope(
    args: argparse.Namespace,
    loaded: LoadedTarget | _LoadedTemplate,
    *,
    fallback_timeframe: str,
) -> tuple[str, str | None, tuple[str, ...] | None]:
    timeframe: str = args.timeframe or loaded.default_timeframe or fallback_timeframe
    symbols = _parse_symbols_arg(args.symbols)
    symbol: str | None = args.symbol
    if symbol is None and symbols is None:
        symbol = loaded.default_symbol
        symbols = loaded.default_symbols
    return timeframe, symbol, symbols


def _load_command_target(
    args: argparse.Namespace,
    *,
    fallback_timeframe: str,
) -> tuple[LoadedTarget, str, str | None, tuple[str, ...] | None]:
    loaded = _load_strategy_target(args.target, _parse_params(args.param))
    timeframe, symbol, symbols = _resolve_target_scope(
        args, loaded, fallback_timeframe=fallback_timeframe
    )
    return loaded, timeframe, symbol, symbols


def _resolve_cli_data(raw_data: str | None, loaded: LoadedTarget | _LoadedTemplate) -> Any:
    if raw_data is not None:
        data_path = Path(raw_data).expanduser()
        if not data_path.exists():
            raise CliError(
                f"Data path not found: {data_path}",
                hint="Pass a valid .parquet/.csv file or directory via --data.",
                exit_code=2,
            )
        if data_path.is_dir():
            files = sorted(
                p
                for p in data_path.iterdir()
                if p.info.is_file() and p.suffix.lower() in _DATA_FILE_SUFFIXES
            )
            if not files:
                raise CliError(
                    f"No .parquet or .csv files found in data directory: {data_path}",
                    hint="Place per-symbol files such as BTC.parquet inside the directory.",
                    exit_code=2,
                )
            return {p.stem: p for p in files}
        return data_path

    has_adapters = (
        bool(loaded.strategy.adapters) if isinstance(loaded, LoadedTarget) else loaded.has_adapters
    )
    if has_adapters:
        return None
    if loaded.default_data is not None:
        return loaded.default_data
    if loaded.load_data_fn is not None:
        return loaded.load_data_fn()

    raise CliError(
        "No data source provided for backtest.",
        hint=(
            "Pass `--data <file_or_dir>`, define `load_data()` in your strategy module, "
            "or attach data adapters via `.use(...)`."
        ),
        exit_code=2,
    )
