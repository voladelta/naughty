"""Shared CLI error types, terminal styling, JSON serialization, and argument validators."""

import argparse
import os
import re
import sys
from dataclasses import dataclass
lazy import ast
lazy import json
lazy import math
lazy import operator
lazy from collections.abc import Callable, Mapping
lazy from pathlib import Path
lazy from types import SimpleNamespace
lazy from typing import Any, Final, TextIO

lazy from nautilus_trader.execution import FeeModel

lazy from naughty.expr import InvalidExprError, parse_wall_duration_ns
lazy from naughty.strategy import Strategy, StrategyTemplate

type _SubParsersAction = argparse._SubParsersAction[argparse.ArgumentParser]
type _CommandHandler = Callable[[argparse.Namespace], int]
type _Strategy = Strategy
type _StrategyTemplate = StrategyTemplate[Any]
type _FeeModel = FeeModel

_DEFAULT_PROJECT_FOLDER: Final[str] = "naughty-project"
_CONVENTIONAL_STRATEGY_NAMES: Final[tuple[str, ...]] = (
    "strategy",
    "STRATEGY",
    "strat",
    "STRAT",
    "build_strategy",
)
_LITERAL_PARAMS: Final[frozendict[str, Any]] = frozendict(
    {"true": True, "false": False, "none": None}
)
_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")

_ANSI_RESET: Final[str] = "\033[0m"
_ANSI_BOLD: Final[str] = "\033[1m"
_ANSI_DIM: Final[str] = "\033[2m"
_ANSI_RED: Final[str] = "\033[31m"
_ANSI_GREEN: Final[str] = "\033[32m"
_ANSI_YELLOW: Final[str] = "\033[33m"
_ANSI_CYAN: Final[str] = "\033[36m"

_PROJECT_TEMPLATES: Final[tuple[tuple[str, str, bool], ...]] = (
    ("pyproject.toml.tmpl", "pyproject.toml", True),
    ("python-version.tmpl", ".python-version", False),
    ("gitignore.tmpl", ".gitignore", False),
    ("AGENTS.md.tmpl", "AGENTS.md", True),
    ("README.md.tmpl", "README.md", True),
    ("strategies/ema_cross.py.tmpl", "strategies/ema_cross.py", False),
)


class CliError(Exception):
    """User-facing CLI error with an explicit exit code and optional remediation hint."""

    def __init__(self, message: str, *, hint: str | None = None, exit_code: int = 1) -> None:
        super().__init__(message)
        self.hint = hint
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class LoadedTarget:
    """Resolved strategy plus optional module-level defaults discovered by the CLI."""

    strategy: _Strategy
    module_name: str
    attr_name: str
    default_timeframe: str | None = None
    default_symbol: str | None = None
    default_symbols: tuple[str, ...] | None = None
    default_data: Any = None
    load_data_fn: Callable[[], Any] | None = None
    fee_model: _FeeModel | None = None


def _use_color(stream: TextIO) -> bool:
    """Respect ``PYTHON_COLORS``, ``NO_COLOR``, ``FORCE_COLOR``, ``TERM=dumb``, and TTY status."""
    if (py_colors := os.environ.get("PYTHON_COLORS")) == "0":
        return False
    if py_colors == "1":
        return True
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return os.environ.get("TERM", "").lower() != "dumb" and stream.isatty()


def _style(text: str, code: str, *, stream: TextIO | None = None) -> str:
    target = sys.stdout if stream is None else stream
    return f"{code}{text}{_ANSI_RESET}" if _use_color(target) else text


def _print_error(message: str, *, hint: str | None = None) -> None:
    prefix = _style("error:", f"{_ANSI_BOLD}{_ANSI_RED}", stream=sys.stderr)
    print(f"{prefix} {message}", file=sys.stderr)
    if hint:
        hint_prefix = _style("hint:", f"{_ANSI_BOLD}{_ANSI_CYAN}", stream=sys.stderr)
        print(f"{hint_prefix} {hint}", file=sys.stderr)


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively normalize payloads for strict RFC 8259 JSON (no ``NaN`` / ``Infinity``)."""
    match obj:
        case bool() | int() | str() | None:
            return obj
        case float():
            return obj if math.isfinite(obj) else None
        case Mapping():
            return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
        case list() | tuple():
            return [_sanitize_json_value(item) for item in obj]
        case set() | frozenset():
            return [_sanitize_json_value(item) for item in sorted(obj, key=str)]
        case _:
            return str(obj)


def _print_json(payload: Any) -> None:
    print(json.dumps(_sanitize_json_value(payload), indent=2, allow_nan=False))


def _validate_positive_float(value: float, flag_name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise CliError(f"{flag_name} must be a positive finite number, got {value!r}.", exit_code=2)
    return value


def _validate_positive_int(value: int, flag_name: str) -> int:
    if value <= 0:
        raise CliError(f"{flag_name} must be a positive integer, got {value!r}.", exit_code=2)
    return value


def _validate_nonneg_int(value: int, flag_name: str) -> int:
    if value < 0:
        raise CliError(
            f"{flag_name} must be a non-negative integer (>= 0), got {value!r}.",
            exit_code=2,
        )
    return value


def _validate_port(value: int, flag_name: str = "--port") -> int:
    if not (0 <= value <= 65_535):
        raise CliError(f"{flag_name} must be between 0 and 65535, got {value!r}.", exit_code=2)
    return int(value)


def _validate_finite_float(value: float, flag_name: str) -> float:
    if not math.isfinite(value):
        raise CliError(f"{flag_name} must be a finite number, got {value!r}.", exit_code=2)
    return value


def _validate_open_unit_float(value: float, flag_name: str) -> float:
    if not math.isfinite(value) or not (0.0 < value < 1.0):
        raise CliError(
            f"{flag_name} must be strictly between 0 and 1, got {value!r}.",
            exit_code=2,
        )
    return value


def _validate_even_int(value: int, flag_name: str, *, minimum: int = 4) -> int:
    if value < minimum or value % 2 != 0:
        raise CliError(
            f"{flag_name} must be an even integer >= {minimum}, got {value!r}.",
            exit_code=2,
        )
    return value


def _parse_multipliers_arg(raw: str) -> tuple[float, ...]:
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise CliError(
            f"Invalid --multipliers value {raw!r}: must contain at least one number.",
            hint="Pass comma-separated non-negative floats (e.g. `--multipliers 1.0,1.5,2.0,3.0`).",
            exit_code=2,
        )
    values: list[float] = []
    for tok in tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise CliError(
                f"Invalid number {tok!r} in --multipliers {raw!r}.",
                hint="Pass comma-separated non-negative floats (e.g. `1.0,1.5,2.0,3.0`).",
                exit_code=2,
            ) from exc
        if not math.isfinite(val) or val < 0.0:
            raise CliError(
                f"--multipliers values must be finite numbers >= 0, got {tok!r}.",
                exit_code=2,
            )
        values.append(val)
    return tuple(values)


def _compile_where_predicate(raw: str) -> Callable[[SimpleNamespace], bool]:
    """Parse a safe boolean filter expression over sweep parameters (no arbitrary eval)."""
    expr_text = raw.strip()
    if not expr_text:
        raise CliError("--where expression cannot be empty.", exit_code=2)
    try:
        tree = ast.parse(expr_text, mode="eval")
    except SyntaxError as exc:
        raise CliError(
            f"Invalid --where expression {raw!r}: {exc.msg}",
            hint="Use a boolean comparison like `--where 'fast < slow'`.",
            exit_code=2,
        ) from exc

    unary_ops: dict[type[ast.unaryop], Callable[[Any], Any]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Not: operator.not_,
    }
    bin_ops: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    cmp_ops: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.In: lambda a, b: a in b,
        ast.NotIn: lambda a, b: a not in b,
    }

    def _validate_node(node: ast.AST) -> None:
        match node:
            case ast.Expression(body=body):
                _validate_node(body)
            case ast.Constant(value=bool() | int() | float() | str() | None):
                return
            case ast.Name(id=ident):
                if ident.startswith("_"):
                    raise CliError(
                        f"Disallowed identifier {ident!r} in --where expression.", exit_code=2
                    )
            case ast.Attribute(value=ast.Name(id=base), attr=attr):
                if base.startswith("_") or attr.startswith("_"):
                    raise CliError(
                        f"Disallowed attribute access {base}.{attr} in --where expression.",
                        exit_code=2,
                    )
            case ast.UnaryOp(op=op, operand=operand) if type(op) in unary_ops:
                _validate_node(operand)
            case ast.BinOp(left=left, op=op, right=right) if type(op) in bin_ops:
                _validate_node(left)
                _validate_node(right)
            case ast.BoolOp(op=ast.And() | ast.Or(), values=values):
                for val in values:
                    _validate_node(val)
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                _validate_node(left)
                for op in ops:
                    if type(op) not in cmp_ops:
                        raise CliError(
                            f"Unsupported comparison operator in --where expression {raw!r}.",
                            exit_code=2,
                        )
                for comp in comparators:
                    _validate_node(comp)
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
                for elt in elts:
                    _validate_node(elt)
            case ast.IfExp(test=test, body=body, orelse=orelse):
                _validate_node(test)
                _validate_node(body)
                _validate_node(orelse)
            case _:
                raise CliError(
                    f"Unsupported syntax ({type(node).__name__}) in --where expression {raw!r}.",
                    hint="Use comparisons, arithmetic, and `and`/`or`/`not` over parameter names.",
                    exit_code=2,
                )

    _validate_node(tree)

    def _eval_node(node: ast.AST, ns: SimpleNamespace) -> Any:
        params = vars(ns)
        match node:
            case ast.Expression(body=body):
                return _eval_node(body, ns)
            case ast.Constant(value=val):
                return val
            case ast.Name(id=ident):
                if ident in params:
                    return params[ident]
                if ident == "p":
                    return ns
                avail = ", ".join(sorted(params)) or "<none>"
                raise CliError(
                    f"Unknown parameter {ident!r} in --where {raw!r} (available: {avail}).",
                    exit_code=2,
                )
            case ast.Attribute(value=ast.Name(id=base), attr=attr):
                target = _eval_node(ast.Name(id=base), ns)
                if not isinstance(target, SimpleNamespace) or attr not in vars(target):
                    avail = ", ".join(sorted(params)) or "<none>"
                    raise CliError(
                        f"Unknown parameter {base}.{attr} in --where {raw!r} (available: {avail}).",
                        exit_code=2,
                    )
                return vars(target)[attr]
            case ast.UnaryOp(op=op, operand=operand):
                return unary_ops[type(op)](_eval_node(operand, ns))
            case ast.BinOp(left=left, op=op, right=right):
                return bin_ops[type(op)](_eval_node(left, ns), _eval_node(right, ns))
            case ast.BoolOp(op=ast.And(), values=values):
                res: Any = True
                for val in values:
                    res = _eval_node(val, ns)
                    if not res:
                        return res
                return res
            case ast.BoolOp(op=ast.Or(), values=values):
                res = False
                for val in values:
                    res = _eval_node(val, ns)
                    if res:
                        return res
                return res
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                lhs = _eval_node(left, ns)
                for op, comp in zip(ops, comparators, strict=True):
                    rhs = _eval_node(comp, ns)
                    if not cmp_ops[type(op)](lhs, rhs):
                        return False
                    lhs = rhs
                return True
            case ast.Tuple(elts=elts):
                return tuple(_eval_node(e, ns) for e in elts)
            case ast.List(elts=elts):
                return [_eval_node(e, ns) for e in elts]
            case ast.Set(elts=elts):
                return {_eval_node(e, ns) for e in elts}
            case ast.IfExp(test=test, body=body, orelse=orelse):
                return _eval_node(body, ns) if _eval_node(test, ns) else _eval_node(orelse, ns)
            case _:  # pragma: no cover - validated statically above
                raise CliError(f"Unsupported syntax in --where {raw!r}.", exit_code=2)

    def _predicate(ns: SimpleNamespace) -> bool:
        return bool(_eval_node(tree, ns))

    return _predicate


def _parse_cli_duration_ns(raw: str, flag_name: str = "--duration") -> int:
    try:
        return parse_wall_duration_ns(raw)
    except InvalidExprError as exc:
        raise CliError(
            f"Invalid {flag_name} value {raw!r}: {exc}",
            hint="Use positive wall-clock durations like '30m', '24h', '7d', or '1d12h'.",
            exit_code=2,
        ) from exc


def _has_drive_prefix(raw: str) -> bool:
    return len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()


def _split_target_spec(target: str) -> tuple[str, str | None]:
    """Split ``path_or_module[:attr]`` safely, preserving Windows drive letters like ``C:\\``."""
    raw = target.strip()
    if not raw:
        raise CliError("Strategy target cannot be empty.", exit_code=2)
    colon_idx = raw.rfind(":", 2 if _has_drive_prefix(raw) else 0)
    if colon_idx == -1:
        return raw, None
    attr = raw[colon_idx + 1 :].strip()
    if not attr:
        raise CliError(
            f"Empty attribute name in target {target!r}.",
            hint="Use `path/to/strategy.py` or `path/to/strategy.py:strategy_name`.",
            exit_code=2,
        )
    return raw[:colon_idx], attr


def _is_file_target(path_or_module: str) -> tuple[Path, bool]:
    candidate = Path(path_or_module).expanduser()
    is_path = (
        candidate.is_file()
        or path_or_module.endswith(".py")
        or "/" in path_or_module
        or "\\" in path_or_module
        or _has_drive_prefix(path_or_module)
    )
    return candidate, is_path


def _resolve_service_target_spec(target: str) -> str:
    """Resolve file-based target specs to absolute paths so systemd ExecStart is CWD-safe."""
    path_or_mod, attr_name = _split_target_spec(target)
    candidate, is_path = _is_file_target(path_or_mod)
    resolved_base = str(candidate.resolve()) if is_path else path_or_mod
    return f"{resolved_base}:{attr_name}" if attr_name is not None else resolved_base
