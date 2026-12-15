"""CLI for ``naughty`` (init, backtest, sweep, validate, run, ps, logs, stop, flatten, report)."""

import os
import sys
lazy import threading
lazy import traceback
lazy from collections.abc import Sequence

from naughty.cli._common import (
    _ANSI_DIM,
    CliError,
    LoadedTarget,
    _print_error,
    _style,
)
from naughty.cli._parser import _build_parser
lazy from naughty.expr import NaughtyError
lazy from naughty.live.service import CommandRunner, ServiceError

_SERVICE_COMMAND_RUNNER: CommandRunner | None = None
_LOGS_FOLLOW_STOP_EVENT: threading.Event | None = None


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``naughty`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    debug_enabled = bool(getattr(args, "debug", False) or os.environ.get("NAUGHTY_DEBUG"))
    if (handler := getattr(args, "handler", None)) is None:
        getattr(args, "help_parser", parser).print_help()
        return 0
    try:
        return int(handler(args))
    except (CliError, ServiceError) as exc:
        if debug_enabled and exc.__cause__ is not None:
            traceback.print_exception(exc.__cause__)
        _print_error(str(exc), hint=exc.hint)
        return exc.exit_code if isinstance(exc, CliError) else 1
    except (NaughtyError, ValueError, RuntimeError) as exc:
        if debug_enabled:
            traceback.print_exception(exc)
        _print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print(_style("\nInterrupted.", _ANSI_DIM, stream=sys.stderr), file=sys.stderr)
        return 130


__all__ = ["CliError", "LoadedTarget", "main"]
