"""``naughty init`` project scaffolding command."""

import sys
lazy import argparse
lazy import importlib.resources
lazy import shlex
lazy from pathlib import Path

from naughty.cli._common import (
    _ANSI_BOLD,
    _ANSI_GREEN,
    _DEFAULT_PROJECT_FOLDER,
    _PROJECT_TEMPLATES,
    _SLUG_RE,
    CliError,
    _print_json,
    _style,
)
lazy import naughty as nt


def _sanitize_project_name(raw: str) -> str:
    slug = _SLUG_RE.sub("-", raw.strip().lower()).strip("-")
    if not slug or slug == "naughty":
        return _DEFAULT_PROJECT_FOLDER
    return f"naughty-{slug}" if slug[0].isdigit() else slug


def _preflight_destinations(target_dir: Path, planned: list[tuple[Path, bytes]]) -> None:
    project_root = target_dir.resolve()
    checked_dirs: set[Path] = set()
    for dest_path, _ in planned:
        if not dest_path.resolve().is_relative_to(project_root):
            raise CliError(f"Target path resolves outside the project: {dest_path}")
        cur = dest_path.parent
        while cur not in checked_dirs:
            checked_dirs.add(cur)
            if cur.is_symlink():
                raise CliError(f"Refusing to write through a directory symlink: {cur}")
            if cur.exists() and not cur.is_dir():
                raise CliError(
                    f"Target path exists and is not a directory: {cur}",
                    hint="Remove or rename the conflicting file, or choose another folder.",
                )
            if cur == target_dir or cur.parent == cur:
                break
            cur = cur.parent
        if dest_path.is_symlink():
            raise CliError(f"Refusing to overwrite a symlink: {dest_path}")
        if dest_path.exists() and dest_path.is_dir():
            raise CliError(
                f"Target path exists and is a directory: {dest_path}",
                hint="Remove or rename the conflicting directory, or choose another folder.",
            )
        if dest_path.exists() and (not dest_path.is_file() or dest_path.stat().st_nlink > 1):
            raise CliError(f"Refusing to overwrite a special or hardlinked file: {dest_path}")


def _scaffold_project(
    target_dir: Path,
    *,
    force: bool = False,
) -> list[Path]:
    if (target_dir.exists() or target_dir.is_symlink()) and not target_dir.is_dir():
        raise CliError(
            f"Target path exists and is not a directory: {target_dir}",
            hint="Choose a new folder name or remove the conflicting file.",
        )
    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        raise CliError(
            f"Target directory is not empty: {target_dir}",
            hint="Choose an empty folder, or re-run with --force to overwrite template files.",
        )

    templates_root = importlib.resources.files("naughty._templates")
    reinstall_hint = "Reinstall naughty (`uv sync --reinstall-package naughty`)."
    planned: list[tuple[Path, bytes]] = []

    replacements = {
        "project_name": _sanitize_project_name(target_dir.name),
        "naughty_version": nt.__version__,
    }
    project_src = templates_root.joinpath("project")
    for src_rel, dest_rel, should_render in _PROJECT_TEMPLATES:
        src_node = project_src.joinpath(*src_rel.split("/"))
        if not src_node.is_file():
            raise CliError(f"Bundled template file is missing: {src_rel}", hint=reinstall_hint)
        text = src_node.read_text(encoding="utf-8")
        if should_render:
            for key, val in replacements.items():
                text = text.replace(f"{{{{{key}}}}}", val)
        planned.append((target_dir / dest_rel, text.encode("utf-8")))

    _preflight_destinations(target_dir, planned)

    for dest_path, data in planned:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
    return [dest_path for dest_path, _ in planned]


def _prompt_init_folder(*, no_input: bool) -> str:
    if no_input or not sys.stdin.isatty():
        raise CliError(
            "Missing target folder in non-interactive mode.",
            hint="Pass a folder explicitly (e.g. `naughty init my-quant-project`).",
            exit_code=2,
        )
    sys.stderr.write(
        _style(f"Project folder [{_DEFAULT_PROJECT_FOLDER}]: ", _ANSI_BOLD, stream=sys.stderr)
    )
    sys.stderr.flush()
    entered = sys.stdin.readline()
    if entered == "":
        raise CliError("Aborted: no folder name provided.", exit_code=2)
    return entered.strip() or _DEFAULT_PROJECT_FOLDER


def _cmd_init(args: argparse.Namespace) -> int:
    raw_folder: str = (
        args.folder
        if args.folder is not None
        else _prompt_init_folder(no_input=bool(args.no_input))
    )
    target_dir = Path(raw_folder).expanduser().resolve()
    written = _scaffold_project(target_dir, force=bool(args.force))
    rel_files = [p.relative_to(target_dir).as_posix() for p in written]

    if args.json:
        _print_json(
            {
                "action": "init",
                "directory": str(target_dir),
                "project_name": _sanitize_project_name(target_dir.name),
                "naughty_version": nt.__version__,
                "files": rel_files,
            }
        )
        return 0
    if args.quiet:
        return 0

    print(f"{_style('Initialized', f'{_ANSI_BOLD}{_ANSI_GREEN}')} naughty project in {target_dir}")
    for rel in rel_files:
        print(f"  {_style('+', _ANSI_GREEN)} {rel}")

    cd_hint = f"cd {shlex.quote(raw_folder)} && " if raw_folder not in {".", "./"} else ""
    print(_style("\nNext steps:", _ANSI_BOLD))
    print(f"  {cd_hint}uv sync")
    print("  uv run naughty backtest strategies/ema_cross.py")
    print("  uv run naughty run dry strategies/ema_cross.py --symbol BTC")
    return 0
