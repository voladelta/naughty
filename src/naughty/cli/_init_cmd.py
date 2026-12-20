"""``naughty init`` project scaffolding command."""

import sys
lazy import argparse
lazy import importlib.resources
lazy import shlex
lazy from importlib.resources.abc import Traversable
lazy from pathlib import Path

from naughty.cli._common import (
    _ANSI_BOLD,
    _ANSI_CYAN,
    _ANSI_GREEN,
    _ANSI_YELLOW,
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


def _is_ignored_skill_name(name: str) -> bool:
    return name in {"__pycache__", ".DS_Store"} or name.endswith((".pyc", ".pyo"))


def _walk_traversable(src: Traversable, dest: Path) -> list[tuple[Path, bytes]]:
    files: list[tuple[Path, bytes]] = []
    for child in sorted(src.iterdir(), key=lambda p: p.name):
        if _is_ignored_skill_name(child.name):
            continue
        if child.is_dir():
            files.extend(_walk_traversable(child, dest / child.name))
        else:
            files.append((dest / child.name, child.read_bytes()))
    return files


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


def _find_stale_skill_files(
    skill_dest: Path,
    target_dir: Path,
    written: list[Path],
) -> list[str]:
    if not skill_dest.is_dir():
        return []
    written_set = set(written)
    stale: list[str] = []
    for path in skill_dest.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(skill_dest).parts
        if any(_is_ignored_skill_name(part) for part in rel_parts):
            continue
        if path not in written_set:
            stale.append(path.relative_to(target_dir).as_posix())
    return sorted(stale)


def _scaffold_project(
    target_dir: Path,
    *,
    force: bool = False,
    skill_only: bool = False,
) -> list[Path]:
    if (target_dir.exists() or target_dir.is_symlink()) and not target_dir.is_dir():
        raise CliError(
            f"Target path exists and is not a directory: {target_dir}",
            hint="Choose a new folder name or remove the conflicting file.",
        )
    if not skill_only and target_dir.exists() and any(target_dir.iterdir()) and not force:
        raise CliError(
            f"Target directory is not empty: {target_dir}",
            hint="Choose an empty folder, or re-run with --force to overwrite template files.",
        )

    templates_root = importlib.resources.files("naughty._templates")
    reinstall_hint = "Reinstall naughty (`uv sync --reinstall-package naughty`)."
    planned: list[tuple[Path, bytes]] = []

    if not skill_only:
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

    skill_src = templates_root.joinpath("skill", "naughty")
    if not skill_src.is_dir() or not skill_src.joinpath("SKILL.md").is_file():
        raise CliError(
            "Bundled naughty agent skill assets are missing from this installation.",
            hint=reinstall_hint,
        )
    skill_files = _walk_traversable(skill_src, target_dir / ".agents" / "skills" / "naughty")
    if not skill_files:
        raise CliError("Bundled naughty agent skill directory is empty.", hint=reinstall_hint)
    planned.extend(skill_files)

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
    skill_only = bool(args.skill_only)
    raw_folder: str = (
        args.folder
        if args.folder is not None
        else ("." if skill_only else _prompt_init_folder(no_input=bool(args.no_input)))
    )
    target_dir = Path(raw_folder).expanduser().resolve()
    written = _scaffold_project(target_dir, force=bool(args.force), skill_only=skill_only)
    rel_files = [p.relative_to(target_dir).as_posix() for p in written]
    skill_dest = target_dir / ".agents" / "skills" / "naughty"
    stale_files = _find_stale_skill_files(skill_dest, target_dir, written) if skill_only else []

    if args.json:
        if skill_only:
            _print_json(
                {
                    "action": "skill_only",
                    "directory": str(target_dir),
                    "naughty_version": nt.__version__,
                    "files": rel_files,
                    "stale_files": stale_files,
                }
            )
            return 0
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

    if skill_only:
        note_prefix = _style("note:", f"{_ANSI_BOLD}{_ANSI_YELLOW}", stream=sys.stderr)
        if args.force:
            print(
                f"{note_prefix} --force has no effect with --skill-only; "
                "matching bundled skill files are always overwritten.",
                file=sys.stderr,
            )
        header = _style("Updated", f"{_ANSI_BOLD}{_ANSI_GREEN}")
        print(f"{header} naughty agent skill in {skill_dest}")
        for rel in rel_files:
            print(f"  {_style('~', _ANSI_CYAN)} {rel}")
        if stale_files:
            print(
                f"{note_prefix} Left {len(stale_files)} stale/unbundled file(s) in place "
                "(remove manually if obsolete):",
                file=sys.stderr,
            )
            for rel in stale_files:
                print(f"  ? {rel}", file=sys.stderr)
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
