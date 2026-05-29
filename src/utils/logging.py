from __future__ import annotations

import fnmatch
import time
from pathlib import Path

from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from utils.rich import console


def show_logs(
    log_dir: Path,
    extensions: str,
    name_pattern: str | None,
    name_include: str | None,
    name_exclude: str | None,
    tail: int,
    watch: bool,
) -> None:
    extension_set = _parse_extensions(extensions)
    log_dir = log_dir.expanduser()
    if not log_dir.exists():
        console.print(f"[yellow]Log directory does not exist:[/yellow] {log_dir}")
        return

    if watch:
        with Live(
            _render(log_dir, extension_set, name_pattern, name_include, name_exclude, tail),
            refresh_per_second=2,
        ) as live:
            while True:
                time.sleep(1)
                live.update(_render(log_dir, extension_set, name_pattern, name_include, name_exclude, tail))
    else:
        console.print(_render(log_dir, extension_set, name_pattern, name_include, name_exclude, tail))


def _parse_extensions(extensions: str) -> set[str]:
    return {item.strip().lstrip(".") for item in extensions.split(",") if item.strip()}


def _matching_logs(
    log_dir: Path,
    extensions: set[str],
    name_pattern: str | None,
    name_include: str | None,
    name_exclude: str | None,
) -> list[Path]:
    files = []
    for path in sorted(log_dir.iterdir()):
        if not path.is_file():
            continue
        if extensions and path.suffix.lstrip(".") not in extensions:
            continue
        if name_pattern and not fnmatch.fnmatch(path.name, name_pattern):
            continue
        if name_include and name_include not in path.name:
            continue
        if name_exclude and name_exclude in path.name:
            continue
        files.append(path)
    return files


def _render(
    log_dir: Path,
    extensions: set[str],
    name_pattern: str | None,
    name_include: str | None,
    name_exclude: str | None,
    tail: int,
):
    files = _matching_logs(log_dir, extensions, name_pattern, name_include, name_exclude)
    if not files:
        table = Table(title=f"Logs in {log_dir}")
        table.add_column("Status")
        table.add_row("No matching log files.")
        return table

    table = Table(title=f"Logs in {log_dir}", expand=True)
    table.add_column("File", style="cyan", no_wrap=True)
    table.add_column("Last Lines")
    for path in files:
        table.add_row(path.name, _tail_text(path, tail))
    return table


def _tail_text(path: Path, lines: int) -> Panel:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return Panel(f"Could not read log: {exc}", style="red")
    content = "\n".join(text[-lines:]) if text else ""
    return Panel(content or "[empty]", border_style="dim")
