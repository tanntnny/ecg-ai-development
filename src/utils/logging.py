from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from utils.rich import console


def show_logs(
    log_dir: Path,
    extensions: str,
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
        with Live(_render(log_dir, extension_set, name_include, name_exclude, tail), refresh_per_second=2) as live:
            while True:
                time.sleep(1)
                live.update(_render(log_dir, extension_set, name_include, name_exclude, tail))
    else:
        console.print(_render(log_dir, extension_set, name_include, name_exclude, tail))


def _format_log_value(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple, set, dict)):
        return json.dumps(value, ensure_ascii=True, default=str)
    return str(value)


def format_log_fields(fields: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None) -> str:
    if not fields:
        return ""
    items = fields.items() if isinstance(fields, Mapping) else fields
    parts = [f"{key}={_format_log_value(value)}" for key, value in items if value is not None]
    return " ".join(parts)


def print_kv(
    label: str,
    fields: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    *,
    style: str = "cyan",
    target_console=None,
) -> None:
    message = label
    payload = format_log_fields(fields)
    if payload:
        message = f"{message} {payload}"
    active_console = target_console or console
    active_console.print(Text(message, style=style))


def build_check_table(title: str, rows: Sequence[Mapping[str, Any]]) -> Table:
    table = Table(title=title, expand=True)
    table.add_column("Check", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Value", overflow="fold")
    table.add_column("Detail", overflow="fold")
    if not rows:
        table.add_row("(none)", "n/a", "", "")
        return table
    for row in rows:
        ok = bool(row.get("ok"))
        table.add_row(
            str(row.get("check", "")),
            "PASS" if ok else "FAIL",
            _format_log_value(row.get("value", "")),
            _format_log_value(row.get("detail", "")),
            style="green" if ok else "red",
        )
    return table


def _parse_extensions(extensions: str) -> set[str]:
    return {item.strip().lstrip(".") for item in extensions.split(",") if item.strip()}


def _matching_logs(
    log_dir: Path,
    extensions: set[str],
    name_include: str | None,
    name_exclude: str | None,
) -> list[Path]:
    files = []
    for path in sorted(log_dir.iterdir()):
        if not path.is_file():
            continue
        if extensions and path.suffix.lstrip(".") not in extensions:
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
    name_include: str | None,
    name_exclude: str | None,
    tail: int,
):
    files = _matching_logs(log_dir, extensions, name_include, name_exclude)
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
