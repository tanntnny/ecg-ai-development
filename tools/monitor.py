#!/usr/bin/env python3
"""Direct module entrypoint for log monitoring.

Examples:
    python -m tools.monitor --lines 50 --interval 10
    python -m tools.monitor --dir logs --lines 100
    python -m tools.monitor --ext .err .out --select latest --n 1 --cat
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

from tools import logs


def _normalize_ext(ext: str) -> str:
    return ext if ext.startswith(".") else f".{ext}"


def _discover_with_exts(log_dir: Path, exts: list[str]) -> list[logs.LogFile]:
    files = logs.discover_log_files(log_dir)
    normalized_exts = {_normalize_ext(ext) for ext in exts}
    return [item for item in files if item.path.suffix in normalized_exts]


def _select_latest_files(log_dir: Path, exts: list[str] | None, n: int) -> list[logs.LogFile]:
    files = logs.discover_log_files(log_dir)
    if exts is None:
        return files[:n]

    grouped: OrderedDict[str, list[logs.LogFile]] = OrderedDict(
        (_normalize_ext(ext), []) for ext in exts
    )
    for item in files:
        bucket = grouped.get(item.path.suffix)
        if bucket is not None and len(bucket) < n:
            bucket.append(item)

    selected: list[logs.LogFile] = []
    for bucket in grouped.values():
        selected.extend(bucket)
    return selected


def _print_selected_files(args: argparse.Namespace) -> int:
    log_dir = Path(args.dir)
    if not log_dir.exists() or not log_dir.is_dir():
        print(f"Error: log directory does not exist: {log_dir}", file=sys.stderr)
        return 2

    if args.n <= 0:
        print("Error: --n must be greater than 0", file=sys.stderr)
        return 2

    files = _select_latest_files(log_dir, args.ext, args.n)
    if not files:
        print(f"No files found in {log_dir}")
        return 0

    selected = files
    if not args.cat:
        for item in selected:
            print(item.path)
        return 0

    for index, item in enumerate(selected):
        if len(selected) > 1:
            print(f"==> {item.path} <==")
        for line in item.path.read_text(encoding="utf-8", errors="replace").splitlines():
            if args.max_char is not None and args.max_char > 0:
                print(line[: args.max_char])
            else:
                print(line)
        if len(selected) > 1 and index != len(selected) - 1:
            print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Follow the latest modified .out and .err files in a log directory."
    )
    logs.add_common_options(parser, include_pattern=False)
    parser.add_argument("--lines", type=int, default=50, help="lines to print")
    parser.add_argument("--interval", type=float, default=10, help="seconds between refreshes (default: 10)")
    parser.add_argument("--ext", nargs="+", default=None, help="filter files by extension, e.g. .err .out")
    parser.add_argument("--select", choices=["latest"], default=None, help="selection mode for non-watch output")
    parser.add_argument("--n", type=int, default=1, help="number of files to return for selection mode")
    parser.add_argument("--max-char", type=int, default=None, help="truncate printed lines to this many characters")
    parser.add_argument("--cat", action="store_true", help="print contents of selected files instead of file paths")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ext is not None or args.select is not None or args.cat or args.max_char is not None:
        return _print_selected_files(args)
    return logs.command_monitor(args)


if __name__ == "__main__":
    raise SystemExit(main())
