#!/usr/bin/env python3
"""Direct module entrypoint for log monitoring.

Examples:
    python -m tools.monitor --lines 50 --interval 10
    python -m tools.monitor --dir logs --lines 100
"""

from __future__ import annotations

import argparse

from tools import logs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Follow the latest modified .out and .err files in a log directory."
    )
    logs.add_common_options(parser, include_pattern=False)
    parser.add_argument("--lines", type=int, default=50, help="lines to print")
    parser.add_argument("--interval", type=float, default=10, help="seconds between refreshes (default: 10)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return logs.command_monitor(args)


if __name__ == "__main__":
    raise SystemExit(main())
