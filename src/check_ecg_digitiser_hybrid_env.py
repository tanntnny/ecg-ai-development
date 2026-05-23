from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.check_ecg_digitiser_infer_env import run as run_preflight
from src.inferences.ecg_digitiser_hybrid import resolve_inference_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate the hybrid ECG digitiser inference runtime before submitting the job.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    run_preflight(cfg, preset_path=preset_path, console=console)


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_inference_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
