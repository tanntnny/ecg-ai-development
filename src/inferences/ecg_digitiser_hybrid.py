from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.inferences import ecg_digitiser_batch as batch_module
from src.pipeline.config import load_preset, merge_stage_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run hybrid ECG digitiser inference from a TOML preset.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_inference_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    return merge_stage_config(preset, "ecg_digitiser_hybrid")


def run(cfg: dict[str, Any], preset_path: Path) -> None:
    batch_module.run(cfg, preset_path=preset_path)


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_inference_config(preset_path)
    run(cfg, preset_path=preset_path)


if __name__ == "__main__":
    main()
