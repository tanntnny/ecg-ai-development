from __future__ import annotations

import argparse
from pathlib import Path

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.prepare_hybrid_ecg_digitiser_data import build_runtime_namespace, run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare hybrid ECG digitiser artifacts from a TOML preset.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    preset = load_preset(preset_path)
    stage_cfg = merge_stage_config(preset, "prepare_hybrid_ecg_digitiser_data")
    run(build_runtime_namespace(stage_cfg))


if __name__ == "__main__":
    main()
