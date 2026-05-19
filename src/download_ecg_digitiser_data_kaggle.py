from __future__ import annotations

import argparse
from pathlib import Path

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config, to_namespace
from src.pipeline.download_ecg_digitiser_data_kaggle import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download PTB-XL from Kaggle and PTB-XL+ labels for the ECG digitiser workflow."
    )
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    preset = load_preset(preset_path)
    preset["_path"] = str(preset_path)
    pipeline_cfg = merge_stage_config(preset, "download_ecg_digitiser_data")
    run(to_namespace({"pipeline": pipeline_cfg}))


if __name__ == "__main__":
    main()
