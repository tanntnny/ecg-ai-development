from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config, to_namespace
import src.pipeline.prepare_ecg_digitiser_finetune_v2 as prepare_module
import src.train_digitiser as train_module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and fine-tune the ECG digitiser model on extracted-ecg-v2.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_runtime_sections(preset_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    prepare_cfg = merge_stage_config(preset, "prepare_ecg_digitiser_finetune_v2")
    train_cfg = merge_stage_config(preset, "ecg_digitiser_train")
    return prepare_cfg, train_cfg


def run(*, preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    prepare_cfg, train_cfg = resolve_runtime_sections(preset_path)
    prepare_module.run(to_namespace({"pipeline": prepare_cfg}))
    train_module.run(train_cfg, preset_path=preset_path)
    console.print("[green]Completed extracted-ecg-v2 fine-tune workflow.[/green]")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    run(preset_path=preset_path)


if __name__ == "__main__":
    main()
