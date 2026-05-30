from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .config import load_preset, merge_stage_config, to_namespace
from utils.logging import print_kv


PIPELINE_MODULES = {
    "download_ecg_digitiser_data": "src.pipeline.download_ecg_digitiser_data",
    "prepare_ecg_digitiser_data": "src.pipeline.prepare_ecg_digitiser_data",
    "prepare_ecg_digitiser_finetune_v2": "src.pipeline.prepare_ecg_digitiser_finetune_v2",
    "extract_ecg": "src.pipeline.extract_ecg",
    "build_ecg_data_csv": "src.pipeline.build_ecg_data_csv",
    "preprocess_ecg": "src.pipeline.preprocess_ecg",
}


def run_pipeline(pipeline_name: str, preset_path: str | Path, console: Console | None = None) -> None:
    if pipeline_name not in PIPELINE_MODULES:
        available = ", ".join(sorted(PIPELINE_MODULES))
        raise ValueError(f"Unsupported pipeline '{pipeline_name}'. Available pipelines: {available}")

    console = console or Console()
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    pipeline_cfg = merge_stage_config(preset, pipeline_name)
    module = importlib.import_module(PIPELINE_MODULES[pipeline_name])

    table = Table(title="ECG Pipeline Run")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Pipeline", pipeline_name)
    table.add_row("Preset", str(Path(preset_path).expanduser().resolve()))
    if pipeline_cfg.get("preset_name"):
        table.add_row("Preset Name", str(pipeline_cfg["preset_name"]))
    console.print(table)
    print_kv(
        "workflow.start",
        {
            "pipeline": pipeline_name,
            "preset": Path(preset_path).expanduser().resolve(),
        },
        target_console=console,
    )

    module.run(to_namespace({"pipeline": pipeline_cfg}))
    print_kv("workflow.complete", {"pipeline": pipeline_name}, style="green", target_console=console)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ECG data pipelines from TOML presets.")
    parser.add_argument("pipeline_name", choices=sorted(PIPELINE_MODULES))
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_pipeline(pipeline_name=args.pipeline_name, preset_path=args.preset)
