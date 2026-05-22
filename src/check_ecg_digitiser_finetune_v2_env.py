from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.ecg_digitiser_support import default_python, normalize_path
from src.pipeline.prepare_ecg_digitiser_finetune_v2 import validate_source_inventory
from src.train_digitiser import (
    build_missing_nnunet_checkout_message,
    build_missing_nnunet_clis_message,
    missing_nnunet_clis,
    resolve_nnunet_dir,
    resolve_pretrained_weights_path,
    resolve_trainer_name,
    required_nnunet_clis,
    validate_nnunet_trainer_available,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the extracted-ecg-v2 fine-tune workflow before submitting the job."
    )
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_runtime_sections(preset_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    prepare_cfg = merge_stage_config(preset, "prepare_ecg_digitiser_finetune_v2")
    train_cfg = merge_stage_config(preset, "ecg_digitiser_train")
    return prepare_cfg, train_cfg


def run(prepare_cfg: dict[str, Any], train_cfg: dict[str, Any], *, preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    image_dir = normalize_path(prepare_cfg.get("source_image_dir"), project_root)
    points_dir = normalize_path(prepare_cfg.get("source_points_dir"), project_root)
    extract_preset_path = normalize_path(prepare_cfg.get("extract_preset_path"), project_root)
    if image_dir is None or points_dir is None or extract_preset_path is None:
        raise RuntimeError("prepare_ecg_digitiser_finetune_v2 must define source_image_dir, source_points_dir, and extract_preset_path.")
    if not extract_preset_path.is_file():
        raise FileNotFoundError(f"Extract preset not found: {extract_preset_path}")

    source_summary = validate_source_inventory(
        image_dir=image_dir,
        points_dir=points_dir,
        fallback_prefix_match=bool(prepare_cfg.get("fallback_prefix_match", True)),
    )
    pretrained_weights_path = resolve_pretrained_weights_path(train_cfg, project_root)
    if pretrained_weights_path is None:
        raise RuntimeError("ecg_digitiser_train.pretrained_weights is required for the fine-tune workflow.")
    if not pretrained_weights_path.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {pretrained_weights_path}")

    nnunet_dir = resolve_nnunet_dir(train_cfg, project_root)
    required_clis = required_nnunet_clis(train_cfg)
    python_bin = default_python()

    table = Table(title="ECG Digitiser Fine-Tune V2 Preflight")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in [
        ("Preset", preset_path),
        ("Source Image Dir", image_dir),
        ("Source Points Dir", points_dir),
        ("Extract Preset", extract_preset_path),
        ("Image Count", source_summary["image_count"]),
        ("Pairable Count", source_summary["pairable_count"]),
        ("Pretrained Weights", pretrained_weights_path),
        ("Bundled nnUNet Dir", nnunet_dir),
        ("Trainer", resolve_trainer_name(train_cfg)),
        ("Python", python_bin),
    ]:
        table.add_row(field, str(value))
    console.print(table)

    if not nnunet_dir.is_dir():
        raise FileNotFoundError(build_missing_nnunet_checkout_message(nnunet_dir))

    missing_clis = missing_nnunet_clis(required_clis)
    if missing_clis:
        raise RuntimeError(
            build_missing_nnunet_clis_message(
                missing_clis=missing_clis,
                nnunet_dir=nnunet_dir,
                python_bin=python_bin,
            )
        )

    validate_nnunet_trainer_available(train_cfg, project_root)
    console.print("[green]Fine-tune environment is ready.[/green]")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    prepare_cfg, train_cfg = resolve_runtime_sections(preset_path)
    run(prepare_cfg, train_cfg, preset_path=preset_path)


if __name__ == "__main__":
    main()
