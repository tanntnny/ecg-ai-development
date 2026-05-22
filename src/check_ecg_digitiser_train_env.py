from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.ecg_digitiser_support import default_python, normalize_path
from src.train_digitiser import (
    build_missing_nnunet_checkout_message,
    build_missing_nnunet_clis_message,
    resolve_pretrained_weights_path,
    resolve_splits_file_path,
    resolve_trainer_name,
    required_nnunet_clis,
    resolve_nnunet_dir,
    resolve_train_config,
    validate_nnunet_trainer_available,
    missing_nnunet_clis,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate the ECG digitiser train-stage runtime before submitting the job.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    dataset_output_dir = normalize_path(cfg.get("dataset_output_dir"), project_root)
    if dataset_output_dir is None:
        raise RuntimeError("dataset_output_dir is required.")
    if not dataset_output_dir.is_dir():
        raise FileNotFoundError(f"Dataset output dir not found: {dataset_output_dir}")
    dataset_json_path = dataset_output_dir / "dataset.json"
    if not dataset_json_path.is_file():
        raise FileNotFoundError(f"Dataset metadata file not found: {dataset_json_path}")
    pretrained_weights_path = resolve_pretrained_weights_path(cfg, project_root)
    splits_file_path = resolve_splits_file_path(cfg, project_root)
    if pretrained_weights_path is not None and not pretrained_weights_path.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {pretrained_weights_path}")
    if splits_file_path is not None and not splits_file_path.is_file():
        raise FileNotFoundError(f"Custom splits file not found: {splits_file_path}")

    nnunet_dir = resolve_nnunet_dir(cfg, project_root)
    required_clis = required_nnunet_clis(cfg)
    python_bin = default_python()

    table = Table(title="ECG Digitiser Train Preflight")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in [
        ("Preset", preset_path),
        ("Dataset Output Dir", dataset_output_dir),
        ("Dataset Metadata", dataset_json_path),
        ("Bundled nnUNet Dir", nnunet_dir),
        ("Trainer", resolve_trainer_name(cfg)),
        ("Pretrained Weights", pretrained_weights_path or ""),
        ("Splits File", splits_file_path or ""),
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

    validate_nnunet_trainer_available(cfg, project_root)

    console.print("[green]Train environment is ready.[/green]")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_train_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
