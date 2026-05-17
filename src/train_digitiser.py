from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.ecg_digitiser_support import normalize_path, run_command, shell_join, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the ECG digitiser nnUNet model from a TOML preset.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_train_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    return merge_stage_config(preset, "ecg_digitiser_train")


def build_nnunet_commands(cfg: dict[str, Any]) -> list[list[str]]:
    dataset_id = str(cfg["dataset_id"])
    configuration = str(cfg.get("configuration", "2d"))
    trainer_name = str(cfg.get("trainer_name", "nnUNetTrainer"))
    plans_name = str(cfg.get("plans_name", "nnUNetPlans"))
    verify_dataset_integrity = bool(cfg.get("verify_dataset_integrity", True))
    clean = bool(cfg.get("clean", False))
    continue_training = bool(cfg.get("continue_training", False))
    device = str(cfg.get("device", "")).strip()
    folds = [str(fold) for fold in cfg.get("folds", [0])]

    plan_cmd = ["nnUNetv2_plan_and_preprocess", "-d", dataset_id]
    if clean:
        plan_cmd.append("--clean")
    plan_cmd.extend(["-c", configuration])
    if verify_dataset_integrity:
        plan_cmd.append("--verify_dataset_integrity")

    commands = [plan_cmd]
    for fold in folds:
        train_cmd = [
            "nnUNetv2_train",
            dataset_id,
            configuration,
            fold,
            "-tr",
            trainer_name,
            "-p",
            plans_name,
        ]
        if device:
            train_cmd.extend(["-device", device])
        if continue_training:
            train_cmd.append("--c")
        commands.append(train_cmd)

    if bool(cfg.get("run_find_best_configuration", True)):
        best_cmd = [
            "nnUNetv2_find_best_configuration",
            dataset_id,
            "-c",
            configuration,
        ]
        if bool(cfg.get("disable_ensembling", True)):
            best_cmd.append("--disable_ensembling")
        commands.append(best_cmd)

    return commands


def run(cfg: dict[str, Any], preset_path: Path) -> None:
    console = Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    dataset_output_dir = normalize_path(cfg.get("dataset_output_dir"), project_root)
    work_dir = normalize_path(cfg.get("work_dir"), project_root)
    if dataset_output_dir is None or work_dir is None:
        raise RuntimeError("dataset_output_dir and work_dir are required.")
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = str(cfg.get("dataset_name", dataset_output_dir.name))
    if dataset_output_dir.name != dataset_name:
        raise RuntimeError(
            f"dataset_output_dir must end with dataset_name '{dataset_name}' so nnUNet_raw can be inferred cleanly."
        )
    if not dataset_output_dir.is_dir():
        raise FileNotFoundError(f"Dataset output dir not found: {dataset_output_dir}")
    if not (dataset_output_dir / "dataset.json").is_file():
        raise FileNotFoundError(f"Dataset metadata file not found: {dataset_output_dir / 'dataset.json'}")

    nnunet_raw_dir = normalize_path(cfg.get("nnunet_raw_dir"), project_root) or dataset_output_dir.parent
    nnunet_preprocessed_dir = normalize_path(cfg.get("nnunet_preprocessed_dir"), project_root) or (work_dir / "nnUNet_preprocessed")
    model_dir = normalize_path(cfg.get("model_dir"), project_root) or (work_dir / "model")
    nnunet_results_dir = model_dir / "nnUNet_results"
    nnunet_preprocessed_dir.mkdir(parents=True, exist_ok=True)
    nnunet_results_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["nnUNet_raw"] = str(nnunet_raw_dir)
    env["nnUNet_preprocessed"] = str(nnunet_preprocessed_dir)
    env["nnUNet_results"] = str(nnunet_results_dir)

    required_clis = [
        "nnUNetv2_plan_and_preprocess",
        "nnUNetv2_train",
    ]
    if bool(cfg.get("run_find_best_configuration", True)):
        required_clis.append("nnUNetv2_find_best_configuration")
    missing_clis = [cli for cli in required_clis if shutil.which(cli) is None]
    if missing_clis:
        raise RuntimeError(f"Missing nnUNet CLIs: {', '.join(missing_clis)}")

    commands = build_nnunet_commands(cfg)
    table = Table(title="ECG Digitiser Training")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in [
        ("Preset", preset_path),
        ("Dataset Output Dir", dataset_output_dir),
        ("nnUNet Raw", nnunet_raw_dir),
        ("nnUNet Preprocessed", nnunet_preprocessed_dir),
        ("Model Dir", model_dir),
        ("Commands", len(commands)),
    ]:
        table.add_row(field, str(value))
    console.print(table)

    command_results: list[dict[str, Any]] = []
    started_at = time.time()
    for command in commands:
        command_started = time.time()
        completed = run_command(command, env=env)
        command_results.append(
            {
                "command": command,
                "command_text": shell_join(command),
                "returncode": int(completed.returncode),
                "duration_sec": round(time.time() - command_started, 4),
                "stdout_tail": (completed.stdout or "")[-4000:],
                "stderr_tail": (completed.stderr or "")[-4000:],
            }
        )

    summary = {
        "preset_path": str(preset_path),
        "dataset_output_dir": str(dataset_output_dir),
        "dataset_name": dataset_name,
        "work_dir": str(work_dir),
        "nnunet_raw_dir": str(nnunet_raw_dir),
        "nnunet_preprocessed_dir": str(nnunet_preprocessed_dir),
        "model_dir": str(model_dir),
        "nnunet_results_dir": str(nnunet_results_dir),
        "duration_sec": round(time.time() - started_at, 4),
        "commands": command_results,
    }
    write_json(work_dir / "run_summary.json", summary)
    (work_dir / "commands.json").write_text(json.dumps(command_results, indent=2) + "\n", encoding="utf-8")
    console.print(f"[green]Completed ECG digitiser training.[/green] Summary: {work_dir / 'run_summary.json'}")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_train_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
