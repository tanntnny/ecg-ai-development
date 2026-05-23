from __future__ import annotations

import argparse
import importlib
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
from src.pipeline.ecg_digitiser_support import (
    StageProgressTracker,
    default_python,
    normalize_path,
    run_command,
    shell_join,
    utc_now_iso,
    write_json,
)


DEFAULT_DIGITISER_REPO_DIR = "external/ECG-Digitiser"
DEFAULT_NNUNET_DIR = f"{DEFAULT_DIGITISER_REPO_DIR}/nnUNet"
TRAIN_HEARTBEAT_INTERVAL_SEC = 30.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the ECG digitiser nnUNet model from a TOML preset.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_train_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    return merge_stage_config(preset, "ecg_digitiser_train")


def required_nnunet_clis(cfg: dict[str, Any]) -> list[str]:
    required = [
        "nnUNetv2_plan_and_preprocess",
        "nnUNetv2_train",
    ]
    if bool(cfg.get("run_find_best_configuration", True)):
        required.append("nnUNetv2_find_best_configuration")
    return required


def resolve_trainer_name(cfg: dict[str, Any]) -> str:
    return str(cfg.get("trainer_name", "nnUNetTrainer"))


def resolve_nnunet_dir(cfg: dict[str, Any], project_root: Path) -> Path:
    repo_dir = normalize_path(cfg.get("repo_dir", DEFAULT_DIGITISER_REPO_DIR), project_root)
    if repo_dir is None:
        raise RuntimeError("repo_dir is required.")
    return repo_dir / "nnUNet"


def missing_nnunet_clis(required_clis: list[str]) -> list[str]:
    return [cli for cli in required_clis if shutil.which(cli) is None]


def build_install_nnunet_command(python_bin: str) -> str:
    return (
        f"PYTHON_BIN={python_bin} INSTALL_ROOT_REQUIREMENTS=1 "
        "INSTALL_NNUNET_LOCAL=1 bash scripts/install_project_requirements.sh"
    )


def build_verify_nnunet_command(python_bin: str) -> str:
    return f"PYTHON_BIN={python_bin} bash scripts/check_ecg_digitiser_train_env.sh"


def build_missing_nnunet_checkout_message(nnunet_dir: Path) -> str:
    return "\n".join(
        [
            f"Bundled nnUNet checkout not found: {nnunet_dir}",
            "Initialize the tracked submodule before installing the nnUNet CLIs:",
            "git submodule update --init --recursive",
        ]
    )


def build_missing_nnunet_clis_message(
    *,
    missing_clis: list[str],
    nnunet_dir: Path,
    python_bin: str,
) -> str:
    lines = [
        f"Missing nnUNet CLIs: {', '.join(missing_clis)}",
        f"Expected bundled nnUNet checkout: {nnunet_dir}",
        "Install the bundled nnUNet package in the same environment used for training:",
        build_install_nnunet_command(python_bin),
        "Verify the environment before rerunning the train job:",
        build_verify_nnunet_command(python_bin),
    ]
    if not nnunet_dir.is_dir():
        lines.extend(
            [
                "Bundled nnUNet checkout is missing:",
                build_missing_nnunet_checkout_message(nnunet_dir),
            ]
        )
    return "\n".join(lines)


def resolve_installed_nnunet_trainer(trainer_name: str) -> type[Any] | None:
    nnunetv2 = importlib.import_module("nnunetv2")
    recursive_find_python_class = importlib.import_module(
        "nnunetv2.utilities.find_class_by_name"
    ).recursive_find_python_class
    trainer_root = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer"
    return recursive_find_python_class(
        str(trainer_root),
        trainer_name,
        "nnunetv2.training.nnUNetTrainer",
    )


def build_missing_nnunet_trainer_message(*, trainer_name: str, nnunet_dir: Path) -> str:
    return "\n".join(
        [
            f"Missing nnUNet trainer: {trainer_name}",
            f"Expected bundled nnUNet checkout: {nnunet_dir}",
            "The configured trainer could not be resolved from the nnunetv2 package in the current environment.",
            "This usually means the preset and bundled nnUNet checkout are out of sync.",
            "If this is a custom smoke/debug trainer, make sure the vendored nnUNet changes are present in this checkout.",
        ]
    )


def validate_nnunet_trainer_available(cfg: dict[str, Any], project_root: Path) -> type[Any]:
    trainer_name = resolve_trainer_name(cfg)
    nnunet_dir = resolve_nnunet_dir(cfg, project_root)
    try:
        trainer_class = resolve_installed_nnunet_trainer(trainer_name)
    except Exception as exc:  # pragma: no cover - defensive path for broken installs
        raise RuntimeError(
            "\n".join(
                [
                    f"Unable to resolve nnUNet trainer: {trainer_name}",
                    f"Expected bundled nnUNet checkout: {nnunet_dir}",
                    f"Import error while loading nnunetv2: {exc}",
                ]
            )
        ) from exc
    if trainer_class is None:
        raise RuntimeError(
            build_missing_nnunet_trainer_message(
                trainer_name=trainer_name,
                nnunet_dir=nnunet_dir,
            )
        )
    return trainer_class


def build_nnunet_commands(cfg: dict[str, Any]) -> list[list[str]]:
    dataset_id = str(cfg["dataset_id"])
    configuration = str(cfg.get("configuration", "2d"))
    trainer_name = resolve_trainer_name(cfg)
    plans_name = str(cfg.get("plans_name", "nnUNetPlans"))
    verify_dataset_integrity = bool(cfg.get("verify_dataset_integrity", True))
    clean = bool(cfg.get("clean", False))
    continue_training = bool(cfg.get("continue_training", False))
    pretrained_weights = str(cfg.get("pretrained_weights", "")).strip()
    device = str(cfg.get("device", "")).strip()
    folds = [str(fold) for fold in cfg.get("folds", [0])]

    if continue_training and pretrained_weights:
        raise ValueError("continue_training and pretrained_weights cannot both be enabled.")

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
        if pretrained_weights:
            train_cmd.extend(["-pretrained_weights", pretrained_weights])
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


def resolve_pretrained_weights_path(cfg: dict[str, Any], project_root: Path) -> Path | None:
    return normalize_path(cfg.get("pretrained_weights"), project_root)


def resolve_splits_file_path(cfg: dict[str, Any], project_root: Path) -> Path | None:
    return normalize_path(cfg.get("splits_file"), project_root)


def install_splits_file(*, splits_file: Path, nnunet_preprocessed_dir: Path, dataset_name: str) -> Path:
    dataset_preprocessed_dir = nnunet_preprocessed_dir / dataset_name
    dataset_preprocessed_dir.mkdir(parents=True, exist_ok=True)
    target_path = dataset_preprocessed_dir / "splits_final.json"
    shutil.copy2(splits_file, target_path)
    return target_path


def build_progress_stage_names(commands: list[list[str]]) -> list[str]:
    stage_names = ["validate_environment"]
    train_index = 0
    for command in commands:
        executable = command[0]
        if executable == "nnUNetv2_plan_and_preprocess":
            stage_names.append("plan_and_preprocess")
        elif executable == "nnUNetv2_train":
            fold = command[3] if len(command) > 3 else str(train_index)
            stage_names.append(f"train_fold_{fold}")
            train_index += 1
        elif executable == "nnUNetv2_find_best_configuration":
            stage_names.append("find_best_configuration")
        else:
            stage_names.append(f"command_{len(stage_names)}")
    stage_names.append("write_summary")
    return stage_names


def should_stream_command(command: list[str]) -> bool:
    return bool(command) and command[0] == "nnUNetv2_train"


def resolve_nnunet_compile_env(cfg: dict[str, Any]) -> str | None:
    raw_value = cfg.get("nnunet_compile")
    if raw_value is None:
        return None
    return "true" if bool(raw_value) else "false"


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
    pretrained_weights_path = resolve_pretrained_weights_path(cfg, project_root)
    splits_file_path = resolve_splits_file_path(cfg, project_root)
    nnunet_results_dir = model_dir / "nnUNet_results"
    nnunet_preprocessed_dir.mkdir(parents=True, exist_ok=True)
    nnunet_results_dir.mkdir(parents=True, exist_ok=True)
    if pretrained_weights_path is not None and not pretrained_weights_path.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {pretrained_weights_path}")
    if splits_file_path is not None and not splits_file_path.is_file():
        raise FileNotFoundError(f"Custom splits file not found: {splits_file_path}")

    env = os.environ.copy()
    env["nnUNet_raw"] = str(nnunet_raw_dir)
    env["nnUNet_preprocessed"] = str(nnunet_preprocessed_dir)
    env["nnUNet_results"] = str(nnunet_results_dir)
    nnunet_compile = resolve_nnunet_compile_env(cfg)
    if nnunet_compile is not None:
        env["nnUNet_compile"] = nnunet_compile
    if pretrained_weights_path is not None and "TORCH_FORCE_WEIGHTS_ONLY_LOAD" not in env:
        env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    required_clis = required_nnunet_clis(cfg)
    nnunet_dir = resolve_nnunet_dir(cfg, project_root)
    commands = build_nnunet_commands(cfg)
    stage_names = build_progress_stage_names(commands)
    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow="train_ecg_digitiser",
        stage_names=stage_names,
        console=console,
        metadata={
            "dataset_name": dataset_name,
            "dataset_output_dir": dataset_output_dir,
            "preset_path": preset_path,
        },
    )

    missing_clis = missing_nnunet_clis(required_clis)
    if missing_clis:
        error = RuntimeError(
            build_missing_nnunet_clis_message(
                missing_clis=missing_clis,
                nnunet_dir=nnunet_dir,
                python_bin=default_python(),
            )
        )
        tracker.start_stage("validate_environment", detail={"required_clis": required_clis})
        tracker.fail_stage("validate_environment", error)
        raise error

    table = Table(title="ECG Digitiser Training")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in [
        ("Preset", preset_path),
        ("Dataset Output Dir", dataset_output_dir),
        ("nnUNet Raw", nnunet_raw_dir),
        ("nnUNet Preprocessed", nnunet_preprocessed_dir),
        ("Model Dir", model_dir),
        ("Pretrained Weights", pretrained_weights_path or ""),
        ("Splits File", splits_file_path or ""),
        ("Commands", len(commands)),
    ]:
        table.add_row(field, str(value))
    console.print(table)

    command_results: list[dict[str, Any]] = []
    started_at = time.time()
    tracker.run_stage(
        "validate_environment",
        lambda: {
            "required_clis": required_clis,
            "trainer_name": resolve_trainer_name(cfg),
            "trainer_class": validate_nnunet_trainer_available(cfg, project_root).__name__,
            "nnUNet_raw": env["nnUNet_raw"],
            "nnUNet_preprocessed": env["nnUNet_preprocessed"],
            "nnUNet_results": env["nnUNet_results"],
            "pretrained_weights": str(pretrained_weights_path) if pretrained_weights_path is not None else "",
            "splits_file": str(splits_file_path) if splits_file_path is not None else "",
        },
    )

    command_stage_names = stage_names[1:-1]
    for command, stage_name in zip(commands, command_stage_names, strict=False):
        command_started = time.time()
        stream_output = should_stream_command(command)

        def run_current_command(current_command: list[str] = command, current_stage: str = stage_name):
            def heartbeat() -> None:
                tracker.update_stage(
                    current_stage,
                    detail={
                        "heartbeat": {
                            "last_heartbeat_at": utc_now_iso(),
                            "elapsed_sec": round(time.time() - command_started, 1),
                        }
                    },
                )

            return run_command(
                current_command,
                env=env,
                stream_output=stream_output,
                heartbeat_interval_sec=TRAIN_HEARTBEAT_INTERVAL_SEC if stream_output else None,
                heartbeat=heartbeat if stream_output else None,
            )

        completed = tracker.run_stage(
            stage_name,
            run_current_command,
            detail={"command": shell_join(command), "stream_output": stream_output},
        )
        command_results.append(
            {
                "stage": stage_name,
                "command": command,
                "command_text": shell_join(command),
                "returncode": int(completed.returncode),
                "duration_sec": round(time.time() - command_started, 4),
                "stdout_tail": (completed.stdout or "")[-4000:],
                "stderr_tail": (completed.stderr or "")[-4000:],
            }
        )
        if command and command[0] == "nnUNetv2_plan_and_preprocess" and splits_file_path is not None:
            installed_splits_path = install_splits_file(
                splits_file=splits_file_path,
                nnunet_preprocessed_dir=nnunet_preprocessed_dir,
                dataset_name=dataset_name,
            )
            tracker.update_stage(
                stage_name,
                result={"installed_splits_file": str(installed_splits_path)},
                message=f"Installed custom splits file: {installed_splits_path}",
                style="green",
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
        "pretrained_weights": str(pretrained_weights_path) if pretrained_weights_path is not None else None,
        "splits_file": str(splits_file_path) if splits_file_path is not None else None,
        "duration_sec": round(time.time() - started_at, 4),
        "commands": command_results,
    }
    tracker.run_stage("write_summary", lambda: write_json(work_dir / "run_summary.json", summary))
    (work_dir / "commands.json").write_text(json.dumps(command_results, indent=2) + "\n", encoding="utf-8")
    tracker.complete_run(summary=summary)
    console.print(f"[green]Completed ECG digitiser training.[/green] Summary: {work_dir / 'run_summary.json'}")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_train_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
