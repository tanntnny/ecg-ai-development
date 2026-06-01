from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, run_command, shell_join, write_json
from src.utils.configs import PresetConfig
from src.utils.logging import build_check_table, print_kv


WORKFLOW_NAME = "train_digitiser"


def _resolve_project_root() -> Path:
    return Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))


def _table(console: Console, rows: list[tuple[str, Any]]) -> None:
    table = Table(title="ECG Digitiser nnU-Net Training")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def _parse_dataset_id(dataset_name: str, explicit_id: Any) -> int:
    if explicit_id not in (None, ""):
        return int(explicit_id)
    if not dataset_name.startswith("Dataset"):
        raise RuntimeError("dataset_name must start with 'Dataset' when dataset_id is not provided.")
    prefix = dataset_name.split("_", 1)[0]
    return int(prefix.replace("Dataset", ""))


def _resolve_model_checkpoint(model_root: Path, dataset_name: str, trainer_name: str, plans_name: str, configuration: str, fold: str) -> Path:
    fold_name = "fold_all" if str(fold) == "all" else f"fold_{fold}"
    return (
        model_root
        / "nnUNet_results"
        / dataset_name
        / f"{trainer_name}__{plans_name}__{configuration}"
        / fold_name
        / "checkpoint_final.pth"
    )


def _existing_ancestor(path: Path) -> Path | None:
    for candidate in [path, *path.parents]:
        if candidate.exists():
            return candidate
    return None


def _resolve_pretrained_weights(pretrained_weights: Path | None) -> tuple[Path | None, str | None]:
    if pretrained_weights is None:
        return None, None
    if pretrained_weights.is_file():
        return pretrained_weights, None

    search_root = _existing_ancestor(pretrained_weights.parent)
    if search_root is None or not search_root.is_dir():
        return pretrained_weights, "configured path does not exist and no existing parent directory was found"

    matches = sorted(search_root.rglob(pretrained_weights.name))
    if len(matches) == 1:
        return matches[0], f"auto-resolved from missing configured path via search under {search_root}"
    if len(matches) > 1:
        preview = ", ".join(str(path) for path in matches[:3])
        if len(matches) > 3:
            preview = f"{preview}, ..."
        return (
            pretrained_weights,
            f"configured path is missing and {len(matches)} candidate checkpoints were found under {search_root}; examples: {preview}",
    )
    return pretrained_weights, f"configured path is missing and no matching checkpoint was found under {search_root}"


def _load_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _dataset_label_count(dataset_root: Path) -> int | None:
    dataset_json = _load_json_file(dataset_root / "dataset.json")
    if not isinstance(dataset_json, dict):
        return None
    labels = dataset_json.get("labels")
    if not isinstance(labels, dict) or not labels:
        return None
    return len(labels)


def _torch_load_checkpoint(path: Path) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _pretrained_segmentation_head_label_count(pretrained_weights: Path) -> tuple[int | None, str | None]:
    checkpoint = _torch_load_checkpoint(pretrained_weights)
    state_dict = checkpoint.get("network_weights")
    if not isinstance(state_dict, dict):
        return None, "checkpoint does not contain a network_weights state_dict"

    class_counts: set[int] = set()
    for key, value in state_dict.items():
        if ".seg_layers." not in key:
            continue
        shape = getattr(value, "shape", None)
        if shape is None or len(shape) == 0:
            continue
        class_counts.add(int(shape[0]))

    if not class_counts:
        return None, "checkpoint does not expose nnU-Net segmentation head tensors"
    if len(class_counts) != 1:
        counts = ", ".join(str(count) for count in sorted(class_counts))
        return None, f"checkpoint segmentation heads expose inconsistent class counts: {counts}"
    return next(iter(class_counts)), None


def _resolve_validation_summary_path_from_checkpoint(checkpoint_path: Path) -> Path:
    return checkpoint_path.parent / "validation" / "summary.json"


def _load_validation_foreground_summary(summary_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    payload = _load_json_file(summary_path)
    if payload is None:
        return None, f"validation summary not found at {summary_path}"
    foreground = payload.get("foreground_mean")
    if not isinstance(foreground, dict):
        return None, f"validation summary at {summary_path} does not contain a foreground_mean block"
    return foreground, None


def _metric_as_float(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if value is None:
        return None
    return float(value)


def _foreground_summary_is_all_background(metrics: dict[str, Any]) -> bool:
    dice = _metric_as_float(metrics, "Dice")
    n_pred = _metric_as_float(metrics, "n_pred")
    return dice == 0.0 and n_pred == 0.0


def _validation_summary_runtime_fields(summary_path: Path) -> dict[str, Any]:
    foreground, note = _load_validation_foreground_summary(summary_path)
    fields: dict[str, Any] = {
        "validation_summary_path": str(summary_path),
        "validation_summary_note": note,
        "validation_foreground_dice": None,
        "validation_foreground_n_pred": None,
        "validation_foreground_n_ref": None,
        "validation_predictions_all_empty": None,
    }
    if foreground is None:
        return fields
    fields["validation_summary_note"] = None
    fields["validation_foreground_dice"] = _metric_as_float(foreground, "Dice")
    fields["validation_foreground_n_pred"] = _metric_as_float(foreground, "n_pred")
    fields["validation_foreground_n_ref"] = _metric_as_float(foreground, "n_ref")
    fields["validation_predictions_all_empty"] = _foreground_summary_is_all_background(foreground)
    return fields


def _build_python_entry_command(cli_name: str, module_name: str, function_name: str) -> list[str]:
    cli_path = shutil.which(cli_name)
    if cli_path is not None:
        return [cli_path]
    return [
        sys.executable,
        "-c",
        f"from {module_name} import {function_name}; {function_name}()",
    ]


def _build_plan_and_preprocess_command(
    *,
    dataset_id: int,
    configuration: str,
    fingerprint_processes: int,
    preprocess_processes: int,
    verify_dataset_integrity: bool,
    clean: bool,
) -> list[str]:
    cmd = _build_python_entry_command(
        "nnUNetv2_plan_and_preprocess",
        "nnunetv2.experiment_planning.plan_and_preprocess_entrypoints",
        "plan_and_preprocess_entry",
    )
    cmd.extend(
        [
            "-d",
            str(dataset_id),
            "-c",
            configuration,
            "-npfp",
            str(fingerprint_processes),
            "-np",
            str(preprocess_processes),
        ]
    )
    if verify_dataset_integrity:
        cmd.append("--verify_dataset_integrity")
    if clean:
        cmd.append("--clean")
    return cmd


def _build_train_command(
    *,
    dataset_name_or_id: str,
    configuration: str,
    fold: str,
    trainer_name: str,
    plans_name: str,
    pretrained_weights: Path | None,
    num_gpus: int,
    device: str,
    continue_training: bool,
    use_compressed: bool,
    disable_checkpointing: bool,
) -> list[str]:
    if continue_training and pretrained_weights is not None:
        raise RuntimeError("nnU-Net does not allow `continue_training` and `pretrained_weights` together.")
    cmd = _build_python_entry_command(
        "nnUNetv2_train",
        "nnunetv2.run.run_training",
        "run_training_entry",
    )
    cmd.extend(
        [
            str(dataset_name_or_id),
            configuration,
            str(fold),
            "-tr",
            trainer_name,
            "-p",
            plans_name,
            "-num_gpus",
            str(num_gpus),
            "-device",
            device,
        ]
    )
    if pretrained_weights is not None:
        cmd.extend(["-pretrained_weights", str(pretrained_weights)])
    if continue_training:
        cmd.append("--c")
    if use_compressed:
        cmd.append("--use_compressed")
    if disable_checkpointing:
        cmd.append("--disable_checkpointing")
    return cmd


def _ensure_raw_dataset_link(raw_root: Path, dataset_root: Path, dataset_name: str) -> Path:
    raw_root.mkdir(parents=True, exist_ok=True)
    target = raw_root / dataset_name
    if target.exists():
        if target.resolve() == dataset_root.resolve():
            return target
        if target.is_symlink() or target.is_file():
            target.unlink()
        else:
            raise RuntimeError(f"Raw dataset target already exists and is not the requested dataset: {target}")
    target.symlink_to(dataset_root.resolve(), target_is_directory=True)
    return target


def _build_train_env(
    *,
    base_env: dict[str, str],
    vendored_nnunet_root: Path,
    raw_root: Path,
    preprocessed_root: Path,
    results_root: Path,
    default_processes: int,
    da_processes: int,
) -> dict[str, str]:
    env = dict(base_env)
    vendored_root_text = str(vendored_nnunet_root.resolve())
    pythonpath_parts = [part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part]
    if vendored_root_text not in pythonpath_parts:
        pythonpath_parts.insert(0, vendored_root_text)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    env["nnUNet_raw"] = str(raw_root.resolve())
    env["nnUNet_preprocessed"] = str(preprocessed_root.resolve())
    env["nnUNet_results"] = str(results_root.resolve())
    env["nnUNet_def_n_proc"] = str(default_processes)
    env["nnUNet_n_proc_DA"] = str(da_processes)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return env


def _preflight_table(
    *,
    dataset_root: Path,
    dataset_name: str,
    fold: str,
    raw_root: Path,
    preprocessed_root: Path,
    results_root: Path,
    vendored_nnunet_root: Path,
    pretrained_weights: Path | None,
    pretrained_weights_note: str | None = None,
    require_matching_pretrained_seg_heads: bool = False,
) -> pd.DataFrame:
    requires_stable_split = str(fold) != "all"
    rows = [
        {"check": "dataset_root_exists", "ok": dataset_root.is_dir(), "value": str(dataset_root), "detail": ""},
        {"check": "dataset_json_exists", "ok": (dataset_root / "dataset.json").is_file(), "value": str(dataset_root / "dataset.json"), "detail": ""},
        {"check": "imagesTr_exists", "ok": (dataset_root / "imagesTr").is_dir(), "value": str(dataset_root / "imagesTr"), "detail": ""},
        {"check": "labelsTr_exists", "ok": (dataset_root / "labelsTr").is_dir(), "value": str(dataset_root / "labelsTr"), "detail": ""},
        {
            "check": "splits_final_exists",
            "ok": (dataset_root / "splits_final.json").is_file() if requires_stable_split else True,
            "value": str(dataset_root / "splits_final.json"),
            "detail": (
                "Needed for a stable train/val fold when fine-tuning extracted-ecg-v2."
                if requires_stable_split
                else "Optional for fold=all pretraining; nnU-Net can train on the full dataset without an explicit split file."
            ),
        },
        {"check": "vendored_nnunet_exists", "ok": vendored_nnunet_root.is_dir(), "value": str(vendored_nnunet_root), "detail": ""},
        {"check": "nnunet_raw_parent", "ok": raw_root.parent.exists() or raw_root.exists(), "value": str(raw_root), "detail": f"Dataset will be exposed as {raw_root / dataset_name}"},
        {"check": "nnunet_preprocessed_dir", "ok": True, "value": str(preprocessed_root), "detail": "Will be created if missing."},
        {"check": "nnunet_results_dir", "ok": True, "value": str(results_root), "detail": "Will be created if missing."},
    ]
    if pretrained_weights is not None:
        pretrained_weights_exists = pretrained_weights.is_file()
        rows.append(
            {
                "check": "pretrained_weights_exists",
                "ok": pretrained_weights_exists,
                "value": str(pretrained_weights),
                "detail": (
                    "Expected nnU-Net PTB-XL checkpoint used for initialization."
                    if pretrained_weights_note is None
                    else f"Expected nnU-Net PTB-XL checkpoint used for initialization. Resolver note: {pretrained_weights_note}"
                ),
            }
        )
        if pretrained_weights_exists:
            dataset_labels = _dataset_label_count(dataset_root)
            checkpoint_labels, checkpoint_note = _pretrained_segmentation_head_label_count(pretrained_weights)
            labels_match = dataset_labels is not None and checkpoint_labels is not None and dataset_labels == checkpoint_labels
            if checkpoint_note is not None:
                detail = f"Unable to validate checkpoint segmentation heads: {checkpoint_note}"
            elif dataset_labels is None:
                detail = "Unable to validate checkpoint segmentation heads because dataset.json labels could not be parsed."
            else:
                detail = f"dataset.json labels={dataset_labels}; checkpoint segmentation head classes={checkpoint_labels}"
            if not labels_match and checkpoint_note is None and dataset_labels is not None:
                if require_matching_pretrained_seg_heads:
                    detail += " Required a matching label-space checkpoint for this preset."
                else:
                    detail += " Proceeding because require_matching_pretrained_seg_heads is disabled."
            rows.append(
                {
                    "check": "pretrained_seg_head_classes_match",
                    "ok": labels_match if require_matching_pretrained_seg_heads else checkpoint_note is None,
                    "value": str(pretrained_weights),
                    "detail": detail,
                }
            )
            validation_summary_path = _resolve_validation_summary_path_from_checkpoint(pretrained_weights)
            foreground_summary, foreground_note = _load_validation_foreground_summary(validation_summary_path)
            collapsed = foreground_summary is not None and _foreground_summary_is_all_background(foreground_summary)
            if foreground_summary is None:
                validation_detail = (
                    "Unable to validate pretrained checkpoint predictions before fine-tuning. "
                    f"{foreground_note}"
                )
            else:
                dice = _metric_as_float(foreground_summary, "Dice")
                n_pred = _metric_as_float(foreground_summary, "n_pred")
                n_ref = _metric_as_float(foreground_summary, "n_ref")
                validation_detail = (
                    f"foreground_mean Dice={dice}; n_pred={n_pred}; n_ref={n_ref}"
                )
                if collapsed:
                    validation_detail += " Collapsed all-background checkpoint; do not use for fine-tuning."
            rows.append(
                {
                    "check": "pretrained_validation_not_collapsed",
                    "ok": not collapsed,
                    "value": str(validation_summary_path),
                    "detail": validation_detail,
                }
            )
        rows.append(
            {
                "check": "pretrained_validation_summary_checked",
                "ok": pretrained_weights_exists,
                "value": str(pretrained_weights),
                "detail": "Checkpoint must exist before pretrained validation summary can be inspected.",
            }
        )
    return pd.DataFrame(rows)


def _assert_preflight(preflight_df: pd.DataFrame) -> None:
    failing = preflight_df[~preflight_df["ok"]]
    if not failing.empty:
        raise RuntimeError(
            "nnU-Net training preflight failed.\n"
            + failing[["check", "value", "detail"]].to_string(index=False)
        )


def run(cfg: PresetConfig) -> None:
    console = Console()
    project_root = _resolve_project_root()
    runtime_output_dir = Path(cfg.runtime.output_dir).resolve()
    runtime_output_dir.mkdir(parents=True, exist_ok=True)

    params = dict(cfg.train.params)

    dataset_root = normalize_path(params.get("dataset_root") or cfg.data.params.get("dataset_root"), project_root)
    repo_dir = normalize_path(params.get("repo_dir", "external/ECG-Digitiser"), project_root)
    if dataset_root is None or repo_dir is None:
        raise RuntimeError("dataset_root and repo_dir are required for nnU-Net training.")
    dataset_name = str(params.get("dataset_name") or dataset_root.name)
    dataset_id = _parse_dataset_id(dataset_name, params.get("dataset_id"))
    model_root = normalize_path(params.get("model_dir"), project_root) or (runtime_output_dir / "model")
    raw_root = normalize_path(params.get("nnunet_raw"), project_root) or dataset_root.parent
    preprocessed_root = normalize_path(params.get("nnunet_preprocessed"), project_root) or (model_root / "nnUNet_preprocessed")
    results_root = normalize_path(params.get("nnunet_results"), project_root) or (model_root / "nnUNet_results")
    configuration = str(params.get("configuration", "2d"))
    fold = str(params.get("fold", "0"))
    trainer_name = str(params.get("trainer_name", "nnUNetTrainer"))
    plans_name = str(params.get("plans_name", "nnUNetPlans"))
    verify_dataset_integrity = bool(params.get("verify_dataset_integrity", True))
    clean = bool(params.get("clean", False))
    run_plan_and_preprocess = bool(params.get("plan_and_preprocess", True))
    continue_training = bool(params.get("continue_training", False))
    use_compressed = bool(params.get("use_compressed", False))
    disable_checkpointing = bool(params.get("disable_checkpointing", False))
    device = str(params.get("device", "cuda"))
    num_gpus = int(params.get("num_gpus", 1))
    fingerprint_processes = max(1, int(params.get("fingerprint_processes", 8)))
    preprocess_processes = max(1, int(params.get("preprocess_processes", 8)))
    da_processes = max(1, int(params.get("da_processes", 8)))
    pretrained_weights = normalize_path(params.get("pretrained_weights"), project_root)
    pretrained_weights, pretrained_weights_note = _resolve_pretrained_weights(pretrained_weights)
    require_matching_pretrained_seg_heads = bool(params.get("require_matching_pretrained_seg_heads", False))
    vendored_nnunet_root = repo_dir / "nnUNet"

    _table(
        console,
        [
            ("Preset", cfg.id),
            ("Dataset Root", dataset_root),
            ("Dataset Name", dataset_name),
            ("Dataset ID", dataset_id),
            ("Model Root", model_root),
            ("Configuration", configuration),
            ("Fold", fold),
            ("Trainer", trainer_name),
            ("Plans", plans_name),
            ("Device", device),
            ("Num GPUs", num_gpus),
            ("Fingerprint Processes", fingerprint_processes),
            ("Preprocess Processes", preprocess_processes),
            ("DA Processes", da_processes),
            ("Pretrained Weights", pretrained_weights or "disabled"),
            ("Pretrained Weights Note", pretrained_weights_note or "configured path used"),
            ("Require Matching Pretrained Seg Heads", require_matching_pretrained_seg_heads),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=runtime_output_dir,
        workflow=WORKFLOW_NAME,
        stage_names=["preflight", "link_raw_dataset", "plan_and_preprocess", "train_nnunet", "write_summary"],
        console=console,
        metadata={
            "dataset_root": str(dataset_root),
            "dataset_name": dataset_name,
            "dataset_id": dataset_id,
            "model_root": str(model_root),
            "configuration": configuration,
            "fold": fold,
            "trainer_name": trainer_name,
            "plans_name": plans_name,
            "fingerprint_processes": fingerprint_processes,
            "preprocess_processes": preprocess_processes,
            "da_processes": da_processes,
            "pretrained_weights": str(pretrained_weights) if pretrained_weights is not None else None,
            "require_matching_pretrained_seg_heads": require_matching_pretrained_seg_heads,
        },
    )

    model_root.mkdir(parents=True, exist_ok=True)
    preprocessed_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    preflight_df = _preflight_table(
        dataset_root=dataset_root,
        dataset_name=dataset_name,
        fold=fold,
        raw_root=raw_root,
        preprocessed_root=preprocessed_root,
        results_root=results_root,
        vendored_nnunet_root=vendored_nnunet_root,
        pretrained_weights=pretrained_weights,
        pretrained_weights_note=pretrained_weights_note,
        require_matching_pretrained_seg_heads=require_matching_pretrained_seg_heads,
    )
    console.print(build_check_table("nnU-Net Train Preflight", preflight_df.to_dict("records")))
    tracker.run_stage("preflight", lambda: preflight_df.to_dict("records"))
    _assert_preflight(preflight_df)

    env = _build_train_env(
        base_env=os.environ,
        vendored_nnunet_root=vendored_nnunet_root,
        raw_root=raw_root,
        preprocessed_root=preprocessed_root,
        results_root=results_root,
        default_processes=max(fingerprint_processes, preprocess_processes),
        da_processes=da_processes,
    )

    raw_dataset_link = tracker.run_stage(
        "link_raw_dataset",
        lambda: {"raw_dataset_link": str(_ensure_raw_dataset_link(raw_root, dataset_root, dataset_name).resolve())},
        detail={"raw_root": raw_root, "dataset_name": dataset_name},
    )

    if run_plan_and_preprocess:
        plan_and_preprocess_command = _build_plan_and_preprocess_command(
            dataset_id=dataset_id,
            configuration=configuration,
            fingerprint_processes=fingerprint_processes,
            preprocess_processes=preprocess_processes,
            verify_dataset_integrity=verify_dataset_integrity,
            clean=clean,
        )
        tracker.run_stage(
            "plan_and_preprocess",
            lambda: {
                "command": shell_join(plan_and_preprocess_command),
                "raw_root": str(raw_root),
                "preprocessed_root": str(preprocessed_root),
                "results_root": str(results_root),
                "completed": run_command(
                    plan_and_preprocess_command,
                    env=env,
                    stream_output=True,
                ).returncode
                == 0,
            },
            detail={"command": shell_join(plan_and_preprocess_command)},
        )
    else:
        tracker.skip_stage(
            "plan_and_preprocess",
            detail={"reason": "disabled_by_preset"},
            result={"completed": False},
        )

    train_command = _build_train_command(
        dataset_name_or_id=str(dataset_id),
        configuration=configuration,
        fold=fold,
        trainer_name=trainer_name,
        plans_name=plans_name,
        pretrained_weights=pretrained_weights,
        num_gpus=num_gpus,
        device=device,
        continue_training=continue_training,
        use_compressed=use_compressed,
        disable_checkpointing=disable_checkpointing,
    )
    expected_checkpoint = _resolve_model_checkpoint(model_root, dataset_name, trainer_name, plans_name, configuration, fold)
    train_result = tracker.run_stage(
        "train_nnunet",
        lambda: {
            "command": shell_join(train_command),
            "expected_checkpoint": str(expected_checkpoint),
            "completed": run_command(
                train_command,
                env=env,
                stream_output=True,
            ).returncode
            == 0,
        },
        detail={"command": shell_join(train_command)},
    )
    validation_summary_path = _resolve_validation_summary_path_from_checkpoint(expected_checkpoint)

    summary = {
        "dataset_root": str(dataset_root),
        "dataset_name": dataset_name,
        "dataset_id": dataset_id,
        "model_dir": str(model_root),
        "nnUNet_raw": str(raw_root),
        "nnUNet_preprocessed": str(preprocessed_root),
        "nnUNet_results": str(results_root),
        "raw_dataset_link": raw_dataset_link.get("raw_dataset_link"),
        "train_command": shell_join(train_command),
        "expected_checkpoint": str(expected_checkpoint),
        "expected_checkpoint_exists": expected_checkpoint.is_file(),
        "train_completed": bool(train_result.get("completed")),
    }
    summary.update(_validation_summary_runtime_fields(validation_summary_path))
    tracker.run_stage("write_summary", lambda: write_json(runtime_output_dir / "run_summary.json", summary))
    tracker.complete_run(summary=summary)
    print_kv(
        "workflow.summary",
        {"workflow": WORKFLOW_NAME, "summary_path": runtime_output_dir / "run_summary.json"},
        style="green",
        target_console=console,
    )
    if summary.get("validation_predictions_all_empty") is True:
        raise RuntimeError(
            "nnU-Net validation collapsed to all-background predictions.\n"
            f"Checkpoint: {expected_checkpoint}\n"
            f"Validation summary: {validation_summary_path}"
        )
