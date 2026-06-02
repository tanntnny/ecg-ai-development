from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from collections import deque
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import rootutils
import torch
from rich.console import Console
from rich.table import Table
from torchvision.io import write_png
import wfdb

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.evals.ecg_digitiser import (
    SUPPORTED_EXTENSIONS,
    assert_preflight_ready,
    find_model_weight_files,
    natural_sort_key,
    resolve_model_dir,
    sort_paths,
)
from src.hybrid_ecg_digitiser import (
    DEFAULT_SIGNAL_SAMPLES,
    ensure_dense_waveforms,
    lead_metadata_rows,
    lead_order_from_mapping,
    signals_to_dense_matrix,
)
from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.ecg_digitiser_crop_and_rotate import build_crop_and_rotate_config, crop_and_rotate_image
from src.pipeline.ecg_digitiser_support import (
    StageProgressTracker,
    normalize_path,
    run_command,
    shell_join,
    write_json,
)
from src.pipeline.segmentation_trace import (
    build_trace_config,
    build_trace_debug_config,
    extract_waveforms_from_segmentation_mask,
)
from src.utils.logging import build_check_table, print_kv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run batched ECG-Digitiser inference from a TOML preset."
    )
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_inference_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    return merge_stage_config(preset, "ecg_digitiser_batch")


def sanitize_filename_token(value: str) -> str:
    import re

    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return sanitized or "image"


def build_case_id(index: int, stem: str) -> str:
    return f"{index:05d}_{sanitize_filename_token(stem)}"


def case_id_from_prepared_name(name: str) -> str:
    stem = Path(name).stem
    if stem.endswith("_0000"):
        return stem[:-5]
    return stem


def pil_rgb_to_tensor(image: Image.Image) -> torch.Tensor:
    rgb = image.convert("RGB")
    array = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def grayscale_to_tensor(image: Image.Image) -> torch.Tensor:
    gray = image.convert("L")
    array = np.asarray(gray, dtype=np.uint8)
    return torch.from_numpy(array).unsqueeze(0).contiguous()


def infer_channel_count(image: Image.Image) -> int:
    return len(image.getbands())


def summarize_input_channels(image_dir: Path, *, max_samples: int = 16) -> dict[int, int]:
    counts: dict[int, int] = {}
    files = sort_paths(
        [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS],
        sort_by="name",
    )
    for image_path in files[:max_samples]:
        with Image.open(image_path) as image:
            channel_count = infer_channel_count(image)
        counts[channel_count] = counts.get(channel_count, 0) + 1
    return counts


def load_expected_model_channels(model_dir: Path, dataset_name: str) -> int | None:
    candidate_paths = [
        model_dir.parent / "nnUNet_preprocessed" / dataset_name / "dataset.json",
        model_dir / "nnUNet_preprocessed" / dataset_name / "dataset.json",
    ]
    results_root = model_dir / "nnUNet_results" / dataset_name
    if results_root.is_dir():
        candidate_paths.extend(sorted(results_root.glob("*/dataset.json")))

    dataset_json_path = next((path for path in candidate_paths if path.is_file()), None)
    if dataset_json_path is None:
        return None

    payload = json.loads(dataset_json_path.read_text())
    channel_names = payload.get("channel_names")
    if isinstance(channel_names, dict):
        return len(channel_names)
    return None


def compute_batch_preflight_table(
    *,
    input_image_dir: Path,
    model_dir: Path,
    model_results_dir: Path,
    helper_module_path: Path,
    dataset_name: str,
) -> pd.DataFrame:
    weight_files = find_model_weight_files(model_results_dir)
    nnunet_predict_command = resolve_nnunet_predict_command()
    preflight_df = pd.DataFrame(
        [
            {"check": "input_image_dir_exists", "ok": input_image_dir.exists(), "value": str(input_image_dir), "detail": ""},
            {"check": "helper_module_exists", "ok": helper_module_path.exists(), "value": str(helper_module_path), "detail": ""},
            {"check": "model_dir_exists", "ok": model_dir.exists(), "value": str(model_dir), "detail": ""},
            {"check": "model_results_dir_exists", "ok": model_results_dir.exists(), "value": str(model_results_dir), "detail": ""},
            {
                "check": "model_weight_files_found",
                "ok": len(weight_files) > 0,
                "value": len(weight_files),
                "detail": str(weight_files[0]) if weight_files else "No .pth files found under nnUNet_results",
            },
            {
                "check": "nnunet_predict_available",
                "ok": nnunet_predict_command is not None,
                "value": shell_join(nnunet_predict_command) if nnunet_predict_command is not None else "missing",
                "detail": (
                    "Uses nnUNetv2_predict when on PATH, otherwise falls back to "
                    "`python -m nnunetv2.inference.predict_from_raw_data`. "
                    "If missing, run `uv sync` in the repo checkout or install the vendored "
                    "`external/ECG-Digitiser/nnUNet` package into the active environment."
                ),
            },
        ]
    )
    expected_model_channels = load_expected_model_channels(model_dir, dataset_name)
    input_channel_counts = summarize_input_channels(input_image_dir)
    staged_channel_count = 1
    extra_rows = pd.DataFrame(
        [
            {
                "check": "model_expected_input_channels",
                "ok": expected_model_channels is not None,
                "value": expected_model_channels if expected_model_channels is not None else "unknown",
                "detail": f"Derived from {model_dir.parent / 'nnUNet_preprocessed' / dataset_name / 'dataset.json'}",
            },
            {
                "check": "input_sample_channels_before_staging",
                "ok": bool(input_channel_counts),
                "value": ", ".join(f"{channels}ch:{count}" for channels, count in sorted(input_channel_counts.items())) or "none",
                "detail": "Sampled up to 16 source images before staging.",
            },
            {
                "check": "staged_channels_match_model",
                "ok": expected_model_channels is not None and expected_model_channels == staged_channel_count,
                "value": staged_channel_count,
                "detail": "Batch staging rotates source images, then writes single-channel grayscale PNGs for nnUNet.",
            },
        ]
    )
    return pd.concat([preflight_df, extra_rows], ignore_index=True)


def load_digitize_helper_module(repo_dir: Path | None = None) -> ModuleType:
    _ = repo_dir
    from src import ecg_digitiser_helper

    return ecg_digitiser_helper


def resolve_nnunet_predict_command() -> list[str] | None:
    cli_path = shutil.which("nnUNetv2_predict")
    if cli_path is not None:
        return [cli_path]

    module_spec = _find_nnunet_predict_module()
    if module_spec is not None:
        return [
            sys.executable,
            "-c",
            "from nnunetv2.inference.predict_from_raw_data import predict_entry_point; predict_entry_point()",
        ]
    return None


def _find_nnunet_predict_module():
    try:
        module_spec = importlib.util.find_spec("nnunetv2.inference.predict_from_raw_data")
    except ModuleNotFoundError:
        module_spec = None
    if module_spec is not None:
        return module_spec

    vendored_root = _ensure_vendored_nnunet_on_path()
    if vendored_root is None:
        return None

    try:
        return importlib.util.find_spec("nnunetv2.inference.predict_from_raw_data")
    except ModuleNotFoundError:
        return None


def _ensure_vendored_nnunet_on_path() -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    vendored_root = repo_root / "external" / "ECG-Digitiser" / "nnUNet"
    package_root = vendored_root / "nnunetv2"
    if not package_root.is_dir():
        return None

    vendored_root_text = str(vendored_root)
    if vendored_root_text not in sys.path:
        sys.path.insert(0, vendored_root_text)

    pythonpath_parts = [part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part]
    if vendored_root_text not in pythonpath_parts:
        pythonpath_parts.insert(0, vendored_root_text)
        os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    return vendored_root


def load_hybrid_refiner_bundle(checkpoint_path: Path, device_text: str) -> dict[str, Any]:
    from src.models.hybrid_ecg_digitiser_module import HybridEcgDigitiserLitModule

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Hybrid refiner checkpoint not found: {checkpoint_path}")
    device = torch.device(device_text if str(device_text).strip() else "cpu")
    module = HybridEcgDigitiserLitModule.load_from_checkpoint(str(checkpoint_path), map_location=device)
    module.eval()
    module.to(device)
    return {"module": module, "device": device}


def run_hybrid_refiner(
    *,
    bundle: dict[str, Any],
    provisional_waveform: np.ndarray,
    provisional_visibility: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    module = bundle["module"]
    device = bundle["device"]
    with torch.no_grad():
        refined, confidence = module(
            provisional_waveform=torch.from_numpy(np.asarray(provisional_waveform, dtype=np.float32)).unsqueeze(0).to(device),
            provisional_visibility=torch.from_numpy(np.asarray(provisional_visibility, dtype=np.float32)).unsqueeze(0).to(device),
        )
    return (
        refined.squeeze(0).detach().cpu().numpy().astype(np.float32),
        confidence.squeeze(0).detach().cpu().numpy().astype(np.float32),
    )


def collect_input_inventory(
    image_dir: Path,
    *,
    image_prefixes: tuple[str, ...] | list[str] = (),
    sort_by: str = "name",
) -> pd.DataFrame:
    files = [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS]
    files = sort_paths(files, sort_by=sort_by)
    prefixes = tuple(str(prefix).strip() for prefix in image_prefixes if str(prefix).strip())
    rows: list[dict[str, Any]] = []
    for image_path in files:
        stem = image_path.stem
        if prefixes and not any(stem.startswith(prefix) for prefix in prefixes):
            continue
        rows.append(
            {
                "image_stem": stem,
                "image_name": image_path.name,
                "source_path": str(image_path.resolve()),
            }
        )
    return pd.DataFrame(rows)


def query_gpu_snapshot(device_text: str) -> dict[str, Any] | None:
    if not str(device_text).startswith("cuda"):
        return None
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return {"available": False, "detail": (completed.stderr or completed.stdout or "").strip()}

    rows: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "memory_total_mb": int(parts[2]),
                "memory_used_mb": int(parts[3]),
                "utilization_gpu_pct": int(parts[4]),
            }
        )
    return {"available": True, "gpus": rows}


def build_stage_profile_summary(tracker: StageProgressTracker) -> dict[str, Any]:
    return {
        stage["name"]: {
            "status": stage["status"],
            "duration_sec": stage["duration_sec"],
        }
        for stage in tracker.state["stages"]
    }


def stage_selected_inputs(
    inventory_df: pd.DataFrame,
    *,
    run_input_dir: Path,
    allow_failures: bool,
    helper_module: ModuleType,
    max_workers: int = 1,
    prepared_inputs: bool = False,
    crop_and_rotate_cfg: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> pd.DataFrame:
    if run_input_dir.exists() and not prepared_inputs:
        shutil.rmtree(run_input_dir)
    run_input_dir.mkdir(parents=True, exist_ok=True)

    total_rows = len(inventory_df)
    if total_rows == 0:
        raise RuntimeError("No input images were provided for staging.")

    if prepared_inputs:
        if run_input_dir.exists():
            shutil.rmtree(run_input_dir)
        run_input_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(inventory_df.to_dict("records"), start=1):
            source_path = Path(str(row["source_path"])).resolve()
            staged_path = (run_input_dir / source_path.name).resolve()
            shutil.copy2(source_path, staged_path)
            record = {
                **row,
                "record_id": case_id_from_prepared_name(str(row["image_name"])),
                "staged_image_name": staged_path.name,
                "staged_input_path": str(staged_path),
                "rotation_angle_deg": None,
                "alignment_source": None,
                "crop_and_rotate_applied": False,
                "status": "staged",
                "error": None,
            }
            rows.append(record)
            if progress_callback is not None:
                progress_callback(index, total_rows, record)
        return pd.DataFrame(rows)

    def stage_single_input(index: int, row: dict[str, Any]) -> dict[str, Any]:
        source_path = Path(str(row["source_path"]))
        case_id = build_case_id(index, str(row["image_stem"]))
        staged_name = f"{case_id}_0000.png"
        staged_path = (run_input_dir / staged_name).resolve()
        record = {
            **row,
            "record_id": case_id,
            "staged_image_name": staged_name,
            "staged_input_path": str(staged_path),
            "staging_index": index,
            "rotation_angle_deg": None,
            "alignment_source": None,
            "crop_and_rotate_applied": bool(crop_and_rotate_cfg and crop_and_rotate_cfg.get("enabled")),
            "status": "pending",
            "error": None,
        }
        try:
            with Image.open(source_path) as image:
                if crop_and_rotate_cfg and crop_and_rotate_cfg.get("enabled"):
                    staged_array, stage_meta = crop_and_rotate_image(
                        np.asarray(image.convert("RGB"), dtype=np.uint8),
                        helper_module=helper_module,
                        config=crop_and_rotate_cfg,
                    )
                    staged_tensor = torch.from_numpy(np.asarray(staged_array, dtype=np.uint8)).unsqueeze(0).contiguous()
                    rotation_angle = float(stage_meta["rotation_angle_deg"])
                    record["alignment_source"] = str(stage_meta["alignment_source"])
                else:
                    image_tensor = pil_rgb_to_tensor(image)
                    rotation_angle = float(
                        helper_module.get_rotation_angle(
                            image_tensor.permute(1, 2, 0).numpy().astype(np.uint8)
                        )
                    )
                    if np.isnan(rotation_angle):
                        rotation_angle = 0.0
                    staged_tensor = torch.from_numpy(
                        np.asarray(image.convert("L").rotate(rotation_angle, expand=True), dtype=np.uint8)
                    ).unsqueeze(0).contiguous()
                    record["alignment_source"] = "digitiser_helper"
            write_png(staged_tensor, str(staged_path))
            record["rotation_angle_deg"] = rotation_angle
            record["status"] = "staged"
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            if not allow_failures:
                raise
        return record

    rows_by_index: dict[int, dict[str, Any]] = {}
    completed_count = 0
    worker_count = max(1, min(int(max_workers), total_rows))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(stage_single_input, index, row): index
            for index, row in enumerate(inventory_df.to_dict("records"))
        }
        for future in as_completed(futures):
            record = future.result()
            rows_by_index[int(record["staging_index"])] = record
            completed_count += 1
            if progress_callback is not None:
                progress_callback(completed_count, total_rows, record)

    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    manifest_df = pd.DataFrame(rows)
    if "staging_index" in manifest_df.columns:
        manifest_df = manifest_df.drop(columns=["staging_index"])
    staged_count = int((manifest_df["status"] == "staged").sum()) if not manifest_df.empty else 0
    if staged_count == 0:
        raise RuntimeError("No images were successfully staged for batched inference.")
    return manifest_df


def infer_dataset_name(model_results_dir: Path) -> str:
    if not model_results_dir.exists():
        return "Dataset500_Signals"
    dataset_dirs = sorted([path for path in model_results_dir.iterdir() if path.is_dir()], key=lambda p: natural_sort_key(p.name))
    if len(dataset_dirs) == 1:
        return dataset_dirs[0].name
    return "Dataset500_Signals"


def build_segmentation_command(
    *,
    staged_input_dir: Path,
    segmentation_workspace_dir: Path,
    dataset_name: str,
    folds: list[int | str],
    trainer_name: str,
    configuration: str,
    plans_name: str,
    checkpoint_name: str,
    npp: int,
    nps: int,
    device: str,
    num_parts: int,
    part_id: int,
) -> list[str]:
    command_prefix = resolve_nnunet_predict_command()
    if command_prefix is None:
        raise RuntimeError(
            "nnU-Net predictor is unavailable: neither `nnUNetv2_predict` nor the Python module "
            "entrypoint could be resolved. Run `uv sync` in this checkout, or install the vendored "
            "`external/ECG-Digitiser/nnUNet` package into the active environment."
        )
    command: list[str] = [
        *command_prefix,
        "-d",
        dataset_name,
        "-i",
        str(staged_input_dir),
        "-o",
        str(segmentation_workspace_dir),
        "-tr",
        trainer_name,
        "-c",
        configuration,
        "-p",
        plans_name,
        "-chk",
        checkpoint_name,
        "-npp",
        str(npp),
        "-nps",
        str(nps),
        "-device",
        device,
        "--disable_progress_bar",
        "-num_parts",
        str(num_parts),
        "-part_id",
        str(part_id),
    ]
    if folds:
        command.extend(["-f", *[str(fold) for fold in folds]])
    return command


def count_completed_segmentation_masks(segmentation_workspace_dir: Path, case_ids: list[str]) -> int:
    return sum(1 for case_id in case_ids if (segmentation_workspace_dir / f"{case_id}.png").is_file())


def build_segmentation_progress_update(
    *,
    part_id: int,
    total_chunks: int,
    chunk_image_count: int,
    completed_chunk_images: int,
    completed_images_before_chunk: int,
    total_images: int,
    elapsed_sec: float,
) -> tuple[dict[str, Any], str]:
    completed_total_images = completed_images_before_chunk + completed_chunk_images
    detail = {
        "progress": {
            "completed_chunks": part_id,
            "total_chunks": total_chunks,
            "completed_images": completed_total_images,
            "total_images": total_images,
            "current_chunk": {
                "part_id": part_id + 1,
                "image_count": chunk_image_count,
                "completed_images": completed_chunk_images,
            },
            "elapsed_sec": round(elapsed_sec, 1),
        }
    }
    message = (
        f"Segmentation chunk {part_id + 1}/{total_chunks} running: "
        f"{completed_total_images}/{total_images} masks written "
        f"({elapsed_sec:.0f}s elapsed)"
    )
    return detail, message


def build_parallel_segmentation_progress_update(
    *,
    total_chunks: int,
    completed_chunks: int,
    total_images: int,
    completed_images: int,
    running_chunks: list[dict[str, Any]],
    queued_chunks: int,
    max_concurrency: int,
    elapsed_sec: float,
) -> tuple[dict[str, Any], str]:
    detail = {
        "progress": {
            "completed_chunks": completed_chunks,
            "total_chunks": total_chunks,
            "active_chunks": len(running_chunks),
            "queued_chunks": queued_chunks,
            "max_concurrency": max_concurrency,
            "completed_images": completed_images,
            "total_images": total_images,
            "running_chunks": [
                {
                    "part_id": int(chunk["part_id"]) + 1,
                    "image_count": int(chunk["image_count"]),
                    "completed_images": int(chunk["completed_images"]),
                    "device": str(chunk["device"]),
                }
                for chunk in running_chunks
            ],
            "elapsed_sec": round(elapsed_sec, 1),
        }
    }
    message = (
        f"Segmentation running: {completed_images}/{total_images} masks written, "
        f"{len(running_chunks)} active chunk(s), {queued_chunks} queued "
        f"({elapsed_sec:.0f}s elapsed)"
    )
    return detail, message


def build_digitization_progress_update(
    *,
    completed_images: int,
    total_images: int,
    elapsed_sec: float,
    record_id: str | None = None,
    latest_status: str | None = None,
) -> tuple[dict[str, Any], str]:
    detail = {
        "progress": {
            "processed_images": completed_images,
            "total_images": total_images,
            "elapsed_sec": round(elapsed_sec, 1),
            "latest_record_id": record_id,
            "latest_status": latest_status,
        }
    }
    message = (
        f"Processed {completed_images}/{total_images} digitization rows "
        f"({elapsed_sec:.0f}s elapsed)"
    )
    return detail, message


def build_parallel_digitization_progress_update(
    *,
    completed_images: int,
    total_images: int,
    active_images: int,
    queued_images: int,
    reused_images: int,
    elapsed_sec: float,
    running_record_ids: list[str],
) -> tuple[dict[str, Any], str]:
    detail = {
        "progress": {
            "processed_images": completed_images,
            "total_images": total_images,
            "active_images": active_images,
            "queued_images": queued_images,
            "reused_images": reused_images,
            "running_record_ids": list(running_record_ids),
            "elapsed_sec": round(elapsed_sec, 1),
        }
    }
    message = (
        f"Digitization running: {completed_images}/{total_images} rows processed, "
        f"{active_images} active, {queued_images} queued"
    )
    if reused_images > 0:
        message += f", {reused_images} reused"
    message += f" ({elapsed_sec:.0f}s elapsed)"
    return detail, message


def build_reused_segmentation_chunk_profile(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "part_id": int(job["part_id"]),
        "num_parts": int(job["num_parts"]),
        "image_count": int(job["image_count"]),
        "case_ids": list(job["case_ids"]),
        "device": str(job["device_label"]),
        "command_text": shell_join(job["command"]),
        "duration_sec": 0.0,
        "images_per_sec": None,
        "returncode": 0,
        "stdout_tail": "",
        "stderr_tail": "",
        "gpu_before": None,
        "gpu_after": None,
        "reused_existing": True,
    }


def _clean_failure_tail(value: Any, *, max_chars: int = 240) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return f"...{compact[-max_chars:]}"


def summarize_segmentation_failures(
    failed_chunks: list[dict[str, Any]],
    *,
    prefix: str,
    max_chunks: int = 3,
) -> str:
    if not failed_chunks:
        return prefix

    details: list[str] = []
    for profile in failed_chunks[:max_chunks]:
        part_id = int(profile["part_id"]) + 1
        returncode = int(profile["returncode"])
        device = str(profile.get("device", "unknown"))
        stderr_tail = _clean_failure_tail(profile.get("stderr_tail"))
        stdout_tail = _clean_failure_tail(profile.get("stdout_tail"))
        command_text = str(profile.get("command_text", "")).strip()
        output_excerpt = stderr_tail or stdout_tail or "No stdout/stderr captured."
        details.append(
            f"chunk {part_id} rc={returncode} device={device}; "
            f"command={command_text or 'unknown'}; output={output_excerpt}"
        )

    remaining = len(failed_chunks) - len(details)
    suffix = f" (+{remaining} more failed chunk(s))" if remaining > 0 else ""
    return f"{prefix} Diagnostics: {' | '.join(details)}{suffix}"


def partition_segmentation_jobs_for_resume(
    chunk_jobs: list[dict[str, Any]],
    *,
    segmentation_workspace_dir: Path,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    reused_profiles: dict[int, dict[str, Any]] = {}
    pending_jobs: list[dict[str, Any]] = []
    for job in chunk_jobs:
        case_ids = list(job["case_ids"])
        if case_ids and all((segmentation_workspace_dir / f"{case_id}.png").is_file() for case_id in case_ids):
            reused_profiles[int(job["part_id"])] = build_reused_segmentation_chunk_profile(job)
            continue
        pending_jobs.append(job)
    return reused_profiles, pending_jobs


def completed_images_for_part_ids(
    chunk_profiles_by_part: dict[int, dict[str, Any]],
    *,
    before_part_id: int | None = None,
) -> int:
    total = 0
    for part_id, profile in chunk_profiles_by_part.items():
        if before_part_id is not None and part_id >= before_part_id:
            continue
        if int(profile["returncode"]) == 0:
            total += int(profile["image_count"])
    return total


def build_expected_digitization_paths(
    *,
    record_id: str,
    raw_mask_dir: Path,
    overlay_dir: Path,
    digitized_dir: Path,
    hybrid_metadata_dir: Path | None,
    trace_metadata_dir: Path | None,
    hybrid_bundle: dict[str, Any] | None,
    postprocess_mode: str,
) -> dict[str, Path]:
    paths = {
        "raw_mask_path": raw_mask_dir / f"{record_id}.png",
        "overlay_path": overlay_dir / f"{record_id}.png",
        "digitized_dat_path": digitized_dir / f"{record_id}.dat",
        "digitized_hea_path": digitized_dir / f"{record_id}.hea",
    }
    if hybrid_bundle is not None and hybrid_metadata_dir is not None:
        paths["hybrid_metadata_path"] = hybrid_metadata_dir / f"{record_id}.json"
    if postprocess_mode == "viterbi_trace" and trace_metadata_dir is not None:
        paths["trace_metadata_path"] = trace_metadata_dir / f"{record_id}.json"
    return paths


def build_reused_digitization_profile(
    row: dict[str, Any],
    *,
    raw_mask_dir: Path,
    overlay_dir: Path,
    digitized_dir: Path,
    hybrid_metadata_dir: Path | None,
    trace_metadata_dir: Path | None,
    hybrid_bundle: dict[str, Any] | None,
    postprocess_mode: str,
) -> dict[str, Any]:
    record_id = str(row["record_id"])
    output_paths = build_expected_digitization_paths(
        record_id=record_id,
        raw_mask_dir=raw_mask_dir,
        overlay_dir=overlay_dir,
        digitized_dir=digitized_dir,
        hybrid_metadata_dir=hybrid_metadata_dir,
        trace_metadata_dir=trace_metadata_dir,
        hybrid_bundle=hybrid_bundle,
        postprocess_mode=postprocess_mode,
    )
    return {
        "record_id": record_id,
        "raw_mask_path": str(output_paths["raw_mask_path"].resolve()),
        "overlay_path": str(output_paths["overlay_path"].resolve()),
        "digitized_dat_path": str(output_paths["digitized_dat_path"].resolve()),
        "digitized_hea_path": str(output_paths["digitized_hea_path"].resolve()),
        "signal_shape": None,
        "hybrid_metadata_path": (
            str(output_paths["hybrid_metadata_path"].resolve())
            if "hybrid_metadata_path" in output_paths
            else None
        ),
        "trace_metadata_path": (
            str(output_paths["trace_metadata_path"].resolve())
            if "trace_metadata_path" in output_paths
            else None
        ),
        "status": "completed",
        "duration_sec": 0.0,
        "reused_existing": True,
    }


def digitization_outputs_exist(
    row: dict[str, Any],
    *,
    raw_mask_dir: Path,
    overlay_dir: Path,
    digitized_dir: Path,
    hybrid_metadata_dir: Path | None,
    trace_metadata_dir: Path | None,
    hybrid_bundle: dict[str, Any] | None,
    postprocess_mode: str,
) -> bool:
    output_paths = build_expected_digitization_paths(
        record_id=str(row["record_id"]),
        raw_mask_dir=raw_mask_dir,
        overlay_dir=overlay_dir,
        digitized_dir=digitized_dir,
        hybrid_metadata_dir=hybrid_metadata_dir,
        trace_metadata_dir=trace_metadata_dir,
        hybrid_bundle=hybrid_bundle,
        postprocess_mode=postprocess_mode,
    )
    return all(path.is_file() for path in output_paths.values())


def chunk_case_records(staged_df: pd.DataFrame, images_per_chunk: int) -> list[pd.DataFrame]:
    staged_rows = staged_df[staged_df["status"] == "staged"].copy().reset_index(drop=True)
    if staged_rows.empty:
        return []
    if images_per_chunk <= 0 or images_per_chunk >= len(staged_rows):
        return [staged_rows]
    num_chunks = int(math.ceil(len(staged_rows) / images_per_chunk))
    return [staged_rows.iloc[part_id::num_chunks].copy().reset_index(drop=True) for part_id in range(num_chunks)]


def resolve_trace_debug_record_ids(staged_df: pd.DataFrame, trace_debug_cfg: dict[str, Any]) -> set[str]:
    if not bool(trace_debug_cfg.get("enabled", False)):
        return set()

    requested_ids = [str(record_id) for record_id in trace_debug_cfg.get("record_ids", [])]
    requested_set = set(requested_ids)
    max_records = max(0, int(trace_debug_cfg.get("max_records", 0)))
    resolved: list[str] = []
    for record_id in staged_df["record_id"].tolist():
        record_id_text = str(record_id)
        if requested_set and record_id_text not in requested_set:
            continue
        resolved.append(record_id_text)
        if max_records > 0 and len(resolved) >= max_records:
            break
    return set(resolved)


def save_segmentation_overlay(image_tensor: torch.Tensor, mask_tensor: torch.Tensor, output_path: Path) -> None:
    image_np = image_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8, copy=False)
    mask_np = mask_tensor.squeeze(0).cpu().numpy().astype(np.uint8, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_np = np.array(image_np, copy=True)
    masked_pixels = mask_np > 0
    if np.any(masked_pixels):
        heatmap_np = np.zeros_like(overlay_np)
        heatmap_np[..., 0] = mask_np
        heatmap_np[..., 1] = np.clip(mask_np.astype(np.uint16) * 3 // 4, 0, 255).astype(np.uint8)
        overlay_np[masked_pixels] = (
            (overlay_np[masked_pixels].astype(np.uint16) * 13)
            + (heatmap_np[masked_pixels].astype(np.uint16) * 7)
        ) // 20
    Image.fromarray(overlay_np, mode="RGB").save(output_path)


def build_signal_values_from_prediction(
    rotated_image: torch.Tensor,
    mask_tensor: torch.Tensor,
    helper_module: ModuleType,
) -> dict[str, np.ndarray | None]:
    signal_masks_cropped, signal_positions_cropped, _ = helper_module.cut_binary(
        mask_tensor, rotated_image
    )
    x_pixel_list = [mask.shape[2] for mask in signal_masks_cropped.values() if mask is not None]
    if not x_pixel_list:
        raise ValueError("No lead masks detected in predicted segmentation.")

    x_pixel_list_median = np.median(x_pixel_list)
    x_pixel_list_below_2x_median_mean = np.mean([value for value in x_pixel_list if value < 2 * x_pixel_list_median])
    sec_per_pixel = 2.5 / x_pixel_list_below_2x_median_mean
    mm_per_pixel = 25 * sec_per_pixel
    sec_per_pixel = mm_per_pixel / 25
    mv_per_pixel = mm_per_pixel / 10

    signals_predicted: dict[str, np.ndarray | None] = {}
    for lead in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None)):
        mask = signal_masks_cropped.get(lead)
        if mask is not None:
            signals_predicted[lead] = helper_module.vectorise(
                rotated_image,
                mask,
                signal_positions_cropped[lead]["y1"],
                sec_per_pixel,
                mv_per_pixel,
                helper_module.Y_SHIFT_RATIO,
                lead,
            ).detach().cpu().numpy()
        else:
            signals_predicted[lead] = None
    return signals_predicted


def pack_signal_values(
    signal_values: dict[str, np.ndarray | None],
    *,
    helper_module: ModuleType,
) -> tuple[np.ndarray, list[str]]:
    available = {
        signal_name: np.asarray(signal_values[signal_name], dtype=np.float32)
        for signal_name in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))
        if signal_values.get(signal_name) is not None
    }
    if not available:
        raise ValueError("Signal dictionary is empty after vectorization.")

    num_samples = int(helper_module.LONG_SIGNAL_LENGTH_SEC * helper_module.FREQUENCY)
    signal_list: list[np.ndarray] = []
    for signal in available.values():
        if len(signal) < num_samples:
            nan_signal = np.empty(num_samples)
            nan_signal[:] = np.nan
            nan_signal[: int(len(signal))] = signal
            signal_list.append(nan_signal)
        else:
            signal_list.append(signal)
    sig_names = list(available.keys())
    signals = np.array(signal_list).T
    if signals.shape[0] == 0:
        raise ValueError("Vectorized signal array is empty.")
    if (np.nanmax(signals) > 10) or (np.nanmin(signals) < -10):
        max_val = np.nanmax(signals)
        min_val = np.nanmin(signals)
        signals = (signals - min_val) / (max_val - min_val) * 2 - 1
    return signals, sig_names


def build_signals_from_prediction(
    rotated_image: torch.Tensor,
    mask_tensor: torch.Tensor,
    helper_module: ModuleType,
) -> tuple[np.ndarray, list[str]]:
    signals_predicted = build_signal_values_from_prediction(rotated_image, mask_tensor, helper_module)
    return pack_signal_values(signals_predicted, helper_module=helper_module)


def merge_signal_values(
    primary: dict[str, np.ndarray | None],
    fallback: dict[str, np.ndarray | None],
    *,
    helper_module: ModuleType,
) -> tuple[dict[str, np.ndarray | None], np.ndarray]:
    lead_order = lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))
    merged: dict[str, np.ndarray | None] = {}
    fallback_used = np.zeros((len(lead_order),), dtype=bool)
    for index, lead in enumerate(lead_order):
        primary_values = primary.get(lead)
        if primary_values is not None and np.asarray(primary_values).size > 0:
            merged[lead] = np.asarray(primary_values, dtype=np.float32)
            continue
        fallback_values = fallback.get(lead)
        if fallback_values is not None and np.asarray(fallback_values).size > 0:
            merged[lead] = np.asarray(fallback_values, dtype=np.float32)
            fallback_used[index] = True
            continue
        merged[lead] = None
    return merged, fallback_used


def write_digitized_record(
    *,
    record_id: str,
    signals: np.ndarray,
    sig_names: list[str],
    output_dir: Path,
    helper_module: ModuleType,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        record_id,
        fs=helper_module.FREQUENCY,
        units=[helper_module.SIGNAL_UNITS] * signals.shape[1],
        sig_name=sig_names,
        p_signal=np.nan_to_num(signals),
        write_dir=str(output_dir),
        fmt=[helper_module.FMT] * signals.shape[1],
        adc_gain=[helper_module.ADC_GAIN] * signals.shape[1],
        baseline=[helper_module.BASELINE] * signals.shape[1],
    )


def write_hybrid_metadata(*, record_id: str, metadata_rows: list[dict[str, Any]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "record_id": record_id,
        "leads": metadata_rows,
        "lead_count": len(metadata_rows),
    }
    output_path = output_dir / f"{record_id}.json"
    write_json(output_path, payload)
    return output_path


def write_trace_metadata(*, record_id: str, payload: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{record_id}.json"
    write_json(output_path, payload)
    return output_path


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


def maybe_profile_postprocess(
    *,
    profiling_mode: str,
    trace_dir: Path,
    trace_name: str,
    enabled: bool,
    func: Any,
) -> Any:
    if not enabled or profiling_mode != "torch":
        return func()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    trace_dir.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        result = func()
    prof.export_chrome_trace(str(trace_dir / f"{trace_name}.json"))
    return result


def process_prediction_row(
    row: dict[str, Any],
    *,
    helper_module: ModuleType,
    segmentation_workspace_dir: Path,
    raw_mask_dir: Path,
    overlay_dir: Path,
    digitized_dir: Path,
    hybrid_metadata_dir: Path | None,
    trace_metadata_dir: Path | None,
    hybrid_bundle: dict[str, Any] | None,
    postprocess_mode: str,
    trace_cfg: dict[str, Any],
    trace_debug_cfg: dict[str, Any] | None,
    profiling_mode: str,
    profiler_trace_dir: Path,
    enable_torch_profiler: bool,
    trace_debug_dir: Path | None,
    phase_durations_sec: dict[str, float] | None = None,
    phase_logging_enabled: bool = False,
) -> dict[str, Any]:
    record_id = str(row["record_id"])

    def timed_call(name: str, func: Callable[[], Any]) -> Any:
        if phase_logging_enabled:
            print_kv("digitize.phase_start", {"record_id": record_id, "phase": name}, style="cyan")
        started = time.perf_counter()
        result = func()
        elapsed_sec = round(time.perf_counter() - started, 4)
        if phase_durations_sec is not None:
            phase_durations_sec[name] = elapsed_sec
        if phase_logging_enabled:
            print_kv(
                "digitize.phase_complete",
                {"record_id": record_id, "phase": name, "duration_sec": elapsed_sec},
                style="green",
            )
        return result

    staged_input_path = Path(str(row["staged_input_path"]))
    workspace_mask_path = segmentation_workspace_dir / f"{record_id}.png"
    if not workspace_mask_path.is_file():
        raise FileNotFoundError(f"Predicted mask not found: {workspace_mask_path}")

    public_mask_path = raw_mask_dir / f"{record_id}.png"
    overlay_path = overlay_dir / f"{record_id}.png"
    def load_rotated_image() -> torch.Tensor:
        with Image.open(staged_input_path) as staged_image:
            return pil_rgb_to_tensor(staged_image)

    rotated_image = timed_call("load_staged_image_sec", load_rotated_image)

    def load_mask_and_write_raw_copy() -> tuple[Image.Image, torch.Tensor]:
        with Image.open(workspace_mask_path) as workspace_mask_image:
            workspace_mask = workspace_mask_image.convert("L")
            workspace_mask.save(public_mask_path)
            return workspace_mask, grayscale_to_tensor(workspace_mask)

    workspace_mask, mask_tensor = timed_call(
        "load_mask_and_write_raw_sec",
        load_mask_and_write_raw_copy,
    )

    def process_case() -> tuple[np.ndarray, list[str], str | None, str | None]:
        timed_call(
            "write_overlay_sec",
            lambda: save_segmentation_overlay(rotated_image, mask_tensor, overlay_path),
        )
        trace_metadata_path: str | None = None
        if postprocess_mode == "viterbi_trace":
            trace_runtime_cfg = dict(trace_cfg)
            if trace_debug_cfg is not None:
                trace_runtime_cfg["debug"] = dict(trace_debug_cfg)
            traced_signal_values, trace_metadata = timed_call(
                "trace_extract_sec",
                lambda: extract_waveforms_from_segmentation_mask(
                    rotated_image,
                    mask_tensor,
                    helper_module,
                    trace_runtime_cfg,
                    debug_dir=trace_debug_dir,
                ),
            )
            if trace_metadata_dir is not None:
                trace_metadata_path = str(
                    timed_call(
                        "write_trace_metadata_sec",
                        lambda: write_trace_metadata(
                            record_id=record_id,
                            payload=trace_metadata,
                            output_dir=trace_metadata_dir,
                        ).resolve(),
                    )
                )
            if trace_metadata.get("fallback_leads"):
                legacy_signal_values = timed_call(
                    "legacy_signal_extract_sec",
                    lambda: build_signal_values_from_prediction(rotated_image, mask_tensor, helper_module),
                )
                signal_values, fallback_used = timed_call(
                    "merge_fallback_signals_sec",
                    lambda: merge_signal_values(
                        traced_signal_values,
                        legacy_signal_values,
                        helper_module=helper_module,
                    ),
                )
            else:
                signal_values = traced_signal_values
                fallback_used = np.zeros(
                    (len(lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))),),
                    dtype=bool,
                )
        else:
            signal_values = timed_call(
                "legacy_signal_extract_sec",
                lambda: build_signal_values_from_prediction(rotated_image, mask_tensor, helper_module),
            )
            fallback_used = np.zeros(
                (len(lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))),),
                dtype=bool,
            )
        signals, sig_names = timed_call(
            "pack_signals_sec",
            lambda: pack_signal_values(signal_values, helper_module=helper_module),
        )
        hybrid_metadata_path: str | None = None
        if hybrid_bundle is not None:
            lead_order = lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))
            provisional_waveform, provisional_visibility = timed_call(
                "prepare_hybrid_inputs_sec",
                lambda: signals_to_dense_matrix(
                    signal_values,
                    lead_order=lead_order,
                    target_samples=DEFAULT_SIGNAL_SAMPLES,
                ),
            )
            provisional_input = np.nan_to_num(provisional_waveform, nan=0.0).astype(np.float32)
            refined_waveform, confidence = timed_call(
                "hybrid_refiner_sec",
                lambda: run_hybrid_refiner(
                    bundle=hybrid_bundle,
                    provisional_waveform=provisional_input,
                    provisional_visibility=provisional_visibility.astype(np.float32),
                ),
            )

            fallback_source = timed_call(
                "prepare_hybrid_fallback_sec",
                lambda: ensure_dense_waveforms(
                    provisional_waveform,
                    provisional_visibility,
                    fill_missing=True,
                ),
            )
            fallback_mask = np.any(~np.isfinite(refined_waveform), axis=1)
            if np.any(fallback_mask):
                refined_waveform[fallback_mask] = fallback_source[fallback_mask]
            metadata_rows = timed_call(
                "build_hybrid_metadata_rows_sec",
                lambda: lead_metadata_rows(
                    lead_order=lead_order,
                    confidence=confidence.tolist(),
                    visibility=provisional_visibility,
                    fallback_used=np.logical_or(fallback_mask, fallback_used).tolist(),
                ),
            )
            if hybrid_metadata_dir is not None:
                hybrid_metadata_path = str(
                    timed_call(
                        "write_hybrid_metadata_sec",
                        lambda: write_hybrid_metadata(
                            record_id=record_id,
                            metadata_rows=metadata_rows,
                            output_dir=hybrid_metadata_dir,
                        ).resolve(),
                    )
                )
            signals = refined_waveform.T
            sig_names = list(lead_order)
        return signals, sig_names, hybrid_metadata_path, trace_metadata_path

    signals, sig_names, hybrid_metadata_path, trace_metadata_path = maybe_profile_postprocess(
        profiling_mode=profiling_mode,
        trace_dir=profiler_trace_dir,
        trace_name=record_id,
        enabled=enable_torch_profiler,
        func=process_case,
    )
    timed_call(
        "write_digitized_record_sec",
        lambda: write_digitized_record(
            record_id=record_id,
            signals=signals,
            sig_names=sig_names,
            output_dir=digitized_dir,
            helper_module=helper_module,
        ),
    )

    return {
        "record_id": record_id,
        "raw_mask_path": str(public_mask_path.resolve()),
        "overlay_path": str(overlay_path.resolve()),
        "digitized_dat_path": str((digitized_dir / f"{record_id}.dat").resolve()),
        "digitized_hea_path": str((digitized_dir / f"{record_id}.hea").resolve()),
        "signal_shape": list(signals.shape),
        "hybrid_metadata_path": hybrid_metadata_path,
        "trace_metadata_path": trace_metadata_path,
    }


def collect_output_inventory(
    output_roots: dict[str, Path],
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    existing_roots = [(group, root) for group, root in output_roots.items() if root.exists()]
    total_groups = len(existing_roots)
    discovered_files_total = 0

    for group_index, (group, root) in enumerate(existing_roots, start=1):
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "start_group",
                    "group": group,
                    "root": str(root),
                    "completed_groups": group_index - 1,
                    "total_groups": total_groups,
                    "discovered_files": discovered_files_total,
                }
            )

        group_files: list[Path] = []
        for candidate in root.rglob("*"):
            if not candidate.is_file():
                continue
            group_files.append(candidate)
            if progress_callback is not None and (len(group_files) == 1 or len(group_files) % 250 == 0):
                progress_callback(
                    {
                        "phase": "scan_group",
                        "group": group,
                        "root": str(root),
                        "completed_groups": group_index - 1,
                        "total_groups": total_groups,
                        "group_files": len(group_files),
                        "discovered_files": discovered_files_total + len(group_files),
                    }
                )

        for path in sorted(group_files, key=lambda p: natural_sort_key(str(p.relative_to(root)))):
            rows.append(
                {
                    "artifact_group": group,
                    "relative_path": str(path.relative_to(root)),
                    "suffix": path.suffix.lower(),
                    "size_bytes": int(path.stat().st_size),
                    "absolute_path": str(path.resolve()),
                }
            )
        discovered_files_total += len(group_files)
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "finish_group",
                    "group": group,
                    "root": str(root),
                    "completed_groups": group_index,
                    "total_groups": total_groups,
                    "group_files": len(group_files),
                    "discovered_files": discovered_files_total,
                }
            )
    return pd.DataFrame(rows)


def print_run_table(console: Console, title: str, rows: list[tuple[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def save_run_artifacts(
    *,
    work_dir: Path,
    selected_inputs_df: pd.DataFrame,
    staging_manifest_df: pd.DataFrame,
    preflight_df: pd.DataFrame,
    output_inventory_df: pd.DataFrame,
    summary: dict[str, Any],
    profiling_payload: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    artifact_writers: list[tuple[str, Callable[[], None]]] = [
        ("selected_inputs.csv", lambda: selected_inputs_df.to_csv(work_dir / "selected_inputs.csv", index=False)),
        ("staging_manifest.csv", lambda: staging_manifest_df.to_csv(work_dir / "staging_manifest.csv", index=False)),
        ("preflight.csv", lambda: preflight_df.to_csv(work_dir / "preflight.csv", index=False)),
        ("output_inventory.csv", lambda: output_inventory_df.to_csv(work_dir / "output_inventory.csv", index=False)),
        ("profiling.json", lambda: write_json(work_dir / "profiling.json", profiling_payload)),
        ("run_summary.json", lambda: write_json(work_dir / "run_summary.json", summary)),
    ]
    total_artifacts = len(artifact_writers)
    for index, (artifact_name, writer) in enumerate(artifact_writers, start=1):
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "start_artifact",
                    "artifact_name": artifact_name,
                    "completed_artifacts": index - 1,
                    "total_artifacts": total_artifacts,
                }
            )
        writer()
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "finish_artifact",
                    "artifact_name": artifact_name,
                    "completed_artifacts": index,
                    "total_artifacts": total_artifacts,
                }
            )


def remove_run_artifacts(
    *,
    work_dir: Path,
    artifact_names: list[str],
) -> None:
    for artifact_name in artifact_names:
        artifact_path = work_dir / artifact_name
        if artifact_path.is_file():
            artifact_path.unlink()


def save_initial_run_artifacts(
    *,
    work_dir: Path,
    selected_inputs_df: pd.DataFrame,
    staging_manifest_df: pd.DataFrame,
    preflight_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    selected_inputs_df.to_csv(work_dir / "selected_inputs.csv", index=False)
    staging_manifest_df.to_csv(work_dir / "staging_manifest.csv", index=False)
    preflight_df.to_csv(work_dir / "preflight.csv", index=False)
    write_json(work_dir / "run_summary.json", summary)


def resolve_segmentation_device_slots(
    *,
    device_text: str,
    segmentation_devices: Any | None,
) -> list[dict[str, Any]]:
    raw_entries: list[Any]
    if segmentation_devices is None:
        raw_entries = [device_text]
    elif isinstance(segmentation_devices, str):
        raw_entries = [part.strip() for part in segmentation_devices.split(",")]
    else:
        raw_entries = list(segmentation_devices)

    slots: list[dict[str, Any]] = []
    for entry in raw_entries:
        label = str(entry).strip()
        if not label:
            continue
        command_device = label
        env_overrides: dict[str, str] = {}
        if label.isdigit():
            label = f"cuda:{label}"
            command_device = "cuda"
            env_overrides["CUDA_VISIBLE_DEVICES"] = str(entry).strip()
        elif label.startswith("cuda:"):
            command_device = "cuda"
            env_overrides["CUDA_VISIBLE_DEVICES"] = label.split(":", 1)[1]
        slots.append(
            {
                "label": label,
                "command_device": command_device,
                "env_overrides": env_overrides,
            }
        )

    if not slots:
        return [
            {
                "label": device_text,
                "command_device": device_text,
                "env_overrides": {},
            }
        ]
    return slots


def run_segmentation_chunk_job(
    job: dict[str, Any],
    *,
    cwd: Path,
    env_base: dict[str, str],
    profiling_enabled: bool,
    profiling_mode: str,
    stream_output: bool,
    log_output: bool,
    heartbeat_interval_sec: float | None = None,
    heartbeat: Callable[[], None] | None = None,
) -> dict[str, Any]:
    chunk_env = env_base.copy()
    chunk_env.update({str(key): str(value) for key, value in job["env_overrides"].items()})
    device_label = str(job["device_label"])
    gpu_before = query_gpu_snapshot(device_label) if profiling_enabled and profiling_mode in {"stage+gpu", "torch"} else None
    started = time.time()
    completed = run_command(
        job["command"],
        cwd=cwd,
        env=chunk_env,
        check=False,
        stream_output=stream_output,
        log_output=log_output,
        heartbeat_interval_sec=heartbeat_interval_sec,
        heartbeat=heartbeat,
    )
    duration_sec = round(time.time() - started, 4)
    gpu_after = query_gpu_snapshot(device_label) if profiling_enabled and profiling_mode in {"stage+gpu", "torch"} else None
    return {
        "part_id": int(job["part_id"]),
        "num_parts": int(job["num_parts"]),
        "image_count": int(job["image_count"]),
        "case_ids": list(job["case_ids"]),
        "device": device_label,
        "command_text": shell_join(job["command"]),
        "duration_sec": duration_sec,
        "images_per_sec": round(int(job["image_count"]) / duration_sec, 4) if duration_sec > 0 else None,
        "returncode": int(completed.returncode),
        "stdout_tail": (completed.stdout or "")[-2000:],
        "stderr_tail": (completed.stderr or "")[-2000:],
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
    }


def digitize_prediction_rows(
    staged_df: pd.DataFrame,
    *,
    helper_module: ModuleType,
    segmentation_workspace_dir: Path,
    raw_mask_dir: Path,
    overlay_dir: Path,
    digitized_dir: Path,
    hybrid_metadata_dir: Path | None,
    trace_metadata_dir: Path | None,
    hybrid_bundle: dict[str, Any] | None,
    postprocess_mode: str,
    trace_cfg: dict[str, Any],
    trace_debug_cfg: dict[str, Any] | None,
    profiling_mode: str,
    profiler_trace_dir: Path,
    profiling_enabled: bool,
    torch_profiler_max_images: int,
    allow_failures: bool,
    resume_existing: bool,
    trace_debug_root_dir: Path | None,
    trace_debug_record_ids: set[str] | None = None,
    max_workers: int = 1,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
    status_callback: Callable[[dict[str, Any], str | None], None] | None = None,
    progress_interval_sec: float | None = 30.0,
    timing_log_path: Path | None = None,
    phase_logging_enabled: bool = False,
) -> list[dict[str, Any]]:
    total_rows = len(staged_df)
    if total_rows == 0:
        raise RuntimeError("No staged predictions are available for digitization.")

    worker_count = max(1, min(int(max_workers), total_rows))
    completed_count = 0
    reused_count = 0
    rows_by_index: dict[int, dict[str, Any]] = {}
    pending_rows: deque[tuple[int, dict[str, Any]]] = deque()
    started_at = time.time()

    for index, row in enumerate(staged_df.to_dict("records"), start=1):
        if resume_existing and digitization_outputs_exist(
            row,
            raw_mask_dir=raw_mask_dir,
            overlay_dir=overlay_dir,
            digitized_dir=digitized_dir,
            hybrid_metadata_dir=hybrid_metadata_dir,
            trace_metadata_dir=trace_metadata_dir,
            hybrid_bundle=hybrid_bundle,
            postprocess_mode=postprocess_mode,
        ):
            result = build_reused_digitization_profile(
                row,
                raw_mask_dir=raw_mask_dir,
                overlay_dir=overlay_dir,
                digitized_dir=digitized_dir,
                hybrid_metadata_dir=hybrid_metadata_dir,
                trace_metadata_dir=trace_metadata_dir,
                hybrid_bundle=hybrid_bundle,
                postprocess_mode=postprocess_mode,
            )
            rows_by_index[index] = result
            completed_count += 1
            reused_count += 1
            if progress_callback is not None:
                progress_callback(completed_count, total_rows, result)
            continue
        pending_rows.append((index, row))

    def digitize_single_prediction(index: int, row: dict[str, Any]) -> dict[str, Any]:
        started = time.time()
        phase_durations_sec: dict[str, float] | None = {} if timing_log_path is not None else None
        record_id = str(row["record_id"])
        trace_debug_dir = (
            (trace_debug_root_dir / record_id).resolve()
            if trace_debug_root_dir is not None and record_id in (trace_debug_record_ids or set())
            else None
        )
        try:
            result = process_prediction_row(
                row,
                helper_module=helper_module,
                segmentation_workspace_dir=segmentation_workspace_dir,
                raw_mask_dir=raw_mask_dir,
                overlay_dir=overlay_dir,
                digitized_dir=digitized_dir,
                hybrid_metadata_dir=hybrid_metadata_dir,
                trace_metadata_dir=trace_metadata_dir,
                hybrid_bundle=hybrid_bundle,
                postprocess_mode=postprocess_mode,
                trace_cfg=trace_cfg,
                trace_debug_cfg=trace_debug_cfg,
                profiling_mode=profiling_mode,
                profiler_trace_dir=profiler_trace_dir,
                enable_torch_profiler=(
                    profiling_enabled
                    and profiling_mode == "torch"
                    and worker_count == 1
                    and index <= torch_profiler_max_images
                ),
                trace_debug_dir=trace_debug_dir,
                phase_durations_sec=phase_durations_sec,
                phase_logging_enabled=phase_logging_enabled,
            )
            result["status"] = "completed"
            result["duration_sec"] = round(time.time() - started, 4)
        except Exception as exc:
            if not allow_failures:
                raise
            result = {
                "record_id": record_id,
                "status": "failed",
                "duration_sec": round(time.time() - started, 4),
                "error": str(exc),
            }
        if timing_log_path is not None:
            accounted_duration_sec = round(sum((phase_durations_sec or {}).values()), 4)
            total_duration_sec = float(result["duration_sec"])
            result["timing_profile"] = {
                "record_id": str(row["record_id"]),
                "row_index": index,
                "status": str(result["status"]),
                "total_duration_sec": total_duration_sec,
                "accounted_duration_sec": accounted_duration_sec,
                "unaccounted_duration_sec": round(max(total_duration_sec - accounted_duration_sec, 0.0), 4),
                "phase_durations_sec": phase_durations_sec or {},
                "error": result.get("error"),
            }
        result["row_index"] = index
        return result

    if pending_rows:
        pending_worker_count = max(1, min(worker_count, len(pending_rows)))
        active_futures: dict[Any, tuple[int, dict[str, Any]]] = {}
        poll_timeout = progress_interval_sec or 1.0

        with ThreadPoolExecutor(max_workers=pending_worker_count) as executor:
            while pending_rows or active_futures:
                while pending_rows and len(active_futures) < pending_worker_count:
                    index, row = pending_rows.popleft()
                    future = executor.submit(digitize_single_prediction, index, row)
                    active_futures[future] = (index, row)

                done, _ = wait(
                    active_futures.keys(),
                    timeout=poll_timeout,
                    return_when=FIRST_COMPLETED,
                )

                if status_callback is not None:
                    detail, message = build_parallel_digitization_progress_update(
                        completed_images=completed_count,
                        total_images=total_rows,
                        active_images=len(active_futures),
                        queued_images=len(pending_rows),
                        reused_images=reused_count,
                        elapsed_sec=time.time() - started_at,
                        running_record_ids=[
                            str(row["record_id"])
                            for _, row in list(active_futures.values())[: min(len(active_futures), 5)]
                        ],
                    )
                    status_callback(detail, message if not done else None)

                for future in done:
                    result = future.result()
                    timing_profile = result.pop("timing_profile", None)
                    row_index = int(result.pop("row_index"))
                    rows_by_index[row_index] = result
                    completed_count += 1
                    if timing_log_path is not None and timing_profile is not None:
                        append_jsonl(timing_log_path, timing_profile)
                    if progress_callback is not None:
                        progress_callback(completed_count, total_rows, result)
                    active_futures.pop(future, None)

    profiles = [rows_by_index[index] for index in range(1, total_rows + 1)]
    successful = [profile for profile in profiles if profile["status"] == "completed"]
    if not successful:
        raise RuntimeError("No predictions were successfully digitized.")
    return profiles


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    repo_dir = normalize_path(cfg.get("repo_dir"), project_root)
    input_image_dir = normalize_path(cfg.get("input_image_dir"), project_root)
    work_dir = normalize_path(cfg.get("work_dir"), project_root)
    if input_image_dir is None or work_dir is None:
        raise RuntimeError("Preset must define input_image_dir and work_dir.")

    helper_module = load_digitize_helper_module(repo_dir)
    model_dir = resolve_model_dir(cfg, project_root, repo_dir or project_root)
    model_results_dir = model_dir / "nnUNet_results"
    helper_module_path = Path(str(getattr(helper_module, "__file__", project_root / "src/ecg_digitiser_helper.py"))).resolve()
    dataset_name = str(cfg.get("dataset_name", "")).strip() or infer_dataset_name(model_results_dir)
    trainer_name = str(cfg.get("trainer_name", "nnUNetTrainer"))
    configuration = str(cfg.get("configuration", "2d"))
    plans_name = str(cfg.get("plans_name", "nnUNetPlans"))
    checkpoint_name = str(cfg.get("checkpoint_name", "checkpoint_final.pth"))
    device = str(cfg.get("device", "cuda"))
    folds = list(cfg.get("folds", [0]))
    npp = int(cfg.get("npp", 3))
    nps = int(cfg.get("nps", 3))
    images_per_chunk = int(cfg.get("images_per_chunk", -1))
    segmentation_max_concurrency = max(1, int(cfg.get("segmentation_max_concurrency", 1)))
    stage_num_workers = max(1, int(cfg.get("stage_num_workers", 1)))
    digitize_num_workers = max(1, int(cfg.get("digitize_num_workers", 1)))
    prepared_inputs = bool(cfg.get("prepared_inputs", False))
    crop_and_rotate_cfg = build_crop_and_rotate_config(cfg.get("crop_and_rotate"))
    allow_failures = bool(cfg.get("allow_failures", True))
    resume_existing = bool(cfg.get("resume_existing", False))
    profiling_enabled = bool(cfg.get("profiling_enabled", True))
    profiling_mode = str(cfg.get("profiling_mode", "stage+gpu"))
    segmentation_progress_interval_sec_raw = float(cfg.get("segmentation_progress_interval_sec", 30.0))
    segmentation_progress_interval_sec = (
        max(segmentation_progress_interval_sec_raw, 1.0)
        if segmentation_progress_interval_sec_raw > 0
        else None
    )
    digitization_progress_interval_sec_raw = float(cfg.get("digitization_progress_interval_sec", 30.0))
    digitization_progress_interval_sec = (
        max(digitization_progress_interval_sec_raw, 1.0)
        if digitization_progress_interval_sec_raw > 0
        else None
    )
    digitization_timing_enabled = bool(cfg.get("digitization_timing_enabled", False))
    digitization_phase_logging_enabled = bool(cfg.get("digitization_phase_logging_enabled", False))
    hybrid_refiner_checkpoint = normalize_path(cfg.get("hybrid_refiner_checkpoint"), project_root)

    staged_input_dir = normalize_path(cfg.get("run_input_dir"), project_root) or (work_dir / "input").resolve()
    segmentation_workspace_dir = (work_dir / "segmentation_workspace").resolve()
    raw_mask_dir = (work_dir / "segmentation_raw").resolve()
    overlay_dir = (work_dir / "segmentation_overlay").resolve()
    digitized_dir = normalize_path(cfg.get("run_output_dir"), project_root) or (work_dir / "digitized").resolve()
    hybrid_metadata_dir = normalize_path(cfg.get("hybrid_metadata_dir"), project_root) or (work_dir / "hybrid_metadata").resolve()
    profiler_trace_dir = normalize_path(cfg.get("profiler_trace_dir"), project_root) or (work_dir / "profiler_traces").resolve()
    trace_metadata_dir = normalize_path(cfg.get("trace_metadata_dir"), project_root) or (work_dir / "trace_metadata").resolve()
    trace_debug_root_dir = normalize_path(cfg.get("trace_debug_dir"), project_root) or (work_dir / "trace_debug").resolve()
    digitization_timing_log_path = (
        normalize_path(cfg.get("digitization_timing_log_path"), project_root)
        or (work_dir / "digitization_timings.jsonl").resolve()
    )
    postprocess_mode = str(cfg.get("postprocess_mode", "viterbi_trace")).strip().lower()
    trace_cfg = build_trace_config(cfg.get("trace"))
    trace_debug_cfg = build_trace_debug_config(cfg.get("trace"))
    hybrid_bundle = (
        load_hybrid_refiner_bundle(hybrid_refiner_checkpoint, device)
        if hybrid_refiner_checkpoint is not None
        else None
    )
    segmentation_device_slots = resolve_segmentation_device_slots(
        device_text=device,
        segmentation_devices=cfg.get("segmentation_devices"),
    )

    selected_inputs_df = collect_input_inventory(
        input_image_dir,
        image_prefixes=tuple(cfg.get("image_prefixes", [])),
        sort_by=str(cfg.get("sort_by", "name")),
    )
    max_iters = int(cfg.get("max_iters", -1))
    if max_iters >= 0:
        selected_inputs_df = selected_inputs_df.head(max_iters).copy()
    selected_inputs_df = selected_inputs_df.reset_index(drop=True)
    if selected_inputs_df.empty:
        raise RuntimeError("No input images selected. Check input_image_dir, image_prefixes, or max_iters.")

    print_run_table(
        console,
        "ECG Digitizer Batched Inference",
        [
            ("Preset", preset_path),
            ("Input Image Dir", input_image_dir),
            ("Selected Images", len(selected_inputs_df)),
            ("Helper Module", helper_module_path),
            ("Model Dir", model_dir),
            ("Work Dir", work_dir),
            ("Prepared Image Dir", staged_input_dir),
            ("Prepared Inputs", prepared_inputs),
            ("Crop-And-Rotate", crop_and_rotate_cfg["enabled"]),
            ("Images Per Chunk", images_per_chunk),
            ("Segmentation Devices", ", ".join(str(slot["label"]) for slot in segmentation_device_slots)),
            ("Segmentation Concurrency", segmentation_max_concurrency),
            ("Segmentation Progress Interval (s)", segmentation_progress_interval_sec or "disabled"),
            ("Stage Workers", stage_num_workers),
            ("Digitize Workers", digitize_num_workers),
            ("Digitize Progress Interval (s)", digitization_progress_interval_sec or "disabled"),
            ("Digitize Timing Profile", digitization_timing_log_path if digitization_timing_enabled else "disabled"),
            ("Digitize Phase Logging", digitization_phase_logging_enabled),
            ("Profiling Mode", profiling_mode if profiling_enabled else "none"),
            ("Postprocess Mode", postprocess_mode),
            ("Trace Debug", trace_debug_cfg["enabled"]),
            ("Hybrid Refiner", hybrid_refiner_checkpoint or "disabled"),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow="ecg_digitiser_batch",
        stage_names=[
            "collect_input_inventory",
            "preflight",
            "stage_selected_inputs",
            "run_batched_segmentation",
            "digitize_predictions",
            "collect_output_inventory",
            "write_summary",
        ],
        console=console,
        metadata={
            "preset_path": preset_path,
            "repo_dir": repo_dir,
            "helper_module_path": helper_module_path,
            "model_dir": model_dir,
            "segmentation_devices": [str(slot["label"]) for slot in segmentation_device_slots],
            "segmentation_max_concurrency": segmentation_max_concurrency,
            "stage_num_workers": stage_num_workers,
            "digitize_num_workers": digitize_num_workers,
            "segmentation_progress_interval_sec": segmentation_progress_interval_sec,
            "digitization_progress_interval_sec": digitization_progress_interval_sec,
            "digitization_timing_enabled": digitization_timing_enabled,
            "digitization_timing_log_path": digitization_timing_log_path if digitization_timing_enabled else None,
            "digitization_phase_logging_enabled": digitization_phase_logging_enabled,
            "profiling_enabled": profiling_enabled,
            "profiling_mode": profiling_mode,
            "postprocess_mode": postprocess_mode,
            "trace_debug_enabled": bool(trace_debug_cfg["enabled"]),
            "trace_debug_record_ids": list(trace_debug_cfg["record_ids"]),
            "trace_debug_max_records": int(trace_debug_cfg["max_records"]),
            "trace_debug_root_dir": trace_debug_root_dir if trace_debug_cfg["enabled"] else None,
            "crop_and_rotate_enabled": bool(crop_and_rotate_cfg["enabled"]),
            "crop_and_rotate_config": crop_and_rotate_cfg if crop_and_rotate_cfg["enabled"] else None,
            "resume_existing": resume_existing,
        },
        resume_existing=resume_existing,
    )

    tracker.start_stage("collect_input_inventory", detail={"input_image_dir": input_image_dir})
    tracker.complete_stage("collect_input_inventory", result={"selected_images": int(len(selected_inputs_df))})

    tracker.start_stage("preflight", detail={"helper_module_path": helper_module_path})
    try:
        preflight_df = compute_batch_preflight_table(
            input_image_dir=input_image_dir,
            model_dir=model_dir,
            model_results_dir=model_results_dir,
            helper_module_path=helper_module_path,
            dataset_name=dataset_name,
        )
        print_kv("preflight.start", {"workflow": "ecg_digitiser_batch"}, target_console=console)
        console.print(build_check_table("Preflight Checks", preflight_df.to_dict("records")))
        assert_preflight_ready(preflight_df)
    except Exception as exc:
        tracker.fail_stage("preflight", exc)
        raise
    tracker.complete_stage("preflight", result={"checks": int(len(preflight_df))})

    if bool(cfg.get("overwrite_run_output", True)) and not resume_existing:
        for path in (
            segmentation_workspace_dir,
            raw_mask_dir,
            overlay_dir,
            digitized_dir,
            hybrid_metadata_dir,
            trace_metadata_dir,
            profiler_trace_dir,
        ):
            if path.exists():
                shutil.rmtree(path)
        remove_run_artifacts(
            work_dir=work_dir,
            artifact_names=[
                "selected_inputs.csv",
                "staging_manifest.csv",
                "preflight.csv",
                "output_inventory.csv",
                "profiling.json",
                "run_summary.json",
            ],
        )
    if digitization_timing_enabled and not resume_existing and digitization_timing_log_path.exists():
        digitization_timing_log_path.unlink()

    staging_manifest_df = tracker.run_stage(
        "stage_selected_inputs",
        lambda: stage_selected_inputs(
            selected_inputs_df,
            run_input_dir=staged_input_dir,
            allow_failures=allow_failures,
            helper_module=helper_module,
            max_workers=stage_num_workers,
            prepared_inputs=prepared_inputs,
            crop_and_rotate_cfg=crop_and_rotate_cfg,
            progress_callback=lambda completed, total, _record: tracker.update_stage(
                "stage_selected_inputs",
                detail={
                    "progress": {
                        "prepared_images": completed,
                        "total_images": total,
                    }
                },
                message=(
                    f"Prepared {completed}/{total} images"
                    if total <= 20 or completed == total or completed % 25 == 0
                    else None
                ),
            ),
        ),
        detail={
            "run_input_dir": staged_input_dir,
            "prepared_inputs": prepared_inputs,
            "stage_num_workers": stage_num_workers,
            "crop_and_rotate_enabled": bool(crop_and_rotate_cfg["enabled"]),
        },
    )

    staged_df = staging_manifest_df[staging_manifest_df["status"] == "staged"].copy().reset_index(drop=True)
    initial_summary = {
        "preset_path": str(preset_path),
        "repo_dir": str(repo_dir) if repo_dir is not None else None,
        "helper_module_path": str(helper_module_path),
        "input_image_dir": str(input_image_dir),
        "model_dir": str(model_dir),
        "work_dir": str(work_dir),
        "staged_input_dir": str(staged_input_dir),
        "segmentation_workspace_dir": str(segmentation_workspace_dir),
        "raw_mask_dir": str(raw_mask_dir),
        "overlay_dir": str(overlay_dir),
        "digitized_dir": str(digitized_dir),
        "hybrid_metadata_dir": str(hybrid_metadata_dir) if hybrid_bundle is not None else None,
        "trace_debug_root_dir": str(trace_debug_root_dir) if trace_debug_cfg["enabled"] else None,
        "selected_images": int(len(selected_inputs_df)),
        "staged_images": int(len(staged_df)),
        "digitized_images": 0,
        "output_files": 0,
        "dataset_name": dataset_name,
        "trainer_name": trainer_name,
        "configuration": configuration,
        "plans_name": plans_name,
        "checkpoint_name": checkpoint_name,
        "hybrid_refiner_checkpoint": str(hybrid_refiner_checkpoint) if hybrid_refiner_checkpoint is not None else None,
        "profiling_path": str((work_dir / "profiling.json").resolve()),
        "profiling": {
            "selected_images": int(len(selected_inputs_df)),
            "staged_images": int(len(staged_df)),
            "segmentation_chunk_count": 0,
            "successful_digitized_images": 0,
            "failed_digitized_images": 0,
            "combined_profiled_duration_sec": 0.0,
            "images_per_sec": None,
        },
        "run_status": "staged_inputs_ready",
    }
    save_initial_run_artifacts(
        work_dir=work_dir,
        selected_inputs_df=selected_inputs_df,
        staging_manifest_df=staging_manifest_df,
        preflight_df=preflight_df,
        summary=initial_summary,
    )
    trace_debug_record_ids = resolve_trace_debug_record_ids(staged_df, trace_debug_cfg)
    chunks = chunk_case_records(staged_df, images_per_chunk)
    segmentation_workspace_dir.mkdir(parents=True, exist_ok=True)
    raw_mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    digitized_dir.mkdir(parents=True, exist_ok=True)
    if hybrid_bundle is not None:
        hybrid_metadata_dir.mkdir(parents=True, exist_ok=True)
    if postprocess_mode == "viterbi_trace":
        trace_metadata_dir.mkdir(parents=True, exist_ok=True)
        if trace_debug_cfg["enabled"]:
            trace_debug_root_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["nnUNet_results"] = str(model_results_dir)

    segmentation_chunk_profiles: list[dict[str, Any]] = []

    def run_batched_segmentation() -> list[dict[str, Any]]:
        total_chunks = max(len(chunks), 1)
        total_images = int(len(staged_df))
        chunk_jobs: list[dict[str, Any]] = []
        for part_id, chunk_df in enumerate(chunks):
            case_ids = chunk_df["record_id"].tolist()
            chunk_image_count = int(len(chunk_df))
            slot = segmentation_device_slots[part_id % len(segmentation_device_slots)]
            command = build_segmentation_command(
                staged_input_dir=staged_input_dir,
                segmentation_workspace_dir=segmentation_workspace_dir,
                dataset_name=dataset_name,
                folds=folds,
                trainer_name=trainer_name,
                configuration=configuration,
                plans_name=plans_name,
                checkpoint_name=checkpoint_name,
                npp=npp,
                nps=nps,
                device=str(slot["command_device"]),
                num_parts=total_chunks,
                part_id=part_id,
            )
            chunk_jobs.append(
                {
                    "part_id": part_id,
                    "num_parts": total_chunks,
                    "image_count": chunk_image_count,
                    "case_ids": case_ids,
                    "command": command,
                    "device_label": str(slot["label"]),
                    "env_overrides": dict(slot["env_overrides"]),
                }
            )
        chunk_profiles_by_part, pending_chunk_jobs = (
            partition_segmentation_jobs_for_resume(
                chunk_jobs,
                segmentation_workspace_dir=segmentation_workspace_dir,
            )
            if resume_existing
            else ({}, chunk_jobs)
        )
        for part_id in sorted(chunk_profiles_by_part):
            profile = chunk_profiles_by_part[part_id]
            tracker.update_stage(
                "run_batched_segmentation",
                detail={
                    "progress": {
                        "completed_chunks": len(chunk_profiles_by_part),
                        "total_chunks": total_chunks,
                        "completed_images": completed_images_for_part_ids(chunk_profiles_by_part),
                        "total_images": total_images,
                        "last_completed_chunk": {
                            "part_id": part_id + 1,
                            "image_count": int(profile["image_count"]),
                            "device": str(profile["device"]),
                            "reused_existing": True,
                        },
                    }
                },
                result={"latest_chunk": profile},
                message=f"Reusing segmentation chunk {part_id + 1}/{total_chunks} from existing masks",
            )
        resolved_segmentation_concurrency = max(
            1,
            min(segmentation_max_concurrency, len(segmentation_device_slots), max(len(pending_chunk_jobs), 1)),
        )

        if pending_chunk_jobs and resolved_segmentation_concurrency == 1:
            for job in pending_chunk_jobs:
                part_id = int(job["part_id"])
                chunk_image_count = int(job["image_count"])
                case_ids = list(job["case_ids"])
                device_label = str(job["device_label"])
                completed_images_before_chunk = completed_images_for_part_ids(
                    chunk_profiles_by_part,
                    before_part_id=part_id,
                )
                tracker.update_stage(
                    "run_batched_segmentation",
                    detail={
                        "progress": {
                            "completed_chunks": part_id,
                            "total_chunks": total_chunks,
                            "completed_images": completed_images_before_chunk,
                            "total_images": total_images,
                            "current_chunk": {
                                "part_id": part_id + 1,
                                "image_count": chunk_image_count,
                                "completed_images": 0,
                                "device": device_label,
                            },
                        }
                    },
                    message=(
                        f"Segmentation chunk {part_id + 1}/{total_chunks} started "
                        f"({chunk_image_count} images on {device_label})"
                    ),
                )
                started = time.time()

                def emit_chunk_progress() -> None:
                    detail, message = build_segmentation_progress_update(
                        part_id=part_id,
                        total_chunks=total_chunks,
                        chunk_image_count=chunk_image_count,
                        completed_chunk_images=count_completed_segmentation_masks(
                            segmentation_workspace_dir,
                            case_ids,
                        ),
                        completed_images_before_chunk=completed_images_before_chunk,
                        total_images=total_images,
                        elapsed_sec=time.time() - started,
                    )
                    detail["progress"]["current_chunk"]["device"] = device_label
                    tracker.update_stage(
                        "run_batched_segmentation",
                        detail=detail,
                        message=message,
                    )

                chunk_profile = run_segmentation_chunk_job(
                    job,
                    cwd=project_root,
                    env_base=env,
                    profiling_enabled=profiling_enabled,
                    profiling_mode=profiling_mode,
                    stream_output=False,
                    log_output=False,
                    heartbeat_interval_sec=segmentation_progress_interval_sec,
                    heartbeat=emit_chunk_progress,
                )
                chunk_profiles_by_part[part_id] = chunk_profile
                tracker.update_stage(
                    "run_batched_segmentation",
                    detail={
                        "progress": {
                            "completed_chunks": part_id + 1,
                            "total_chunks": total_chunks,
                            "completed_images": completed_images_before_chunk + chunk_image_count,
                            "total_images": total_images,
                            "current_chunk": {
                                "part_id": part_id + 1,
                                "image_count": chunk_image_count,
                                "completed_images": chunk_image_count,
                                "device": device_label,
                            },
                            "elapsed_sec": chunk_profile["duration_sec"],
                        }
                    },
                    result={"latest_chunk": chunk_profile},
                    message=f"Segmentation chunk {part_id + 1}/{total_chunks} finished",
                )
        elif pending_chunk_jobs:
            pending_jobs: deque[dict[str, Any]] = deque(pending_chunk_jobs)
            active_jobs_by_future: dict[Any, dict[str, Any]] = {}
            started_at = time.time()
            poll_timeout = segmentation_progress_interval_sec or 1.0

            with ThreadPoolExecutor(max_workers=resolved_segmentation_concurrency) as executor:
                while pending_jobs or active_jobs_by_future:
                    while pending_jobs and len(active_jobs_by_future) < resolved_segmentation_concurrency:
                        job = pending_jobs.popleft()
                        part_id = int(job["part_id"])
                        tracker.update_stage(
                            "run_batched_segmentation",
                            detail={
                                "progress": {
                                    "completed_chunks": len(chunk_profiles_by_part),
                                    "total_chunks": total_chunks,
                                    "completed_images": sum(
                                        int(profile["image_count"])
                                        for profile in chunk_profiles_by_part.values()
                                        if int(profile["returncode"]) == 0
                                    ),
                                    "total_images": total_images,
                                }
                            },
                            message=(
                                f"Segmentation chunk {part_id + 1}/{total_chunks} started "
                                f"({job['image_count']} images on {job['device_label']})"
                            ),
                        )
                        future = executor.submit(
                            run_segmentation_chunk_job,
                            job,
                            cwd=project_root,
                            env_base=env,
                            profiling_enabled=profiling_enabled,
                            profiling_mode=profiling_mode,
                            stream_output=False,
                            log_output=False,
                        )
                        active_jobs_by_future[future] = job

                    done, _ = wait(
                        active_jobs_by_future.keys(),
                        timeout=poll_timeout,
                        return_when=FIRST_COMPLETED,
                    )

                    running_chunks = []
                    completed_images = sum(
                        int(profile["image_count"])
                        for profile in chunk_profiles_by_part.values()
                        if int(profile["returncode"]) == 0
                    )
                    for job in active_jobs_by_future.values():
                        completed_chunk_images = count_completed_segmentation_masks(
                            segmentation_workspace_dir,
                            list(job["case_ids"]),
                        )
                        completed_images += completed_chunk_images
                        running_chunks.append(
                            {
                                "part_id": int(job["part_id"]),
                                "image_count": int(job["image_count"]),
                                "completed_images": completed_chunk_images,
                                "device": str(job["device_label"]),
                            }
                        )

                    detail, message = build_parallel_segmentation_progress_update(
                        total_chunks=total_chunks,
                        completed_chunks=len(chunk_profiles_by_part),
                        total_images=total_images,
                        completed_images=completed_images,
                        running_chunks=running_chunks,
                        queued_chunks=len(pending_jobs),
                        max_concurrency=resolved_segmentation_concurrency,
                        elapsed_sec=time.time() - started_at,
                    )
                    tracker.update_stage(
                        "run_batched_segmentation",
                        detail=detail,
                        message=message if not done else None,
                    )

                    for future in done:
                        job = active_jobs_by_future.pop(future)
                        chunk_profile = future.result()
                        part_id = int(chunk_profile["part_id"])
                        chunk_profiles_by_part[part_id] = chunk_profile
                        tracker.update_stage(
                            "run_batched_segmentation",
                            detail={
                                "progress": {
                                    "completed_chunks": len(chunk_profiles_by_part),
                                    "total_chunks": total_chunks,
                                    "completed_images": sum(
                                        int(profile["image_count"])
                                        for profile in chunk_profiles_by_part.values()
                                        if int(profile["returncode"]) == 0
                                    ),
                                    "total_images": total_images,
                                    "last_completed_chunk": {
                                        "part_id": part_id + 1,
                                        "image_count": int(job["image_count"]),
                                        "device": str(job["device_label"]),
                                    },
                                }
                            },
                            result={"latest_chunk": chunk_profile},
                            message=(
                                f"Segmentation chunk {part_id + 1}/{total_chunks} finished "
                                f"on {job['device_label']}"
                            ),
                        )

        chunk_profiles = [chunk_profiles_by_part[index] for index in sorted(chunk_profiles_by_part)]
        failed_chunks = [profile for profile in chunk_profiles if int(profile["returncode"]) != 0]
        if failed_chunks and not allow_failures:
            failed_ids = ", ".join(str(int(profile["part_id"]) + 1) for profile in failed_chunks)
            raise RuntimeError(
                summarize_segmentation_failures(
                    failed_chunks,
                    prefix=f"Batched segmentation failed for chunk(s): {failed_ids}.",
                )
            )

        successful_chunks = [profile for profile in chunk_profiles if profile["returncode"] == 0]
        if not successful_chunks:
            raise RuntimeError(
                summarize_segmentation_failures(
                    failed_chunks,
                    prefix="All batched segmentation chunks failed.",
                )
            )
        return chunk_profiles

    segmentation_chunk_profiles = tracker.run_stage(
        "run_batched_segmentation",
        run_batched_segmentation,
        detail={
            "dataset_name": dataset_name,
            "trainer_name": trainer_name,
            "configuration": configuration,
            "segmentation_devices": [str(slot["label"]) for slot in segmentation_device_slots],
            "segmentation_max_concurrency": segmentation_max_concurrency,
        },
    )

    postprocess_profiles: list[dict[str, Any]] = []

    def digitize_predictions() -> list[dict[str, Any]]:
        started_at = time.time()

        def should_emit_digitization_completion(completed: int, total: int, result: dict[str, Any]) -> bool:
            if str(result.get("status")) == "failed":
                return True
            if total <= 20 or completed == total:
                return True
            if total <= 200:
                return completed % 10 == 0
            if total <= 1000:
                return completed % 25 == 0
            return completed % 100 == 0

        return digitize_prediction_rows(
            staged_df,
            helper_module=helper_module,
            segmentation_workspace_dir=segmentation_workspace_dir,
            raw_mask_dir=raw_mask_dir,
            overlay_dir=overlay_dir,
            digitized_dir=digitized_dir,
            hybrid_metadata_dir=hybrid_metadata_dir if hybrid_bundle is not None else None,
            trace_metadata_dir=trace_metadata_dir if postprocess_mode == "viterbi_trace" else None,
            hybrid_bundle=hybrid_bundle,
            postprocess_mode=postprocess_mode,
            trace_cfg=trace_cfg,
            trace_debug_cfg=trace_debug_cfg if trace_debug_cfg["enabled"] else None,
            profiling_mode=profiling_mode,
            profiler_trace_dir=profiler_trace_dir,
            profiling_enabled=profiling_enabled,
            torch_profiler_max_images=int(cfg.get("torch_profiler_max_images", 4)),
            allow_failures=allow_failures,
            resume_existing=resume_existing,
            trace_debug_root_dir=trace_debug_root_dir if trace_debug_cfg["enabled"] else None,
            trace_debug_record_ids=trace_debug_record_ids,
            max_workers=digitize_num_workers,
            progress_interval_sec=digitization_progress_interval_sec,
            timing_log_path=digitization_timing_log_path if digitization_timing_enabled else None,
            phase_logging_enabled=digitization_phase_logging_enabled,
            progress_callback=lambda completed, total, result: (
                lambda detail, message: tracker.update_stage(
                    "digitize_predictions",
                    detail=detail,
                    message=message if should_emit_digitization_completion(completed, total, result) else None,
                )
            )(
                *build_digitization_progress_update(
                    completed_images=completed,
                    total_images=total,
                    elapsed_sec=time.time() - started_at,
                    record_id=str(result.get("record_id")) if result.get("record_id") is not None else None,
                    latest_status=str(result.get("status")) if result.get("status") is not None else None,
                )
            ),
            status_callback=lambda detail, message: tracker.update_stage(
                "digitize_predictions",
                detail=detail,
                message=message,
            ),
        )

    postprocess_profiles = tracker.run_stage(
        "digitize_predictions",
        digitize_predictions,
        detail={
            "segmentation_workspace_dir": segmentation_workspace_dir,
            "digitized_dir": digitized_dir,
            "digitize_num_workers": digitize_num_workers,
            "digitization_timing_enabled": digitization_timing_enabled,
            "digitization_timing_log_path": digitization_timing_log_path if digitization_timing_enabled else None,
            "digitization_phase_logging_enabled": digitization_phase_logging_enabled,
        },
    )

    output_inventory_df = tracker.run_stage(
        "collect_output_inventory",
        lambda: collect_output_inventory(
            {
                "segmentation_raw": raw_mask_dir,
                "segmentation_overlay": overlay_dir,
                "digitized": digitized_dir,
                **({"hybrid_metadata": hybrid_metadata_dir} if hybrid_bundle is not None else {}),
                **({"trace_debug": trace_debug_root_dir} if trace_debug_cfg["enabled"] else {}),
            },
            progress_callback=lambda progress: tracker.update_stage(
                "collect_output_inventory",
                detail={"progress": progress},
                message=(
                    f"Collecting output inventory for {progress['group']} "
                    f"({progress['completed_groups'] + 1}/{progress['total_groups']})"
                    if progress["phase"] == "start_group"
                    else (
                        f"Scanning {progress['group']}: {progress['group_files']} files found so far"
                        if progress["phase"] == "scan_group"
                        and (
                            int(progress.get("group_files", 0)) == 1
                            or int(progress.get("group_files", 0)) % 250 == 0
                        )
                        else (
                            f"Collected {progress['discovered_files']} output files across "
                            f"{progress['completed_groups']}/{progress['total_groups']} groups"
                            if progress["phase"] == "finish_group"
                            else None
                        )
                    )
                ),
            ),
        ),
        detail={"work_dir": work_dir},
    )

    successful_postprocess = [profile for profile in postprocess_profiles if profile["status"] == "completed"]
    total_duration_sec = sum(float(profile["duration_sec"]) for profile in segmentation_chunk_profiles if profile["returncode"] == 0) + sum(
        float(profile["duration_sec"]) for profile in successful_postprocess
    )
    profiling_payload = {
        "profiling_enabled": profiling_enabled,
        "profiling_mode": profiling_mode if profiling_enabled else "none",
        "device": {
            "requested": device,
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "torch_cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "stage_durations": build_stage_profile_summary(tracker),
        "segmentation_chunks": segmentation_chunk_profiles,
        "postprocess_records": postprocess_profiles,
        "totals": {
            "selected_images": int(len(selected_inputs_df)),
            "staged_images": int(len(staged_df)),
            "segmentation_chunk_count": int(len(segmentation_chunk_profiles)),
            "successful_digitized_images": int(len(successful_postprocess)),
            "failed_digitized_images": int(len(postprocess_profiles) - len(successful_postprocess)),
            "combined_profiled_duration_sec": round(total_duration_sec, 4),
            "images_per_sec": round(len(successful_postprocess) / total_duration_sec, 4) if total_duration_sec > 0 else None,
        },
    }

    summary = {
        "preset_path": str(preset_path),
        "repo_dir": str(repo_dir) if repo_dir is not None else None,
        "helper_module_path": str(helper_module_path),
        "input_image_dir": str(input_image_dir),
        "model_dir": str(model_dir),
        "work_dir": str(work_dir),
        "staged_input_dir": str(staged_input_dir),
        "segmentation_workspace_dir": str(segmentation_workspace_dir),
        "raw_mask_dir": str(raw_mask_dir),
        "overlay_dir": str(overlay_dir),
        "digitized_dir": str(digitized_dir),
        "hybrid_metadata_dir": str(hybrid_metadata_dir) if hybrid_bundle is not None else None,
        "trace_debug_root_dir": str(trace_debug_root_dir) if trace_debug_cfg["enabled"] else None,
        "selected_images": int(len(selected_inputs_df)),
        "staged_images": int(len(staged_df)),
        "digitized_images": int(len(successful_postprocess)),
        "output_files": int(len(output_inventory_df)),
        "dataset_name": dataset_name,
        "trainer_name": trainer_name,
        "configuration": configuration,
        "plans_name": plans_name,
        "checkpoint_name": checkpoint_name,
        "hybrid_refiner_checkpoint": str(hybrid_refiner_checkpoint) if hybrid_refiner_checkpoint is not None else None,
        "profiling_path": str((work_dir / "profiling.json").resolve()),
        "profiling": profiling_payload["totals"],
        "run_status": "completed",
    }

    tracker.run_stage(
        "write_summary",
        lambda: save_run_artifacts(
            work_dir=work_dir,
            selected_inputs_df=selected_inputs_df,
            staging_manifest_df=staging_manifest_df,
            preflight_df=preflight_df,
            output_inventory_df=output_inventory_df,
            summary=summary,
            profiling_payload=profiling_payload,
            progress_callback=lambda progress: tracker.update_stage(
                "write_summary",
                detail={"progress": progress},
                message=(
                    f"Writing {progress['artifact_name']} "
                    f"({progress['completed_artifacts'] + 1}/{progress['total_artifacts']})"
                    if progress["phase"] == "start_artifact"
                    else (
                        f"Wrote {progress['completed_artifacts']}/{progress['total_artifacts']} summary artifacts"
                        if progress["phase"] == "finish_artifact"
                        else None
                    )
                ),
            ),
        ),
        detail={"work_dir": work_dir},
    )

    tracker.complete_run(summary=summary)
    print_kv(
        "workflow.summary",
        {"workflow": "ecg_digitiser_batch", "summary_path": work_dir / "run_summary.json"},
        style="green",
        target_console=console,
    )


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_inference_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
