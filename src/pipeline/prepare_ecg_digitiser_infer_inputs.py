from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import rootutils
from rich.console import Console
from rich.table import Table
import torch
from torchvision.io import write_png

try:
    from src.pipeline.ecg_digitiser_crop_and_rotate import build_crop_and_rotate_config, crop_and_rotate_image
    from src.pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, write_json
    from src.utils.logging import print_kv
except ModuleNotFoundError:
    from pipeline.ecg_digitiser_crop_and_rotate import build_crop_and_rotate_config, crop_and_rotate_image
    from pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, write_json
    from utils.logging import print_kv


WORKFLOW_NAME = "prepare_ecg_digitiser_infer_inputs"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def sanitize_filename_token(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return sanitized or "image"


def build_case_id(index: int, stem: str) -> str:
    return f"{index:05d}_{sanitize_filename_token(stem)}"


def pil_rgb_to_tensor(image: Image.Image) -> torch.Tensor:
    rgb = image.convert("RGB")
    array = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def collect_input_inventory(image_dir: Path) -> pd.DataFrame:
    files = sorted(
        [
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ],
        key=lambda path: path.name.lower(),
    )
    rows = [
        {
            "image_stem": path.stem,
            "image_name": path.name,
            "source_path": str(path.resolve()),
        }
        for path in files
    ]
    return pd.DataFrame(rows)


def limit_input_inventory(inventory_df: pd.DataFrame, max_inputs: int) -> pd.DataFrame:
    if max_inputs < 0:
        return inventory_df
    return inventory_df.head(max_inputs).copy().reset_index(drop=True)


def load_digitize_helper_module() -> Any:
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))
    project_root_text = str(project_root)
    if project_root_text not in sys.path:
        sys.path.insert(0, project_root_text)

    loaded_src = sys.modules.get("src")
    if loaded_src is not None:
        loaded_src_file = getattr(loaded_src, "__file__", "") or ""
        if project_root_text not in loaded_src_file:
            for module_key in [key for key in sys.modules if key == "src" or key.startswith("src.")]:
                sys.modules.pop(module_key, None)

    return importlib.import_module("src.ecg_digitiser_helper")


def stage_selected_inputs(
    inventory_df: pd.DataFrame,
    *,
    run_input_dir: Path,
    allow_failures: bool,
    helper_module: Any,
    max_workers: int,
    crop_and_rotate_cfg: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> pd.DataFrame:
    if run_input_dir.exists():
        for path in run_input_dir.iterdir():
            if path.is_file():
                path.unlink()
    else:
        run_input_dir.mkdir(parents=True, exist_ok=True)

    total_rows = len(inventory_df)
    if total_rows == 0:
        raise RuntimeError("No input images were provided for staging.")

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
    run_input_dir.mkdir(parents=True, exist_ok=True)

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


def _print_table(console: Console, title: str, rows: list[tuple[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def _write_prepare_artifacts(
    *,
    work_dir: Path,
    selected_inputs_df: pd.DataFrame,
    staging_manifest_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    selected_inputs_df.to_csv(work_dir / "prepare_selected_inputs.csv", index=False)
    staging_manifest_df.to_csv(work_dir / "prepare_staging_manifest.csv", index=False)
    write_json(work_dir / "prepare_run_summary.json", summary)


def run(cfg: Any) -> None:
    console = Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))
    pipeline_cfg = cfg.pipeline

    input_image_dir = normalize_path(getattr(pipeline_cfg, "input_image_dir", None), project_root)
    run_input_dir = normalize_path(getattr(pipeline_cfg, "run_input_dir", None), project_root)
    work_dir = normalize_path(getattr(pipeline_cfg, "work_dir", None), project_root)
    if input_image_dir is None or run_input_dir is None or work_dir is None:
        raise RuntimeError("input_image_dir, run_input_dir, and work_dir are required.")

    allow_failures = bool(getattr(pipeline_cfg, "allow_failures", True))
    prepare_num_workers = max(1, int(getattr(pipeline_cfg, "prepare_num_workers", 1)))
    max_inputs = int(getattr(pipeline_cfg, "max_inputs", -1))
    crop_and_rotate_cfg = build_crop_and_rotate_config(getattr(pipeline_cfg, "crop_and_rotate", None))
    helper_module = load_digitize_helper_module()
    helper_module_path = Path(str(getattr(helper_module, "__file__", project_root / "src/ecg_digitiser_helper.py"))).resolve()

    available_inputs_df = collect_input_inventory(input_image_dir)
    selected_inputs_df = limit_input_inventory(available_inputs_df, max_inputs)
    if selected_inputs_df.empty:
        raise RuntimeError("No input images selected. Check prepare.params.input_image_dir.")

    _print_table(
        console,
        "ECG Digitiser Inference Input Preparation",
        [
            ("Input Image Dir", input_image_dir),
            ("Prepared Image Dir", run_input_dir),
            ("Work Dir", work_dir),
            ("Available Images", len(available_inputs_df)),
            ("Selected Images", len(selected_inputs_df)),
            ("Max Inputs", max_inputs if max_inputs >= 0 else "all"),
            ("Prepare Workers", prepare_num_workers),
            ("Crop-And-Rotate", crop_and_rotate_cfg["enabled"]),
            ("Helper Module", helper_module_path),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow=WORKFLOW_NAME,
        stage_names=[
            "collect_input_inventory",
            "crop-and-rotate",
            "write_summary",
        ],
        console=console,
        summary_filename="prepare_run_summary.json",
        metadata={
            "input_image_dir": input_image_dir,
            "run_input_dir": run_input_dir,
            "available_images": int(len(available_inputs_df)),
            "max_inputs": max_inputs,
            "prepare_num_workers": prepare_num_workers,
            "crop_and_rotate_enabled": bool(crop_and_rotate_cfg["enabled"]),
            "crop_and_rotate_config": crop_and_rotate_cfg if crop_and_rotate_cfg["enabled"] else None,
            "helper_module_path": helper_module_path,
        },
    )

    tracker.start_stage("collect_input_inventory", detail={"input_image_dir": input_image_dir})
    tracker.complete_stage(
        "collect_input_inventory",
        result={
            "available_images": int(len(available_inputs_df)),
            "selected_images": int(len(selected_inputs_df)),
            "max_inputs": max_inputs,
        },
    )

    staging_manifest_df = tracker.run_stage(
        "crop-and-rotate",
        lambda: stage_selected_inputs(
            selected_inputs_df,
            run_input_dir=run_input_dir,
            allow_failures=allow_failures,
            helper_module=helper_module,
            max_workers=prepare_num_workers,
            crop_and_rotate_cfg=crop_and_rotate_cfg,
            progress_callback=lambda completed, total, record: tracker.update_stage(
                "crop-and-rotate",
                detail={
                    "progress": {
                        "prepared_images": completed,
                        "total_images": total,
                    }
                },
                result={"latest_record": record},
                message=(
                    f"Prepared {completed}/{total} images"
                    if total <= 20 or completed == total or completed % 25 == 0
                    else None
                ),
            ),
        ),
        detail={
            "run_input_dir": run_input_dir,
            "available_images": int(len(available_inputs_df)),
            "max_inputs": max_inputs,
            "prepare_num_workers": prepare_num_workers,
            "crop_and_rotate_enabled": bool(crop_and_rotate_cfg["enabled"]),
        },
    )

    prepared_df = staging_manifest_df[staging_manifest_df["status"] == "staged"].copy().reset_index(drop=True)
    summary = {
        "workflow": WORKFLOW_NAME,
        "input_image_dir": str(input_image_dir),
        "prepared_image_dir": str(run_input_dir),
        "work_dir": str(work_dir),
        "available_images": int(len(available_inputs_df)),
        "selected_images": int(len(selected_inputs_df)),
        "max_inputs": max_inputs,
        "prepared_images": int(len(prepared_df)),
        "prepare_num_workers": prepare_num_workers,
        "crop_and_rotate_enabled": bool(crop_and_rotate_cfg["enabled"]),
    }

    tracker.run_stage(
        "write_summary",
        lambda: _write_prepare_artifacts(
            work_dir=work_dir,
            selected_inputs_df=selected_inputs_df,
            staging_manifest_df=staging_manifest_df,
            summary=summary,
        ),
        detail={"work_dir": work_dir},
    )

    tracker.complete_run(summary=summary)
    print_kv(
        "workflow.summary",
        {"workflow": WORKFLOW_NAME, "summary_path": work_dir / "prepare_run_summary.json"},
        style="green",
        target_console=console,
    )
