from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
import rootutils
import torch
from torchvision.transforms.functional import rotate
from torchvision.transforms import InterpolationMode
import wfdb
from rich.console import Console
from rich.table import Table

from src.hybrid_ecg_digitiser import (
    DEFAULT_SIGNAL_SAMPLES,
    EXPECTED_LEADS,
    compute_visibility_fraction,
    lead_order_from_mapping,
    load_wfdb_as_lead_matrix,
    signals_to_dense_matrix,
)
from src.inferences.ecg_digitiser_batch import load_digitize_helper_module, pil_rgb_to_tensor
from src.pipeline.config import to_namespace
from src.pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, write_json
from src.pipeline.extract_ecg import LEAD_ORDER, _find_points_csv
from src.pipeline.extract_ecg_v2_transform import (
    load_transform_config,
    recompute_transformed_case,
)
from src.pipeline.prepare_ecg_digitiser_finetune_v2 import build_split_assignments, rasterize_multilabel_mask


WORKFLOW_NAME = "prepare_hybrid_ecg_digitiser_data"
DEFAULT_PLOTTED_PIXELS_KEY = "dense_plotted_pixels"


def _resolve_project_root() -> Path:
    return Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))


def _table(console: Console, title: str, rows: list[tuple[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def _safe_rotation_angle(helper_module: Any, image_tensor: torch.Tensor) -> float:
    angle = float(helper_module.get_rotation_angle(image_tensor.permute(1, 2, 0).numpy().astype(np.uint8)))
    if math.isnan(angle):
        return 0.0
    return angle


def _build_signal_values_from_mask(
    *,
    image_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    helper_module: Any,
) -> dict[str, np.ndarray | None]:
    signal_masks_cropped, signal_positions_cropped, _ = helper_module.cut_binary(mask_tensor, image_tensor)
    x_pixel_list = [mask.shape[2] for mask in signal_masks_cropped.values() if mask is not None]
    if not x_pixel_list:
        return {lead: None for lead in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))}

    x_pixel_list_median = np.median(x_pixel_list)
    x_pixel_list_below_2x_median_mean = np.mean([value for value in x_pixel_list if value < 2 * x_pixel_list_median])
    sec_per_pixel = 2.5 / x_pixel_list_below_2x_median_mean
    mm_per_pixel = 25 * sec_per_pixel
    sec_per_pixel = mm_per_pixel / 25
    mv_per_pixel = mm_per_pixel / 10

    signal_values: dict[str, np.ndarray | None] = {}
    for lead in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None)):
        mask = signal_masks_cropped.get(lead)
        if mask is None:
            signal_values[lead] = None
            continue
        signal_values[lead] = (
            helper_module.vectorise(
                image_tensor,
                mask,
                signal_positions_cropped[lead]["y1"],
                sec_per_pixel,
                mv_per_pixel,
                helper_module.Y_SHIFT_RATIO,
                lead,
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
    return signal_values


def _provisional_from_image_and_mask(
    *,
    image_array: np.ndarray,
    mask_array: np.ndarray,
    helper_module: Any,
    lead_order: Iterable[str],
) -> tuple[np.ndarray, np.ndarray]:
    image_pil = Image.fromarray(np.asarray(image_array, dtype=np.uint8)).convert("RGB")
    image_tensor = pil_rgb_to_tensor(image_pil)
    mask_tensor = torch.from_numpy(np.asarray(mask_array, dtype=np.uint8)).unsqueeze(0)
    angle = _safe_rotation_angle(helper_module, image_tensor)
    rotated_image = rotate(image_tensor, angle)
    rotated_mask = rotate(mask_tensor, angle, interpolation=InterpolationMode.NEAREST)
    signal_values = _build_signal_values_from_mask(
        image_tensor=rotated_image,
        mask_tensor=rotated_mask,
        helper_module=helper_module,
    )
    return signals_to_dense_matrix(signal_values, lead_order=tuple(lead_order))


def _collect_synthetic_pairs(
    generated_images_dir: Path,
    *,
    max_cases: int | None,
) -> list[tuple[Path, Path]]:
    json_paths = sorted(generated_images_dir.rglob("*.json"))
    pairs: list[tuple[Path, Path]] = []
    for json_path in json_paths:
        image_path = json_path.with_suffix(".png")
        if not image_path.is_file():
            continue
        pairs.append((image_path, json_path))
        if max_cases is not None and len(pairs) >= max_cases:
            break
    return pairs


def _generated_mask_from_json(
    *,
    json_path: Path,
    plotted_pixels_key: str,
) -> tuple[np.ndarray, list[str]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    image_height = int(payload["height"])
    image_width = int(payload["width"])
    leads = payload.get("leads_augmented") or payload.get("leads") or []
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    lead_names: list[str] = []
    mapping = {lead: idx + 1 for idx, lead in enumerate(EXPECTED_LEADS)}
    for lead in leads:
        lead_name = str(lead.get("lead_name", "")).strip()
        if lead_name not in mapping:
            continue
        lead_names.append(lead_name)
        for row, col in lead.get(plotted_pixels_key, []) or lead.get("plotted_pixels", []):
            row_i = int(round(float(row)))
            col_i = int(round(float(col)))
            if 0 <= row_i < image_height and 0 <= col_i < image_width:
                mask[row_i, col_i] = mapping[lead_name]
    return mask, sorted(set(lead_names))


def _record_path_from_image(image_path: Path, prepared_records_dir: Path) -> Path | None:
    matches = list(prepared_records_dir.rglob(f"{image_path.stem}.hea"))
    if not matches:
        return None
    return matches[0].with_suffix("")


def _build_synthetic_artifact(
    *,
    image_path: Path,
    json_path: Path,
    prepared_records_dir: Path,
    helper_module: Any,
    plotted_pixels_key: str,
    artifact_dir: Path,
) -> dict[str, Any]:
    mask, present_leads = _generated_mask_from_json(json_path=json_path, plotted_pixels_key=plotted_pixels_key)
    image = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    provisional_waveform, provisional_visibility = _provisional_from_image_and_mask(
        image_array=image,
        mask_array=mask,
        helper_module=helper_module,
        lead_order=EXPECTED_LEADS,
    )
    record_path = _record_path_from_image(image_path, prepared_records_dir)
    if record_path is None:
        raise FileNotFoundError(f"Prepared WFDB record not found for {image_path.stem}")
    target_waveform = load_wfdb_as_lead_matrix(record_path, lead_order=EXPECTED_LEADS, target_samples=DEFAULT_SIGNAL_SAMPLES)
    target_visibility = np.ones_like(target_waveform, dtype=np.float32)

    artifact_path = artifact_dir / f"{image_path.stem}.npz"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_path,
        provisional_waveform=provisional_waveform.astype(np.float32),
        provisional_visibility=provisional_visibility.astype(np.float32),
        target_waveform=target_waveform.astype(np.float32),
        target_visibility=target_visibility.astype(np.float32),
    )
    return {
        "record_id": image_path.stem,
        "artifact_path": str(artifact_path.resolve()),
        "source_type": "synthetic_pretrain",
        "present_leads": ",".join(present_leads),
        "observed_fraction_mean": float(compute_visibility_fraction(provisional_visibility).mean()),
    }


def _collect_extracted_pairs(
    image_dir: Path,
    points_dir: Path,
    *,
    fallback_prefix_match: bool,
    max_cases: int | None,
) -> list[tuple[Path, Path]]:
    image_paths = sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    pairs: list[tuple[Path, Path]] = []
    for image_path in image_paths:
        points_path = _find_points_csv(image_path.stem, points_dir, fallback_prefix_match=fallback_prefix_match)
        if points_path is None:
            continue
        pairs.append((image_path, points_path))
        if max_cases is not None and len(pairs) >= max_cases:
            break
    return pairs


def _build_extracted_artifact(
    *,
    image_path: Path,
    points_path: Path,
    helper_module: Any,
    transform_config: dict[str, Any],
    artifact_dir: Path,
) -> dict[str, Any]:
    transformed = recompute_transformed_case(image_path, points_path, config=transform_config)
    transformed_image = np.asarray(transformed["final_prethreshold_img"], dtype=np.uint8)
    transformed_points = transformed["final_prethreshold_points"]
    mask = rasterize_multilabel_mask(
        {lead: np.asarray(transformed_points.get(lead, np.zeros((0, 2), dtype=np.float32))) for lead in LEAD_ORDER},
        shape=transformed_image.shape,
    )
    provisional_waveform, provisional_visibility = _provisional_from_image_and_mask(
        image_array=transformed_image,
        mask_array=mask,
        helper_module=helper_module,
        lead_order=EXPECTED_LEADS,
    )
    target_waveform = provisional_waveform.astype(np.float32, copy=True)
    target_visibility = provisional_visibility.astype(np.float32, copy=True)

    artifact_path = artifact_dir / f"{image_path.stem}.npz"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_path,
        provisional_waveform=provisional_waveform.astype(np.float32),
        provisional_visibility=provisional_visibility.astype(np.float32),
        target_waveform=target_waveform.astype(np.float32),
        target_visibility=target_visibility.astype(np.float32),
    )
    return {
        "record_id": image_path.stem,
        "artifact_path": str(artifact_path.resolve()),
        "source_type": "extracted_finetune",
        "present_leads": ",".join(lead for lead in EXPECTED_LEADS if np.any(target_visibility[EXPECTED_LEADS.index(lead)] > 0)),
        "observed_fraction_mean": float(compute_visibility_fraction(provisional_visibility).mean()),
        "input_coordinate_space": str(transformed.get("input_coordinate_space", "unknown")),
    }


def _write_manifest(manifest_rows: list[dict[str, Any]], *, manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if not manifest_rows:
        raise RuntimeError("No manifest rows to write.")
    fieldnames = sorted({key for row in manifest_rows for key in row.keys()})
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)


def run(cfg: Any) -> None:
    console = Console()
    project_root = _resolve_project_root()
    pipeline_cfg = cfg.pipeline

    source_type = str(getattr(pipeline_cfg, "source_type", "")).strip().lower()
    if source_type not in {"synthetic_pretrain", "extracted_finetune"}:
        raise RuntimeError("source_type must be one of: synthetic_pretrain, extracted_finetune")

    work_dir = normalize_path(getattr(pipeline_cfg, "work_dir", None), project_root)
    artifact_dir = normalize_path(getattr(pipeline_cfg, "artifact_dir", None), project_root)
    repo_dir = normalize_path(getattr(pipeline_cfg, "repo_dir", "external/ECG-Digitiser"), project_root)
    if work_dir is None or artifact_dir is None or repo_dir is None:
        raise RuntimeError("work_dir, artifact_dir, and repo_dir are required.")
    work_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    helper_module = load_digitize_helper_module(repo_dir)
    split_seed = int(getattr(pipeline_cfg, "split_seed", 42))
    max_cases_raw = getattr(pipeline_cfg, "max_cases", None)
    max_cases = None if max_cases_raw in (None, "", -1, "-1") else int(max_cases_raw)

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow=WORKFLOW_NAME,
        stage_names=["validate_sources", "build_artifacts", "write_summary"],
        console=console,
        metadata={"source_type": source_type, "artifact_dir": str(artifact_dir), "repo_dir": str(repo_dir)},
    )

    if source_type == "synthetic_pretrain":
        generated_images_dir = normalize_path(getattr(pipeline_cfg, "generated_images_dir", None), project_root)
        prepared_records_dir = normalize_path(getattr(pipeline_cfg, "prepared_records_dir", None), project_root)
        if generated_images_dir is None or prepared_records_dir is None:
            raise RuntimeError("generated_images_dir and prepared_records_dir are required for synthetic_pretrain.")
        plotted_pixels_key = str(getattr(pipeline_cfg, "plotted_pixels_key", DEFAULT_PLOTTED_PIXELS_KEY))
        pairs = _collect_synthetic_pairs(generated_images_dir, max_cases=max_cases)
        source_rows = [
            ("Generated Images Dir", generated_images_dir),
            ("Prepared Records Dir", prepared_records_dir),
            ("Selected Cases", len(pairs)),
            ("Plotted Pixels Key", plotted_pixels_key),
        ]
    else:
        image_dir = normalize_path(getattr(pipeline_cfg, "source_image_dir", None), project_root)
        points_dir = normalize_path(getattr(pipeline_cfg, "source_points_dir", None), project_root)
        extract_preset_path = normalize_path(getattr(pipeline_cfg, "extract_preset_path", None), project_root)
        if image_dir is None or points_dir is None or extract_preset_path is None:
            raise RuntimeError("source_image_dir, source_points_dir, and extract_preset_path are required for extracted_finetune.")
        fallback_prefix_match = bool(getattr(pipeline_cfg, "fallback_prefix_match", True))
        transform_config = load_transform_config(extract_preset_path)
        pairs = _collect_extracted_pairs(
            image_dir,
            points_dir,
            fallback_prefix_match=fallback_prefix_match,
            max_cases=max_cases,
        )
        source_rows = [
            ("Source Image Dir", image_dir),
            ("Source Points Dir", points_dir),
            ("Extract Preset", extract_preset_path),
            ("Selected Cases", len(pairs)),
        ]

    _table(
        console,
        title="Hybrid ECG Digitiser Artifact Prep",
        rows=[("Source Type", source_type), ("Work Dir", work_dir), ("Artifact Dir", artifact_dir), *source_rows],
    )

    if not pairs:
        raise RuntimeError("No source pairs were found for hybrid artifact preparation.")

    tracker.run_stage("validate_sources", lambda: {"selected_cases": len(pairs), "source_type": source_type})

    def build_artifacts() -> dict[str, Any]:
        assignments = build_split_assignments([image_path.stem for image_path, _ in pairs], seed=split_seed)
        manifest_rows: list[dict[str, Any]] = []
        for index, (image_path, second_path) in enumerate(pairs, start=1):
            if source_type == "synthetic_pretrain":
                result = _build_synthetic_artifact(
                    image_path=image_path,
                    json_path=second_path,
                    prepared_records_dir=prepared_records_dir,
                    helper_module=helper_module,
                    plotted_pixels_key=plotted_pixels_key,
                    artifact_dir=artifact_dir,
                )
            else:
                result = _build_extracted_artifact(
                    image_path=image_path,
                    points_path=second_path,
                    helper_module=helper_module,
                    transform_config=transform_config,
                    artifact_dir=artifact_dir,
                )
            result["split"] = assignments[image_path.stem]
            manifest_rows.append(result)
            tracker.update_stage(
                "build_artifacts",
                detail={"progress": {"completed": index, "total": len(pairs)}},
                result={"latest_record": result["record_id"]},
                message=f"Built hybrid artifact {index}/{len(pairs)}: {result['record_id']}",
            )

        manifest_path = work_dir / "manifest.csv"
        _write_manifest(manifest_rows, manifest_path=manifest_path)
        return {
            "artifact_count": len(manifest_rows),
            "manifest_path": str(manifest_path),
            "split_counts": {
                split: sum(1 for row in manifest_rows if row["split"] == split)
                for split in ("train", "val", "test")
            },
        }

    build_summary = tracker.run_stage("build_artifacts", build_artifacts)
    summary = {
        "source_type": source_type,
        "artifact_dir": str(artifact_dir),
        "artifact_count": build_summary["artifact_count"],
        "manifest_path": build_summary["manifest_path"],
        "split_counts": build_summary["split_counts"],
        "signal_samples": DEFAULT_SIGNAL_SAMPLES,
        "lead_order": list(EXPECTED_LEADS),
    }
    tracker.run_stage("write_summary", lambda: write_json(work_dir / "run_summary.json", summary))
    tracker.complete_run(summary=summary)


def build_runtime_namespace(cfg: dict[str, Any]) -> Any:
    return to_namespace({"pipeline": cfg})
