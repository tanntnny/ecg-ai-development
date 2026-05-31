from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import rootutils
from PIL import Image
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split

from src.pipeline.config import to_namespace
from src.pipeline.ecg_digitiser_dataset import LEAD_LABEL_MAPPING, validate_nnunet_dataset_channels
from src.pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, write_json
from src.pipeline.extract_ecg import LEAD_ORDER, _find_points_csv
from src.pipeline.extract_ecg_v2_transform import (
    load_transform_config,
    recompute_transformed_case,
    translated_points_to_df,
)


WORKFLOW_NAME = "prepare_ecg_digitiser_finetune_v2"
DEFAULT_DATASET_ID = 501
DEFAULT_DATASET_NAME = "Dataset501_ExtractedECGV2"
EXPECTED_LEADS = tuple(LEAD_ORDER)
PROGRESS_LOG_EVERY_CASES = 25
PROGRESS_LOG_EVERY_SECONDS = 30.0


def _resolve_project_root() -> Path:
    return Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))


def _table(console: Console, rows: list[tuple[str, Any]]) -> None:
    table = Table(title="ECG Digitiser Fine-Tune V2 Dataset Prep")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def _case_name_for_image(image_path: Path) -> str:
    return image_path.stem


def _list_image_files(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"})


def validate_source_inventory(
    *,
    image_dir: Path,
    points_dir: Path,
    fallback_prefix_match: bool,
) -> dict[str, Any]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Source image dir not found: {image_dir}")
    if not points_dir.is_dir():
        raise FileNotFoundError(f"Source points dir not found: {points_dir}")

    image_files = _list_image_files(image_dir)
    if not image_files:
        raise RuntimeError(f"No image files found under: {image_dir}")

    pairable = 0
    missing = 0
    for image_path in image_files:
        points_csv = _find_points_csv(image_path.stem, points_dir, fallback_prefix_match=fallback_prefix_match)
        if points_csv is None:
            missing += 1
        else:
            pairable += 1

    if pairable <= 0:
        raise RuntimeError(f"No pairable image/points cases found between {image_dir} and {points_dir}")

    return {
        "image_count": len(image_files),
        "pairable_count": pairable,
        "missing_points_count": missing,
    }


def _can_stratify(labels: list[str]) -> bool:
    if len(set(labels)) < 2:
        return False
    counts = pd.Series(labels).value_counts()
    return bool((counts >= 2).all())


def build_split_assignments(
    case_names: list[str],
    *,
    seed: int,
    stratify_labels: dict[str, str] | None = None,
) -> dict[str, str]:
    shuffled = list(sorted(case_names))
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_count = int(total * 0.8)
    val_count = int(total * 0.1)
    test_count = total - train_count - val_count

    if total < 3:
        assignments = {case_name: "train" for case_name in shuffled}
        if total >= 2:
            assignments[shuffled[-1]] = "val"
        return assignments

    if stratify_labels is not None:
        labels = [str(stratify_labels[case_name]) for case_name in shuffled]
        if _can_stratify(labels):
            train_cases, temp_cases = train_test_split(
                shuffled,
                test_size=(val_count + test_count),
                random_state=seed,
                shuffle=True,
                stratify=labels,
            )
            if val_count == 0:
                val_cases, test_cases = [], list(temp_cases)
            elif test_count == 0:
                val_cases, test_cases = list(temp_cases), []
            else:
                temp_labels = [str(stratify_labels[case_name]) for case_name in temp_cases]
                val_cases, test_cases = train_test_split(
                    temp_cases,
                    test_size=test_count / (val_count + test_count),
                    random_state=seed,
                    shuffle=True,
                    stratify=temp_labels if _can_stratify(temp_labels) else None,
                )

            assignments = {case_name: "train" for case_name in train_cases}
            assignments.update({case_name: "val" for case_name in val_cases})
            assignments.update({case_name: "test" for case_name in test_cases})
            return assignments

    assignments: dict[str, str] = {}
    for index, case_name in enumerate(shuffled):
        if index < train_count:
            assignments[case_name] = "train"
        elif index < train_count + val_count:
            assignments[case_name] = "val"
        else:
            assignments[case_name] = "test"

    assert len(assignments) == total
    assert sum(1 for split in assignments.values() if split == "test") == test_count
    return assignments


def _draw_dense_polyline(
    mask: np.ndarray,
    points: np.ndarray,
    label_value: int,
    *,
    line_thickness: int,
    point_radius: int,
) -> None:
    if points.size == 0:
        return
    finite = np.isfinite(points[:, 0]) & np.isfinite(points[:, 1])
    if not bool(np.any(finite)):
        return
    pts = np.round(points[finite]).astype(np.int32)
    if pts.shape[0] == 0:
        return
    pts[:, 0] = np.clip(pts[:, 0], 0, mask.shape[1] - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, mask.shape[0] - 1)
    if pts.shape[0] == 1:
        cv2.circle(mask, (int(pts[0, 0]), int(pts[0, 1])), int(point_radius), int(label_value), -1, cv2.LINE_8)
        return
    cv2.polylines(mask, [pts.reshape(-1, 1, 2)], False, int(label_value), int(line_thickness), cv2.LINE_8)
    for point in pts[:: max(int(math.ceil(pts.shape[0] / 1200.0)), 1)]:
        cv2.circle(mask, (int(point[0]), int(point[1])), int(point_radius), int(label_value), -1, cv2.LINE_8)


def _count_nonempty_leads(points_by_lead: dict[str, np.ndarray]) -> int:
    count = 0
    for lead in EXPECTED_LEADS:
        points = points_by_lead.get(lead)
        if points is None:
            continue
        if np.asarray(points).size > 0:
            count += 1
    return count


def rasterize_mask(
    points_by_lead: dict[str, np.ndarray],
    *,
    shape: tuple[int, int],
    multilabel: bool = True,
    line_thickness: int = 1,
    point_radius: int = 1,
) -> np.ndarray:
    height, width = shape
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid mask shape: {(height, width)}")
    if line_thickness <= 0:
        raise ValueError(f"line_thickness must be positive, got {line_thickness}.")
    if point_radius < 0:
        raise ValueError(f"point_radius must be non-negative, got {point_radius}.")
    mask = np.zeros((height, width), dtype=np.uint8)
    for lead in EXPECTED_LEADS:
        label_value = LEAD_LABEL_MAPPING[lead] if multilabel else 1
        _draw_dense_polyline(
            mask,
            np.asarray(points_by_lead.get(lead, np.zeros((0, 2), dtype=np.float32))),
            label_value,
            line_thickness=line_thickness,
            point_radius=point_radius,
        )
    return mask


def _prepare_output_dirs(dataset_output_dir: Path) -> dict[str, Path]:
    folders = {
        "imagesTr": dataset_output_dir / "imagesTr",
        "labelsTr": dataset_output_dir / "labelsTr",
        "imagesTs": dataset_output_dir / "imagesTs",
        "labelsTs": dataset_output_dir / "labelsTs",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    return folders


def _write_dataset_json(dataset_output_dir: Path, num_training: int, *, mask_multilabel: bool) -> Path:
    dataset_json_path = dataset_output_dir / "dataset.json"
    dataset_json = {
        "channel_names": {"0": "Signals"},
        "labels": {"background": 0, **LEAD_LABEL_MAPPING} if mask_multilabel else {"background": 0, "signal": 1},
        "numTraining": int(num_training),
        "file_ending": ".png",
    }
    dataset_json_path.write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")
    return dataset_json_path


def _sanitize_worker_count(value: Any, *, default: int = 1) -> int:
    if value in (None, "", 0, "0"):
        return default
    return max(1, int(value))


def _build_case_row(case_name: str, image_path: Path, points_csv: Path | None) -> dict[str, Any]:
    return {
        "case_name": case_name,
        "source_image_path": str(image_path.resolve()),
        "source_points_path": str(points_csv.resolve()) if points_csv is not None else "",
        "status": "skipped",
        "reason": "",
        "split": "",
        "lead_count": 0,
        "transformed_rows": 0,
        "image_height": 0,
        "image_width": 0,
    }


def _prepare_case(
    *,
    image_path: Path,
    points_csv: Path,
    transform_config: Any,
) -> dict[str, Any]:
    case_name = _case_name_for_image(image_path)
    row = _build_case_row(case_name, image_path, points_csv)
    try:
        transformed = recompute_transformed_case(image_path, points_csv, config=transform_config)
        transformed_points = transformed["final_prethreshold_points"]
        transformed_df = translated_points_to_df(transformed_points)
        transformed_image = np.asarray(transformed["final_prethreshold_img"], dtype=np.uint8)
        if transformed_df.empty:
            raise RuntimeError("Transformed points are empty after rotate/crop/trim")
        lead_count = _count_nonempty_leads(transformed_points)
        row.update(
            {
                "lead_count": lead_count,
                "transformed_rows": int(len(transformed_df)),
                "image_height": int(transformed_image.shape[0]),
                "image_width": int(transformed_image.shape[1]),
                "input_coordinate_space": str(transformed.get("input_coordinate_space", "")),
            }
        )
        if lead_count != len(EXPECTED_LEADS):
            row["reason"] = "expected_12_unique_leads"
            return {"case_name": case_name, "row": row, "prepared": None}

        row["status"] = "prepared"
        return {
            "case_name": case_name,
            "row": row,
            "prepared": {
                "case_name": case_name,
                "image": transformed_image,
                "points": transformed_points,
            },
        }
    except Exception as exc:
        row["reason"] = str(exc)
        return {"case_name": case_name, "row": row, "prepared": None}


def _write_prepared_case(
    *,
    case_name: str,
    split: str,
    image: np.ndarray,
    points: dict[str, np.ndarray],
    output_dirs: dict[str, Path],
    mask_multilabel: bool,
    mask_line_thickness: int,
    mask_point_radius: int,
) -> dict[str, str]:
    image_name = f"{case_name}_0000.png"
    label_name = f"{case_name}.png"
    if split == "test":
        image_path = output_dirs["imagesTs"] / image_name
        label_path = output_dirs["labelsTs"] / label_name
    else:
        image_path = output_dirs["imagesTr"] / image_name
        label_path = output_dirs["labelsTr"] / label_name

    mask = rasterize_mask(
        {lead: np.asarray(points.get(lead, np.zeros((0, 2), dtype=np.float32))) for lead in EXPECTED_LEADS},
        shape=(int(image.shape[0]), int(image.shape[1])),
        multilabel=mask_multilabel,
        line_thickness=mask_line_thickness,
        point_radius=mask_point_radius,
    )
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L").save(image_path)
    Image.fromarray(mask, mode="L").save(label_path)
    return {
        "case_name": case_name,
        "prepared_image_path": str(image_path.resolve()),
        "prepared_label_path": str(label_path.resolve()),
    }


def _resolve_cfg_value(cfg: Any, key: str, default: Any = None) -> Any:
    return getattr(cfg, key, default)


def _first_present_value(values: pd.Series) -> Any:
    for value in values.tolist():
        if pd.isna(value):
            continue
        if isinstance(value, str) and value.strip() == "":
            continue
        return value
    return None


def _normalize_target_case_name(value: Any) -> str:
    text = str(value).strip()
    return text


def _candidate_target_case_names(case_name: str) -> list[str]:
    normalized = _normalize_target_case_name(case_name)
    if normalized == "":
        return []
    candidates = [normalized]
    stem, separator, suffix = normalized.rpartition("_")
    if separator and suffix.isdigit() and stem:
        candidates.append(stem)
    return candidates


def _lookup_target_metadata(
    metadata_lookup: dict[str, dict[str, Any]],
    case_name: str,
) -> tuple[dict[str, Any] | None, str | None]:
    for candidate in _candidate_target_case_names(case_name):
        case_meta = metadata_lookup.get(candidate)
        if case_meta is not None:
            return case_meta, candidate
    return None, None


def _load_target_metadata_table(metadata_csv: Path) -> tuple[dict[str, dict[str, Any]], str]:
    df = pd.read_csv(metadata_csv)
    case_column = "name" if "name" in df.columns else "id" if "id" in df.columns else None
    if case_column is None:
        raise RuntimeError(f"Target metadata CSV must contain either 'name' or 'id': {metadata_csv}")
    cv_column = "cv_risk" if "cv_risk" in df.columns else "cv" if "cv" in df.columns else None
    if cv_column is None:
        raise RuntimeError(f"Target metadata CSV must contain 'cv_risk' or 'cv': {metadata_csv}")
    required = {case_column, "age", "sex", cv_column}
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise RuntimeError(f"Target metadata CSV is missing required columns {missing}: {metadata_csv}")

    grouped_rows: dict[str, dict[str, Any]] = {}
    for raw_case_name, group in df.groupby(case_column, sort=False):
        case_name = _normalize_target_case_name(raw_case_name)
        if case_name == "":
            continue
        age_value = pd.to_numeric(pd.Series([_first_present_value(group["age"])]), errors="coerce").iloc[0]
        cv_value = pd.to_numeric(pd.Series([_first_present_value(group[cv_column])]), errors="coerce").iloc[0]
        sex_value = _first_present_value(group["sex"])
        grouped_rows[case_name] = {
            "age": None if pd.isna(age_value) else float(age_value),
            "sex": None if sex_value is None else str(sex_value).strip(),
            "cv_risk": None if pd.isna(cv_value) else float(cv_value),
        }
    return grouped_rows, case_column


def _normalize_sex_label(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"m", "male", "0", "0.0"}:
        return "male"
    if text in {"f", "female", "1", "1.0"}:
        return "female"
    raise ValueError(f"Unsupported sex label for stratification: {value!r}")


def _compute_target_stats(supervised_df: pd.DataFrame) -> dict[str, Any]:
    train_df = supervised_df[supervised_df["split"] == "train"].copy()
    if train_df.empty:
        raise RuntimeError("Supervised manifest has no train rows; cannot compute target normalization stats.")

    stats: dict[str, Any] = {
        "normalization": "train_split_standardize",
        "train_count": int(len(train_df)),
        "case_column": "case_name",
    }
    for column in ("age", "cv_risk"):
        mean_value = float(train_df[column].mean())
        std_value = float(train_df[column].std(ddof=0))
        if not np.isfinite(std_value) or std_value <= 0:
            std_value = 1.0
        stats[column] = {"mean": mean_value, "std": std_value}
    return stats


def run(cfg: Any) -> None:
    console = Console()
    project_root = _resolve_project_root()
    pipeline_cfg = cfg.pipeline

    image_dir = normalize_path(_resolve_cfg_value(pipeline_cfg, "source_image_dir"), project_root)
    points_dir = normalize_path(_resolve_cfg_value(pipeline_cfg, "source_points_dir"), project_root)
    extract_preset_path = normalize_path(_resolve_cfg_value(pipeline_cfg, "extract_preset_path"), project_root)
    dataset_output_dir = normalize_path(_resolve_cfg_value(pipeline_cfg, "dataset_output_dir"), project_root)
    work_dir = normalize_path(_resolve_cfg_value(pipeline_cfg, "work_dir"), project_root)
    target_metadata_csv = normalize_path(_resolve_cfg_value(pipeline_cfg, "target_metadata_csv"), project_root)
    if image_dir is None or points_dir is None or extract_preset_path is None or dataset_output_dir is None or work_dir is None:
        raise RuntimeError(
            "source_image_dir, source_points_dir, extract_preset_path, dataset_output_dir, and work_dir are required."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_output_dir.mkdir(parents=True, exist_ok=True)
    fallback_prefix_match = bool(_resolve_cfg_value(pipeline_cfg, "fallback_prefix_match", True))
    split_seed = int(_resolve_cfg_value(pipeline_cfg, "split_seed", 42))
    mask_line_thickness = int(_resolve_cfg_value(pipeline_cfg, "mask_line_thickness", 1))
    mask_point_radius = int(_resolve_cfg_value(pipeline_cfg, "mask_point_radius", 1))
    mask_multilabel = bool(_resolve_cfg_value(pipeline_cfg, "mask_multilabel", True))
    transform_workers = _sanitize_worker_count(_resolve_cfg_value(pipeline_cfg, "transform_workers", 1))
    write_workers = _sanitize_worker_count(_resolve_cfg_value(pipeline_cfg, "write_workers", 1))
    max_cases_raw = _resolve_cfg_value(pipeline_cfg, "max_cases", None)
    max_cases = None if max_cases_raw in (None, "", -1, "-1") else int(max_cases_raw)
    dataset_name = str(_resolve_cfg_value(pipeline_cfg, "dataset_name", DEFAULT_DATASET_NAME))
    dataset_id = int(_resolve_cfg_value(pipeline_cfg, "dataset_id", DEFAULT_DATASET_ID))
    if dataset_output_dir.name != dataset_name:
        raise RuntimeError(f"dataset_output_dir must end with dataset_name '{dataset_name}'.")
    if not extract_preset_path.is_file():
        raise FileNotFoundError(f"Extract preset not found: {extract_preset_path}")
    if target_metadata_csv is not None and not target_metadata_csv.is_file():
        raise FileNotFoundError(f"Target metadata CSV not found: {target_metadata_csv}")

    source_summary = validate_source_inventory(
        image_dir=image_dir,
        points_dir=points_dir,
        fallback_prefix_match=fallback_prefix_match,
    )
    transform_config = load_transform_config(extract_preset_path)
    image_files = _list_image_files(image_dir)
    if max_cases is not None:
        if max_cases <= 0:
            raise RuntimeError(f"max_cases must be positive when provided, got {max_cases}.")
        image_files = image_files[:max_cases]

    _table(
        console,
        [
            ("Source Image Dir", image_dir),
            ("Source Points Dir", points_dir),
            ("Extract Preset", extract_preset_path),
            ("Dataset Output Dir", dataset_output_dir),
            ("Work Dir", work_dir),
            ("Dataset ID", dataset_id),
            ("Split Seed", split_seed),
            ("Mask Line Thickness", mask_line_thickness),
            ("Mask Point Radius", mask_point_radius),
            ("Mask Multilabel", mask_multilabel),
            ("Transform Workers", transform_workers),
            ("Write Workers", write_workers),
            ("Target Metadata CSV", target_metadata_csv or "disabled"),
            ("Image Count", source_summary["image_count"]),
            ("Selected Cases", len(image_files)),
            ("Pairable Count", source_summary["pairable_count"]),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow=WORKFLOW_NAME,
        stage_names=["validate_sources", "prepare_dataset", "write_summary"],
        console=console,
        metadata={
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "dataset_output_dir": str(dataset_output_dir),
            "extract_preset_path": str(extract_preset_path),
            "split_seed": split_seed,
            "mask_line_thickness": mask_line_thickness,
            "mask_point_radius": mask_point_radius,
            "mask_multilabel": mask_multilabel,
            "transform_workers": transform_workers,
            "write_workers": write_workers,
            "target_metadata_csv": str(target_metadata_csv) if target_metadata_csv is not None else None,
        },
    )

    tracker.run_stage("validate_sources", lambda: source_summary)

    def prepare_dataset() -> dict[str, Any]:
        output_dirs = _prepare_output_dirs(dataset_output_dir)
        manifest_rows: list[dict[str, Any]] = []
        prepared_cases: list[dict[str, Any]] = []
        manifest_by_case: dict[str, dict[str, Any]] = {}
        stage_started = time.time()
        last_progress_log_at = 0.0
        last_progress_logged_completed = 0

        def log_progress(
            *,
            phase: str,
            completed: int,
            total_cases: int,
            current_case: str,
            force: bool = False,
        ) -> None:
            nonlocal last_progress_log_at, last_progress_logged_completed

            now = time.time()
            should_log = force
            if not should_log and completed == 1:
                should_log = True
            if not should_log and completed == total_cases:
                should_log = True
            if not should_log and completed - last_progress_logged_completed >= PROGRESS_LOG_EVERY_CASES:
                should_log = True
            if not should_log and now - last_progress_log_at >= PROGRESS_LOG_EVERY_SECONDS:
                should_log = True

            detail = {
                "progress": {
                    "phase": phase,
                    "completed": completed,
                    "total": total_cases,
                    "current_case": current_case,
                    "prepared_count": len(prepared_cases),
                    "skipped_count": int(sum(1 for row in manifest_rows if row["status"] != "prepared")),
                    "elapsed_sec": round(now - stage_started, 1),
                }
            }
            if total_cases > 0:
                detail["progress"]["percent"] = round((completed / total_cases) * 100.0, 1)

            message = None
            if should_log:
                progress = detail["progress"]
                message = (
                    f"prepare_dataset {phase}: {completed}/{total_cases}"
                    f" ({progress['percent']}%)"
                    f" prepared={progress['prepared_count']}"
                    f" skipped={progress['skipped_count']}"
                    f" elapsed={progress['elapsed_sec']}s"
                    f" current_case={current_case}"
                )
                last_progress_log_at = now
                last_progress_logged_completed = completed

            tracker.update_stage("prepare_dataset", detail=detail, message=message)

        total = len(image_files)
        prepared_inputs: list[tuple[Path, Path]] = []
        completed_source_cases = 0
        for image_path in image_files:
            case_name = _case_name_for_image(image_path)
            points_csv = _find_points_csv(case_name, points_dir, fallback_prefix_match=fallback_prefix_match)
            row = _build_case_row(case_name, image_path, points_csv)
            manifest_by_case[case_name] = row
            if points_csv is None:
                row["reason"] = "no_matching_points_csv"
                manifest_rows.append(row)
                completed_source_cases += 1
                log_progress(
                    phase="transform_cases",
                    completed=completed_source_cases,
                    total_cases=total,
                    current_case=case_name,
                )
                continue
            prepared_inputs.append((image_path, points_csv))

        if transform_workers == 1:
            for image_path, points_csv in prepared_inputs:
                payload = _prepare_case(image_path=image_path, points_csv=points_csv, transform_config=transform_config)
                row = payload["row"]
                manifest_rows.append(row)
                if payload["prepared"] is not None:
                    prepared_cases.append(payload["prepared"])
                completed_source_cases += 1
                log_progress(
                    phase="transform_cases",
                    completed=completed_source_cases,
                    total_cases=total,
                    current_case=str(payload["case_name"]),
                )
        else:
            with ThreadPoolExecutor(max_workers=min(transform_workers, max(len(prepared_inputs), 1))) as executor:
                futures = {
                    executor.submit(
                        _prepare_case,
                        image_path=image_path,
                        points_csv=points_csv,
                        transform_config=transform_config,
                    ): image_path
                    for image_path, points_csv in prepared_inputs
                }
                for future in as_completed(futures):
                    payload = future.result()
                    row = payload["row"]
                    manifest_rows.append(row)
                    if payload["prepared"] is not None:
                        prepared_cases.append(payload["prepared"])
                    completed_source_cases += 1
                    log_progress(
                        phase="transform_cases",
                        completed=completed_source_cases,
                        total_cases=total,
                        current_case=str(payload["case_name"]),
                    )

        if not prepared_cases:
            reason_counts = pd.DataFrame(manifest_rows)["reason"].fillna("").value_counts().head(5).to_dict()
            raise RuntimeError(
                "No valid fine-tune cases were prepared. Top skip reasons: "
                + ", ".join(f"{reason} ({count})" for reason, count in reason_counts.items() if reason)
            )

        tracker.update_stage(
            "prepare_dataset",
            message=(
                f"prepare_dataset split_assignments: building train/val/test splits "
                f"for {len(prepared_cases)} prepared cases"
            ),
        )
        assignments = build_split_assignments([item["case_name"] for item in prepared_cases], seed=split_seed)
        total_prepared = len(prepared_cases)
        for item in prepared_cases:
            manifest_by_case[str(item["case_name"])]["split"] = assignments[str(item["case_name"])]

        if write_workers == 1:
            for write_index, item in enumerate(prepared_cases, start=1):
                case_name = str(item["case_name"])
                result = _write_prepared_case(
                    case_name=case_name,
                    split=assignments[case_name],
                    image=np.asarray(item["image"], dtype=np.uint8),
                    points=item["points"],
                    output_dirs=output_dirs,
                    mask_multilabel=mask_multilabel,
                    mask_line_thickness=mask_line_thickness,
                    mask_point_radius=mask_point_radius,
                )
                manifest_by_case[case_name].update(result)
                log_progress(
                    phase="write_dataset",
                    completed=write_index,
                    total_cases=total_prepared,
                    current_case=case_name,
                )
        else:
            with ThreadPoolExecutor(max_workers=min(write_workers, max(total_prepared, 1))) as executor:
                futures = {
                    executor.submit(
                        _write_prepared_case,
                        case_name=str(item["case_name"]),
                        split=assignments[str(item["case_name"])],
                        image=np.asarray(item["image"], dtype=np.uint8),
                        points=item["points"],
                        output_dirs=output_dirs,
                        mask_multilabel=mask_multilabel,
                        mask_line_thickness=mask_line_thickness,
                        mask_point_radius=mask_point_radius,
                    ): str(item["case_name"])
                    for item in prepared_cases
                }
                for write_index, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    case_name = str(result["case_name"])
                    manifest_by_case[case_name].update(result)
                    log_progress(
                        phase="write_dataset",
                        completed=write_index,
                        total_cases=total_prepared,
                        current_case=case_name,
                    )

        supervised_manifest_path = None
        target_stats_path = None
        supervised_summary = None
        if target_metadata_csv is not None:
            metadata_lookup, metadata_case_column = _load_target_metadata_table(target_metadata_csv)
            supervised_rows: list[dict[str, Any]] = []
            supervised_skip_reasons: dict[str, int] = {}

            for row in manifest_rows:
                if row["status"] != "prepared":
                    continue
                row["supervised_status"] = "skipped"
                row["supervised_reason"] = ""
                case_meta, matched_case_name = _lookup_target_metadata(metadata_lookup, str(row["case_name"]))
                if case_meta is None:
                    row["supervised_reason"] = "missing_target_metadata"
                    supervised_skip_reasons[row["supervised_reason"]] = supervised_skip_reasons.get(row["supervised_reason"], 0) + 1
                    continue

                age_value = case_meta.get("age")
                sex_value = case_meta.get("sex")
                cv_risk_value = case_meta.get("cv_risk")
                if age_value is None or sex_value in (None, "") or cv_risk_value is None:
                    row["supervised_reason"] = "incomplete_target_metadata"
                    supervised_skip_reasons[row["supervised_reason"]] = supervised_skip_reasons.get(row["supervised_reason"], 0) + 1
                    continue

                row["age"] = float(age_value)
                row["sex"] = str(sex_value)
                row["cv_risk"] = float(cv_risk_value)
                row["target_case_name"] = matched_case_name
                row["supervised_status"] = "prepared"
                supervised_rows.append(
                    {
                        "case_name": str(row["case_name"]),
                        "target_case_name": str(matched_case_name),
                        "source_split": str(row["split"]),
                        "image_path": str(row["prepared_image_path"]),
                        "label_path": str(row["prepared_label_path"]),
                        "age": float(age_value),
                        "sex": str(sex_value),
                        "cv_risk": float(cv_risk_value),
                    }
                )

            if not supervised_rows:
                reason_text = ", ".join(f"{key} ({value})" for key, value in sorted(supervised_skip_reasons.items()))
                raise RuntimeError(
                    "No supervised risk rows were produced from the prepared cases. "
                    + (f"Top reasons: {reason_text}" if reason_text else "Check target metadata joins.")
                )

            supervised_assignments = build_split_assignments(
                [str(item["case_name"]) for item in supervised_rows],
                seed=split_seed,
                stratify_labels={
                    str(item["case_name"]): _normalize_sex_label(item["sex"])
                    for item in supervised_rows
                },
            )
            for item in supervised_rows:
                item["split"] = supervised_assignments[str(item["case_name"])]

            supervised_df = pd.DataFrame(supervised_rows)
            target_stats = _compute_target_stats(supervised_df)
            target_stats["source_metadata_csv"] = str(target_metadata_csv)
            target_stats["source_case_column"] = metadata_case_column
            target_stats["supervised_count"] = int(len(supervised_df))
            target_stats["split_counts"] = {
                split: int((supervised_df["split"] == split).sum())
                for split in ("train", "val", "test")
            }

            supervised_manifest_path = work_dir / "supervised_manifest.csv"
            target_stats_path = work_dir / "target_stats.json"
            supervised_df.to_csv(supervised_manifest_path, index=False)
            write_json(target_stats_path, target_stats)
            supervised_summary = {
                "supervised_manifest_path": str(supervised_manifest_path),
                "target_stats_path": str(target_stats_path),
                "supervised_count": int(len(supervised_df)),
                "supervised_skipped_count": int(sum(supervised_skip_reasons.values())),
                "supervised_skip_reasons": supervised_skip_reasons,
            }

        manifest_df = pd.DataFrame(manifest_rows)
        manifest_path = work_dir / "case_manifest.csv"
        manifest_df.to_csv(manifest_path, index=False)

        splits_payload = [
            {
                "train": [item["case_name"] for item in prepared_cases if assignments[item["case_name"]] == "train"],
                "val": [item["case_name"] for item in prepared_cases if assignments[item["case_name"]] == "val"],
            }
        ]
        splits_path = work_dir / "splits_final.json"
        dataset_splits_path = dataset_output_dir / "splits_final.json"
        write_json(splits_path, splits_payload)
        write_json(dataset_splits_path, splits_payload)
        _write_dataset_json(
            dataset_output_dir,
            num_training=sum(1 for split in assignments.values() if split in {"train", "val"}),
            mask_multilabel=mask_multilabel,
        )
        tracker.update_stage(
            "prepare_dataset",
            message="prepare_dataset validate_dataset: validating nnUNet dataset channels",
        )
        validation = validate_nnunet_dataset_channels(dataset_output_dir)

        split_counts = {
            split: sum(1 for assigned in assignments.values() if assigned == split)
            for split in ("train", "val", "test")
        }
        summary = {
            "dataset_output_dir": str(dataset_output_dir),
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "manifest_path": str(manifest_path),
            "splits_path": str(splits_path),
            "source_count": len(image_files),
            "prepared_count": len(prepared_cases),
            "skipped_count": int(sum(1 for row in manifest_rows if row["status"] != "prepared")),
            "split_counts": split_counts,
            "mask_multilabel": mask_multilabel,
            "transform_workers": transform_workers,
            "write_workers": write_workers,
            "validation": validation,
        }
        if supervised_summary is not None:
            summary["supervised"] = supervised_summary
        return summary

    prep_summary = tracker.run_stage("prepare_dataset", prepare_dataset)
    tracker.run_stage("write_summary", lambda: write_json(work_dir / "run_summary.json", prep_summary))
    tracker.complete_run(summary=prep_summary)


def build_runtime_namespace(cfg: dict[str, Any]) -> Any:
    return to_namespace({"pipeline": cfg})
