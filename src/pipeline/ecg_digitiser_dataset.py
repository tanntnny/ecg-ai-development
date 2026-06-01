from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image


SUBSTRING_IMAGES = "# Image:"
SUBSTRING_LABELS = "# Labels:"
LEAD_LABEL_MAPPING = {
    "I": 1,
    "II": 2,
    "III": 3,
    "aVR": 4,
    "aVL": 5,
    "aVF": 6,
    "V1": 7,
    "V2": 8,
    "V3": 9,
    "V4": 10,
    "V5": 11,
    "V6": 12,
}


def cast_int_float_unknown(value: Any) -> str | int | float:
    if pd.isna(value):
        return "Unknown"
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if float(value).is_integer():
            return int(value)
        return float(value)
    return str(value)


def find_records(folder: Path) -> list[str]:
    records = set()
    for path in folder.rglob("*.hea"):
        records.add(str(path.relative_to(folder).with_suffix("")))
    return sorted(records)


def get_signal_files_from_header(header: str) -> list[str]:
    signal_files: list[str] = []
    num_channels = None
    for index, line in enumerate(header.splitlines()):
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(" ") if part.strip()]
        if index == 0:
            if len(parts) < 2:
                break
            num_channels = int(parts[1])
            continue
        if num_channels is None or index > num_channels:
            break
        signal_file = parts[0]
        if signal_file not in signal_files:
            signal_files.append(signal_file)
    return signal_files


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _report_progress(
    progress_callback: Callable[[dict[str, Any]], None] | None,
    *,
    stage: str,
    completed: int,
    total: int,
    extra: dict[str, Any] | None = None,
    force: bool = False,
) -> None:
    if progress_callback is None:
        return
    if not force and completed != total and completed != 1 and completed % 100 != 0:
        return
    payload = {
        "stage": stage,
        "completed": completed,
        "total": total,
    }
    if total > 0:
        payload["percent"] = round((completed / total) * 100, 2)
    if extra:
        payload.update(extra)
    progress_callback(payload)


def prepare_ptbxl_records(
    *,
    input_folder: Path,
    ptbxl_database_file: Path,
    ptbxl_mapping_file: Path,
    sl_database_file: Path | None,
    sl_mapping_file: Path | None,
    output_folder: Path,
    max_records: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    df_ptbxl_mapping = pd.read_csv(ptbxl_mapping_file, index_col=0)
    subclass_to_superclass = {
        key: row["diagnostic_class"]
        for key, row in df_ptbxl_mapping.iterrows()
        if row["diagnostic"] == 1
    }

    def assign_superclass(subclasses: dict[str, Any]) -> list[str]:
        superclasses: list[str] = []
        for subclass in subclasses:
            if subclass in subclass_to_superclass:
                superclass = str(subclass_to_superclass[subclass])
                if superclass not in superclasses:
                    superclasses.append(superclass)
        return superclasses

    df_ptbxl_database = pd.read_csv(ptbxl_database_file, index_col="ecg_id")
    df_ptbxl_database["scp_codes"] = df_ptbxl_database["scp_codes"].apply(ast.literal_eval)
    df_ptbxl_database["diagnostic_superclass"] = df_ptbxl_database["scp_codes"].apply(assign_superclass)

    has_sl_labels = (
        sl_database_file is not None
        and sl_mapping_file is not None
        and sl_database_file.exists()
        and sl_mapping_file.exists()
    )
    df_sl_database: pd.DataFrame | None = None
    acute_mi_classes: set[str] = set()
    if has_sl_labels:
        df_sl_database = pd.read_csv(sl_database_file, index_col="ecg_id")
        df_sl_mapping = pd.read_csv(sl_mapping_file, index_col="StatementNumber")

        acute_mi_statements = {821, 822, 823, 827, 829, 902, 903, 904, 963, 964, 965, 966, 967, 968}
        acute_mi_classes = {
            str(df_sl_mapping.loc[statement]["Acronym"])
            for statement in acute_mi_statements
            if statement in df_sl_mapping.index
        }

    records = find_records(input_folder)
    available_record_count = len(records)
    if max_records is not None:
        if max_records <= 0:
            raise ValueError(f"max_records must be positive when provided, got {max_records}.")
        records = records[:max_records]
    copied_signal_files = 0
    total_records = len(records)
    for index, record in enumerate(records, start=1):
        record_path = input_folder / f"{record}.hea"
        relative_path = Path(record)
        ecg_id = int(relative_path.name.split("_")[0])
        row = df_ptbxl_database.loc[ecg_id]

        recording_date_string = str(row["recording_date"])
        date_string, time_string = recording_date_string.split(" ")
        yyyy, mm, dd = date_string.split("-")
        formatted_date = f"{dd}/{mm}/{yyyy}"

        sex = row["sex"]
        if sex == 0:
            sex = "Male"
        elif sex == 1:
            sex = "Female"
        else:
            sex = "Unknown"

        scp_code_dict = row["scp_codes"]
        scp_codes = [scp_code for scp_code, score in scp_code_dict.items() if score >= 0]
        superclasses = row["diagnostic_superclass"]
        sl_codes = df_sl_database.loc[ecg_id]["statements"] if df_sl_database is not None and ecg_id in df_sl_database.index else []

        labels: list[str] = []
        if "NORM" in superclasses:
            labels.append("NORM")
        has_acute_mi = bool(acute_mi_classes) and any(code in sl_codes for code in acute_mi_classes)
        if has_acute_mi:
            labels.append("Acute MI")
        if "MI" in superclasses and has_sl_labels and not has_acute_mi:
            labels.append("Old MI")
        if "MI" in superclasses and not has_sl_labels:
            labels.append("MI")
        if "STTC" in superclasses:
            labels.append("STTC")
        if "CD" in superclasses:
            labels.append("CD")
        if "HYP" in superclasses:
            labels.append("HYP")
        if "PAC" in scp_codes:
            labels.append("PAC")
        if "PVC" in scp_codes:
            labels.append("PVC")
        if "AFIB" in scp_codes or "AFLT" in scp_codes:
            labels.append("AFIB/AFL")
        if "STACH" in scp_codes or "SVTAC" in scp_codes or "PSVT" in scp_codes:
            labels.append("TACHY")
        if "SBRAD" in scp_codes:
            labels.append("BRADY")

        input_header = _load_text(record_path)
        lines = input_header.splitlines()
        record_line = " ".join(lines[0].strip().split(" ")[:4]) + f" {time_string} {formatted_date}"
        signal_lines = [
            line.strip()
            for line in lines[1:]
            if line.strip() and not line.startswith("#")
        ]
        comment_lines = [
            line.strip()
            for line in lines[1:]
            if line.startswith("#")
            and not any(
                line.startswith(prefix)
                for prefix in ("# Age:", "# Sex:", "# Height:", "# Weight:", SUBSTRING_LABELS)
            )
        ]
        comment_lines.extend(
            [
                f"# Age: {cast_int_float_unknown(row['age'])}",
                f"# Sex: {sex}",
                f"# Height: {cast_int_float_unknown(row['height'])}",
                f"# Weight: {cast_int_float_unknown(row['weight'])}",
                f"{SUBSTRING_LABELS} {', '.join(labels)}",
            ]
        )

        target_header = output_folder / f"{record}.hea"
        target_header.parent.mkdir(parents=True, exist_ok=True)
        target_header.write_text(
            "\n".join([record_line, *signal_lines, *comment_lines]).strip() + "\n",
            encoding="utf-8",
        )

        if input_folder.resolve() != output_folder.resolve():
            for signal_file in get_signal_files_from_header(input_header):
                source_signal = record_path.parent / signal_file
                target_signal = target_header.parent / signal_file
                if source_signal.is_file():
                    shutil.copy2(source_signal, target_signal)
                    copied_signal_files += 1
        _report_progress(
            progress_callback,
            stage="prepare_ptbxl_records",
            completed=index,
            total=total_records,
            extra={"record": record, "copied_signal_files": copied_signal_files},
            force=index == total_records,
        )

    return {
        "record_count": len(records),
        "available_record_count": available_record_count,
        "max_records": max_records,
        "output_dir": str(output_folder),
        "copied_signal_files": copied_signal_files,
        "used_ptbxl_plus": has_sl_labels,
    }


def attach_generated_images(
    *,
    input_folder: Path,
    output_folder: Path,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    image_extensions = {".png", ".jpg", ".jpeg"}
    image_files = sorted(
        [path for path in input_folder.rglob("*") if path.is_file() and path.suffix.lower() in image_extensions]
    )
    record_to_image_files: dict[str, list[str]] = {}
    for image_file in image_files:
        record = "-".join(image_file.relative_to(input_folder).with_suffix("").as_posix().split("-")[:1])
        record_to_image_files.setdefault(record, []).append(image_file.name)

    records = find_records(input_folder)
    copied_files = 0
    total_records = len(records)
    for index, record in enumerate(records, start=1):
        record_image_files = sorted(record_to_image_files.get(record, []))
        input_header_file = input_folder / f"{record}.hea"
        output_header_file = output_folder / f"{record}.hea"
        output_header_file.parent.mkdir(parents=True, exist_ok=True)

        input_header = _load_text(input_header_file)
        retained_lines = [line for line in input_header.splitlines() if line and not line.startswith(SUBSTRING_IMAGES)]
        retained_lines.append(f"{SUBSTRING_IMAGES} {', '.join(record_image_files)}")
        output_header_file.write_text("\n".join(retained_lines).strip() + "\n", encoding="utf-8")

        if input_folder.resolve() != output_folder.resolve():
            relative_dir = Path(record).parent
            for signal_file in get_signal_files_from_header(input_header):
                source_signal = input_folder / relative_dir / signal_file
                target_signal = output_folder / relative_dir / signal_file
                if source_signal.is_file():
                    target_signal.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_signal, target_signal)
                    copied_files += 1
            for image_file in record_image_files:
                source_image = input_folder / relative_dir / image_file
                target_image = output_folder / relative_dir / image_file
                if source_image.is_file():
                    target_image.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_image, target_image)
                    copied_files += 1
        _report_progress(
            progress_callback,
            stage="attach_generated_images",
            completed=index,
            total=total_records,
            extra={"record": record, "image_count": len(record_image_files), "copied_files": copied_files},
            force=index == total_records,
        )

    return {
        "record_count": len(records),
        "image_count": len(image_files),
        "copied_files": copied_files,
        "output_dir": str(output_folder),
    }


def densify_plotted_pixels(
    *,
    folder: Path,
    resample_factor: int,
    include_augmented: bool = True,
    num_workers: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    processed = 0
    json_paths = sorted(folder.rglob("*.json"))
    total_json_files = len(json_paths)
    resolved_workers = max(1, int(num_workers or 1))
    if resolved_workers == 1:
        for file_path in json_paths:
            _densify_json_file(
                file_path=file_path,
                resample_factor=resample_factor,
                include_augmented=include_augmented,
            )
            processed += 1
            _report_progress(
                progress_callback,
                stage="densify_plotted_pixels",
                completed=processed,
                total=total_json_files,
                extra={"file": str(file_path)},
                force=processed == total_json_files,
            )
    else:
        # This stage rewrites large JSON files in place. On the cluster we have
        # observed the forked process-pool path wedge after partial progress,
        # while threads remain stable and avoid the extra memory overhead.
        processed = _densify_plotted_pixels_parallel(
            executor_cls=ThreadPoolExecutor,
            json_paths=json_paths,
            resample_factor=resample_factor,
            include_augmented=include_augmented,
            num_workers=resolved_workers,
            total_json_files=total_json_files,
            progress_callback=progress_callback,
        )

    return {
        "json_files_processed": processed,
        "resample_factor": resample_factor,
        "num_workers": resolved_workers,
        "output_dir": str(folder),
    }


def _densify_json_file(*, file_path: Path, resample_factor: int, include_augmented: bool) -> str:
    data = json.loads(file_path.read_text(encoding="utf-8"))
    keys_to_process = ["leads"]
    if include_augmented and "leads_augmented" in data:
        keys_to_process.append("leads_augmented")

    for key in keys_to_process:
        for lead in data.get(key, []):
            pixels = np.asarray(lead.get("plotted_pixels", []), dtype=float)
            if len(pixels) < 2:
                lead["dense_plotted_pixels"] = pixels.tolist()
                continue
            new_pixels = np.zeros(((len(pixels) - 1) * resample_factor, 2), dtype=float)
            for index in range(len(pixels) - 1):
                start = index * resample_factor
                stop = (index + 1) * resample_factor
                new_pixels[start:stop, 0] = np.linspace(pixels[index, 0], pixels[index + 1, 0], resample_factor)
                new_pixels[start:stop, 1] = np.linspace(pixels[index, 1], pixels[index + 1, 1], resample_factor)
            lead["dense_plotted_pixels"] = new_pixels.tolist()
    file_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return str(file_path)


def _densify_plotted_pixels_parallel(
    *,
    executor_cls: type[ProcessPoolExecutor] | type[ThreadPoolExecutor],
    json_paths: list[Path],
    resample_factor: int,
    include_augmented: bool,
    num_workers: int,
    total_json_files: int,
    progress_callback: Callable[[dict[str, Any]], None] | None,
) -> int:
    processed = 0
    with executor_cls(max_workers=num_workers) as executor:
        futures = [
            executor.submit(
                _densify_json_file,
                file_path=file_path,
                resample_factor=resample_factor,
                include_augmented=include_augmented,
            )
            for file_path in json_paths
        ]
        for future in as_completed(futures):
            completed_path = future.result()
            processed += 1
            _report_progress(
                progress_callback,
                stage="densify_plotted_pixels",
                completed=processed,
                total=total_json_files,
                extra={"file": str(completed_path)},
                force=processed == total_json_files,
            )
    return processed


def _transfer_file(source_path: Path, target_dir: Path, move: bool) -> None:
    target_path = target_dir / source_path.name
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        target_path.unlink()
    if move:
        shutil.move(str(source_path), str(target_dir))
    else:
        shutil.copy2(source_path, target_path)


def _transfer_file_task(*, source_path: Path, target_dir: Path, move: bool) -> str:
    _transfer_file(source_path, target_dir, move)
    return source_path.name


def _convert_image(*, file_path: Path, rotate_image: bool, rgba_to_rgb: bool, rgb_to_gray: bool) -> str:
    image = Image.open(file_path)
    if rgba_to_rgb and image.mode == "RGBA":
        image = image.convert("RGB")
    if rgb_to_gray and image.mode != "L":
        image = image.convert("L")
    if rotate_image:
        json_file = file_path.with_suffix(".json")
        if json_file.is_file():
            data = json.loads(json_file.read_text(encoding="utf-8"))
            image = image.rotate(float(data.get("rotate", 0)))
    image.save(file_path)
    return file_path.name


def _infer_image_channels(image_path: Path) -> tuple[int, tuple[int, int]]:
    image = Image.open(image_path)
    width, height = image.size
    bands = image.getbands()
    return len(bands), (height, width)


def validate_nnunet_dataset_channels(output_folder: Path) -> dict[str, Any]:
    dataset_json_path = output_folder / "dataset.json"
    if not dataset_json_path.is_file():
        raise FileNotFoundError(f"Dataset metadata file not found: {dataset_json_path}")

    dataset_json = json.loads(dataset_json_path.read_text(encoding="utf-8"))
    expected_input_channels = len(dataset_json.get("channel_names", {}))
    if expected_input_channels <= 0:
        raise RuntimeError(f"Dataset metadata does not declare any input channels: {dataset_json_path}")

    sample_pair: dict[str, str] | None = None
    for image_folder, label_folder in (("imagesTr", "labelsTr"), ("imagesTv", "labelsTv"), ("imagesTs", "labelsTs")):
        image_dir = output_folder / image_folder
        label_dir = output_folder / label_folder
        if not image_dir.is_dir() or not label_dir.is_dir():
            continue
        for image_path in sorted(image_dir.glob("*.png")):
            label_name = image_path.name.replace("_0000.png", ".png")
            label_path = label_dir / label_name
            if label_path.is_file():
                sample_pair = {"image_path": str(image_path), "label_path": str(label_path)}
                image_channels, image_shape = _infer_image_channels(image_path)
                label_channels, label_shape = _infer_image_channels(label_path)
                if image_shape != label_shape:
                    raise RuntimeError(
                        "\n".join(
                            [
                                "Prepared nnUNet dataset has mismatched image and mask spatial shapes.",
                                f"Image: {image_path} shape={image_shape}",
                                f"Mask: {label_path} shape={label_shape}",
                            ]
                        )
                    )
                if image_channels != expected_input_channels:
                    raise RuntimeError(
                        "\n".join(
                            [
                                "Prepared nnUNet dataset image channels do not match dataset.json channel_names.",
                                f"Image: {image_path} channels={image_channels}",
                                f"Mask: {label_path} channels={label_channels}",
                                f"dataset.json channel_names={dataset_json.get('channel_names', {})}",
                                "For single-channel nnUNet training data, set rgb_to_gray = true and gray_to_rgb = false.",
                            ]
                        )
                    )
                if label_channels != 1:
                    raise RuntimeError(
                        "\n".join(
                            [
                                "Prepared nnUNet dataset masks must be single-channel.",
                                f"Image: {image_path} channels={image_channels}",
                                f"Mask: {label_path} channels={label_channels}",
                                "For nnUNet label masks, keep gray_to_rgb = false.",
                            ]
                        )
                    )
                return {
                    "validated_image_path": str(image_path),
                    "validated_label_path": str(label_path),
                    "validated_image_channels": image_channels,
                    "validated_label_channels": label_channels,
                    "validated_image_shape": list(image_shape),
                }

    return sample_pair or {"validated_image_path": None, "validated_label_path": None}


def _create_mask_from_json(
    *,
    json_path: Path,
    mask_path: Path,
    rgb: bool,
    multilabel: bool,
    plotted_pixels_key: str,
    dense_resample_factor: int | None = None,
) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    keys_to_use = ["leads_augmented", "leads"] if "leads_augmented" in data else ["leads"]
    mask_paths = [mask_path.with_name(mask_path.stem + "_augmented.png"), mask_path] if "leads_augmented" in data else [mask_path]

    def paint_points(mask: np.ndarray, points: np.ndarray, value: int) -> None:
        if points.size == 0:
            return
        rows = np.rint(points[:, 0]).astype(int)
        cols = np.rint(points[:, 1]).astype(int)
        valid = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])
        if np.any(valid):
            mask[rows[valid], cols[valid]] = value

    def paint_lead(mask: np.ndarray, lead: dict[str, Any], value: int) -> None:
        dense_points = np.asarray(lead.get(plotted_pixels_key, []), dtype=float)
        if dense_points.size > 0:
            paint_points(mask, dense_points, value)
            return

        base_points = np.asarray(lead.get("plotted_pixels", []), dtype=float)
        if base_points.size == 0:
            return
        if base_points.ndim == 1:
            base_points = base_points.reshape(-1, 2)

        should_interpolate = (
            plotted_pixels_key == "dense_plotted_pixels"
            and dense_resample_factor is not None
            and dense_resample_factor > 1
            and len(base_points) >= 2
        )
        if not should_interpolate:
            paint_points(mask, base_points, value)
            return

        for index in range(len(base_points) - 1):
            segment = np.column_stack(
                [
                    np.linspace(base_points[index, 0], base_points[index + 1, 0], dense_resample_factor),
                    np.linspace(base_points[index, 1], base_points[index + 1, 1], dense_resample_factor),
                ]
            )
            paint_points(mask, segment, value)

    for key, target_path in zip(keys_to_use, mask_paths):
        leads = list(data.get(key, []))
        full_mode_lead = data["full_mode_lead"]
        full_lead_lengths = [
            int(lead["end_sample"]) - int(lead["start_sample"])
            for lead in leads
            if lead["lead_name"] == full_mode_lead
        ]
        max_full_lead_length = max(full_lead_lengths) if full_lead_lengths else None
        if max_full_lead_length is not None:
            leads = [
                lead
                for lead in leads
                if lead["lead_name"] != full_mode_lead
                or int(lead["end_sample"]) - int(lead["start_sample"]) == max_full_lead_length
            ]

        mask = np.zeros((int(data["height"]), int(data["width"])), dtype=np.uint8)
        for lead in leads:
            lead_name = str(lead["lead_name"])
            if multilabel and lead_name not in LEAD_LABEL_MAPPING:
                continue
            value = LEAD_LABEL_MAPPING[lead_name] if multilabel else 1
            paint_lead(mask, lead, value)
        if rgb:
            mask = np.stack([mask] * 3, axis=-1)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(target_path)


def _create_mask_task(
    *,
    json_path: Path,
    mask_path: Path,
    rgb: bool,
    multilabel: bool,
    plotted_pixels_key: str,
    dense_resample_factor: int | None = None,
) -> str:
    _create_mask_from_json(
        json_path=json_path,
        mask_path=mask_path,
        rgb=rgb,
        multilabel=multilabel,
        plotted_pixels_key=plotted_pixels_key,
        dense_resample_factor=dense_resample_factor,
    )
    return json_path.name


def _record_key_from_name(name: str) -> str | None:
    if "_hr" not in name:
        return None
    prefix, _ = name.split("_hr", 1)
    return f"{prefix}_hr"


def _run_parallel_tasks(
    *,
    executor_cls: Any,
    items: list[Any],
    worker_fn: Any,
    make_kwargs: Any,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    stage: str,
    total: int,
    extra_builder: Any,
    num_workers: int,
) -> None:
    if total == 0:
        return
    with executor_cls(max_workers=num_workers) as executor:
        futures = {executor.submit(worker_fn, **make_kwargs(item)): item for item in items}
        for completed, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            result = future.result()
            _report_progress(
                progress_callback,
                stage=stage,
                completed=completed,
                total=total,
                extra=extra_builder(item, result),
                force=completed == total,
            )


def _run_parallel_tasks_with_fallback(
    *,
    items: list[Any],
    worker_fn: Any,
    make_kwargs: Any,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    stage: str,
    total: int,
    extra_builder: Any,
    num_workers: int,
) -> None:
    try:
        _run_parallel_tasks(
            executor_cls=ProcessPoolExecutor,
            items=items,
            worker_fn=worker_fn,
            make_kwargs=make_kwargs,
            progress_callback=progress_callback,
            stage=stage,
            total=total,
            extra_builder=extra_builder,
            num_workers=num_workers,
        )
    except (NotImplementedError, PermissionError, OSError):
        _run_parallel_tasks(
            executor_cls=ThreadPoolExecutor,
            items=items,
            worker_fn=worker_fn,
            make_kwargs=make_kwargs,
            progress_callback=progress_callback,
            stage=stage,
            total=total,
            extra_builder=extra_builder,
            num_workers=num_workers,
        )


def create_nnunet_dataset(
    *,
    input_data: Path,
    database_file: Path,
    output_folder: Path,
    move: bool,
    mask: bool,
    mask_multilabel: bool,
    rgba_to_rgb: bool,
    rgb_to_gray: bool,
    gray_to_rgb: bool,
    rotate_image: bool,
    plotted_pixels_key: str,
    dense_resample_factor: int | None = None,
    no_split: bool,
    num_workers: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    resolved_workers = max(1, int(num_workers or 1))
    if no_split:
        data_groups = {"imagesTr": [path for path in input_data.rglob("*") if path.is_file()], "imagesTv": [], "imagesTs": []}
    else:
        dg = pd.read_csv(database_file, index_col="ecg_id")
        dg["file_start"] = dg.index.map(lambda value: str(value).zfill(5))
        all_file_paths = sorted((path for path in input_data.rglob("*") if path.is_file()), key=lambda path: path.as_posix())
        path_index: dict[str, list[Path]] = {}
        for path in all_file_paths:
            record_key = _record_key_from_name(path.name)
            if record_key is None:
                continue
            path_index.setdefault(record_key, []).append(path)
        data_groups = {"imagesTr": [], "imagesTv": [], "imagesTs": []}
        for _, row in dg.iterrows():
            file_start = row["file_start"]
            matches = path_index.get(f"{file_start}_hr", [])
            strat_fold = int(row["strat_fold"])
            if strat_fold in {1, 2, 3, 4, 5, 6, 7, 8}:
                data_groups["imagesTr"].extend(matches)
            elif strat_fold == 9:
                data_groups["imagesTv"].extend(matches)
            elif strat_fold == 10:
                data_groups["imagesTs"].extend(matches)

    for group_name, file_paths in data_groups.items():
        target_dir = output_folder / group_name
        target_dir.mkdir(parents=True, exist_ok=True)
        total_files = len(file_paths)
        if resolved_workers == 1:
            for index, file_path in enumerate(file_paths, start=1):
                _transfer_file(file_path, target_dir, move)
                _report_progress(
                    progress_callback,
                    stage="create_nnunet_dataset.transfer",
                    completed=index,
                    total=total_files,
                    extra={"group": group_name, "file": file_path.name},
                    force=index == total_files,
                )
        else:
            _run_parallel_tasks(
                executor_cls=ThreadPoolExecutor,
                items=file_paths,
                worker_fn=_transfer_file_task,
                make_kwargs=lambda file_path: {"source_path": file_path, "target_dir": target_dir, "move": move},
                progress_callback=progress_callback,
                stage="create_nnunet_dataset.transfer",
                total=total_files,
                extra_builder=lambda file_path, result: {"group": group_name, "file": str(result)},
                num_workers=resolved_workers,
            )

    if rgba_to_rgb or rgb_to_gray or rotate_image:
        for folder in ("imagesTr", "imagesTv", "imagesTs"):
            png_paths = sorted((output_folder / folder).glob("*.png"))
            total_pngs = len(png_paths)
            if resolved_workers == 1:
                for index, file_path in enumerate(png_paths, start=1):
                    _convert_image(
                        file_path=file_path,
                        rotate_image=rotate_image,
                        rgba_to_rgb=rgba_to_rgb,
                        rgb_to_gray=rgb_to_gray,
                    )
                    _report_progress(
                        progress_callback,
                        stage="create_nnunet_dataset.convert",
                        completed=index,
                        total=total_pngs,
                        extra={"group": folder, "file": file_path.name},
                        force=index == total_pngs,
                    )
            else:
                _run_parallel_tasks_with_fallback(
                    items=png_paths,
                    worker_fn=_convert_image,
                    make_kwargs=lambda file_path: {
                        "file_path": file_path,
                        "rotate_image": rotate_image,
                        "rgba_to_rgb": rgba_to_rgb,
                        "rgb_to_gray": rgb_to_gray,
                    },
                    progress_callback=progress_callback,
                    stage="create_nnunet_dataset.convert",
                    total=total_pngs,
                    extra_builder=lambda file_path, result: {"group": folder, "file": str(result)},
                    num_workers=resolved_workers,
                )

    if mask:
        for folder in ("imagesTr", "imagesTv", "imagesTs"):
            old_folder_path = output_folder / folder
            new_folder_path = output_folder / folder.replace("imagesT", "labelsT")
            new_folder_path.mkdir(parents=True, exist_ok=True)
            json_paths = sorted(old_folder_path.glob("*.json"))
            total_jsons = len(json_paths)
            if resolved_workers == 1:
                for index, json_path in enumerate(json_paths, start=1):
                    mask_path = new_folder_path / json_path.name.replace("_0000.json", ".png")
                    _create_mask_from_json(
                        json_path=json_path,
                        mask_path=mask_path,
                        rgb=gray_to_rgb,
                        multilabel=mask_multilabel,
                        plotted_pixels_key=plotted_pixels_key,
                        dense_resample_factor=dense_resample_factor,
                    )
                    _report_progress(
                        progress_callback,
                        stage="create_nnunet_dataset.mask",
                        completed=index,
                        total=total_jsons,
                        extra={"group": folder, "file": json_path.name},
                        force=index == total_jsons,
                    )
            else:
                _run_parallel_tasks_with_fallback(
                    items=json_paths,
                    worker_fn=_create_mask_task,
                    make_kwargs=lambda json_path: {
                        "json_path": json_path,
                        "mask_path": new_folder_path / json_path.name.replace("_0000.json", ".png"),
                        "rgb": gray_to_rgb,
                        "multilabel": mask_multilabel,
                        "plotted_pixels_key": plotted_pixels_key,
                        "dense_resample_factor": dense_resample_factor,
                    },
                    progress_callback=progress_callback,
                    stage="create_nnunet_dataset.mask",
                    total=total_jsons,
                    extra_builder=lambda json_path, result: {"group": folder, "file": str(result)},
                    num_workers=resolved_workers,
                )

    num_training = len(list((output_folder / "imagesTr").glob("*.png")))
    num_validation = len(list((output_folder / "imagesTv").glob("*.png")))
    num_test = len(list((output_folder / "imagesTs").glob("*.png")))

    labels_dict: dict[str, int]
    if mask_multilabel:
        labels_dict = {"background": 0, **LEAD_LABEL_MAPPING}
    else:
        labels_dict = {"background": 0, "signal": 1}
    dataset_json = {
        "channel_names": {"0": "Signals"},
        "labels": labels_dict,
        "numTraining": num_training,
        "file_ending": ".png",
    }
    (output_folder / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")
    validation_summary = validate_nnunet_dataset_channels(output_folder)

    return {
        "output_dir": str(output_folder),
        "num_training_images": num_training,
        "num_validation_images": num_validation,
        "num_test_images": num_test,
        "mask_multilabel": mask_multilabel,
        "num_workers": resolved_workers,
        "rgb_to_gray": rgb_to_gray,
        "dense_resample_factor": dense_resample_factor,
        "validation": validation_summary,
    }
