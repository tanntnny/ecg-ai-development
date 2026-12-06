"""Bookkeeping for batch inference runs: input/output inventories, progress
updates, resuming partly finished runs, failure summaries, and run artifacts.
None of this changes predictions."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
import subprocess
from pathlib import Path
from typing import Any
import pandas as pd
from rich.console import Console
from rich.table import Table
from src.evals.ecg_digitiser import (
    SUPPORTED_EXTENSIONS,
    natural_sort_key,
    sort_paths,
)
from src.pipeline.ecg_digitiser_support import (
    StageProgressTracker,
    shell_join,
    write_json,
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


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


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
