from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from src.inferences import ecg_digitiser_batch as batch_module
from src.inferences.ecg_digitiser_batch import stage_selected_inputs
from src.pipeline import prepare_ecg_digitiser_infer_inputs as prepare_module


def test_stage_selected_inputs_writes_prepared_images_with_progress(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw-images"
    prepared_dir = tmp_path / "prepared-images"
    source_dir.mkdir()

    rows: list[dict[str, str]] = []
    for index in range(3):
        image_path = source_dir / f"sample-{index}.png"
        Image.new("RGB", (12, 12), color=(index * 40, 10, 200)).save(image_path)
        rows.append(
            {
                "image_stem": image_path.stem,
                "image_name": image_path.name,
                "source_path": str(image_path),
            }
        )

    inventory_df = pd.DataFrame(rows)
    progress_updates: list[tuple[int, int, str]] = []

    manifest_df = stage_selected_inputs(
        inventory_df,
        run_input_dir=prepared_dir,
        allow_failures=False,
        helper_module=SimpleNamespace(get_rotation_angle=lambda _: 0.0),
        max_workers=2,
        progress_callback=lambda completed, total, record: progress_updates.append(
            (completed, total, str(record["record_id"]))
        ),
    )

    assert manifest_df["status"].tolist() == ["staged", "staged", "staged"]
    assert manifest_df["record_id"].tolist() == [
        "00000_sample-0",
        "00001_sample-1",
        "00002_sample-2",
    ]
    assert all(Path(path).parent == prepared_dir for path in manifest_df["staged_input_path"])
    assert [update[:2] for update in progress_updates] == [(1, 3), (2, 3), (3, 3)]

    written_files = sorted(path.name for path in prepared_dir.glob("*.png"))
    assert written_files == [
        "00000_sample-0_0000.png",
        "00001_sample-1_0000.png",
        "00002_sample-2_0000.png",
    ]


def test_stage_selected_inputs_applies_crop_and_rotate_when_enabled(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "raw-images"
    prepared_dir = tmp_path / "prepared-images"
    source_dir.mkdir()

    image_path = source_dir / "sample.png"
    Image.new("RGB", (12, 12), color=(10, 40, 200)).save(image_path)
    inventory_df = pd.DataFrame(
        [
            {
                "image_stem": image_path.stem,
                "image_name": image_path.name,
                "source_path": str(image_path),
            }
        ]
    )

    monkeypatch.setattr(
        batch_module,
        "crop_and_rotate_image",
        lambda *_args, **_kwargs: (np.full((5, 7), 127, dtype=np.uint8), {"rotation_angle_deg": 12.5, "alignment_source": "longest_lines"}),
    )

    manifest_df = stage_selected_inputs(
        inventory_df,
        run_input_dir=prepared_dir,
        allow_failures=False,
        helper_module=SimpleNamespace(get_rotation_angle=lambda _: 0.0),
        max_workers=1,
        crop_and_rotate_cfg={"enabled": True},
    )

    assert manifest_df["crop_and_rotate_applied"].tolist() == [True]
    assert manifest_df["alignment_source"].tolist() == ["longest_lines"]
    assert manifest_df["rotation_angle_deg"].tolist() == [12.5]
    assert Image.open(prepared_dir / "00000_sample_0000.png").size == (7, 5)


def test_stage_selected_inputs_copies_prepared_subset_into_run_input_dir(tmp_path: Path) -> None:
    prepared_dir = tmp_path / "prepared-images"
    staged_dir = tmp_path / "run-input"
    prepared_dir.mkdir()
    staged_dir.mkdir()
    (staged_dir / "stale-file.png").write_bytes(b"stale")

    prepared_paths: list[Path] = []
    for name in ("00000_alpha_0000.png", "00001_beta_0000.png"):
        image_path = prepared_dir / name
        Image.new("L", (8, 8), color=128).save(image_path)
        prepared_paths.append(image_path)

    inventory_df = pd.DataFrame(
        [
            {
                "image_stem": path.stem,
                "image_name": path.name,
                "source_path": str(path),
            }
            for path in prepared_paths
        ]
    )

    manifest_df = stage_selected_inputs(
        inventory_df,
        run_input_dir=staged_dir,
        allow_failures=False,
        helper_module=SimpleNamespace(get_rotation_angle=lambda _: 0.0),
        prepared_inputs=True,
    )

    assert manifest_df["status"].tolist() == ["staged", "staged"]
    assert manifest_df["record_id"].tolist() == ["00000_alpha", "00001_beta"]
    assert manifest_df["staged_image_name"].tolist() == [path.name for path in prepared_paths]
    assert all(Path(path).parent == staged_dir for path in manifest_df["staged_input_path"])
    assert sorted(path.name for path in staged_dir.glob("*.png")) == [path.name for path in prepared_paths]


def test_prepare_ecg_digitiser_infer_inputs_workflow_writes_prepare_outputs(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "raw-images"
    prepared_dir = tmp_path / "prepared-images"
    work_dir = tmp_path / "work"
    source_dir.mkdir()

    for index in range(2):
        Image.new("RGB", (10, 10), color=(20 * index, 40, 120)).save(source_dir / f"raw-{index}.png")

    monkeypatch.setattr(
        prepare_module,
        "load_digitize_helper_module",
        lambda _repo_dir=None: SimpleNamespace(
            get_rotation_angle=lambda _: 0.0,
            __file__=str(tmp_path / "fake_helper.py"),
        ),
    )

    prepare_module.run(
        SimpleNamespace(
            pipeline=SimpleNamespace(
                input_image_dir=str(source_dir),
                run_input_dir=str(prepared_dir),
                work_dir=str(work_dir),
                prepare_num_workers=2,
                allow_failures=False,
            )
        )
    )

    assert (work_dir / "prepare_run_summary.json").is_file()
    assert (work_dir / "prepare_selected_inputs.csv").is_file()
    assert (work_dir / "prepare_staging_manifest.csv").is_file()
    assert sorted(path.name for path in prepared_dir.glob("*.png")) == [
        "00000_raw-0_0000.png",
        "00001_raw-1_0000.png",
    ]


def test_prepare_ecg_digitiser_infer_inputs_workflow_uses_crop_and_rotate_stage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source_dir = tmp_path / "raw-images"
    prepared_dir = tmp_path / "prepared-images"
    work_dir = tmp_path / "work"
    source_dir.mkdir()
    Image.new("RGB", (10, 10), color=(20, 40, 120)).save(source_dir / "raw-0.png")

    monkeypatch.setattr(
        prepare_module,
        "load_digitize_helper_module",
        lambda _repo_dir=None: SimpleNamespace(
            get_rotation_angle=lambda _: 0.0,
            __file__=str(tmp_path / "fake_helper.py"),
        ),
    )
    monkeypatch.setattr(
        prepare_module,
        "crop_and_rotate_image",
        lambda *_args, **_kwargs: (np.full((6, 4), 200, dtype=np.uint8), {"rotation_angle_deg": 3.0, "alignment_source": "longest_lines"}),
    )

    prepare_module.run(
        SimpleNamespace(
            pipeline=SimpleNamespace(
                input_image_dir=str(source_dir),
                run_input_dir=str(prepared_dir),
                work_dir=str(work_dir),
                prepare_num_workers=1,
                allow_failures=False,
                crop_and_rotate=SimpleNamespace(
                    enabled=True,
                    alignment_method="longest_lines_then_helper",
                    dense_crop=SimpleNamespace(
                        step3_top_percent=30,
                        step4_expand_px=32,
                    ),
                    artifact_filter=SimpleNamespace(
                        enabled=True,
                    ),
                ),
            )
        )
    )

    manifest_df = pd.read_csv(work_dir / "prepare_staging_manifest.csv")
    assert manifest_df["crop_and_rotate_applied"].tolist() == [True]
    assert manifest_df["alignment_source"].tolist() == ["longest_lines"]


def test_build_crop_and_rotate_config_accepts_namespace_config() -> None:
    cfg = prepare_module.build_crop_and_rotate_config(
        SimpleNamespace(
            enabled=True,
            alignment_method="longest_lines_then_helper",
            dense_crop=SimpleNamespace(
                step3_top_percent=30,
                step4_expand_px=32,
            ),
            artifact_filter=SimpleNamespace(
                enabled=True,
                dark_thresh=40,
            ),
        )
    )

    assert cfg["enabled"] is True
    assert cfg["alignment_method"] == "longest_lines_then_helper"
    assert cfg["dense_crop_step3_top_percent"] == 30
    assert cfg["dense_crop_step4_expand_px"] == 32
    assert cfg["artifact_enabled"] is True
    assert cfg["artifact_dark_thresh"] == 40


def test_resolve_nnunet_predict_command_uses_predict_entry_point_fallback(monkeypatch) -> None:
    monkeypatch.setattr(batch_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(batch_module, "_find_nnunet_predict_module", lambda: object())

    command = batch_module.resolve_nnunet_predict_command()

    assert command is not None
    assert command[1] == "-c"
    assert "predict_entry_point" in command[2]


def test_count_completed_segmentation_masks_counts_matching_chunk_outputs(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "segmentation-workspace"
    workspace_dir.mkdir()
    (workspace_dir / "00000_alpha.png").write_bytes(b"mask")
    (workspace_dir / "00002_gamma.png").write_bytes(b"mask")
    (workspace_dir / "unrelated.png").write_bytes(b"mask")

    completed = batch_module.count_completed_segmentation_masks(
        workspace_dir,
        ["00000_alpha", "00001_beta", "00002_gamma"],
    )

    assert completed == 2


def test_build_segmentation_progress_update_reports_running_progress() -> None:
    detail, message = batch_module.build_segmentation_progress_update(
        part_id=0,
        total_chunks=3,
        chunk_image_count=20,
        completed_chunk_images=7,
        completed_images_before_chunk=40,
        total_images=100,
        elapsed_sec=61.2,
    )

    assert detail == {
        "progress": {
            "completed_chunks": 0,
            "total_chunks": 3,
            "completed_images": 47,
            "total_images": 100,
            "current_chunk": {
                "part_id": 1,
                "image_count": 20,
                "completed_images": 7,
            },
            "elapsed_sec": 61.2,
        }
    }
    assert message == "Segmentation chunk 1/3 running: 47/100 masks written (61s elapsed)"


def test_build_parallel_segmentation_progress_update_reports_active_chunks() -> None:
    detail, message = batch_module.build_parallel_segmentation_progress_update(
        total_chunks=4,
        completed_chunks=1,
        total_images=100,
        completed_images=38,
        running_chunks=[
            {"part_id": 1, "image_count": 20, "completed_images": 12, "device": "cuda:0"},
            {"part_id": 2, "image_count": 20, "completed_images": 6, "device": "cuda:1"},
        ],
        queued_chunks=1,
        max_concurrency=2,
        elapsed_sec=45.4,
    )

    assert detail == {
        "progress": {
            "completed_chunks": 1,
            "total_chunks": 4,
            "active_chunks": 2,
            "queued_chunks": 1,
            "max_concurrency": 2,
            "completed_images": 38,
            "total_images": 100,
            "running_chunks": [
                {
                    "part_id": 2,
                    "image_count": 20,
                    "completed_images": 12,
                    "device": "cuda:0",
                },
                {
                    "part_id": 3,
                    "image_count": 20,
                    "completed_images": 6,
                    "device": "cuda:1",
                },
            ],
            "elapsed_sec": 45.4,
        }
    }
    assert message == "Segmentation running: 38/100 masks written, 2 active chunk(s), 1 queued (45s elapsed)"


def test_build_digitization_progress_update_reports_elapsed_time() -> None:
    detail, message = batch_module.build_digitization_progress_update(
        completed_images=38,
        total_images=100,
        elapsed_sec=93.6,
        record_id="case-038",
        latest_status="completed",
    )

    assert detail == {
        "progress": {
            "processed_images": 38,
            "total_images": 100,
            "elapsed_sec": 93.6,
            "latest_record_id": "case-038",
            "latest_status": "completed",
        }
    }
    assert message == "Processed 38/100 digitization rows (94s elapsed)"


def test_build_parallel_digitization_progress_update_reports_active_work() -> None:
    detail, message = batch_module.build_parallel_digitization_progress_update(
        completed_images=12,
        total_images=100,
        active_images=3,
        queued_images=85,
        reused_images=2,
        elapsed_sec=44.4,
        running_record_ids=["case-a", "case-b", "case-c"],
    )

    assert detail == {
        "progress": {
            "processed_images": 12,
            "total_images": 100,
            "active_images": 3,
            "queued_images": 85,
            "reused_images": 2,
            "running_record_ids": ["case-a", "case-b", "case-c"],
            "elapsed_sec": 44.4,
        }
    }
    assert message == "Digitization running: 12/100 rows processed, 3 active, 85 queued, 2 reused (44s elapsed)"


def test_partition_segmentation_jobs_for_resume_reuses_completed_chunks(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "segmentation-workspace"
    workspace_dir.mkdir()
    (workspace_dir / "case-a.png").write_bytes(b"mask")
    (workspace_dir / "case-b.png").write_bytes(b"mask")

    chunk_jobs = [
        {
            "part_id": 0,
            "num_parts": 2,
            "image_count": 2,
            "case_ids": ["case-a", "case-b"],
            "command": ["nnUNetv2_predict"],
            "device_label": "cuda:0",
            "env_overrides": {},
        },
        {
            "part_id": 1,
            "num_parts": 2,
            "image_count": 1,
            "case_ids": ["case-c"],
            "command": ["nnUNetv2_predict"],
            "device_label": "cuda:0",
            "env_overrides": {},
        },
    ]

    reused_profiles, pending_jobs = batch_module.partition_segmentation_jobs_for_resume(
        chunk_jobs,
        segmentation_workspace_dir=workspace_dir,
    )

    assert list(reused_profiles) == [0]
    assert reused_profiles[0]["reused_existing"] is True
    assert reused_profiles[0]["returncode"] == 0
    assert [job["part_id"] for job in pending_jobs] == [1]


def test_summarize_segmentation_failures_includes_command_and_output() -> None:
    message = batch_module.summarize_segmentation_failures(
        [
            {
                "part_id": 0,
                "returncode": 1,
                "device": "cuda:0",
                "command_text": "nnUNetv2_predict -d Dataset500_Signals",
                "stderr_tail": "RuntimeError: CUDA out of memory\nSee above",
                "stdout_tail": "",
            }
        ],
        prefix="All batched segmentation chunks failed.",
    )

    assert "All batched segmentation chunks failed." in message
    assert "chunk 1 rc=1 device=cuda:0" in message
    assert "command=nnUNetv2_predict -d Dataset500_Signals" in message
    assert "output=RuntimeError: CUDA out of memory See above" in message


def test_summarize_segmentation_failures_reports_remaining_chunk_count() -> None:
    message = batch_module.summarize_segmentation_failures(
        [
            {
                "part_id": index,
                "returncode": 1,
                "device": "cuda",
                "command_text": f"cmd-{index}",
                "stderr_tail": f"stderr-{index}",
                "stdout_tail": "",
            }
            for index in range(4)
        ],
        prefix="Batched segmentation failed.",
    )

    assert "chunk 1 rc=1 device=cuda" in message
    assert "chunk 3 rc=1 device=cuda" in message
    assert "chunk 4 rc=1 device=cuda" not in message
    assert "(+1 more failed chunk(s))" in message


def test_resolve_segmentation_device_slots_maps_cuda_indices() -> None:
    slots = batch_module.resolve_segmentation_device_slots(
        device_text="cuda",
        segmentation_devices=["cuda:0", "1", "cuda"],
    )

    assert slots == [
        {
            "label": "cuda:0",
            "command_device": "cuda",
            "env_overrides": {"CUDA_VISIBLE_DEVICES": "0"},
        },
        {
            "label": "cuda:1",
            "command_device": "cuda",
            "env_overrides": {"CUDA_VISIBLE_DEVICES": "1"},
        },
        {
            "label": "cuda",
            "command_device": "cuda",
            "env_overrides": {},
        },
    ]


def test_resolve_trace_debug_record_ids_applies_filters_and_caps() -> None:
    staged_df = pd.DataFrame(
        [
            {"record_id": "case-a"},
            {"record_id": "case-b"},
            {"record_id": "case-c"},
        ]
    )

    assert batch_module.resolve_trace_debug_record_ids(staged_df, {"enabled": False}) == set()
    assert batch_module.resolve_trace_debug_record_ids(
        staged_df,
        {"enabled": True, "record_ids": ["case-b", "missing"], "max_records": 1},
    ) == {"case-b"}
    assert batch_module.resolve_trace_debug_record_ids(
        staged_df,
        {"enabled": True, "record_ids": [], "max_records": 2},
    ) == {"case-a", "case-b"}


def test_digitize_prediction_rows_reports_count_progress_and_preserves_row_order(
    tmp_path: Path,
    monkeypatch,
) -> None:
    staged_df = pd.DataFrame(
        [
            {"record_id": "case-a", "staged_input_path": str(tmp_path / "case-a.png")},
            {"record_id": "case-b", "staged_input_path": str(tmp_path / "case-b.png")},
            {"record_id": "case-c", "staged_input_path": str(tmp_path / "case-c.png")},
        ]
    )
    progress_updates: list[tuple[int, int, str]] = []

    def fake_process_prediction_row(row: dict[str, str], **_: object) -> dict[str, object]:
        record_id = str(row["record_id"])
        sleep_by_record = {
            "case-a": 0.03,
            "case-b": 0.01,
            "case-c": 0.02,
        }
        import time

        time.sleep(sleep_by_record[record_id])
        return {
            "record_id": record_id,
            "digitized_dat_path": f"/tmp/{record_id}.dat",
            "digitized_hea_path": f"/tmp/{record_id}.hea",
            "signal_shape": [100, 12],
        }

    monkeypatch.setattr(batch_module, "process_prediction_row", fake_process_prediction_row)

    profiles = batch_module.digitize_prediction_rows(
        staged_df,
        helper_module=SimpleNamespace(),
        segmentation_workspace_dir=tmp_path / "segmentation-workspace",
        raw_mask_dir=tmp_path / "segmentation-raw",
        overlay_dir=tmp_path / "segmentation-overlay",
        digitized_dir=tmp_path / "digitized",
        hybrid_metadata_dir=None,
        trace_metadata_dir=None,
        hybrid_bundle=None,
        postprocess_mode="viterbi_trace",
        trace_cfg={},
        trace_debug_cfg=None,
        profiling_mode="stage+gpu",
        profiler_trace_dir=tmp_path / "profiler-traces",
        profiling_enabled=False,
        torch_profiler_max_images=4,
        allow_failures=False,
        resume_existing=False,
        trace_debug_root_dir=None,
        max_workers=3,
        progress_callback=lambda completed, total, result: progress_updates.append(
            (completed, total, str(result["record_id"]))
        ),
    )

    assert [profile["record_id"] for profile in profiles] == ["case-a", "case-b", "case-c"]
    assert [profile["status"] for profile in profiles] == ["completed", "completed", "completed"]
    assert [update[:2] for update in progress_updates] == [(1, 3), (2, 3), (3, 3)]


def test_digitize_prediction_rows_reports_parallel_heartbeat_progress(
    tmp_path: Path,
    monkeypatch,
) -> None:
    staged_df = pd.DataFrame(
        [
            {"record_id": "case-a", "staged_input_path": str(tmp_path / "case-a.png")},
            {"record_id": "case-b", "staged_input_path": str(tmp_path / "case-b.png")},
        ]
    )
    status_updates: list[tuple[dict[str, object], str | None]] = []

    def fake_process_prediction_row(row: dict[str, str], **_: object) -> dict[str, object]:
        import time

        time.sleep(0.03)
        record_id = str(row["record_id"])
        return {
            "record_id": record_id,
            "digitized_dat_path": f"/tmp/{record_id}.dat",
            "digitized_hea_path": f"/tmp/{record_id}.hea",
            "signal_shape": [100, 12],
        }

    monkeypatch.setattr(batch_module, "process_prediction_row", fake_process_prediction_row)

    batch_module.digitize_prediction_rows(
        staged_df,
        helper_module=SimpleNamespace(),
        segmentation_workspace_dir=tmp_path / "segmentation-workspace",
        raw_mask_dir=tmp_path / "segmentation-raw",
        overlay_dir=tmp_path / "segmentation-overlay",
        digitized_dir=tmp_path / "digitized",
        hybrid_metadata_dir=None,
        trace_metadata_dir=None,
        hybrid_bundle=None,
        postprocess_mode="viterbi_trace",
        trace_cfg={},
        trace_debug_cfg=None,
        profiling_mode="stage+gpu",
        profiler_trace_dir=tmp_path / "profiler-traces",
        profiling_enabled=False,
        torch_profiler_max_images=4,
        allow_failures=False,
        resume_existing=False,
        trace_debug_root_dir=None,
        max_workers=2,
        progress_interval_sec=0.01,
        status_callback=lambda detail, message: status_updates.append((detail, message)),
    )

    assert status_updates
    assert any(update[0]["progress"]["active_images"] >= 1 for update in status_updates)
    assert any(update[1] and "Digitization running:" in update[1] for update in status_updates)


def test_digitize_prediction_rows_writes_timing_profiles_when_enabled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    staged_df = pd.DataFrame(
        [
            {"record_id": "case-a", "staged_input_path": str(tmp_path / "case-a.png")},
            {"record_id": "case-b", "staged_input_path": str(tmp_path / "case-b.png")},
        ]
    )
    timing_log_path = tmp_path / "digitization-timings.jsonl"

    def fake_process_prediction_row(
        row: dict[str, str],
        *,
        phase_durations_sec: dict[str, float] | None = None,
        **_: object,
    ) -> dict[str, object]:
        record_id = str(row["record_id"])
        if phase_durations_sec is not None:
            phase_durations_sec["trace_extract_sec"] = 0.02
            phase_durations_sec["write_digitized_record_sec"] = 0.01
        return {
            "record_id": record_id,
            "digitized_dat_path": f"/tmp/{record_id}.dat",
            "digitized_hea_path": f"/tmp/{record_id}.hea",
            "signal_shape": [100, 12],
        }

    monkeypatch.setattr(batch_module, "process_prediction_row", fake_process_prediction_row)

    batch_module.digitize_prediction_rows(
        staged_df,
        helper_module=SimpleNamespace(),
        segmentation_workspace_dir=tmp_path / "segmentation-workspace",
        raw_mask_dir=tmp_path / "segmentation-raw",
        overlay_dir=tmp_path / "segmentation-overlay",
        digitized_dir=tmp_path / "digitized",
        hybrid_metadata_dir=None,
        trace_metadata_dir=None,
        hybrid_bundle=None,
        postprocess_mode="viterbi_trace",
        trace_cfg={},
        trace_debug_cfg=None,
        profiling_mode="stage+gpu",
        profiler_trace_dir=tmp_path / "profiler-traces",
        profiling_enabled=False,
        torch_profiler_max_images=4,
        allow_failures=False,
        resume_existing=False,
        trace_debug_root_dir=None,
        max_workers=2,
        timing_log_path=timing_log_path,
    )

    lines = timing_log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    payloads = [batch_module.json.loads(line) for line in lines]
    assert [payload["record_id"] for payload in payloads] == ["case-a", "case-b"]
    assert all(payload["status"] == "completed" for payload in payloads)
    assert all("trace_extract_sec" in payload["phase_durations_sec"] for payload in payloads)
    assert all("write_digitized_record_sec" in payload["phase_durations_sec"] for payload in payloads)


def test_digitize_prediction_rows_skips_timing_profiles_when_disabled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    staged_df = pd.DataFrame(
        [{"record_id": "case-a", "staged_input_path": str(tmp_path / "case-a.png")}]
    )
    timing_log_path = tmp_path / "digitization-timings.jsonl"

    def fake_process_prediction_row(row: dict[str, str], **_: object) -> dict[str, object]:
        record_id = str(row["record_id"])
        return {
            "record_id": record_id,
            "digitized_dat_path": f"/tmp/{record_id}.dat",
            "digitized_hea_path": f"/tmp/{record_id}.hea",
            "signal_shape": [100, 12],
        }

    monkeypatch.setattr(batch_module, "process_prediction_row", fake_process_prediction_row)

    batch_module.digitize_prediction_rows(
        staged_df,
        helper_module=SimpleNamespace(),
        segmentation_workspace_dir=tmp_path / "segmentation-workspace",
        raw_mask_dir=tmp_path / "segmentation-raw",
        overlay_dir=tmp_path / "segmentation-overlay",
        digitized_dir=tmp_path / "digitized",
        hybrid_metadata_dir=None,
        trace_metadata_dir=None,
        hybrid_bundle=None,
        postprocess_mode="viterbi_trace",
        trace_cfg={},
        trace_debug_cfg=None,
        profiling_mode="stage+gpu",
        profiler_trace_dir=tmp_path / "profiler-traces",
        profiling_enabled=False,
        torch_profiler_max_images=4,
        allow_failures=False,
        resume_existing=False,
        trace_debug_root_dir=None,
        max_workers=1,
        timing_log_path=None,
    )

    assert not timing_log_path.exists()


def test_digitize_prediction_rows_reuses_existing_outputs_when_resume_enabled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    staged_df = pd.DataFrame(
        [
            {"record_id": "case-a", "staged_input_path": str(tmp_path / "case-a.png")},
            {"record_id": "case-b", "staged_input_path": str(tmp_path / "case-b.png")},
        ]
    )
    raw_mask_dir = tmp_path / "segmentation-raw"
    overlay_dir = tmp_path / "segmentation-overlay"
    digitized_dir = tmp_path / "digitized"
    trace_metadata_dir = tmp_path / "trace-metadata"
    for directory in (raw_mask_dir, overlay_dir, digitized_dir, trace_metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    (raw_mask_dir / "case-a.png").write_bytes(b"mask")
    (overlay_dir / "case-a.png").write_bytes(b"overlay")
    (digitized_dir / "case-a.dat").write_bytes(b"dat")
    (digitized_dir / "case-a.hea").write_text("hea", encoding="utf-8")
    (trace_metadata_dir / "case-a.json").write_text("{}", encoding="utf-8")

    processed_record_ids: list[str] = []

    def fake_process_prediction_row(row: dict[str, str], **_: object) -> dict[str, object]:
        record_id = str(row["record_id"])
        processed_record_ids.append(record_id)
        return {
            "record_id": record_id,
            "raw_mask_path": f"/tmp/{record_id}.png",
            "overlay_path": f"/tmp/{record_id}.png",
            "digitized_dat_path": f"/tmp/{record_id}.dat",
            "digitized_hea_path": f"/tmp/{record_id}.hea",
            "signal_shape": [100, 12],
            "trace_metadata_path": f"/tmp/{record_id}.json",
        }

    monkeypatch.setattr(batch_module, "process_prediction_row", fake_process_prediction_row)

    profiles = batch_module.digitize_prediction_rows(
        staged_df,
        helper_module=SimpleNamespace(),
        segmentation_workspace_dir=tmp_path / "segmentation-workspace",
        raw_mask_dir=raw_mask_dir,
        overlay_dir=overlay_dir,
        digitized_dir=digitized_dir,
        hybrid_metadata_dir=None,
        trace_metadata_dir=trace_metadata_dir,
        hybrid_bundle=None,
        postprocess_mode="viterbi_trace",
        trace_cfg={},
        trace_debug_cfg=None,
        profiling_mode="stage+gpu",
        profiler_trace_dir=tmp_path / "profiler-traces",
        profiling_enabled=False,
        torch_profiler_max_images=4,
        allow_failures=False,
        resume_existing=True,
        trace_debug_root_dir=None,
        max_workers=2,
    )

    assert processed_record_ids == ["case-b"]
    assert [profile["record_id"] for profile in profiles] == ["case-a", "case-b"]
    assert profiles[0]["reused_existing"] is True
    assert profiles[1]["status"] == "completed"


def test_collect_output_inventory_reports_progress_by_group(tmp_path: Path) -> None:
    raw_mask_dir = tmp_path / "segmentation-raw"
    digitized_dir = tmp_path / "digitized"
    raw_mask_dir.mkdir()
    digitized_dir.mkdir()
    (raw_mask_dir / "case-a.png").write_bytes(b"mask")
    (digitized_dir / "case-a.dat").write_bytes(b"dat")
    (digitized_dir / "case-a.hea").write_text("hea", encoding="utf-8")

    updates: list[dict[str, object]] = []

    inventory_df = batch_module.collect_output_inventory(
        {
            "segmentation_raw": raw_mask_dir,
            "digitized": digitized_dir,
        },
        progress_callback=lambda progress: updates.append(progress),
    )

    assert len(inventory_df) == 3
    assert updates[0]["phase"] == "start_group"
    assert any(update["phase"] == "scan_group" for update in updates)
    assert updates[-1]["phase"] == "finish_group"
    assert updates[-1]["completed_groups"] == 2


def test_save_run_artifacts_reports_write_progress(tmp_path: Path) -> None:
    updates: list[dict[str, object]] = []

    batch_module.save_run_artifacts(
        work_dir=tmp_path / "work",
        selected_inputs_df=pd.DataFrame([{"image_name": "case-a.png"}]),
        staging_manifest_df=pd.DataFrame([{"record_id": "case-a"}]),
        preflight_df=pd.DataFrame([{"check": "ok"}]),
        output_inventory_df=pd.DataFrame([{"artifact_group": "digitized"}]),
        summary={"status": "ok"},
        profiling_payload={"totals": {"selected_images": 1}},
        progress_callback=lambda progress: updates.append(progress),
    )

    assert len(updates) == 12
    assert updates[0] == {
        "phase": "start_artifact",
        "artifact_name": "selected_inputs.csv",
        "completed_artifacts": 0,
        "total_artifacts": 6,
    }
    assert updates[-1] == {
        "phase": "finish_artifact",
        "artifact_name": "run_summary.json",
        "completed_artifacts": 6,
        "total_artifacts": 6,
    }


def test_remove_run_artifacts_deletes_only_requested_files(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    removable = work_dir / "run_summary.json"
    preserved = work_dir / "keep.txt"
    removable.write_text("{}", encoding="utf-8")
    preserved.write_text("keep", encoding="utf-8")

    batch_module.remove_run_artifacts(
        work_dir=work_dir,
        artifact_names=["run_summary.json", "missing.json"],
    )

    assert not removable.exists()
    assert preserved.read_text(encoding="utf-8") == "keep"


def test_save_initial_run_artifacts_writes_fresh_staging_metadata(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    stale_inventory_path = work_dir / "output_inventory.csv"
    stale_profiling_path = work_dir / "profiling.json"
    stale_inventory_path.write_text("artifact_group\nstale\n", encoding="utf-8")
    stale_profiling_path.write_text('{"status":"stale"}', encoding="utf-8")

    batch_module.save_initial_run_artifacts(
        work_dir=work_dir,
        selected_inputs_df=pd.DataFrame([{"image_name": "case-a.png"}]),
        staging_manifest_df=pd.DataFrame([{"record_id": "case-a", "status": "staged"}]),
        preflight_df=pd.DataFrame([{"check": "input_image_dir_exists", "ok": True}]),
        summary={"run_status": "staged_inputs_ready", "selected_images": 1},
    )

    assert (work_dir / "selected_inputs.csv").is_file()
    assert (work_dir / "staging_manifest.csv").is_file()
    assert (work_dir / "preflight.csv").is_file()
    assert json.loads((work_dir / "run_summary.json").read_text(encoding="utf-8")) == {
        "run_status": "staged_inputs_ready",
        "selected_images": 1,
    }
    assert stale_inventory_path.read_text(encoding="utf-8") == "artifact_group\nstale\n"
    assert stale_profiling_path.read_text(encoding="utf-8") == '{"status":"stale"}'
