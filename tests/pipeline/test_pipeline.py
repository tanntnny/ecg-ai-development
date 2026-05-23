from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from scipy.io import wavfile

from src.pipeline import run_pipeline
from src.pipeline.build_ecg_data_csv import _build_rows
from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.ecg_digitiser_support import StageProgressTracker
import src.pipeline.prepare_ecg_digitiser_finetune_v2 as finetune_prepare_module
import src.pipeline.prepare_ecg_digitiser_data as prepare_module
import src.pipeline.extract_ecg_v2_transform as finetune_transform_module
from src.pipeline.preprocess_ecg import run as run_preprocess_pipeline


def _write_point_csv(path: Path) -> None:
    rows = []
    for lead_index, lead in enumerate(["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]):
        for x in range(10):
            rows.append({"lead": lead, "x": float(x * 10), "y": float(lead_index + x)})
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_prepare_source_manifest(tmp_path: Path) -> tuple[Path, Path, Path]:
    source_manifest = tmp_path / "source_manifest.json"
    ptbxl_database = tmp_path / "ptbxl_database.csv"
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    records_input_dir = tmp_path / "records500"
    records_input_dir.mkdir()
    ptbxl_database.write_text("ecg_id,strat_fold\n1,1\n", encoding="utf-8")
    ptbxl_mapping.write_text("code,diagnostic,diagnostic_class\nNORM,1,NORM\n", encoding="utf-8")
    source_manifest.write_text(
        json.dumps(
            {
                "records_input_dir": str(records_input_dir.resolve()),
                "ptbxl_database_file": str(ptbxl_database.resolve()),
                "ptbxl_mapping_file": str(ptbxl_mapping.resolve()),
                "sl_database_file": None,
                "sl_mapping_file": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return source_manifest, ptbxl_database, ptbxl_mapping


def test_merge_stage_config_merges_shared_values(tmp_path: Path) -> None:
    preset_path = tmp_path / "preset.toml"
    preset_path.write_text(
        "\n".join(
            [
                'name = "demo"',
                "",
                "[shared]",
                'save_folder = "data/ecg-alpha-v1"',
                "target_fs = 100",
                "",
                "[preprocess_ecg]",
                'source_type = "points_csv"',
                'metadata_csv = "meta.csv"',
                'output_dir = "preprocessed"',
            ]
        ),
        encoding="utf-8",
    )

    preset = load_preset(preset_path)
    preset["_path"] = str(preset_path)
    merged = merge_stage_config(preset, "preprocess_ecg")

    assert merged["save_folder"] == "data/ecg-alpha-v1"
    assert merged["target_fs"] == 100
    assert merged["metadata_csv"] == "meta.csv"
    assert merged["preset_name"] == "demo"


def test_load_preset_reports_path_and_preview_for_invalid_toml(tmp_path: Path) -> None:
    preset_path = tmp_path / "broken.toml"
    preset_path.write_text("name = [broken\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Failed to parse preset") as exc_info:
        load_preset(preset_path)

    message = str(exc_info.value)
    assert str(preset_path) in message
    assert "First line: 'name = [broken'" in message


def test_digitiser_tiny_presets_define_full_record_single_image_training_run() -> None:
    prepare_preset = load_preset("conf/presets/ecg-digitiser-prepare-tiny.toml")
    prepare_preset["_path"] = "conf/presets/ecg-digitiser-prepare-tiny.toml"
    prepare_cfg = merge_stage_config(prepare_preset, "prepare_ecg_digitiser_data")

    train_preset = load_preset("conf/presets/ecg-digitiser-train-tiny.toml")
    train_preset["_path"] = "conf/presets/ecg-digitiser-train-tiny.toml"
    train_cfg = merge_stage_config(train_preset, "ecg_digitiser_train")

    assert "max_records" not in prepare_cfg
    assert prepare_cfg["no_split"] is False
    assert prepare_cfg["dataset"]["rgb_to_gray"] is True
    assert prepare_cfg["dataset"]["gray_to_rgb"] is False
    assert prepare_cfg["generator"]["args"][prepare_cfg["generator"]["args"].index("--num_images_per_ecg") + 1] == "1"
    assert train_cfg["dataset_output_dir"] == "outputs/ecg-digitiser-prepare-tiny/Dataset500_Signals"
    assert train_cfg["run_find_best_configuration"] is False


def test_digitiser_finetune_v2_preset_uses_tiny_checkpoint_and_new_dataset() -> None:
    preset = load_preset("conf/presets/ecg-digitiser-finetune-v2.toml")
    preset["_path"] = "conf/presets/ecg-digitiser-finetune-v2.toml"
    prepare_cfg = merge_stage_config(preset, "prepare_ecg_digitiser_finetune_v2")
    train_cfg = merge_stage_config(preset, "ecg_digitiser_train")

    assert prepare_cfg["dataset_name"] == "Dataset501_ExtractedECGV2"
    assert prepare_cfg["split_seed"] == 42
    assert train_cfg["dataset_id"] == 501
    assert train_cfg["pretrained_weights"].endswith("checkpoint_best.pth")
    assert train_cfg["splits_file"] == "outputs/ecg-digitiser-finetune-v2/splits_final.json"


def test_stage_progress_tracker_reuses_validated_completed_stage(tmp_path: Path) -> None:
    tracker = StageProgressTracker(work_dir=tmp_path, workflow="demo", stage_names=["stage_a", "stage_b"])
    tracker.run_stage("stage_a", lambda: {"value": 1})
    tracker.complete_run(summary={"done": True})

    resumed = StageProgressTracker(work_dir=tmp_path, workflow="demo", stage_names=["stage_a", "stage_b"], resume_existing=True)
    called = {"value": False}

    result = resumed.run_stage(
        "stage_a",
        lambda: called.__setitem__("value", True),
        resume_validator=lambda: True,
    )

    assert result == {"value": 1}
    assert called["value"] is False
    assert resumed.stage_state("stage_a")["status"] == "completed"


def test_stage_progress_tracker_resume_validation_failure_resets_later_stages(tmp_path: Path) -> None:
    tracker = StageProgressTracker(work_dir=tmp_path, workflow="demo", stage_names=["stage_a", "stage_b"])
    tracker.run_stage("stage_a", lambda: {"value": 1})
    tracker.run_stage("stage_b", lambda: {"value": 2})
    tracker.complete_run(summary={"done": True})

    resumed = StageProgressTracker(work_dir=tmp_path, workflow="demo", stage_names=["stage_a", "stage_b"], resume_existing=True)

    result = resumed.run_stage(
        "stage_a",
        lambda: {"value": 3},
        resume_validator=lambda: False,
    )

    assert result == {"value": 3}
    assert resumed.stage_state("stage_a")["status"] == "completed"
    assert resumed.stage_state("stage_a")["result"] == {"value": 3}
    assert resumed.stage_state("stage_b")["status"] == "pending"
    assert resumed.stage_state("stage_b")["result"] is None


def test_stage_progress_tracker_reruns_failed_stage_on_resume(tmp_path: Path) -> None:
    tracker = StageProgressTracker(work_dir=tmp_path, workflow="demo", stage_names=["stage_a"])
    tracker.start_stage("stage_a")
    tracker.fail_stage("stage_a", RuntimeError("boom"))

    resumed = StageProgressTracker(work_dir=tmp_path, workflow="demo", stage_names=["stage_a"], resume_existing=True)

    result = resumed.run_stage("stage_a", lambda: {"value": 4})

    assert result == {"value": 4}
    assert resumed.stage_state("stage_a")["status"] == "completed"
    assert resumed.stage_state("stage_a")["result"] == {"value": 4}


def test_run_pipeline_preprocess_points_csv(tmp_path: Path) -> None:
    point_csv = tmp_path / "sample.csv"
    _write_point_csv(point_csv)

    metadata_csv = tmp_path / "data_config.csv"
    pd.DataFrame(
        [{"file": str(point_csv), "age": 42, "sex": "F", "name": "sample_1", "cv_risk": 2.1}]
    ).to_csv(metadata_csv, index=False)

    output_dir = tmp_path / "preprocessed"
    preset_path = tmp_path / "preset.toml"
    preset_path.write_text(
        "\n".join(
            [
                'name = "points-csv"',
                "",
                "[shared]",
                "target_fs = 100",
                "target_length = 500",
                "",
                "[preprocess_ecg]",
                'source_type = "points_csv"',
                f'metadata_csv = "{metadata_csv.as_posix()}"',
                f'output_dir = "{output_dir.as_posix()}"',
                f'data_config_path = "{metadata_csv.as_posix()}"',
                "duration_sec = 2.5",
            ]
        ),
        encoding="utf-8",
    )

    run_pipeline("preprocess_ecg", preset_path)

    tensor_path = output_dir / "sample.pt"
    assert tensor_path.is_file()
    tensor = torch.load(tensor_path)
    assert tuple(tensor.shape) == (12, 500)


def test_run_pipeline_prepare_ecg_digitiser_finetune_v2_writes_dataset_and_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_image_dir = tmp_path / "raw" / "images"
    source_points_dir = tmp_path / "raw" / "csv"
    source_image_dir.mkdir(parents=True)
    source_points_dir.mkdir(parents=True)

    for index in range(11):
        Image.fromarray(np.full((12, 18), 255, dtype=np.uint8), mode="L").save(source_image_dir / f"case_{index:02d}.png")
        pd.DataFrame([{"lead": "I", "x": 1.0, "y": 1.0}]).to_csv(
            source_points_dir / f"case_{index:02d}.csv",
            index=False,
        )

    def fake_transform(image_path: Path, points_csv: Path, *, config: dict[str, object]) -> dict[str, object]:
        stem = image_path.stem
        lead_names = list(finetune_prepare_module.EXPECTED_LEADS)
        if stem == "case_10":
            lead_names = lead_names[:-1]
        points = {
            lead: np.asarray([[1.0, float(lead_index + 1)], [12.0, float(lead_index + 1)]], dtype=np.float32)
            for lead_index, lead in enumerate(lead_names)
        }
        return {
            "final_prethreshold_img": np.full((16, 24), 255, dtype=np.uint8),
            "final_prethreshold_points": points,
        }

    monkeypatch.setattr(finetune_prepare_module, "load_transform_config", lambda preset_path: {"demo": True})
    monkeypatch.setattr(finetune_prepare_module, "recompute_transformed_case", fake_transform)

    dataset_output_dir = tmp_path / "outputs" / "Dataset501_ExtractedECGV2"
    work_dir = tmp_path / "outputs" / "prep"
    extract_preset_path = tmp_path / "extract.toml"
    extract_preset_path.write_text("[extract_ecg]\n", encoding="utf-8")
    preset_path = tmp_path / "preset.toml"
    preset_path.write_text(
        "\n".join(
            [
                'name = "finetune-v2-test"',
                "",
                "[prepare_ecg_digitiser_finetune_v2]",
                f'source_image_dir = "{source_image_dir.as_posix()}"',
                f'source_points_dir = "{source_points_dir.as_posix()}"',
                f'extract_preset_path = "{extract_preset_path.as_posix()}"',
                f'dataset_output_dir = "{dataset_output_dir.as_posix()}"',
                f'work_dir = "{work_dir.as_posix()}"',
                'dataset_name = "Dataset501_ExtractedECGV2"',
                "dataset_id = 501",
                "split_seed = 42",
            ]
        ),
        encoding="utf-8",
    )

    run_pipeline("prepare_ecg_digitiser_finetune_v2", preset_path)

    dataset_json = json.loads((dataset_output_dir / "dataset.json").read_text(encoding="utf-8"))
    assert dataset_json["numTraining"] == 9
    assert len(list((dataset_output_dir / "imagesTr").glob("*.png"))) == 9
    assert len(list((dataset_output_dir / "labelsTr").glob("*.png"))) == 9
    assert len(list((dataset_output_dir / "imagesTs").glob("*.png"))) == 1
    assert len(list((dataset_output_dir / "labelsTs").glob("*.png"))) == 1

    manifest_df = pd.read_csv(work_dir / "case_manifest.csv")
    assert len(manifest_df) == 11
    assert int((manifest_df["status"] == "prepared").sum()) == 10
    assert "expected_12_unique_leads" in set(manifest_df["reason"].fillna(""))

    splits = json.loads((work_dir / "splits_final.json").read_text(encoding="utf-8"))
    assert len(splits) == 1
    assert len(splits[0]["train"]) == 8
    assert len(splits[0]["val"]) == 1

    captured = capsys.readouterr()
    assert "prepare_dataset transform_cases:" in captured.out
    assert "prepare_dataset split_assignments:" in captured.out
    assert "prepare_dataset write_dataset:" in captured.out
    assert "prepare_dataset validate_dataset:" in captured.out


def test_resolve_points_for_image_accepts_image_space_csv(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.fromarray(np.full((2000, 3000), 255, dtype=np.uint8), mode="L").save(image_path)
    points_csv = tmp_path / "sample.csv"
    pd.DataFrame(
        [
            {"lead": "I", "x": 1200.0, "y": 850.0},
            {"lead": "I", "x": 2400.0, "y": 1290.0},
        ]
    ).to_csv(points_csv, index=False)

    points, coordinate_space = finetune_transform_module.resolve_points_for_image(
        image_path,
        points_csv,
        points_reference_width=1000.0,
        points_reference_height=600.0,
    )

    assert coordinate_space == "image_space"
    np.testing.assert_allclose(points["I"], np.asarray([[1200.0, 850.0], [2400.0, 1290.0]], dtype=np.float32))


def test_resolve_points_for_image_maps_reference_canvas_csv(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.fromarray(np.full((200, 400), 255, dtype=np.uint8), mode="L").save(image_path)
    points_csv = tmp_path / "sample.csv"
    pd.DataFrame(
        [
            {"lead": "I", "x": 100.0, "y": 100.0},
            {"lead": "I", "x": 900.0, "y": 500.0},
        ]
    ).to_csv(points_csv, index=False)

    points, coordinate_space = finetune_transform_module.resolve_points_for_image(
        image_path,
        points_csv,
        points_reference_width=1000.0,
        points_reference_height=600.0,
    )

    assert coordinate_space == "reference_canvas"
    assert points["I"].shape == (2, 2)
    assert np.all(points["I"][:, 0] >= 0.0)
    assert np.all(points["I"][:, 0] < 400.0)
    assert np.all(points["I"][:, 1] >= 0.0)
    assert np.all(points["I"][:, 1] < 200.0)


def test_build_rows_normalizes_cv_risk_field(tmp_path: Path) -> None:
    grouped_rows = {
        "sample_1": [
            {"id": "sample_1", "lead": lead, "wav_abs": (tmp_path / f"sample_1_lead_{lead}.wav")}
            for lead in ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        ]
    }
    metadata_by_id = {"sample_1": {"sex": "F", "age": 30, "cv_risk": 4.2}}
    excel_ids = {"sample_1"}

    output_rows, stats = _build_rows(
        grouped_rows=grouped_rows,
        metadata_by_id=metadata_by_id,
        excel_ids=excel_ids,
        csv_parent=tmp_path,
    )

    assert stats["ids_kept"] == 1
    assert len(output_rows) == 12
    assert output_rows[0]["cv_risk"] == 4.2


def test_preprocess_wav_manifest_writes_training_artifacts(tmp_path: Path) -> None:
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    sample_id = "sample_1"
    manifest_rows = []
    waveform = (np.sin(np.linspace(0, 10, 600)) * 30000).astype(np.int16)

    for lead in ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]:
        wav_path = wav_dir / f"{sample_id}_lead_{lead}.wav"
        wavfile.write(wav_path, 500, waveform)
        manifest_rows.append(
            {
                "id": sample_id,
                "wav": str(wav_path.relative_to(tmp_path)),
                "lead": lead,
                "sex": "M",
                "age": 50,
                "cv_risk": 3.5,
            }
        )

    manifest_csv = tmp_path / "data.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)

    output_dir = tmp_path / "preprocessed"
    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_type="wav_manifest",
            manifest_csv=str(manifest_csv),
            output_dir=str(output_dir),
            target_fs=100,
            target_length=500,
            bandpass_low_hz=0.05,
            bandpass_high_hz=47.0,
            bandpass_order=101,
        )
    )

    run_preprocess_pipeline(cfg)

    data_config_path = output_dir / "data_config.csv"
    tensor_path = output_dir / f"{sample_id}.pt"
    assert data_config_path.is_file()
    assert tensor_path.is_file()

    data_config = pd.read_csv(data_config_path)
    assert list(data_config.columns) == ["file", "age", "sex", "name", "cv_risk"]
    tensor = torch.load(tensor_path)
    assert tuple(tensor.shape) == (12, 500)


def test_extract_ecg_writes_skip_manifest_when_points_missing(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    from src.pipeline.extract_ecg import run as run_extract_pipeline

    image_dir = tmp_path / "images"
    points_dir = tmp_path / "points"
    output_dir = tmp_path / "output"
    image_dir.mkdir()
    points_dir.mkdir()

    image_path = image_dir / "sample.png"
    blank = np.full((100, 200), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), blank)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            image_dir=str(image_dir),
            points_dir=str(points_dir),
            output_dir=str(output_dir),
            max_iters=-1,
            save_debug=False,
            fallback_prefix_match=True,
            sampling_rate=500,
            time_per_pixel=0.04,
            amplitude_per_pixel=0.1,
            points_reference_width=1000,
            points_reference_height=600,
            outlier_filter=SimpleNamespace(enabled=True, mode="neighbor_x_gap", k=6.0, min_points=20, max_remove_ratio=0.15),
            viterbi=SimpleNamespace(
                hint_enabled=True,
                max_jump=200,
                smooth_penalty=0.5,
                holding_penalty=0.005,
                holding_deadzone_px=50,
                ink_bonus=30.0,
                hint_weight=35.0,
                hint_flat_radius_px=7,
                hint_decay_px=16.0,
                x_margin_px=6,
                y_margin_px=120,
                qrs_adaptive=SimpleNamespace(
                    enabled=True,
                    window_radius_px=18,
                    min_peak_separation_px=6,
                    enforce_one_pos_one_neg=True,
                    hint_flat_radius_expand_px=20,
                    hint_expand_weight_scale=1.0,
                    ink_bonus_scale=3.0,
                    force_include_qrs_marks=True,
                    qrs_mark_y_tolerance_px=1,
                    non_qrs_y_thin_enabled=True,
                    non_qrs_y_thin_kernel_px=3,
                    non_qrs_y_thin_iterations=1,
                    non_qrs_y_thin_min_fg_keep_ratio=0.60,
                    non_qrs_y_thin_min_col_keep_ratio=0.35,
                    non_qrs_y_thin_max_fallback_attempts=2,
                ),
            ),
            qrs=SimpleNamespace(
                enabled=True,
                smooth_window=7,
                curvature_weight=1.2,
                energy_percentile=92.0,
                min_distance_px=100,
                marker_radius=3,
                peak_search_radius_px=8,
                baseline_window_px=31,
                peak_polarity="auto",
            ),
            dense_crop=SimpleNamespace(
                step3_expand_px=50,
                thin_rod_filter_enabled=True,
                thin_rod_distance_thresh=12.0,
                thin_rod_recover_kernel=3,
                thin_rod_recover_iterations=1,
            ),
            bsearch=SimpleNamespace(
                mode="score_search",
                invert=True,
                min_len_ratio=0.60,
                straight_eps=1.5,
                blur_ksize=3,
                max_iter=12,
                downscale_factor=1.0,
                use_dilation=True,
                eval_dilation_kernel_size=6,
                eval_dilation_iterations=2,
                min_long_components=3,
                weight_bg=0.65,
                weight_curve=0.4,
                target_fg_ratio=0.08,
                coarse_step=8,
                score_ignore_left_ratio=0.03,
                score_ignore_right_ratio=0.03,
                score_ignore_top_ratio=0.02,
                score_ignore_bottom_ratio=0.12,
                contrast_aware=SimpleNamespace(
                    enabled=True,
                    low_contrast=0.30,
                    high_contrast=0.55,
                    max_delta_threshold=10,
                    policy="balanced",
                ),
            ),
            artifact_filter=SimpleNamespace(
                enabled=True,
                dark_thresh=40,
                left_margin_ratio=0.06,
                right_margin_ratio=0.02,
                top_margin_ratio=0.02,
                bottom_margin_ratio=0.10,
                min_area=1000,
                max_width_ratio=0.18,
                max_height_ratio=0.25,
                min_fill_ratio=0.35,
            ),
        )
    )

    run_extract_pipeline(cfg)

    skipped_path = output_dir / "skipped_images.json"
    assert skipped_path.is_file()
    skipped = json.loads(skipped_path.read_text(encoding="utf-8"))
    assert skipped["skipped_count"] == 1
    assert skipped["skipped_images"][0]["reason"] == "no_matching_points_csv"


def test_prepare_pipeline_allows_manifest_without_ptbxl_plus_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_manifest = tmp_path / "source_manifest.json"
    ptbxl_database = tmp_path / "ptbxl_database.csv"
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    records_input_dir = tmp_path / "records500"
    records_input_dir.mkdir()
    ptbxl_database.write_text("ecg_id,strat_fold\n1,1\n", encoding="utf-8")
    ptbxl_mapping.write_text("code,diagnostic,diagnostic_class\nNORM,1,NORM\n", encoding="utf-8")
    source_manifest.write_text(
        json.dumps(
            {
                "records_input_dir": str(records_input_dir.resolve()),
                "ptbxl_database_file": str(ptbxl_database.resolve()),
                "ptbxl_mapping_file": str(ptbxl_mapping.resolve()),
                "sl_database_file": None,
                "sl_mapping_file": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)
    work_dir = tmp_path / "outputs" / "prepare"
    prepared_records_dir = work_dir / "records500_prepared"
    generated_images_dir = work_dir / "records500_prepared_w_images"
    dataset_output_dir = work_dir / "Dataset500_Signals"

    observed: dict[str, object] = {}

    def fake_prepare_ptbxl_records(**kwargs):
        observed["sl_database_file"] = kwargs["sl_database_file"]
        observed["sl_mapping_file"] = kwargs["sl_mapping_file"]
        prepared_records_dir.mkdir(parents=True, exist_ok=True)
        return {"record_count": 0}

    def fake_run_command(*args, **kwargs):
        observed["run_command_kwargs"] = kwargs
        generated_images_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_attach_generated_images(**kwargs):
        return {"record_count": 0}

    def fake_densify_plotted_pixels(**kwargs):
        observed["densify_kwargs"] = kwargs
        return {"json_files_processed": 0}

    def fake_create_nnunet_dataset(**kwargs):
        dataset_output_dir.mkdir(parents=True, exist_ok=True)
        return {"output_dir": str(dataset_output_dir), "num_training_images": 0}

    monkeypatch.setattr(prepare_module, "prepare_ptbxl_records", fake_prepare_ptbxl_records)
    monkeypatch.setattr(prepare_module, "run_command", fake_run_command)
    monkeypatch.setattr(prepare_module, "attach_generated_images", fake_attach_generated_images)
    monkeypatch.setattr(prepare_module, "densify_plotted_pixels", fake_densify_plotted_pixels)
    monkeypatch.setattr(prepare_module, "create_nnunet_dataset", fake_create_nnunet_dataset)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(work_dir),
            prepared_records_dir=str(prepared_records_dir),
            generated_images_dir=str(generated_images_dir),
            dataset_output_dir=str(dataset_output_dir),
            generator_python="python3",
        )
    )

    prepare_module.run(cfg)

    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    assert observed["sl_database_file"] is None
    assert observed["sl_mapping_file"] is None
    assert (work_dir / "run_summary.json").is_file()
    assert observed["run_command_kwargs"]["stream_output"] is True
    assert observed["run_command_kwargs"]["heartbeat_interval_sec"] == 30.0
    assert observed["densify_kwargs"]["num_workers"] == 1
    assert progress["status"] == "completed"
    assert [stage["name"] for stage in progress["stages"]] == [
        "prepare_ptbxl_records",
        "generate_images",
        "attach_generated_images",
        "densify_plotted_pixels",
        "create_nnunet_dataset",
        "write_summary",
    ]


def test_prepare_pipeline_missing_generator_dir_reports_submodule_remediation(tmp_path: Path) -> None:
    source_manifest = tmp_path / "source_manifest.json"
    ptbxl_database = tmp_path / "ptbxl_database.csv"
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    records_input_dir = tmp_path / "records500"
    records_input_dir.mkdir()
    ptbxl_database.write_text("ecg_id,strat_fold\n1,1\n", encoding="utf-8")
    ptbxl_mapping.write_text("code,diagnostic,diagnostic_class\nNORM,1,NORM\n", encoding="utf-8")
    source_manifest.write_text(
        json.dumps(
            {
                "records_input_dir": str(records_input_dir.resolve()),
                "ptbxl_database_file": str(ptbxl_database.resolve()),
                "ptbxl_mapping_file": str(ptbxl_mapping.resolve()),
                "sl_database_file": None,
                "sl_mapping_file": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    repo_dir.mkdir(parents=True)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(tmp_path / "outputs" / "prepare"),
        )
    )

    with pytest.raises(FileNotFoundError, match="git submodule update --init --recursive") as excinfo:
        prepare_module.run(cfg)

    message = str(excinfo.value)
    assert str(repo_dir / "ecg-image-generator") in message
    assert "https://github.com/felixkrones/ECG-Digitiser.git" in message


def test_prepare_pipeline_adds_parallel_generator_flags_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_manifest = tmp_path / "source_manifest.json"
    ptbxl_database = tmp_path / "ptbxl_database.csv"
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    records_input_dir = tmp_path / "records500"
    records_input_dir.mkdir()
    ptbxl_database.write_text("ecg_id,strat_fold\n1,1\n", encoding="utf-8")
    ptbxl_mapping.write_text("code,diagnostic,diagnostic_class\nNORM,1,NORM\n", encoding="utf-8")
    source_manifest.write_text(
        json.dumps(
            {
                "records_input_dir": str(records_input_dir.resolve()),
                "ptbxl_database_file": str(ptbxl_database.resolve()),
                "ptbxl_mapping_file": str(ptbxl_mapping.resolve()),
                "sl_database_file": None,
                "sl_mapping_file": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)
    work_dir = tmp_path / "outputs" / "prepare"
    prepared_records_dir = work_dir / "records500_prepared"
    generated_images_dir = work_dir / "records500_prepared_w_images"
    dataset_output_dir = work_dir / "Dataset500_Signals"

    observed: dict[str, object] = {}

    monkeypatch.setenv("ECG_DIGITISER_GENERATOR_PARALLEL", "1")
    monkeypatch.setenv("ECG_DIGITISER_GENERATOR_WORKERS", "64")
    monkeypatch.setattr(prepare_module, "ensure_generator_prerequisites", lambda generator_python, generator_args: None)

    def fake_prepare_ptbxl_records(**kwargs):
        prepared_records_dir.mkdir(parents=True, exist_ok=True)
        return {"record_count": 0}

    def fake_run_command(command, **kwargs):
        observed["command"] = command
        generated_images_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(prepare_module, "prepare_ptbxl_records", fake_prepare_ptbxl_records)
    monkeypatch.setattr(prepare_module, "run_command", fake_run_command)
    monkeypatch.setattr(prepare_module, "attach_generated_images", lambda **kwargs: {"record_count": 0})
    monkeypatch.setattr(prepare_module, "densify_plotted_pixels", lambda **kwargs: {"json_files_processed": 0})
    monkeypatch.setattr(
        prepare_module,
        "create_nnunet_dataset",
        lambda **kwargs: {"output_dir": str(dataset_output_dir), "num_training_images": 0},
    )

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(work_dir),
            prepared_records_dir=str(prepared_records_dir),
            generated_images_dir=str(generated_images_dir),
            dataset_output_dir=str(dataset_output_dir),
            generator_python="python3",
            generator=SimpleNamespace(args=["--fully_random", "--num_images_per_ecg", "4"]),
        )
    )

    prepare_module.run(cfg)

    command = observed["command"]
    assert "--run_in_parallel" in command
    assert "--num_workers" in command
    assert "64" in command


def test_prepare_pipeline_passes_densify_workers_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_manifest = tmp_path / "source_manifest.json"
    ptbxl_database = tmp_path / "ptbxl_database.csv"
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    records_input_dir = tmp_path / "records500"
    records_input_dir.mkdir()
    ptbxl_database.write_text("ecg_id,strat_fold\n1,1\n", encoding="utf-8")
    ptbxl_mapping.write_text("code,diagnostic,diagnostic_class\nNORM,1,NORM\n", encoding="utf-8")
    source_manifest.write_text(
        json.dumps(
            {
                "records_input_dir": str(records_input_dir.resolve()),
                "ptbxl_database_file": str(ptbxl_database.resolve()),
                "ptbxl_mapping_file": str(ptbxl_mapping.resolve()),
                "sl_database_file": None,
                "sl_mapping_file": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)
    work_dir = tmp_path / "outputs" / "prepare"
    prepared_records_dir = work_dir / "records500_prepared"
    generated_images_dir = work_dir / "records500_prepared_w_images"
    dataset_output_dir = work_dir / "Dataset500_Signals"

    observed: dict[str, object] = {}

    monkeypatch.setenv("ECG_DIGITISER_DENSIFY_WORKERS", "6")
    monkeypatch.setattr(prepare_module, "ensure_generator_prerequisites", lambda generator_python, generator_args: None)
    monkeypatch.setattr(prepare_module, "prepare_ptbxl_records", lambda **kwargs: {"record_count": 0})
    monkeypatch.setattr(
        prepare_module,
        "run_command",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(prepare_module, "attach_generated_images", lambda **kwargs: {"record_count": 0})

    def fake_densify_plotted_pixels(**kwargs):
        observed["densify_kwargs"] = kwargs
        return {"json_files_processed": 0}

    monkeypatch.setattr(prepare_module, "densify_plotted_pixels", fake_densify_plotted_pixels)
    monkeypatch.setattr(
        prepare_module,
        "create_nnunet_dataset",
        lambda **kwargs: {"output_dir": str(dataset_output_dir), "num_training_images": 0},
    )

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(work_dir),
            prepared_records_dir=str(prepared_records_dir),
            generated_images_dir=str(generated_images_dir),
            dataset_output_dir=str(dataset_output_dir),
            generator_python="python3",
        )
    )

    prepare_module.run(cfg)

    assert observed["densify_kwargs"]["num_workers"] == 6


def test_prepare_pipeline_passes_nnunet_workers_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_manifest, _, _ = _write_prepare_source_manifest(tmp_path)
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)
    work_dir = tmp_path / "outputs" / "prepare"
    prepared_records_dir = work_dir / "records500_prepared"
    generated_images_dir = work_dir / "records500_prepared_w_images"
    dataset_output_dir = work_dir / "Dataset500_Signals"

    observed: dict[str, object] = {}

    monkeypatch.setenv("ECG_DIGITISER_NNUNET_WORKERS", "5")
    monkeypatch.setattr(prepare_module, "ensure_generator_prerequisites", lambda generator_python, generator_args: None)
    monkeypatch.setattr(prepare_module, "prepare_ptbxl_records", lambda **kwargs: {"record_count": 0})
    monkeypatch.setattr(
        prepare_module,
        "run_command",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(prepare_module, "attach_generated_images", lambda **kwargs: {"record_count": 0})
    monkeypatch.setattr(prepare_module, "densify_plotted_pixels", lambda **kwargs: {"json_files_processed": 0})

    def fake_create_nnunet_dataset(**kwargs):
        observed["nnunet_kwargs"] = kwargs
        return {"output_dir": str(dataset_output_dir), "num_training_images": 0}

    monkeypatch.setattr(prepare_module, "create_nnunet_dataset", fake_create_nnunet_dataset)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(work_dir),
            prepared_records_dir=str(prepared_records_dir),
            generated_images_dir=str(generated_images_dir),
            dataset_output_dir=str(dataset_output_dir),
            generator_python="python3",
        )
    )

    prepare_module.run(cfg)

    assert observed["nnunet_kwargs"]["num_workers"] == 5


def test_prepare_pipeline_resume_reuses_completed_stages_and_rewrites_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_manifest, _, _ = _write_prepare_source_manifest(tmp_path)
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)
    work_dir = tmp_path / "outputs" / "prepare"
    prepared_records_dir = work_dir / "records500_prepared"
    generated_images_dir = work_dir / "records500_prepared_w_images"
    dataset_output_dir = work_dir / "Dataset500_Signals"

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(work_dir),
            prepared_records_dir=str(prepared_records_dir),
            generated_images_dir=str(generated_images_dir),
            dataset_output_dir=str(dataset_output_dir),
            generator_python="python3",
            resume=False,
        )
    )

    def fake_prepare_ptbxl_records(**kwargs):
        prepared_records_dir.mkdir(parents=True, exist_ok=True)
        (prepared_records_dir / "00001_hr.hea").write_text("header\n", encoding="utf-8")
        return {"record_count": 1}

    def fake_run_command(*args, **kwargs):
        generated_images_dir.mkdir(parents=True, exist_ok=True)
        (generated_images_dir / "00001_hr_0000.png").write_bytes(b"png")
        (generated_images_dir / "00001_hr_0000.json").write_text(
            json.dumps({"leads": [{"dense_plotted_pixels": [[0, 0], [1, 1]]}]}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_attach_generated_images(**kwargs):
        return {"record_count": 1}

    def fake_densify_plotted_pixels(**kwargs):
        return {"json_files_processed": 1}

    def fake_create_nnunet_dataset(**kwargs):
        for dirname in ("imagesTr", "imagesTv", "imagesTs", "labelsTr", "labelsTv", "labelsTs"):
            (dataset_output_dir / dirname).mkdir(parents=True, exist_ok=True)
        (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
        return {"output_dir": str(dataset_output_dir), "num_training_images": 1}

    monkeypatch.setattr(prepare_module, "prepare_ptbxl_records", fake_prepare_ptbxl_records)
    monkeypatch.setattr(prepare_module, "run_command", fake_run_command)
    monkeypatch.setattr(prepare_module, "attach_generated_images", fake_attach_generated_images)
    monkeypatch.setattr(prepare_module, "densify_plotted_pixels", fake_densify_plotted_pixels)
    monkeypatch.setattr(prepare_module, "create_nnunet_dataset", fake_create_nnunet_dataset)

    prepare_module.run(cfg)
    (work_dir / "run_summary.json").write_text("stale\n", encoding="utf-8")

    observed = {"prepare": 0, "generate": 0, "attach": 0, "densify": 0, "dataset": 0}

    monkeypatch.setenv("ECG_DIGITISER_RESUME", "1")

    def counting_prepare(**kwargs):
        observed["prepare"] += 1
        return {"record_count": 1}

    def counting_run_command(*args, **kwargs):
        observed["generate"] += 1
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def counting_attach(**kwargs):
        observed["attach"] += 1
        return {"record_count": 1}

    def counting_densify(**kwargs):
        observed["densify"] += 1
        return {"json_files_processed": 1}

    def counting_dataset(**kwargs):
        observed["dataset"] += 1
        return {"output_dir": str(dataset_output_dir), "num_training_images": 1}

    monkeypatch.setattr(prepare_module, "prepare_ptbxl_records", counting_prepare)
    monkeypatch.setattr(prepare_module, "run_command", counting_run_command)
    monkeypatch.setattr(prepare_module, "attach_generated_images", counting_attach)
    monkeypatch.setattr(prepare_module, "densify_plotted_pixels", counting_densify)
    monkeypatch.setattr(prepare_module, "create_nnunet_dataset", counting_dataset)

    prepare_module.run(cfg)

    assert observed == {"prepare": 0, "generate": 0, "attach": 0, "densify": 0, "dataset": 0}
    assert (work_dir / "run_summary.json").read_text(encoding="utf-8") != "stale\n"
    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["metadata"]["resume_enabled"] is True


def test_prepare_pipeline_resume_reruns_from_failed_densify_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_manifest, _, _ = _write_prepare_source_manifest(tmp_path)
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)
    work_dir = tmp_path / "outputs" / "prepare"
    prepared_records_dir = work_dir / "records500_prepared"
    generated_images_dir = work_dir / "records500_prepared_w_images"
    dataset_output_dir = work_dir / "Dataset500_Signals"

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(work_dir),
            prepared_records_dir=str(prepared_records_dir),
            generated_images_dir=str(generated_images_dir),
            dataset_output_dir=str(dataset_output_dir),
            generator_python="python3",
        )
    )

    prepared_records_dir.mkdir(parents=True, exist_ok=True)
    (prepared_records_dir / "00001_hr.hea").write_text("header\n", encoding="utf-8")
    generated_images_dir.mkdir(parents=True, exist_ok=True)
    (generated_images_dir / "00001_hr_0000.png").write_bytes(b"png")
    (generated_images_dir / "00001_hr_0000.json").write_text(
        json.dumps({"leads": [{"dense_plotted_pixels": [[0, 0], [1, 1]]}]}),
        encoding="utf-8",
    )
    for dirname in ("imagesTr", "imagesTv", "imagesTs", "labelsTr", "labelsTv", "labelsTs"):
        (dataset_output_dir / dirname).mkdir(parents=True, exist_ok=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow="prepare_ecg_digitiser_data",
        stage_names=[
            "prepare_ptbxl_records",
            "generate_images",
            "attach_generated_images",
            "densify_plotted_pixels",
            "create_nnunet_dataset",
            "write_summary",
        ],
    )
    tracker.complete_stage("prepare_ptbxl_records", result={"record_count": 1})
    tracker.complete_stage("generate_images", result={"generated_artifacts": {"png_files": 1, "json_files": 1}})
    tracker.complete_stage("attach_generated_images", result={"record_count": 1})
    tracker.start_stage("densify_plotted_pixels")
    tracker.fail_stage("densify_plotted_pixels", RuntimeError("boom"))
    tracker.complete_stage("create_nnunet_dataset", result={"output_dir": str(dataset_output_dir), "num_training_images": 1})
    tracker.complete_run(summary={"done": False})

    observed = {"prepare": 0, "generate": 0, "attach": 0, "densify": 0, "dataset": 0}

    monkeypatch.setenv("ECG_DIGITISER_RESUME", "1")
    monkeypatch.setattr(prepare_module, "prepare_ptbxl_records", lambda **kwargs: observed.__setitem__("prepare", observed["prepare"] + 1))
    monkeypatch.setattr(
        prepare_module,
        "run_command",
        lambda *args, **kwargs: observed.__setitem__("generate", observed["generate"] + 1),
    )
    monkeypatch.setattr(
        prepare_module,
        "attach_generated_images",
        lambda **kwargs: observed.__setitem__("attach", observed["attach"] + 1),
    )

    def fake_densify(**kwargs):
        observed["densify"] += 1
        return {"json_files_processed": 1}

    def fake_dataset(**kwargs):
        observed["dataset"] += 1
        return {"output_dir": str(dataset_output_dir), "num_training_images": 1}

    monkeypatch.setattr(prepare_module, "densify_plotted_pixels", fake_densify)
    monkeypatch.setattr(prepare_module, "create_nnunet_dataset", fake_dataset)

    prepare_module.run(cfg)

    assert observed["prepare"] == 0
    assert observed["generate"] == 0
    assert observed["attach"] == 0
    assert observed["densify"] == 1
    assert observed["dataset"] == 1


def test_default_prepare_preset_does_not_require_scispacy() -> None:
    project_root = Path(__file__).resolve().parents[2]
    preset_path = project_root / "conf" / "presets" / "ecg-digitiser-prepare.toml"

    preset = load_preset(preset_path)
    preset["_path"] = str(preset_path)
    cfg = merge_stage_config(preset, "prepare_ecg_digitiser_data")
    generator_args = [str(arg) for arg in cfg["generator"]["args"]]

    assert prepare_module.generator_args_require_scispacy(generator_args) is False
    assert generator_args[generator_args.index("--num_images_per_ecg") + 1] == "1"


def test_generator_args_require_scispacy_for_fully_random_and_hw_text() -> None:
    assert prepare_module.generator_args_require_scispacy(["--fully_random"]) is True
    assert prepare_module.generator_args_require_scispacy(["--hw_text"]) is True
    assert prepare_module.generator_args_require_scispacy(["--print_header", "--lead_bbox"]) is False


def test_prepare_pipeline_missing_scispacy_model_reports_install_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_manifest = tmp_path / "source_manifest.json"
    ptbxl_database = tmp_path / "ptbxl_database.csv"
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    records_input_dir = tmp_path / "records500"
    records_input_dir.mkdir()
    ptbxl_database.write_text("ecg_id,strat_fold\n1,1\n", encoding="utf-8")
    ptbxl_mapping.write_text("code,diagnostic,diagnostic_class\nNORM,1,NORM\n", encoding="utf-8")
    source_manifest.write_text(
        json.dumps(
            {
                "records_input_dir": str(records_input_dir.resolve()),
                "ptbxl_database_file": str(ptbxl_database.resolve()),
                "ptbxl_mapping_file": str(ptbxl_mapping.resolve()),
                "sl_database_file": None,
                "sl_mapping_file": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)
    monkeypatch.setattr(
        prepare_module,
        "check_scispacy_model_available",
        lambda generator_python: (False, "OSError: [E050] Can't find model 'en_core_sci_sm'."),
    )

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_manifest=str(source_manifest),
            repo_dir=str(repo_dir),
            work_dir=str(tmp_path / "outputs" / "prepare"),
            generator_python="python",
            generator=SimpleNamespace(args=["--fully_random"]),
        )
    )

    with pytest.raises(RuntimeError, match="INSTALL_SCISPACY_MODEL=1") as excinfo:
        prepare_module.run(cfg)

    message = str(excinfo.value)
    assert "--fully_random can randomly enable handwritten-text augmentation." in message
    assert "python -c \"import spacy; spacy.load('en_core_sci_sm'); print('OK')\"" in message
