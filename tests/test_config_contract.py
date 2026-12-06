from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from utils.configs import ConfigError, load_config


ROOT = Path(__file__).resolve().parents[1]


def test_all_presets_are_yaml_full_contracts() -> None:
    assert not list((ROOT / "conf/presets").glob("*.toml"))

    required = {"download", "prepare", "train", "eval", "inference"}
    for preset_path in sorted((ROOT / "conf/presets").glob("*.yaml")):
        cfg = load_config(preset_path)
        raw = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
        assert cfg.id == preset_path.stem
        assert cfg.engine
        assert cfg.data.name
        assert cfg.model.name
        assert required <= set(raw)


def test_ecg_stage_params_are_preserved() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-smoke.yaml")

    assert cfg.engine == "lightning"
    assert cfg.train.enabled is True
    assert cfg.train.name is None
    assert cfg.data.params["dataset_root"] == "outputs/ecg-digitiser-prepare-smoke/Dataset500_Signals"
    assert cfg.model.params["num_classes"] == 13
    assert cfg.runtime.output_dir == str(ROOT / "outputs/ecg-digitiser-train-smoke")


def test_extract_prepare_preset_uses_single_entry_workflow() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-extracted-alpha-v1.yaml")

    assert cfg.data.name == "extracted_ecg_v2"
    assert cfg.prepare.name == "extract_ecg_dataset"
    assert cfg.prepare.params["extract_ecg"]["target_fs"] == 100
    assert cfg.prepare.params["build_ecg_data_csv"]["id_column"] == "row.id"
    assert cfg.prepare.params["preprocess_ecg"]["source_type"] == "wav_manifest"


def test_no_ecg_preset_uses_removed_external_engine_or_sequence() -> None:
    external_engine_presets = {
        "ecg-digitiser-infer-batch",
        "ecg-digitiser-infer-batch-smoke",
        "ecg-digitiser-pretrain-single-label",
        "ecg-digitiser-pretrain-single-label-smoke",
        "ecg-digitiser-train-single-label",
        "ecg-digitiser-train-single-label-smoke",
    }
    for preset_path in sorted((ROOT / "conf/presets").glob("ecg-*.yaml")):
        cfg = load_config(preset_path)
        if cfg.id in external_engine_presets:
            assert cfg.engine == "external_ecg_digitiser"
            if cfg.id in {"ecg-digitiser-infer-batch", "ecg-digitiser-infer-batch-smoke"}:
                assert cfg.inference.name == "ecg_digitiser_batch"
            continue
        assert cfg.engine == "lightning"
        assert cfg.prepare.name != "pipeline_sequence"


def test_ecg_digitiser_infer_batch_preset_targets_traced_external_inference() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-infer-batch.yaml")

    assert cfg.engine == "external_ecg_digitiser"
    assert cfg.prepare.enabled is True
    assert cfg.prepare.name == "prepare_ecg_digitiser_infer_inputs"
    assert cfg.prepare.params["input_image_dir"] == "data/extracted-ecg-v2/raw/images"
    assert cfg.prepare.params["run_input_dir"] == "data/extracted-ecg-v2/preprocessed-crop-and-rotate/images"
    assert cfg.prepare.params["prepare_num_workers"] == 8
    assert cfg.prepare.params["crop_and_rotate"]["enabled"] is True
    assert cfg.prepare.params["crop_and_rotate"]["alignment_method"] == "longest_lines_then_helper"
    assert cfg.prepare.params["crop_and_rotate"]["dense_crop"]["step3_top_percent"] == 30
    assert cfg.prepare.params["crop_and_rotate"]["dense_crop"]["step4_expand_px"] == 32
    assert cfg.inference.enabled is True
    assert cfg.inference.name == "ecg_digitiser_batch"
    assert cfg.inference.params["input_image_dir"] == "data/extracted-ecg-v2/preprocessed-crop-and-rotate/images"
    assert cfg.inference.params["run_input_dir"] == "outputs/ecg-digitiser-infer-batch/run_input"
    assert cfg.inference.params["work_dir"] == "outputs/ecg-digitiser-infer-batch"
    assert cfg.inference.params["model_dir"] == "outputs/ecg-digitiser-train-tiny/model"
    assert cfg.inference.params["images_per_chunk"] == 128
    assert cfg.inference.params["prepared_inputs"] is True
    assert cfg.inference.params["digitize_num_workers"] == 16
    assert cfg.inference.params["resume_existing"] is False
    assert cfg.inference.params["overwrite_run_output"] is True
    assert cfg.inference.params["postprocess_mode"] == "viterbi_trace"
    assert cfg.inference.params["trace"]["end_prior_weight"] == pytest.approx(0.8)
    assert cfg.runtime.output_dir == str(ROOT / "outputs/ecg-digitiser-infer-batch")


def test_ecg_digitiser_infer_batch_smoke_preset_targets_traced_external_inference() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-infer-batch-smoke.yaml")

    assert cfg.engine == "external_ecg_digitiser"
    assert cfg.data.params["predict_image_dir"] == "data/extracted-ecg-v2/raw/images"
    assert cfg.data.params["image_size"] == [512, 512]
    assert cfg.model.params["num_classes"] == 13
    assert cfg.prepare.enabled is True
    assert cfg.prepare.name == "prepare_ecg_digitiser_infer_inputs"
    assert cfg.prepare.params["input_image_dir"] == "data/extracted-ecg-v2/raw/images"
    assert cfg.prepare.params["run_input_dir"] == "outputs/ecg-digitiser-infer-batch-smoke/input"
    assert cfg.prepare.params["max_inputs"] == 8
    assert cfg.prepare.params["prepare_num_workers"] == 8
    assert cfg.prepare.params["crop_and_rotate"]["enabled"] is True
    assert cfg.prepare.params["crop_and_rotate"]["dense_crop"]["trim_min_retained_ratio"] == pytest.approx(0.9)
    assert cfg.inference.enabled is True
    assert cfg.inference.name == "ecg_digitiser_batch"
    assert cfg.inference.params["input_image_dir"] == "outputs/ecg-digitiser-infer-batch-smoke/input"
    assert cfg.inference.params["run_input_dir"] == "outputs/ecg-digitiser-infer-batch-smoke/run_input"
    assert cfg.inference.params["work_dir"] == "outputs/ecg-digitiser-infer-batch-smoke"
    assert cfg.inference.params["model_dir"] == "outputs/ecg-digitiser-train-tiny/model"
    assert cfg.inference.params["images_per_chunk"] == 128
    assert cfg.inference.params["max_iters"] == 8
    assert cfg.inference.params["prepared_inputs"] is True
    assert cfg.inference.params["digitize_num_workers"] == 1
    assert cfg.inference.params["digitization_timing_enabled"] is True
    assert cfg.inference.params["digitization_phase_logging_enabled"] is True
    assert cfg.inference.params["digitization_progress_interval_sec"] == 10
    assert cfg.inference.params["trace"]["debug"]["enabled"] is True
    assert cfg.inference.params["trace"]["debug"]["max_records"] == 8
    assert cfg.inference.params["resume_existing"] is False
    assert cfg.inference.params["overwrite_run_output"] is True
    assert cfg.inference.params["profiling_enabled"] is True
    assert cfg.inference.params["postprocess_mode"] == "viterbi_trace"
    assert cfg.inference.params["trace"]["start_prior_weight"] == pytest.approx(0.8)
    assert cfg.runtime.output_dir == str(ROOT / "outputs/ecg-digitiser-infer-batch-smoke")


def test_risk_train_preset_wires_supervised_manifest_and_stats() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-risk-train.yaml")

    assert cfg.data.name == "ecg_digitiser"
    assert cfg.model.name == "ecg_digitiser_risk"
    assert cfg.data.params["supervised_manifest_csv"] == "outputs/ecg-digitiser-risk-train/supervised_manifest.csv"
    assert cfg.data.params["target_stats_json"] == "outputs/ecg-digitiser-risk-train/target_stats.json"
    assert cfg.prepare.params["target_metadata_csv"] == "data/extracted-ecg-v2/preprocessed/data_config.csv"
    assert cfg.prepare.params["mask_line_thickness"] == 3
    assert cfg.prepare.params["mask_point_radius"] == 2
    assert cfg.train.trainer.monitor == "val/score"
    assert cfg.train.trainer.monitor_mode == "max"
    assert cfg.train.trainer.early_stopping_patience == 5
    assert cfg.train.trainer.early_stopping_min_delta == pytest.approx(0.002)
    assert cfg.model.params["fusion_hidden_dim"] == 256
    assert cfg.model.params["segmentation_ce_weight"] == pytest.approx(0.5)
    assert cfg.model.params["segmentation_dice_weight"] == pytest.approx(0.5)
    assert cfg.model.params["backbone_freeze_epochs"] == 5
    assert cfg.model.params["backbone_lr_scale"] == pytest.approx(0.1)


def test_single_label_finetune_preset_uses_single_label_pretraining_checkpoint() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-single-label.yaml")

    assert cfg.engine == "external_ecg_digitiser"
    assert cfg.train.params["num_gpus"] == 2
    assert cfg.train.params["da_processes"] == 32
    assert cfg.train.params["trainer_name"] == "nnUNetTrainer_100epochs"
    assert cfg.slurm.gpus_per_node == 2
    assert cfg.train.params["pretrained_weights"] == (
        "outputs/ecg-digitiser-pretrain-single-label/model/nnUNet_results/"
        "Dataset500_Signals/nnUNetTrainer_100epochs__nnUNetPlans__2d/fold_all/checkpoint_final.pth"
    )
    assert cfg.train.params["require_matching_pretrained_seg_heads"] is True


def test_single_label_finetune_smoke_preset_requires_matching_pretrained_seg_heads() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-single-label-smoke.yaml")

    assert cfg.engine == "external_ecg_digitiser"
    assert cfg.train.params["pretrained_weights"] == (
        "outputs/ecg-digitiser-pretrain-single-label-smoke/model/nnUNet_results/"
        "Dataset500_Signals/nnUNetTrainer_5epochs__nnUNetPlans__2d/fold_all/checkpoint_final.pth"
    )
    assert cfg.train.params["require_matching_pretrained_seg_heads"] is True


def test_single_label_pretrain_preset_uses_stage_specific_fast_slurm_profile() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-pretrain-single-label.yaml")

    assert cfg.engine == "external_ecg_digitiser"
    assert cfg.prepare.params["generator_workers"] == 48
    assert cfg.prepare.params["densify_workers"] == 48
    assert cfg.prepare.params["nnunet_workers"] == 48
    assert cfg.train.params["fingerprint_processes"] == 48
    assert cfg.train.params["preprocess_processes"] == 48
    assert cfg.train.params["da_processes"] == 32
    assert cfg.train.params["num_gpus"] == 2
    assert cfg.train.params["trainer_name"] == "nnUNetTrainer_100epochs"
    assert cfg.slurm.time == 12 * 60 * 60
    assert cfg.slurm.stages["prepare"]["partition"] == "compute"
    assert cfg.slurm.stages["prepare"]["gpus_per_node"] is None
    assert cfg.slurm.stages["train"]["gpus_per_node"] == 2


def test_task_field_is_rejected(tmp_path: Path) -> None:
    preset = tmp_path / "bad.yaml"
    preset.write_text(
        """
id: bad
engine: lightning
task: ecg_digitiser
data:
  name: ecg_digitiser
model:
  name: ecg_digitiser
download:
  enabled: true
prepare:
  enabled: true
train:
  enabled: true
eval:
  enabled: true
inference:
  enabled: true
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="Do not use `task:`"):
        load_config(preset, global_path=ROOT / "conf/global.yaml")
