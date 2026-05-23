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

    assert cfg.engine == "external_ecg_digitiser"
    assert cfg.train.enabled is True
    assert cfg.train.name == "ecg_digitiser_train"
    assert cfg.train.params["trainer_name"] == "nnUNetTrainerSmokeDebug"
    assert cfg.runtime.output_dir == str(ROOT / "outputs/ecg-digitiser-train-smoke")


def test_sequence_prepare_preset_preserves_ordered_steps() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-extracted-alpha-v1.yaml")

    steps = cfg.prepare.params["steps"]
    assert [step["name"] for step in steps] == ["extract_ecg", "build_ecg_data_csv", "preprocess_ecg"]
    assert steps[0]["params"]["target_fs"] == 100


def test_task_field_is_rejected(tmp_path: Path) -> None:
    preset = tmp_path / "bad.yaml"
    preset.write_text(
        """
id: bad
engine: lightning
task: mnist
data:
  name: mnist
model:
  name: mnist_cnn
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
