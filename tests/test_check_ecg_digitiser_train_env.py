from __future__ import annotations

from pathlib import Path

import pytest

import src.check_ecg_digitiser_train_env as check_module
import src.train_digitiser as train_module


def test_check_train_env_succeeds_when_dataset_and_clis_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    nnunet_dir = tmp_path / "external" / "ECG-Digitiser" / "nnUNet"
    nnunet_dir.mkdir(parents=True)

    monkeypatch.setattr(check_module, "default_python", lambda: "python")
    monkeypatch.setattr(check_module, "missing_nnunet_clis", lambda required_clis: [])
    monkeypatch.setattr(check_module, "validate_nnunet_trainer_available", lambda cfg, project_root: object)

    cfg = {
        "dataset_output_dir": str(dataset_output_dir),
        "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
        "run_find_best_configuration": True,
    }

    check_module.run(cfg, preset_path=tmp_path / "preset.toml")


def test_check_train_env_reports_missing_dataset_metadata(tmp_path: Path) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (tmp_path / "external" / "ECG-Digitiser" / "nnUNet").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="dataset.json"):
        check_module.run(
            {
                "dataset_output_dir": str(dataset_output_dir),
                "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
            },
            preset_path=tmp_path / "preset.toml",
        )


def test_check_train_env_reports_missing_nnunet_clis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    nnunet_dir = tmp_path / "external" / "ECG-Digitiser" / "nnUNet"
    nnunet_dir.mkdir(parents=True)

    monkeypatch.setattr(check_module, "default_python", lambda: "python")
    monkeypatch.setattr(
        check_module,
        "missing_nnunet_clis",
        lambda required_clis: ["nnUNetv2_plan_and_preprocess", "nnUNetv2_train"],
    )

    cfg = {
        "dataset_output_dir": str(dataset_output_dir),
        "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
        "run_find_best_configuration": False,
    }

    with pytest.raises(RuntimeError, match="INSTALL_NNUNET_LOCAL=1") as excinfo:
        check_module.run(cfg, preset_path=tmp_path / "preset.toml")

    message = str(excinfo.value)
    assert "scripts/check_ecg_digitiser_train_env.sh" in message
    assert str(nnunet_dir) in message


def test_check_train_env_reports_missing_nnunet_trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    nnunet_dir = tmp_path / "external" / "ECG-Digitiser" / "nnUNet"
    nnunet_dir.mkdir(parents=True)

    monkeypatch.setattr(check_module, "default_python", lambda: "python")
    monkeypatch.setattr(check_module, "missing_nnunet_clis", lambda required_clis: [])
    monkeypatch.setattr(
        check_module,
        "validate_nnunet_trainer_available",
        lambda cfg, project_root: (_ for _ in ()).throw(
            RuntimeError(
                train_module.build_missing_nnunet_trainer_message(
                    trainer_name="nnUNetTrainerSmokeDebug",
                    nnunet_dir=nnunet_dir,
                )
            )
        ),
    )

    cfg = {
        "dataset_output_dir": str(dataset_output_dir),
        "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
        "trainer_name": "nnUNetTrainerSmokeDebug",
    }

    with pytest.raises(RuntimeError, match="Missing nnUNet trainer: nnUNetTrainerSmokeDebug") as excinfo:
        check_module.run(cfg, preset_path=tmp_path / "preset.toml")

    assert str(nnunet_dir) in str(excinfo.value)


def test_check_train_env_reports_missing_pretrained_weights(tmp_path: Path) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (tmp_path / "external" / "ECG-Digitiser" / "nnUNet").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="Pretrained weights not found"):
        check_module.run(
            {
                "dataset_output_dir": str(dataset_output_dir),
                "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
                "pretrained_weights": str(tmp_path / "missing.pth"),
            },
            preset_path=tmp_path / "preset.toml",
        )


def test_check_train_env_reports_missing_custom_splits_file(tmp_path: Path) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (tmp_path / "external" / "ECG-Digitiser" / "nnUNet").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="Custom splits file not found"):
        check_module.run(
            {
                "dataset_output_dir": str(dataset_output_dir),
                "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
                "splits_file": str(tmp_path / "missing.json"),
            },
            preset_path=tmp_path / "preset.toml",
        )
