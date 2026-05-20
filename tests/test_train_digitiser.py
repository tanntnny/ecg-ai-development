from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evals.ecg_digitiser import resolve_model_dir
import src.train_digitiser as train_module
from src.train_digitiser import build_nnunet_commands, build_progress_stage_names


def test_build_nnunet_commands_includes_plan_train_and_best_config() -> None:
    commands = build_nnunet_commands(
        {
            "dataset_id": 500,
            "configuration": "2d",
            "trainer_name": "nnUNetTrainer",
            "plans_name": "nnUNetPlans",
            "folds": [0, 1],
            "device": "cpu",
            "verify_dataset_integrity": True,
            "run_find_best_configuration": True,
            "disable_ensembling": True,
        }
    )

    assert commands[0][:3] == ["nnUNetv2_plan_and_preprocess", "-d", "500"]
    assert commands[1][:4] == ["nnUNetv2_train", "500", "2d", "0"]
    assert commands[2][:4] == ["nnUNetv2_train", "500", "2d", "1"]
    assert commands[3][-1] == "--disable_ensembling"


def test_resolve_model_dir_prefers_training_summary(tmp_path: Path) -> None:
    train_work_dir = tmp_path / "train"
    train_work_dir.mkdir()
    model_dir = train_work_dir / "model"
    model_dir.mkdir()
    (train_work_dir / "run_summary.json").write_text(
        json.dumps({"model_dir": str(model_dir)}),
        encoding="utf-8",
    )

    resolved = resolve_model_dir(
        {"train_work_dir": str(train_work_dir)},
        project_root=tmp_path,
        repo_dir=tmp_path / "repo",
    )

    assert resolved == model_dir.resolve()


def test_build_progress_stage_names_reflects_nnunet_commands() -> None:
    commands = build_nnunet_commands(
        {
            "dataset_id": 500,
            "configuration": "2d",
            "folds": [0, 2],
            "run_find_best_configuration": True,
            "disable_ensembling": True,
        }
    )

    assert build_progress_stage_names(commands) == [
        "validate_environment",
        "plan_and_preprocess",
        "train_fold_0",
        "train_fold_2",
        "find_best_configuration",
        "write_summary",
    ]


def test_train_run_writes_progress_summary(tmp_path: Path, monkeypatch) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    work_dir = tmp_path / "train"

    monkeypatch.setattr(train_module.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run_command(command, env=None):
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(train_module, "run_command", fake_run_command)

    cfg = {
        "dataset_id": 500,
        "dataset_name": "Dataset500_Signals",
        "dataset_output_dir": str(dataset_output_dir),
        "work_dir": str(work_dir),
        "folds": [0],
        "run_find_best_configuration": True,
        "disable_ensembling": True,
    }

    train_module.run(cfg, preset_path=tmp_path / "preset.toml")

    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    summary = json.loads((work_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert progress["status"] == "completed"
    assert [stage["name"] for stage in progress["stages"]] == [
        "validate_environment",
        "plan_and_preprocess",
        "train_fold_0",
        "find_best_configuration",
        "write_summary",
    ]
    assert len(summary["commands"]) == 3


def test_train_run_reports_actionable_missing_nnunet_clis(tmp_path: Path, monkeypatch) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    work_dir = tmp_path / "train"
    nnunet_dir = tmp_path / "external" / "ECG-Digitiser" / "nnUNet"
    nnunet_dir.mkdir(parents=True)

    monkeypatch.setattr(train_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(train_module, "default_python", lambda: "python")

    cfg = {
        "dataset_id": 500,
        "dataset_name": "Dataset500_Signals",
        "dataset_output_dir": str(dataset_output_dir),
        "work_dir": str(work_dir),
        "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
        "folds": [0],
        "run_find_best_configuration": True,
        "disable_ensembling": True,
    }

    with pytest.raises(RuntimeError, match="INSTALL_NNUNET_LOCAL=1") as excinfo:
        train_module.run(cfg, preset_path=tmp_path / "preset.toml")

    message = str(excinfo.value)
    assert "scripts/check_ecg_digitiser_train_env.sh" in message
    assert str(nnunet_dir) in message
