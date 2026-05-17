from __future__ import annotations

import json
from pathlib import Path

from src.evals.ecg_digitiser import resolve_model_dir
from src.train_digitiser import build_nnunet_commands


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
