from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from src.evals.ecg_digitiser import resolve_model_dir
import src.train_digitiser as train_module
from src.train_digitiser import (
    build_nnunet_commands,
    build_progress_stage_names,
    install_splits_file,
    resolve_installed_nnunet_trainer,
    resolve_train_config,
)


NNUNET_ROOT = Path(__file__).resolve().parents[1] / "external" / "ECG-Digitiser" / "nnUNet"
if str(NNUNET_ROOT) not in sys.path:
    sys.path.insert(0, str(NNUNET_ROOT))

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainerSmokeDebug import (
    nnUNetTrainerSmokeDebug,
)
from nnunetv2.run.load_pretrained_weights import load_pretrained_weights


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


def test_build_nnunet_commands_supports_pretrained_weights_and_rejects_conflicting_resume() -> None:
    commands = build_nnunet_commands(
        {
            "dataset_id": 501,
            "configuration": "2d",
            "folds": [0],
            "pretrained_weights": "/tmp/checkpoint_best.pth",
            "run_find_best_configuration": False,
        }
    )

    assert commands[1][-2:] == ["-pretrained_weights", "/tmp/checkpoint_best.pth"]

    with pytest.raises(ValueError, match="continue_training and pretrained_weights"):
        build_nnunet_commands(
            {
                "dataset_id": 501,
                "configuration": "2d",
                "folds": [0],
                "continue_training": True,
                "pretrained_weights": "/tmp/checkpoint_best.pth",
                "run_find_best_configuration": False,
            }
        )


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

    def fake_run_command(command, env=None, **kwargs):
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


def test_install_splits_file_copies_custom_fold_definition(tmp_path: Path) -> None:
    source_path = tmp_path / "splits.json"
    source_path.write_text('[{"train":["a"],"val":["b"]}]\n', encoding="utf-8")

    installed = install_splits_file(
        splits_file=source_path,
        nnunet_preprocessed_dir=tmp_path / "preprocessed",
        dataset_name="Dataset501_ExtractedECGV2",
    )

    assert installed.read_text(encoding="utf-8") == source_path.read_text(encoding="utf-8")


def test_train_run_installs_splits_file_after_plan(tmp_path: Path, monkeypatch) -> None:
    dataset_output_dir = tmp_path / "Dataset501_ExtractedECGV2"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    work_dir = tmp_path / "train"
    splits_file = tmp_path / "splits_final.json"
    splits_file.write_text('[{"train":["case_a"],"val":["case_b"]}]\n', encoding="utf-8")

    monkeypatch.setattr(train_module.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run_command(command, env=None, **kwargs):
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(train_module, "run_command", fake_run_command)

    cfg = {
        "dataset_id": 501,
        "dataset_name": "Dataset501_ExtractedECGV2",
        "dataset_output_dir": str(dataset_output_dir),
        "work_dir": str(work_dir),
        "folds": [0],
        "run_find_best_configuration": False,
        "disable_ensembling": True,
        "splits_file": str(splits_file),
    }

    train_module.run(cfg, preset_path=tmp_path / "preset.toml")

    installed_path = work_dir / "nnUNet_preprocessed" / "Dataset501_ExtractedECGV2" / "splits_final.json"
    assert installed_path.is_file()
    assert installed_path.read_text(encoding="utf-8") == splits_file.read_text(encoding="utf-8")


def test_train_run_sets_torch_compat_env_for_pretrained_weights(tmp_path: Path, monkeypatch) -> None:
    dataset_output_dir = tmp_path / "Dataset501_ExtractedECGV2"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    work_dir = tmp_path / "train"
    pretrained_weights = tmp_path / "checkpoint_best.pth"
    pretrained_weights.write_text("checkpoint", encoding="utf-8")
    captured_envs: list[dict[str, str]] = []

    monkeypatch.setattr(train_module.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run_command(command, env=None, **kwargs):
        captured_envs.append(dict(env or {}))
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(train_module, "run_command", fake_run_command)

    cfg = {
        "dataset_id": 501,
        "dataset_name": "Dataset501_ExtractedECGV2",
        "dataset_output_dir": str(dataset_output_dir),
        "work_dir": str(work_dir),
        "folds": [0],
        "run_find_best_configuration": False,
        "disable_ensembling": True,
        "pretrained_weights": str(pretrained_weights),
    }

    train_module.run(cfg, preset_path=tmp_path / "preset.toml")

    assert captured_envs
    assert all(env.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") == "1" for env in captured_envs)


def test_load_pretrained_weights_skips_incompatible_shapes(tmp_path: Path) -> None:
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, kernel_size=3),
        torch.nn.Conv2d(2, 3, kernel_size=3),
    )
    original_second_weight = model[1].weight.detach().clone()
    original_second_bias = model[1].bias.detach().clone()

    checkpoint_path = tmp_path / "checkpoint_best.pth"
    pretrained_state = {
        "0.weight": torch.full_like(model[0].weight, 5.0),
        "0.bias": torch.full_like(model[0].bias, -2.0),
        "1.weight": torch.zeros((4, 2, 3, 3), dtype=model[1].weight.dtype),
        "1.bias": torch.zeros((4,), dtype=model[1].bias.dtype),
    }
    torch.save({"network_weights": pretrained_state}, checkpoint_path)

    load_pretrained_weights(model, str(checkpoint_path), verbose=True)

    assert torch.all(model[0].weight == 5.0)
    assert torch.all(model[0].bias == -2.0)
    assert torch.equal(model[1].weight, original_second_weight)
    assert torch.equal(model[1].bias, original_second_bias)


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


def test_resolve_installed_nnunet_trainer_finds_builtin_and_smoke_debug() -> None:
    assert resolve_installed_nnunet_trainer("nnUNetTrainer").__name__ == "nnUNetTrainer"
    assert resolve_installed_nnunet_trainer("nnUNetTrainerSmokeDebug").__name__ == "nnUNetTrainerSmokeDebug"


def test_train_run_reports_missing_nnunet_trainer_before_commands(tmp_path: Path, monkeypatch) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    work_dir = tmp_path / "train"
    nnunet_dir = tmp_path / "external" / "ECG-Digitiser" / "nnUNet"
    nnunet_dir.mkdir(parents=True)

    monkeypatch.setattr(train_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        train_module,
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

    called = False

    def fake_run_command(command, env=None, **kwargs):
        nonlocal called
        called = True
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(train_module, "run_command", fake_run_command)

    cfg = {
        "dataset_id": 500,
        "dataset_name": "Dataset500_Signals",
        "dataset_output_dir": str(dataset_output_dir),
        "work_dir": str(work_dir),
        "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
        "trainer_name": "nnUNetTrainerSmokeDebug",
        "folds": [0],
        "run_find_best_configuration": False,
    }

    with pytest.raises(RuntimeError, match="Missing nnUNet trainer: nnUNetTrainerSmokeDebug") as excinfo:
        train_module.run(cfg, preset_path=tmp_path / "preset.toml")

    assert str(nnunet_dir) in str(excinfo.value)
    assert called is False


def test_smoke_preset_uses_short_debug_trainer() -> None:
    cfg = resolve_train_config(Path("conf/presets/ecg-digitiser-train-smoke.toml"))

    assert cfg["trainer_name"] == "nnUNetTrainerSmokeDebug"
    assert cfg["nnunet_compile"] is False


def test_smoke_debug_trainer_uses_short_schedule(monkeypatch) -> None:
    def fake_init(self, plans, configuration, fold, dataset_json, unpack_dataset=True, device=torch.device("cuda")):
        self.num_epochs = 500
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50

    monkeypatch.setattr(nnUNetTrainer, "__init__", fake_init)

    trainer = nnUNetTrainerSmokeDebug({}, "2d", 0, {})

    assert trainer.num_epochs == 5
    assert trainer.num_iterations_per_epoch == 10
    assert trainer.num_val_iterations_per_epoch == 2


def test_train_run_streams_train_output_and_sets_heartbeat(tmp_path: Path, monkeypatch) -> None:
    dataset_output_dir = tmp_path / "Dataset500_Signals"
    dataset_output_dir.mkdir(parents=True)
    (dataset_output_dir / "dataset.json").write_text("{}", encoding="utf-8")
    work_dir = tmp_path / "train"

    monkeypatch.setattr(train_module.shutil, "which", lambda name: f"/usr/bin/{name}")

    invocations: list[dict[str, object]] = []

    def fake_run_command(command, env=None, **kwargs):
        invocations.append(
            {
                "command": list(command),
                "env": dict(env or {}),
                "kwargs": dict(kwargs),
            }
        )
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(train_module, "run_command", fake_run_command)

    cfg = {
        "dataset_id": 500,
        "dataset_name": "Dataset500_Signals",
        "dataset_output_dir": str(dataset_output_dir),
        "work_dir": str(work_dir),
        "folds": [0],
        "run_find_best_configuration": False,
        "disable_ensembling": True,
        "nnunet_compile": False,
    }

    train_module.run(cfg, preset_path=tmp_path / "preset.toml")

    assert len(invocations) == 2
    assert invocations[0]["command"][0] == "nnUNetv2_plan_and_preprocess"
    assert invocations[0]["kwargs"]["stream_output"] is False
    assert invocations[0]["kwargs"]["heartbeat"] is None
    assert invocations[0]["kwargs"]["heartbeat_interval_sec"] is None

    assert invocations[1]["command"][0] == "nnUNetv2_train"
    assert invocations[1]["kwargs"]["stream_output"] is True
    assert invocations[1]["kwargs"]["heartbeat_interval_sec"] == train_module.TRAIN_HEARTBEAT_INTERVAL_SEC
    assert callable(invocations[1]["kwargs"]["heartbeat"])
    assert invocations[1]["env"]["nnUNet_compile"] == "false"


def test_poly_lr_scheduler_is_compatible_with_current_torch() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.1)

    scheduler = PolyLRScheduler(optimizer, initial_lr=0.1, max_steps=10)

    scheduler.step(0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)

    scheduler.step(5)
    assert optimizer.param_groups[0]["lr"] < 0.1
