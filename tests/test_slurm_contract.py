from __future__ import annotations

from pathlib import Path

from slurm import SlurmOverrides, build_sbatch_command
from utils.configs import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_sbatch_command_uses_preset_values() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-smoke.yaml")

    command = build_sbatch_command(cfg, "train", "conf/presets/ecg-digitiser-train-smoke.yaml")

    assert "--partition=gpu" in command
    assert "--time=08:00:00" in command
    assert "--gpus-per-node=1" in command
    assert "--cpus-per-task=8" in command
    assert "--mem=32G" in command


def test_sbatch_command_reads_account_from_dotenv(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-smoke.yaml")
    cfg.runtime.project_root = str(tmp_path)
    cfg.slurm.account = None
    (tmp_path / "scripts/slurm").mkdir(parents=True)
    (tmp_path / "scripts/slurm/run.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SLURM_ACCOUNT=dotenv-account\n", encoding="utf-8")

    command = build_sbatch_command(cfg, "train", "conf/presets/ecg-digitiser-train-smoke.yaml")

    assert "--account=dotenv-account" in command


def test_sbatch_command_cli_account_override_wins(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-smoke.yaml")
    cfg.runtime.project_root = str(tmp_path)
    cfg.slurm.account = "preset-account"
    (tmp_path / "scripts/slurm").mkdir(parents=True)
    (tmp_path / "scripts/slurm/run.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SLURM_ACCOUNT=dotenv-account\n", encoding="utf-8")

    command = build_sbatch_command(
        cfg,
        "train",
        "conf/presets/ecg-digitiser-train-smoke.yaml",
        overrides=SlurmOverrides(account="cli-account"),
    )

    assert "--account=cli-account" in command
    assert "--account=preset-account" not in command
    assert "--account=dotenv-account" not in command
