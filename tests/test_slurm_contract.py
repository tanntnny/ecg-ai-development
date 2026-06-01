from __future__ import annotations

import os
import subprocess
from pathlib import Path

import slurm
from slurm import SlurmOverrides, build_sbatch_command, submit_sbatch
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


def test_sbatch_command_supports_dependency_override() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-smoke.yaml")

    command = build_sbatch_command(
        cfg,
        "train",
        "conf/presets/ecg-digitiser-train-smoke.yaml",
        overrides=SlurmOverrides(dependency="afterok:12345"),
    )

    assert "--dependency=afterok:12345" in command


def test_sbatch_command_applies_stage_specific_slurm_overrides() -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-smoke.yaml")
    cfg.slurm.partition = "gpu"
    cfg.slurm.gpus_per_node = 1
    cfg.slurm.cpus_per_task = 8
    cfg.slurm.mem = "32G"
    cfg.slurm.stages = {
        "prepare": {
            "partition": "compute",
            "gpus_per_node": None,
            "cpus_per_task": 64,
            "mem": "64G",
        }
    }

    command = build_sbatch_command(cfg, "prepare", "conf/presets/ecg-digitiser-train-smoke.yaml")

    assert "--partition=compute" in command
    assert "--cpus-per-task=64" in command
    assert "--mem=64G" in command
    assert "--gpus-per-node=1" not in command


def test_submit_sbatch_sanitizes_inherited_slurm_env(monkeypatch, tmp_path: Path) -> None:
    cfg = load_config(ROOT / "conf/presets/ecg-digitiser-train-smoke.yaml")
    cfg.runtime.project_root = str(tmp_path)
    (tmp_path / "scripts/slurm").mkdir(parents=True)
    (tmp_path / "scripts/slurm/run.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

    monkeypatch.setenv("KEEP_ME", "1")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "18")
    monkeypatch.setenv("SLURM_TRES_PER_TASK", "cpu=16")
    monkeypatch.setenv("SLURM_CONF", "/etc/slurm/slurm.conf")

    captured: dict[str, object] = {}

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["command"] = command
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(command, 0, stdout="12345\n", stderr="")

    monkeypatch.setattr(slurm.subprocess, "run", fake_run)

    result = submit_sbatch(cfg, "train", "conf/presets/ecg-digitiser-train-smoke.yaml")

    assert result.job_id == "12345"
    submit_env = captured["env"]
    assert isinstance(submit_env, dict)
    assert submit_env["KEEP_ME"] == "1"
    assert submit_env["SLURM_CONF"] == "/etc/slurm/slurm.conf"
    assert "SLURM_CPUS_PER_TASK" not in submit_env
    assert "SLURM_TRES_PER_TASK" not in submit_env


def test_slurm_runner_skips_srun_when_disabled(tmp_path: Path) -> None:
    submit_dir = tmp_path / "submit"
    (submit_dir / "src").mkdir(parents=True)
    (submit_dir / "src/main.py").write_text("# placeholder\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python_marker = tmp_path / "python-call.txt"
    srun_marker = tmp_path / "srun-call.txt"

    (bin_dir / "python").write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" > {python_marker}\n",
        encoding="utf-8",
    )
    (bin_dir / "srun").write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" > {srun_marker}\n",
        encoding="utf-8",
    )
    os.chmod(bin_dir / "python", 0o755)
    os.chmod(bin_dir / "srun", 0o755)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "SLURM_SUBMIT_DIR": str(submit_dir),
            "SLURM_JOB_ID": "999",
            "ML_STAGE": "prepare",
            "ML_PRESET": "conf/presets/ecg-digitiser-train-smoke.yaml",
            "ML_USE_SRUN": "0",
        }
    )

    completed = subprocess.run(
        ["bash", str(ROOT / "scripts/slurm/run.sh")],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0
    assert python_marker.read_text(encoding="utf-8").strip() == (
        "src/main.py prepare --preset conf/presets/ecg-digitiser-train-smoke.yaml"
    )
    assert not srun_marker.exists()
