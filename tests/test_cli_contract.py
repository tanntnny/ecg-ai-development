from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "src/main.py", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_help_exposes_template_stage_commands() -> None:
    result = run_cli("--help")

    assert result.returncode == 0
    for command in ("download", "prepare", "train", "eval", "inference", "submit", "log"):
        assert command in result.stdout


def test_pipeline_and_run_commands_are_not_available() -> None:
    for command in ("pipeline", "run"):
        result = run_cli(command)
        assert result.returncode != 0
        assert "No such command" in result.stderr or "No such command" in result.stdout


def test_submit_dry_run_uses_reusable_slurm_runner() -> None:
    result = run_cli(
        "submit",
        "train",
        "--preset",
        "conf/presets/ecg-digitiser-train-smoke.yaml",
        "--dry-run",
    )

    assert result.returncode == 0
    assert "sbatch" in result.stdout
    assert "scripts/slurm/run.sh" in result.stdout
    assert "ML_STAGE=train" in result.stdout
    assert "ML_PRESET=conf/presets/ecg-digitiser-train-smoke.yaml" in result.stdout
    assert "ML_USE_SRUN=0" in result.stdout


def test_submit_dry_run_supports_dependency_option() -> None:
    result = run_cli(
        "submit",
        "train",
        "--preset",
        "conf/presets/ecg-digitiser-train-smoke.yaml",
        "--dependency",
        "afterok:12345",
        "--dry-run",
    )

    assert result.returncode == 0
    assert "--dependency=afterok:12345" in result.stdout


def test_submit_rejects_unsupported_stage() -> None:
    result = run_cli(
        "submit",
        "run",
        "--preset",
        "conf/presets/ecg-digitiser-train-smoke.yaml",
        "--dry-run",
    )

    assert result.returncode != 0
    assert "Unsupported submit stage" in result.stdout
