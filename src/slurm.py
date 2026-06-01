from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from utils.configs import PresetConfig

VALID_SUBMIT_STAGES = {"download", "prepare", "train", "eval", "inference"}
_SLURM_ENV_ALLOWLIST = {"SLURM_CONF"}


class SlurmError(RuntimeError):
    pass


@dataclass
class SlurmOverrides:
    account: str | None = None
    partition: str | None = None
    qos: str | None = None
    time: str | None = None
    nodes: int | None = None
    ntasks_per_node: int | None = None
    gpus_per_node: int | None = None
    cpus_per_task: int | None = None
    mem: str | None = None
    constraint: str | None = None
    job_name: str | None = None
    dependency: str | None = None


@dataclass
class SlurmSubmitResult:
    command: list[str]
    dry_run: bool
    job_id: str | None = None
    stdout: str = ""
    stderr: str = ""


def build_sbatch_command(
    cfg: PresetConfig,
    stage: str,
    preset_path: str | Path,
    overrides: SlurmOverrides | None = None,
) -> list[str]:
    if stage not in VALID_SUBMIT_STAGES:
        raise SlurmError(
            f"Unsupported submit stage: {stage}. Expected one of: {', '.join(sorted(VALID_SUBMIT_STAGES))}"
        )
    if not cfg.slurm.enabled:
        raise SlurmError(f"Slurm is disabled for preset `{cfg.id}`.")

    overrides = overrides or SlurmOverrides()
    project_root = Path(cfg.runtime.project_root)
    runner = project_root / "scripts/slurm/run.sh"
    if not runner.exists():
        raise SlurmError(f"Reusable Slurm runner not found: {runner}")
    stage_settings = _stage_settings(cfg, stage)

    preset_for_runner = _path_for_runner(project_root, preset_path)
    job_name = overrides.job_name or f"{cfg.id}-{stage}"
    export_values = {
        "ML_STAGE": stage,
        "ML_PRESET": preset_for_runner,
        "ML_USE_SRUN": "1" if bool(stage_settings["use_srun"]) else "0",
    }

    cmd = ["sbatch", "--parsable"]
    _append_option(cmd, "job-name", job_name)
    _append_option(cmd, "account", _resolve_account(cfg, overrides, stage_settings))
    _append_option(cmd, "partition", stage_settings["partition"] if overrides.partition is None else overrides.partition)
    _append_option(cmd, "qos", stage_settings["qos"] if overrides.qos is None else overrides.qos)
    _append_option(cmd, "time", stage_settings["time"] if overrides.time is None else overrides.time)
    _append_option(cmd, "nodes", stage_settings["nodes"] if overrides.nodes is None else overrides.nodes)
    _append_option(
        cmd,
        "ntasks-per-node",
        stage_settings["ntasks_per_node"] if overrides.ntasks_per_node is None else overrides.ntasks_per_node,
    )
    _append_option(
        cmd,
        "gpus-per-node",
        stage_settings["gpus_per_node"] if overrides.gpus_per_node is None else overrides.gpus_per_node,
    )
    _append_option(
        cmd,
        "cpus-per-task",
        stage_settings["cpus_per_task"] if overrides.cpus_per_task is None else overrides.cpus_per_task,
    )
    _append_option(cmd, "mem", stage_settings["mem"] if overrides.mem is None else overrides.mem)
    _append_option(
        cmd,
        "constraint",
        stage_settings["constraint"] if overrides.constraint is None else overrides.constraint,
    )
    _append_option(cmd, "dependency", overrides.dependency)
    _append_option(cmd, "output", stage_settings["output"])
    _append_option(cmd, "error", stage_settings["error"])
    cmd.append("--export=ALL," + ",".join(f"{key}={value}" for key, value in export_values.items()))
    cmd.append(str(runner))
    return cmd


def submit_sbatch(
    cfg: PresetConfig,
    stage: str,
    preset_path: str | Path,
    overrides: SlurmOverrides | None = None,
    dry_run: bool = False,
) -> SlurmSubmitResult:
    cmd = build_sbatch_command(cfg, stage, preset_path, overrides)
    if dry_run:
        return SlurmSubmitResult(command=cmd, dry_run=True)

    submit_env = _build_submit_env()

    try:
        completed = subprocess.run(
            cmd,
            cwd=cfg.runtime.project_root,
            check=False,
            capture_output=True,
            text=True,
            env=submit_env,
        )
    except FileNotFoundError as exc:
        raise SlurmError("`sbatch` was not found on PATH. Use `--dry-run` on non-Slurm machines.") from exc

    if completed.returncode != 0:
        raise SlurmError(completed.stderr.strip() or completed.stdout.strip() or "sbatch failed.")

    stdout = completed.stdout.strip()
    job_id = stdout.split(";", 1)[0] if stdout else None
    return SlurmSubmitResult(
        command=cmd,
        dry_run=False,
        job_id=job_id,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def format_sbatch_command(command: list[str]) -> str:
    return shlex.join(command)


def _resolve_account(cfg: PresetConfig, overrides: SlurmOverrides, stage_settings: dict[str, object]) -> str | None:
    return _first(
        overrides.account,
        stage_settings["account"],
        _read_dotenv(Path(cfg.runtime.project_root) / ".env").get("SLURM_ACCOUNT"),
        os.environ.get("SLURM_ACCOUNT"),
    )


def _stage_settings(cfg: PresetConfig, stage: str) -> dict[str, object]:
    settings = {
        "account": cfg.slurm.account,
        "partition": cfg.slurm.partition,
        "qos": cfg.slurm.qos,
        "time": cfg.slurm.time,
        "nodes": cfg.slurm.nodes,
        "ntasks_per_node": cfg.slurm.ntasks_per_node,
        "gpus_per_node": cfg.slurm.gpus_per_node,
        "cpus_per_task": cfg.slurm.cpus_per_task,
        "mem": cfg.slurm.mem,
        "constraint": cfg.slurm.constraint,
        "output": cfg.slurm.output,
        "error": cfg.slurm.error,
        "use_srun": cfg.slurm.use_srun,
    }
    stage_overrides = cfg.slurm.stages.get(stage, {})
    if not isinstance(stage_overrides, dict):
        raise SlurmError(f"slurm.stages.{stage} must be a mapping when provided.")
    for key, value in stage_overrides.items():
        if key in settings:
            settings[key] = value
    return settings


def _read_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            values[key] = value
    return values


def _path_for_runner(project_root: Path, preset_path: str | Path) -> str:
    path = Path(preset_path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def _append_option(cmd: list[str], name: str, value: object | None) -> None:
    if value is None or value == "":
        return
    cmd.append(f"--{name}={value}")


def _build_submit_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("SLURM_") or key in _SLURM_ENV_ALLOWLIST
    }


def _first(*values):
    for value in values:
        if value is not None and value != "":
            return value
    return None
