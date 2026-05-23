from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from utils.configs import PresetConfig

PACKAGE_NAMES = [
    "hydra-zen",
    "lightning",
    "numpy",
    "PyYAML",
    "rich",
    "torch",
    "torchmetrics",
    "torchvision",
    "typer",
]


def write_run_info(cfg: PresetConfig, argv: list[str] | None = None) -> Path:
    output_dir = Path(cfg.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "run_info.yaml"
    payload = {
        "id": cfg.id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": argv or sys.argv,
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "packages": _package_versions(),
        "git": _git_info(Path(cfg.runtime.project_root)),
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_info(project_root: Path) -> dict[str, Any]:
    commit = _git(project_root, "rev-parse", "HEAD")
    if commit is None:
        return {"available": False, "commit": None, "branch": None, "dirty": None}
    status = _git(project_root, "status", "--porcelain")
    return {
        "available": True,
        "commit": commit,
        "branch": _git(project_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
    }


def _git(project_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()
