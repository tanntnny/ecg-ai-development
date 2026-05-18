from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


class KaggleSubmissionError(RuntimeError):
    """Raised when the Kaggle notebook submission bundle is malformed."""


def _resolve_path(raw_value: str | Path, *, base_dir: Path) -> Path:
    path = Path(raw_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def load_submission_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Kaggle submission config not found: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise KaggleSubmissionError(f"Kaggle submission config must decode to an object: {config_path}")
    return payload, config_path


def resolve_kernel_owner(kernel_cfg: dict[str, Any]) -> str:
    owner = str(kernel_cfg.get("owner", "")).strip()
    if owner:
        return owner
    for env_name in ("KAGGLE_KERNEL_OWNER", "KAGGLE_USERNAME"):
        env_value = str(os.environ.get(env_name, "")).strip()
        if env_value:
            return env_value
    raise KaggleSubmissionError(
        "Kaggle kernel owner is missing. Set kernel.owner in the JSON config or export "
        "KAGGLE_KERNEL_OWNER/KAGGLE_USERNAME before bundling."
    )


def build_kernel_metadata(config: dict[str, Any], *, notebook_filename: str) -> dict[str, Any]:
    kernel_cfg = config.get("kernel")
    if not isinstance(kernel_cfg, dict):
        raise KaggleSubmissionError("Config is missing a 'kernel' object.")

    owner = resolve_kernel_owner(kernel_cfg)
    slug = str(kernel_cfg.get("slug", "")).strip()
    title = str(kernel_cfg.get("title", "")).strip()
    if not slug or not title:
        raise KaggleSubmissionError("Kernel config requires non-empty 'slug' and 'title'.")

    return {
        "id": f"{owner}/{slug}",
        "title": title,
        "code_file": notebook_filename,
        "language": str(kernel_cfg.get("language", "python")),
        "kernel_type": str(kernel_cfg.get("kernel_type", "notebook")),
        "is_private": bool(kernel_cfg.get("is_private", True)),
        "enable_gpu": bool(kernel_cfg.get("enable_gpu", True)),
        "enable_internet": bool(kernel_cfg.get("enable_internet", True)),
        "dataset_sources": list(kernel_cfg.get("dataset_sources", [])),
        "competition_sources": list(kernel_cfg.get("competition_sources", [])),
    }


def bundle_notebook_submission(
    config_path: str | Path,
    *,
    bundle_dir: str | Path | None = None,
) -> Path:
    config, resolved_config_path = load_submission_config(config_path)
    repo_root = resolved_config_path.parents[2]

    notebook_path = _resolve_path(str(config.get("notebook_path", "")), base_dir=repo_root)
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook path not found: {notebook_path}")

    bundle_root = (
        _resolve_path(bundle_dir, base_dir=repo_root)
        if bundle_dir is not None
        else _resolve_path(str(config.get("bundle_dir", "")), base_dir=repo_root)
    )
    if str(bundle_root).strip() == str(repo_root):
        raise KaggleSubmissionError("Bundle directory cannot be the repository root.")

    bundle_root.mkdir(parents=True, exist_ok=True)
    notebook_target = bundle_root / notebook_path.name
    config_target = bundle_root / resolved_config_path.name
    shutil.copy2(notebook_path, notebook_target)
    shutil.copy2(resolved_config_path, config_target)

    metadata = build_kernel_metadata(config, notebook_filename=notebook_target.name)
    (bundle_root / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    runtime_cfg = config.get("runtime", {})
    if isinstance(runtime_cfg, dict):
        summary = {
            "config_path": str(resolved_config_path),
            "notebook_path": str(notebook_path),
            "bundle_dir": str(bundle_root),
            "prepare_preset_path": runtime_cfg.get("prepare_preset_path"),
            "train_preset_path": runtime_cfg.get("train_preset_path"),
        }
        (bundle_root / "bundle-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return bundle_root


def push_bundle(bundle_dir: str | Path) -> subprocess.CompletedProcess[str]:
    kaggle_cli = shutil.which("kaggle")
    if kaggle_cli is None:
        raise KaggleSubmissionError(
            "Kaggle CLI is not installed or not on PATH. Install it first, for example with `pip install kaggle`."
        )
    resolved_bundle_dir = Path(bundle_dir).expanduser().resolve()
    env = os.environ.copy()
    config_dir = str(env.get("KAGGLE_CONFIG_DIR", "")).strip()
    if not config_dir:
        local_config_dir = resolved_bundle_dir / ".kaggle"
        local_config_dir.mkdir(parents=True, exist_ok=True)
        env["KAGGLE_CONFIG_DIR"] = str(local_config_dir)
    return subprocess.run(
        [kaggle_cli, "kernels", "push", "-p", str(resolved_bundle_dir)],
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )
