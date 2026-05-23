from __future__ import annotations

from pathlib import Path

from utils.configs import PresetConfig


def ensure_run_dirs(cfg: PresetConfig) -> None:
    output_dir = Path(cfg.runtime.output_dir)
    for path in (
        output_dir,
        output_dir / "checkpoints",
        output_dir / "metrics",
        output_dir / "predictions",
        output_dir / "logs",
        Path(cfg.runtime.project_root) / "logs",
    ):
        path.mkdir(parents=True, exist_ok=True)
