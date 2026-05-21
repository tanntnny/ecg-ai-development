from __future__ import annotations

import argparse
from pathlib import Path
from shutil import which
from typing import Any

import rootutils
from rich.console import Console

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.ecg_digitiser_support import normalize_path
from src.run_extract_ecg_v2_notebook import resolve_runtime_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate the extracted-ecg-v2 notebook runtime before cluster submission.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    _ = preset_path
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    notebook_path = normalize_path(cfg.get("notebook_path"), project_root) or (project_root / "notebooks" / "07-experiment-extract-ecg-ai-v2.ipynb")
    notebook_preset_path = normalize_path(cfg.get("preset_path"), project_root) or (project_root / "conf" / "presets" / "ecg-extracted-alpha-v1.toml")
    source_image_dir = normalize_path(cfg.get("source_image_dir"), project_root)
    source_points_dir = normalize_path(cfg.get("source_points_dir"), project_root)
    target_raw_dir = normalize_path(cfg.get("target_raw_dir"), project_root)
    target_binary_dir = normalize_path(cfg.get("target_binary_dir"), project_root)

    if source_image_dir is None or source_points_dir is None or target_raw_dir is None or target_binary_dir is None:
        raise RuntimeError("source_image_dir, source_points_dir, target_raw_dir, and target_binary_dir are required.")
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")
    if not notebook_preset_path.is_file():
        raise FileNotFoundError(f"Notebook preset not found: {notebook_preset_path}")
    if not source_image_dir.is_dir():
        raise FileNotFoundError(f"Source image dir not found: {source_image_dir}")
    if not source_points_dir.is_dir():
        raise FileNotFoundError(f"Source points dir not found: {source_points_dir}")
    if which("jupyter") is None:
        raise RuntimeError("jupyter executable not found on PATH.")

    console.print("[bold]Extract ECG V2 Notebook Preflight[/bold]")
    console.print(f"Notebook: {notebook_path}")
    console.print(f"Notebook preset: {notebook_preset_path}")
    console.print(f"Source image dir: {source_image_dir}")
    console.print(f"Source points dir: {source_points_dir}")
    console.print(f"Target raw dir: {target_raw_dir}")
    console.print(f"Target binary dir: {target_binary_dir}")
    console.print("[green]Notebook extraction environment is ready.[/green]")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_runtime_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
