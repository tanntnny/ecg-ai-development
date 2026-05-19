from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.ecg_digitiser_support import default_python, normalize_path
from src.pipeline.prepare_ecg_digitiser_data import (
    build_missing_generator_dir_message,
    ensure_generator_prerequisites,
    generator_args_require_scispacy,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the ECG-Digitiser prepare-stage runtime before submitting the job."
    )
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_prepare_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    return merge_stage_config(preset, "prepare_ecg_digitiser_data")


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    repo_dir = normalize_path(cfg.get("repo_dir", "external/ECG-Digitiser"), project_root)
    if repo_dir is None:
        raise RuntimeError("repo_dir is required.")
    generator_dir = repo_dir / "ecg-image-generator"
    if not generator_dir.is_dir():
        raise FileNotFoundError(build_missing_generator_dir_message(repo_dir, generator_dir))

    generator_python = str(cfg.get("generator_python", default_python()))
    generator_cfg = cfg.get("generator", {})
    generator_args = [str(arg) for arg in generator_cfg.get("args", [])]
    requires_scispacy = generator_args_require_scispacy(generator_args)

    table = Table(title="ECG Digitiser Prepare Preflight")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in [
        ("Preset", preset_path),
        ("Repo Dir", repo_dir),
        ("Generator Dir", generator_dir),
        ("Generator Python", generator_python),
        ("SciSpaCy Required", requires_scispacy),
    ]:
        table.add_row(field, str(value))
    console.print(table)

    ensure_generator_prerequisites(generator_python, generator_args)
    console.print("[green]Prepare environment is ready.[/green]")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_prepare_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
