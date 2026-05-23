from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.inferences.ecg_digitiser_batch import (
    compute_batch_preflight_table,
    load_digitize_helper_module,
    resolve_inference_config,
)
from src.pipeline.ecg_digitiser_support import normalize_path
from src.evals.ecg_digitiser import assert_preflight_ready, resolve_model_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate the ECG digitiser inference runtime before submitting the job.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    repo_dir = normalize_path(cfg.get("repo_dir"), project_root)
    input_image_dir = normalize_path(cfg.get("input_image_dir"), project_root)
    work_dir = normalize_path(cfg.get("work_dir"), project_root)
    if repo_dir is None or input_image_dir is None or work_dir is None:
        raise RuntimeError("repo_dir, input_image_dir, and work_dir are required.")
    if not input_image_dir.is_dir():
        raise FileNotFoundError(f"Input image dir not found: {input_image_dir}")

    model_dir = resolve_model_dir(cfg, project_root, repo_dir)
    model_results_dir = model_dir / "nnUNet_results"
    digitize_entrypoint = repo_dir / "src" / "run" / "digitize.py"
    dataset_name = str(cfg.get("dataset_name", "")).strip() or "Dataset500_Signals"
    load_digitize_helper_module(repo_dir)

    preflight_df = compute_batch_preflight_table(
        input_image_dir=input_image_dir,
        repo_dir=repo_dir,
        model_dir=model_dir,
        model_results_dir=model_results_dir,
        digitize_entrypoint=digitize_entrypoint,
        dataset_name=dataset_name,
    )
    console.print("[bold]ECG Digitiser Inference Preflight[/bold]")
    console.print(preflight_df.to_string(index=False))
    assert_preflight_ready(preflight_df)
    console.print("[green]Inference environment is ready.[/green]")


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_inference_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
