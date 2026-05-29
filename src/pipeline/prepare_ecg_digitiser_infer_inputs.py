from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import rootutils
from rich.console import Console
from rich.table import Table

from src.inferences.ecg_digitiser_batch import (
    collect_input_inventory,
    load_digitize_helper_module,
    stage_selected_inputs,
)
from src.pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, write_json


WORKFLOW_NAME = "prepare_ecg_digitiser_infer_inputs"


def _print_table(console: Console, title: str, rows: list[tuple[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def _write_prepare_artifacts(
    *,
    work_dir: Path,
    selected_inputs_df: pd.DataFrame,
    staging_manifest_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    selected_inputs_df.to_csv(work_dir / "prepare_selected_inputs.csv", index=False)
    staging_manifest_df.to_csv(work_dir / "prepare_staging_manifest.csv", index=False)
    write_json(work_dir / "prepare_run_summary.json", summary)


def run(cfg: Any) -> None:
    console = Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))
    pipeline_cfg = cfg.pipeline

    input_image_dir = normalize_path(getattr(pipeline_cfg, "input_image_dir", None), project_root)
    run_input_dir = normalize_path(getattr(pipeline_cfg, "run_input_dir", None), project_root)
    work_dir = normalize_path(getattr(pipeline_cfg, "work_dir", None), project_root)
    if input_image_dir is None or run_input_dir is None or work_dir is None:
        raise RuntimeError("input_image_dir, run_input_dir, and work_dir are required.")

    allow_failures = bool(getattr(pipeline_cfg, "allow_failures", True))
    prepare_num_workers = max(1, int(getattr(pipeline_cfg, "prepare_num_workers", 1)))
    helper_module = load_digitize_helper_module(None)
    helper_module_path = Path(str(getattr(helper_module, "__file__", project_root / "src/ecg_digitiser_helper.py"))).resolve()

    selected_inputs_df = collect_input_inventory(input_image_dir)
    if selected_inputs_df.empty:
        raise RuntimeError("No input images selected. Check prepare.params.input_image_dir.")

    _print_table(
        console,
        "ECG Digitiser Inference Input Preparation",
        [
            ("Input Image Dir", input_image_dir),
            ("Prepared Image Dir", run_input_dir),
            ("Work Dir", work_dir),
            ("Selected Images", len(selected_inputs_df)),
            ("Prepare Workers", prepare_num_workers),
            ("Helper Module", helper_module_path),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow=WORKFLOW_NAME,
        stage_names=[
            "collect_input_inventory",
            "stage_selected_inputs",
            "write_summary",
        ],
        console=console,
        summary_filename="prepare_run_summary.json",
        metadata={
            "input_image_dir": input_image_dir,
            "run_input_dir": run_input_dir,
            "prepare_num_workers": prepare_num_workers,
            "helper_module_path": helper_module_path,
        },
    )

    tracker.start_stage("collect_input_inventory", detail={"input_image_dir": input_image_dir})
    tracker.complete_stage("collect_input_inventory", result={"selected_images": int(len(selected_inputs_df))})

    staging_manifest_df = tracker.run_stage(
        "stage_selected_inputs",
        lambda: stage_selected_inputs(
            selected_inputs_df,
            run_input_dir=run_input_dir,
            allow_failures=allow_failures,
            helper_module=helper_module,
            max_workers=prepare_num_workers,
            progress_callback=lambda completed, total, record: tracker.update_stage(
                "stage_selected_inputs",
                detail={
                    "progress": {
                        "prepared_images": completed,
                        "total_images": total,
                    }
                },
                result={"latest_record": record},
                message=(
                    f"Prepared {completed}/{total} images"
                    if total <= 20 or completed == total or completed % 25 == 0
                    else None
                ),
            ),
        ),
        detail={"run_input_dir": run_input_dir, "prepare_num_workers": prepare_num_workers},
    )

    prepared_df = staging_manifest_df[staging_manifest_df["status"] == "staged"].copy().reset_index(drop=True)
    summary = {
        "workflow": WORKFLOW_NAME,
        "input_image_dir": str(input_image_dir),
        "prepared_image_dir": str(run_input_dir),
        "work_dir": str(work_dir),
        "selected_images": int(len(selected_inputs_df)),
        "prepared_images": int(len(prepared_df)),
        "prepare_num_workers": prepare_num_workers,
    }

    tracker.run_stage(
        "write_summary",
        lambda: _write_prepare_artifacts(
            work_dir=work_dir,
            selected_inputs_df=selected_inputs_df,
            staging_manifest_df=staging_manifest_df,
            summary=summary,
        ),
        detail={"work_dir": work_dir},
    )

    tracker.complete_run(summary=summary)
    console.print(f"[green]Prepared ECG digitiser inference inputs.[/green] Summary: {work_dir / 'prepare_run_summary.json'}")
