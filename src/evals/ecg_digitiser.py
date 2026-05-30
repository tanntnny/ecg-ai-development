from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, run_command, shell_join, read_json
from src.utils.logging import build_check_table, print_kv


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run ECG-Digitiser inference from a TOML preset without cloning or downloading."
    )
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_eval_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    return merge_stage_config(preset, "ecg_digitiser")


def natural_sort_key(value: str) -> list[Any]:
    import re

    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def sort_paths(paths: list[Path], sort_by: str = "name") -> list[Path]:
    mode = str(sort_by).strip().lower()
    if mode == "mtime":
        return sorted(paths, key=lambda p: (p.stat().st_mtime, natural_sort_key(p.name)))
    return sorted(paths, key=lambda p: natural_sort_key(p.name))


def check_module_import(module_name: str) -> dict[str, str | bool]:
    import subprocess

    completed = subprocess.run(
        [sys.executable, "-c", f"import {module_name}; print('OK')"],
        check=False,
        text=True,
        capture_output=True,
    )
    detail = (completed.stderr or completed.stdout or "").strip()
    if completed.returncode == 0:
        detail = "OK"
    return {
        "ok": completed.returncode == 0,
        "detail": detail[:500] if detail else "OK" if completed.returncode == 0 else "Unknown import error",
    }


def find_model_weight_files(model_results_dir: Path) -> list[Path]:
    if not model_results_dir.exists():
        return []
    return sorted(model_results_dir.rglob("*.pth"))


def resolve_model_dir(cfg: dict[str, Any], project_root: Path, repo_dir: Path) -> Path:
    explicit_model_dir = normalize_path(cfg.get("model_dir"), project_root)
    if explicit_model_dir is not None:
        return explicit_model_dir

    train_work_dir = normalize_path(cfg.get("train_work_dir"), project_root)
    if train_work_dir is not None:
        summary_path = train_work_dir / "run_summary.json"
        if summary_path.is_file():
            summary = read_json(summary_path)
            model_dir = normalize_path(summary.get("model_dir"), project_root)
            if model_dir is not None:
                return model_dir
        fallback_model_dir = train_work_dir / "model"
        if fallback_model_dir.exists():
            return fallback_model_dir.resolve()

    return (repo_dir / "models" / "M3").resolve()


def collect_input_inventory(
    image_dir: Path,
    run_input_dir: Path,
    image_prefixes: tuple[str, ...] | list[str] = (),
    sort_by: str = "name",
) -> pd.DataFrame:
    files = [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS]
    files = sort_paths(files, sort_by=sort_by)
    prefixes = tuple(str(prefix).strip() for prefix in image_prefixes if str(prefix).strip())
    rows: list[dict[str, Any]] = []
    for image_path in files:
        stem = image_path.stem
        if prefixes and not any(stem.startswith(prefix) for prefix in prefixes):
            continue
        rows.append(
            {
                "image_stem": stem,
                "image_name": image_path.name,
                "source_path": str(image_path.resolve()),
                "staged_input_path": str((run_input_dir / image_path.name).resolve()),
            }
        )
    return pd.DataFrame(rows)


def stage_selected_inputs(inventory_df: pd.DataFrame, run_input_dir: Path, overwrite: bool = True) -> pd.DataFrame:
    if overwrite and run_input_dir.exists():
        shutil.rmtree(run_input_dir)
    run_input_dir.mkdir(parents=True, exist_ok=True)

    staged_rows = []
    for row in inventory_df.to_dict("records"):
        source_path = Path(str(row["source_path"]))
        staged_path = Path(str(row["staged_input_path"]))
        staged_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, staged_path)
        staged_rows.append(row)
    return pd.DataFrame(staged_rows)


def compute_preflight_table(
    input_image_dir: Path,
    repo_dir: Path,
    model_dir: Path,
    model_results_dir: Path,
    digitize_entrypoint: Path,
) -> pd.DataFrame:
    weight_files = find_model_weight_files(model_results_dir)
    cv2_check = check_module_import("cv2")
    wfdb_check = check_module_import("wfdb")
    torch_check = check_module_import("torch")
    torchvision_check = check_module_import("torchvision")

    rows = [
        {"check": "input_image_dir_exists", "ok": input_image_dir.exists(), "value": str(input_image_dir), "detail": ""},
        {"check": "repo_dir_exists", "ok": repo_dir.exists(), "value": str(repo_dir), "detail": ""},
        {"check": "digitize_entrypoint_exists", "ok": digitize_entrypoint.exists(), "value": str(digitize_entrypoint), "detail": ""},
        {"check": "model_dir_exists", "ok": model_dir.exists(), "value": str(model_dir), "detail": ""},
        {"check": "model_results_dir_exists", "ok": model_results_dir.exists(), "value": str(model_results_dir), "detail": ""},
        {"check": "model_weight_files_found", "ok": len(weight_files) > 0, "value": len(weight_files), "detail": str(weight_files[0]) if weight_files else "No .pth files found under nnUNet_results"},
        {"check": "cv2_import_ok", "ok": cv2_check["ok"], "value": "cv2", "detail": cv2_check["detail"]},
        {"check": "wfdb_import_ok", "ok": wfdb_check["ok"], "value": "wfdb", "detail": wfdb_check["detail"]},
        {"check": "torch_import_ok", "ok": torch_check["ok"], "value": "torch", "detail": torch_check["detail"]},
        {"check": "torchvision_import_ok", "ok": torchvision_check["ok"], "value": "torchvision", "detail": torchvision_check["detail"]},
        {"check": "nnunet_cli_found", "ok": shutil.which("nnUNetv2_predict") is not None, "value": shutil.which("nnUNetv2_predict") or "missing", "detail": ""},
        {"check": "python_executable", "ok": True, "value": sys.executable, "detail": "Inference and dependency checks use this interpreter."},
    ]
    return pd.DataFrame(rows)


def assert_preflight_ready(preflight_df: pd.DataFrame) -> None:
    failing = preflight_df[~preflight_df["ok"]]
    if not failing.empty:
        raise RuntimeError(
            "Preflight failed. Missing prerequisites:\n"
            + failing[["check", "value", "detail"]].to_string(index=False)
        )


def build_inference_command(
    run_input_dir: Path,
    model_dir: Path,
    run_output_dir: Path,
    verbose: bool,
    show_image: bool,
    allow_failures: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "src.run.digitize",
        "-d",
        run_input_dir,
        "-m",
        model_dir,
        "-o",
        run_output_dir,
    ]
    if verbose:
        cmd.append("-v")
    if show_image:
        cmd.append("--show_image")
    if allow_failures:
        cmd.append("-f")
    return [str(part) for part in cmd]


def collect_output_inventory(output_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not output_dir.exists():
        return pd.DataFrame(columns=["relative_path", "suffix", "size_bytes", "absolute_path"])
    for path in sorted(
        [candidate for candidate in output_dir.rglob("*") if candidate.is_file()],
        key=lambda p: natural_sort_key(str(p.relative_to(output_dir))),
    ):
        rows.append(
            {
                "relative_path": str(path.relative_to(output_dir)),
                "suffix": path.suffix.lower(),
                "size_bytes": int(path.stat().st_size),
                "absolute_path": str(path.resolve()),
            }
        )
    return pd.DataFrame(rows)


def print_run_table(console: Console, title: str, rows: list[tuple[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def print_suffix_table(console: Console, output_inventory_df: pd.DataFrame) -> None:
    table = Table(title="Output Artifact Counts")
    table.add_column("Suffix")
    table.add_column("Count", justify="right")
    if output_inventory_df.empty:
        table.add_row("(none)", "0")
        console.print(table)
        return
    counts = output_inventory_df.groupby("suffix").size().sort_values(ascending=False)
    for suffix, count in counts.items():
        table.add_row(suffix or "(no suffix)", str(int(count)))
    console.print(table)


def save_run_artifacts(
    work_dir: Path,
    input_inventory_df: pd.DataFrame,
    preflight_df: pd.DataFrame,
    output_inventory_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    input_inventory_df.to_csv(work_dir / "selected_inputs.csv", index=False)
    preflight_df.to_csv(work_dir / "preflight.csv", index=False)
    output_inventory_df.to_csv(work_dir / "output_inventory.csv", index=False)
    (work_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))

    repo_dir = normalize_path(cfg.get("repo_dir"), project_root)
    input_image_dir = normalize_path(cfg.get("input_image_dir"), project_root)
    work_dir = normalize_path(cfg.get("work_dir"), project_root)
    if repo_dir is None or input_image_dir is None or work_dir is None:
        raise RuntimeError("Preset must define repo_dir, input_image_dir, and work_dir.")

    run_input_dir = normalize_path(cfg.get("run_input_dir"), project_root) or (work_dir / "input").resolve()
    run_output_dir = normalize_path(cfg.get("run_output_dir"), project_root) or (work_dir / "output").resolve()
    model_dir = resolve_model_dir(cfg, project_root, repo_dir)
    model_results_dir = model_dir / "nnUNet_results"
    digitize_entrypoint = repo_dir / "src" / "run" / "digitize.py"

    input_inventory_df = collect_input_inventory(
        input_image_dir,
        run_input_dir=run_input_dir,
        image_prefixes=tuple(cfg.get("image_prefixes", [])),
        sort_by=str(cfg.get("sort_by", "name")),
    )
    max_iters = int(cfg.get("max_iters", -1))
    if max_iters >= 0:
        input_inventory_df = input_inventory_df.head(max_iters).copy()
    input_inventory_df = input_inventory_df.reset_index(drop=True)

    if input_inventory_df.empty:
        raise RuntimeError("No input images selected. Check input_image_dir, image_prefixes, or max_iters.")

    print_run_table(
        console,
        "ECG Digitizer Eval",
        [
            ("Preset", preset_path),
            ("Input Image Dir", input_image_dir),
            ("Selected Images", len(input_inventory_df)),
            ("Repo Dir", repo_dir),
            ("Work Dir", work_dir),
            ("Run Input Dir", run_input_dir),
            ("Run Output Dir", run_output_dir),
            ("Model Dir", model_dir),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow="eval_ecg_digitiser",
        stage_names=[
            "collect_input_inventory",
            "preflight",
            "stage_selected_inputs",
            "run_inference",
            "collect_output_inventory",
            "write_summary",
        ],
        console=console,
        metadata={
            "preset_path": preset_path,
            "repo_dir": repo_dir,
            "model_dir": model_dir,
        },
    )

    tracker.start_stage(
        "collect_input_inventory",
        detail={"input_image_dir": input_image_dir},
    )
    tracker.complete_stage(
        "collect_input_inventory",
        result={"selected_images": int(len(input_inventory_df))},
    )
    tracker.start_stage("preflight", detail={"digitize_entrypoint": digitize_entrypoint})
    try:
        preflight_df = compute_preflight_table(
            input_image_dir=input_image_dir,
            repo_dir=repo_dir,
            model_dir=model_dir,
            model_results_dir=model_results_dir,
            digitize_entrypoint=digitize_entrypoint,
        )
        print_kv(
            "preflight.start",
            {
                "workflow": "eval_ecg_digitiser",
                "note": "dependency checks use the same interpreter as subprocess inference",
            },
            style="cyan",
            target_console=console,
        )
        console.print(build_check_table("Preflight Checks", preflight_df.to_dict("records")))
        assert_preflight_ready(preflight_df)
    except Exception as exc:
        tracker.fail_stage("preflight", exc)
        raise
    tracker.complete_stage("preflight", result={"checks": int(len(preflight_df))})

    staged_input_df = tracker.run_stage(
        "stage_selected_inputs",
        lambda: stage_selected_inputs(
            input_inventory_df,
            run_input_dir=run_input_dir,
            overwrite=bool(cfg.get("overwrite_run_input", True)),
        ),
        detail={"run_input_dir": run_input_dir},
    )

    if bool(cfg.get("overwrite_run_output", False)) and run_output_dir.exists():
        shutil.rmtree(run_output_dir)
    run_output_dir.mkdir(parents=True, exist_ok=True)

    command = build_inference_command(
        run_input_dir=run_input_dir,
        model_dir=model_dir,
        run_output_dir=run_output_dir,
        verbose=bool(cfg.get("verbose", True)),
        show_image=bool(cfg.get("show_image", False)),
        allow_failures=bool(cfg.get("allow_failures", True)),
    )

    print_run_table(
        console,
        "Pre-Inference Summary",
        [
            ("Selected Image Count", len(staged_input_df)),
            ("Python Executable", sys.executable),
            ("nnUNet CLI Path", shutil.which("nnUNetv2_predict") or "missing"),
            ("Model Weight Files", len(find_model_weight_files(model_results_dir))),
            ("Command", shell_join(command)),
        ],
    )

    started_at = time.time()
    completed = tracker.run_stage(
        "run_inference",
        lambda: run_command(command, cwd=repo_dir),
        detail={"command": shell_join(command), "cwd": repo_dir},
    )
    duration_sec = time.time() - started_at

    output_inventory_df = tracker.run_stage(
        "collect_output_inventory",
        lambda: collect_output_inventory(run_output_dir),
        detail={"run_output_dir": run_output_dir},
    )
    print_suffix_table(console, output_inventory_df)

    summary = {
        "preset_path": str(preset_path),
        "repo_dir": str(repo_dir),
        "input_image_dir": str(input_image_dir),
        "work_dir": str(work_dir),
        "run_input_dir": str(run_input_dir),
        "run_output_dir": str(run_output_dir),
        "model_dir": str(model_dir),
        "selected_images": int(len(staged_input_df)),
        "output_files": int(len(output_inventory_df)),
        "command": command,
        "command_text": shell_join(command),
        "returncode": int(completed.returncode),
        "duration_sec": float(round(duration_sec, 4)),
        "preflight": preflight_df.to_dict("records"),
    }
    tracker.run_stage(
        "write_summary",
        lambda: save_run_artifacts(
            work_dir=work_dir,
            input_inventory_df=staged_input_df,
            preflight_df=preflight_df,
            output_inventory_df=output_inventory_df,
            summary=summary,
        ),
        detail={"work_dir": work_dir},
    )
    tracker.complete_run(summary=summary)
    print_kv(
        "workflow.summary",
        {"workflow": "eval_ecg_digitiser", "summary_path": work_dir / "run_summary.json"},
        style="green",
        target_console=console,
    )


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_eval_config(preset_path)
    run(cfg, preset_path=preset_path)
