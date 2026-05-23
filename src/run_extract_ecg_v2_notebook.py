from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from shutil import which
from typing import Any

import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.ecg_digitiser_support import StageProgressTracker, normalize_path, run_command, write_json


WORKFLOW_NAME = "extract_ecg_v2_notebook"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Execute the extracted-ecg-v2 notebook workflow from a TOML preset.")
    parser.add_argument("--preset", required=True, help="Path to a TOML preset file.")
    return parser


def resolve_runtime_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    return merge_stage_config(preset, WORKFLOW_NAME)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot interpret {value!r} as a boolean.")


def _python_literal(value: Any) -> str:
    return repr(value)


def _max_raw_create_literal(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, str) and not value.strip():
        return "None"
    parsed = int(value)
    if parsed < 0:
        return "None"
    return str(parsed)


def render_config_cell(runtime: dict[str, Any]) -> str:
    lines = [
        f"PRESET_PATH = {_python_literal(str(runtime['preset_path']))}",
        f"SOURCE_IMAGE_DIR = {_python_literal(str(runtime['source_image_dir']))}",
        f"SOURCE_POINTS_DIR = {_python_literal(str(runtime['source_points_dir']))}",
        f"TARGET_RAW_DIR = {_python_literal(str(runtime['target_raw_dir']))}",
        f"TARGET_BINARY_DIR = {_python_literal(str(runtime['target_binary_dir']))}",
        f"MAX_RAW_CREATE = {_max_raw_create_literal(runtime.get('max_raw_create'))}",
        f"MAX_WORKERS = {int(runtime['max_workers'])}",
        f"OVERWRITE = {_python_literal(bool(runtime['overwrite']))}",
        f"SAVE_DEBUGS = {_python_literal(bool(runtime['save_debugs']))}",
        f"ONLY_PAIRABLE = {_python_literal(bool(runtime['only_pairable']))}",
        f"SORT_BY = {_python_literal(str(runtime['sort_by']))}",
        "DEBUG_STAGE_NAMES = (",
    ]
    for stage_name in runtime["debug_stage_names"]:
        lines.append(f"    {_python_literal(stage_name)},")
    lines.append(")")
    return "\n".join(lines) + "\n"


def render_debug_override_cell(runtime: dict[str, Any]) -> str:
    stage_list = ", ".join(_python_literal(stage_name) for stage_name in runtime["debug_stage_names"])
    return (
        f"AVAILABLE_DEBUG_STAGE_NAMES = ({stage_list},)\n"
        "DEBUG_STAGE_NAMES = AVAILABLE_DEBUG_STAGE_NAMES\n"
    )


def prepare_notebook_document(notebook_doc: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    cells = list(notebook_doc.get("cells", []))
    config_idx: int | None = None
    inventory_idx: int | None = None
    process_idx: int | None = None

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if config_idx is None and "PRESET_PATH =" in source and "TARGET_BINARY_DIR =" in source:
            config_idx = idx
        if inventory_idx is None and "INVENTORY_DF = collect_inventory()" in source:
            inventory_idx = idx
        if process_idx is None and "def process_inventory_row" in source:
            process_idx = idx

    if config_idx is None:
        raise RuntimeError("Could not locate the notebook configuration cell.")
    if inventory_idx is None:
        raise RuntimeError("Could not locate the notebook inventory cell.")
    if process_idx is None:
        raise RuntimeError("Could not locate the notebook processing cell.")
    if inventory_idx >= process_idx:
        raise RuntimeError("Notebook inventory cell must come before the processing cell.")

    updated_doc = dict(notebook_doc)
    updated_cells = [dict(cell) for cell in cells]
    updated_cells[config_idx]["source"] = render_config_cell(runtime).splitlines(keepends=True)

    override_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": render_debug_override_cell(runtime).splitlines(keepends=True),
    }
    updated_cells.insert(process_idx, override_cell)
    updated_doc["cells"] = updated_cells
    return updated_doc


def write_prepared_notebook(*, template_path: Path, output_path: Path, runtime: dict[str, Any]) -> None:
    notebook_doc = json.loads(template_path.read_text(encoding="utf-8"))
    prepared_doc = prepare_notebook_document(notebook_doc, runtime)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(prepared_doc, indent=1, ensure_ascii=False), encoding="utf-8")


def build_runtime(cfg: dict[str, Any], *, project_root: Path, preset_path: Path) -> dict[str, Any]:
    notebook_path = normalize_path(cfg.get("notebook_path"), project_root) or (project_root / "notebooks" / "07-experiment-extract-ecg-ai-v2.ipynb")
    source_image_dir = normalize_path(cfg.get("source_image_dir"), project_root)
    source_points_dir = normalize_path(cfg.get("source_points_dir"), project_root)
    target_raw_dir = normalize_path(cfg.get("target_raw_dir"), project_root)
    target_binary_dir = normalize_path(cfg.get("target_binary_dir"), project_root)
    work_dir = normalize_path(cfg.get("work_dir"), project_root) or (project_root / "outputs" / "extract-ecg-v2-notebook")
    output_notebook_path = normalize_path(cfg.get("output_notebook_path"), project_root) or (work_dir / "07-experiment-extract-ecg-ai-v2.executed.ipynb")
    notebook_preset_path = normalize_path(cfg.get("preset_path"), project_root) or (project_root / "conf" / "presets" / "ecg-extracted-alpha-v1.yaml")
    if source_image_dir is None or source_points_dir is None or target_raw_dir is None or target_binary_dir is None:
        raise RuntimeError("source_image_dir, source_points_dir, target_raw_dir, and target_binary_dir are required.")

    env_worker_override = os.getenv("EXTRACT_ECG_V2_MAX_WORKERS", "").strip()
    max_workers = int(env_worker_override or cfg.get("max_workers") or max(1, os.cpu_count() or 1))
    debug_stage_names = tuple(
        str(stage_name)
        for stage_name in cfg.get(
            "debug_stage_names",
            (
                "03_crop_dense_20_feature",
                "06_crop_vertical_via_transpose",
                "06_crop_vertical_via_transpose_annotated",
            ),
        )
        if str(stage_name).strip()
    )
    if not debug_stage_names:
        raise RuntimeError("debug_stage_names must contain at least one stage.")

    return {
        "preset_path": preset_path.resolve(),
        "notebook_path": notebook_path.resolve(),
        "source_image_dir": source_image_dir.resolve(),
        "source_points_dir": source_points_dir.resolve(),
        "target_raw_dir": target_raw_dir.resolve(),
        "target_binary_dir": target_binary_dir.resolve(),
        "work_dir": work_dir.resolve(),
        "output_notebook_path": output_notebook_path.resolve(),
        "notebook_preset_path": notebook_preset_path.resolve(),
        "max_raw_create": cfg.get("max_raw_create"),
        "max_workers": max_workers,
        "overwrite": _as_bool(cfg.get("overwrite", False)),
        "save_debugs": _as_bool(cfg.get("save_debugs", True)),
        "only_pairable": _as_bool(cfg.get("only_pairable", True)),
        "sort_by": str(cfg.get("sort_by", "name")).strip() or "name",
        "debug_stage_names": debug_stage_names,
        "execute_timeout_sec": int(cfg.get("execute_timeout_sec", 0)),
    }


def print_runtime_table(runtime: dict[str, Any], console: Console) -> None:
    table = Table(title="Extract ECG V2 Notebook Runner")
    table.add_column("Field")
    table.add_column("Value")
    for label, value in (
        ("Preset", runtime["preset_path"]),
        ("Notebook", runtime["notebook_path"]),
        ("Notebook Preset", runtime["notebook_preset_path"]),
        ("Source Image Dir", runtime["source_image_dir"]),
        ("Source Points Dir", runtime["source_points_dir"]),
        ("Target Raw Dir", runtime["target_raw_dir"]),
        ("Target Binary Dir", runtime["target_binary_dir"]),
        ("Output Notebook", runtime["output_notebook_path"]),
        ("Max Raw Create", runtime["max_raw_create"] if runtime["max_raw_create"] is not None else "all"),
        ("Max Workers", runtime["max_workers"]),
    ):
        table.add_row(str(label), str(value))
    console.print(table)


def run(cfg: dict[str, Any], preset_path: Path, console: Console | None = None) -> None:
    console = console or Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))
    runtime = build_runtime(cfg, project_root=project_root, preset_path=preset_path)
    runtime["preset_path"] = runtime["notebook_preset_path"]
    runtime["target_raw_dir"] = runtime["target_raw_dir"]
    runtime["target_binary_dir"] = runtime["target_binary_dir"]
    runtime["source_image_dir"] = runtime["source_image_dir"]
    runtime["source_points_dir"] = runtime["source_points_dir"]

    print_runtime_table(runtime, console)

    work_dir = Path(runtime["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow=WORKFLOW_NAME,
        stage_names=["prepare_generated_notebook", "execute_notebook"],
        console=console,
        metadata={
            "preset_path": str(preset_path),
            "notebook_path": str(runtime["notebook_path"]),
            "output_notebook_path": str(runtime["output_notebook_path"]),
            "source_image_dir": str(runtime["source_image_dir"]),
            "source_points_dir": str(runtime["source_points_dir"]),
            "target_raw_dir": str(runtime["target_raw_dir"]),
            "target_binary_dir": str(runtime["target_binary_dir"]),
        },
    )

    def prepare_notebook_stage() -> dict[str, Any]:
        write_prepared_notebook(
            template_path=Path(runtime["notebook_path"]),
            output_path=Path(runtime["output_notebook_path"]),
            runtime=runtime,
        )
        return {"output_notebook_path": str(runtime["output_notebook_path"])}

    tracker.run_stage(
        "prepare_generated_notebook",
        prepare_notebook_stage,
        detail={"output_notebook_path": str(runtime["output_notebook_path"])},
    )

    def execute_notebook_stage() -> dict[str, Any]:
        timeout = int(runtime["execute_timeout_sec"])
        command = [
            which("jupyter") or "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.kernel_name=python3",
            f"--ExecutePreprocessor.timeout={-1 if timeout <= 0 else timeout}",
            str(Path(runtime["output_notebook_path"])),
        ]
        completed = run_command(
            command,
            cwd=project_root,
            check=True,
            stream_output=True,
        )
        return {
            "returncode": int(completed.returncode),
            "output_notebook_path": str(runtime["output_notebook_path"]),
        }

    execute_result = tracker.run_stage(
        "execute_notebook",
        execute_notebook_stage,
        detail={"cwd": str(project_root)},
    )

    summary = {
        "status": "completed",
        "preset_path": str(preset_path),
        "notebook_path": str(runtime["notebook_path"]),
        "output_notebook_path": str(runtime["output_notebook_path"]),
        "source_image_dir": str(runtime["source_image_dir"]),
        "source_points_dir": str(runtime["source_points_dir"]),
        "target_raw_dir": str(runtime["target_raw_dir"]),
        "target_binary_dir": str(runtime["target_binary_dir"]),
        "max_raw_create": runtime["max_raw_create"],
        "max_workers": int(runtime["max_workers"]),
        "overwrite": bool(runtime["overwrite"]),
        "save_debugs": bool(runtime["save_debugs"]),
        "only_pairable": bool(runtime["only_pairable"]),
        "sort_by": runtime["sort_by"],
        "debug_stage_names": list(runtime["debug_stage_names"]),
        "execute_result": execute_result,
    }
    write_json(work_dir / "run_summary.json", summary)
    tracker.complete_run(summary=summary)


def main() -> None:
    args = build_parser().parse_args()
    preset_path = Path(args.preset).expanduser().resolve()
    cfg = resolve_runtime_config(preset_path)
    run(cfg, preset_path)


if __name__ == "__main__":
    main()
