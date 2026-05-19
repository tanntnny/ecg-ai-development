from __future__ import annotations

from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.ecg_digitiser_dataset import (
    attach_generated_images,
    create_nnunet_dataset,
    densify_plotted_pixels,
    prepare_ptbxl_records,
)
from src.pipeline.ecg_digitiser_support import (
    default_python,
    normalize_path,
    read_json,
    run_command,
    shell_join,
    write_json,
)


def build_generator_command(
    *,
    generator_python: str,
    input_dir: Path,
    output_dir: Path,
    extra_args: list[str],
) -> list[str]:
    return [
        generator_python,
        "gen_ecg_images_from_data_batch.py",
        "-i",
        str(input_dir),
        "-o",
        str(output_dir),
        *[str(arg) for arg in extra_args],
    ]


def build_missing_generator_dir_message(repo_dir: Path, generator_dir: Path) -> str:
    return "\n".join(
        [
            f"Generator directory not found: {generator_dir}",
            f"Expected ECG-Digitiser checkout at: {repo_dir}",
            "Initialize the tracked submodule before running this pipeline:",
            "git submodule update --init --recursive",
            (
                "If submodules are unavailable, manually clone "
                "https://github.com/felixkrones/ECG-Digitiser.git into the repo_dir path."
            ),
        ]
    )


def run(cfg: Any) -> None:
    console = Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))
    pipeline_cfg = cfg.pipeline

    source_manifest = normalize_path(getattr(pipeline_cfg, "source_manifest", None), project_root)
    if source_manifest is None or not source_manifest.is_file():
        raise FileNotFoundError(f"Source manifest not found: {source_manifest}")
    manifest = read_json(source_manifest)

    repo_dir = normalize_path(getattr(pipeline_cfg, "repo_dir", "external/ECG-Digitiser"), project_root)
    if repo_dir is None:
        raise RuntimeError("repo_dir is required.")
    generator_dir = repo_dir / "ecg-image-generator"
    if not generator_dir.is_dir():
        raise FileNotFoundError(build_missing_generator_dir_message(repo_dir, generator_dir))

    work_dir = normalize_path(getattr(pipeline_cfg, "work_dir", "outputs/ecg-digitiser-prepare"), project_root)
    if work_dir is None:
        raise RuntimeError("work_dir is required.")
    work_dir.mkdir(parents=True, exist_ok=True)
    prepared_records_dir = normalize_path(getattr(pipeline_cfg, "prepared_records_dir", None), project_root) or (work_dir / "records_prepared")
    generated_images_dir = normalize_path(getattr(pipeline_cfg, "generated_images_dir", None), project_root) or (work_dir / "records_prepared_w_images")
    dataset_output_dir = normalize_path(getattr(pipeline_cfg, "dataset_output_dir", None), project_root) or (work_dir / "Dataset500_Signals")
    generator_python = str(getattr(pipeline_cfg, "generator_python", default_python()))
    resample_factor = int(getattr(pipeline_cfg, "resample_factor", 3))
    plotted_pixels_key = str(getattr(pipeline_cfg, "plotted_pixels_key", "dense_plotted_pixels"))
    no_split = bool(getattr(pipeline_cfg, "no_split", False))
    raw_max_records = getattr(pipeline_cfg, "max_records", None)
    max_records = int(raw_max_records) if raw_max_records not in (None, "") else None

    generator_cfg = getattr(pipeline_cfg, "generator", None)
    generator_args = [str(arg) for arg in getattr(generator_cfg, "args", [])] if generator_cfg is not None else []

    dataset_cfg = getattr(pipeline_cfg, "dataset", None)
    move = bool(getattr(dataset_cfg, "move", False)) if dataset_cfg is not None else False
    mask = bool(getattr(dataset_cfg, "mask", True)) if dataset_cfg is not None else True
    mask_multilabel = bool(getattr(dataset_cfg, "mask_multilabel", True)) if dataset_cfg is not None else True
    rgba_to_rgb = bool(getattr(dataset_cfg, "rgba_to_rgb", True)) if dataset_cfg is not None else True
    gray_to_rgb = bool(getattr(dataset_cfg, "gray_to_rgb", False)) if dataset_cfg is not None else False
    rotate_image = bool(getattr(dataset_cfg, "rotate_image", True)) if dataset_cfg is not None else True

    table = Table(title="ECG Digitiser Preparation")
    table.add_column("Field")
    table.add_column("Value")
    for field, value in [
        ("Source Manifest", source_manifest),
        ("Repo Dir", repo_dir),
        ("Prepared Records Dir", prepared_records_dir),
        ("Generated Images Dir", generated_images_dir),
        ("Dataset Output Dir", dataset_output_dir),
        ("Generator Python", generator_python),
        ("Max Records", max_records if max_records is not None else "<all>"),
    ]:
        table.add_row(field, str(value))
    console.print(table)

    preparation_summary: dict[str, Any] = {
        "source_manifest": str(source_manifest),
        "repo_dir": str(repo_dir),
        "prepared_records_dir": str(prepared_records_dir),
        "generated_images_dir": str(generated_images_dir),
        "dataset_output_dir": str(dataset_output_dir),
        "generator_command": None,
    }

    def optional_manifest_path(key: str) -> Path | None:
        raw_value = manifest.get(key)
        if raw_value in (None, ""):
            return None
        return Path(str(raw_value))

    sl_database_file = optional_manifest_path("sl_database_file")
    sl_mapping_file = optional_manifest_path("sl_mapping_file")

    prep_info = prepare_ptbxl_records(
        input_folder=Path(manifest["records_input_dir"]),
        ptbxl_database_file=Path(manifest["ptbxl_database_file"]),
        ptbxl_mapping_file=Path(manifest["ptbxl_mapping_file"]),
        sl_database_file=sl_database_file,
        sl_mapping_file=sl_mapping_file,
        output_folder=prepared_records_dir,
        max_records=max_records,
    )
    preparation_summary["prepare_ptbxl_records"] = prep_info

    generator_command = build_generator_command(
        generator_python=generator_python,
        input_dir=prepared_records_dir,
        output_dir=generated_images_dir,
        extra_args=generator_args,
    )
    preparation_summary["generator_command"] = shell_join(generator_command)
    run_command(generator_command, cwd=generator_dir)

    attach_info = attach_generated_images(
        input_folder=generated_images_dir,
        output_folder=generated_images_dir,
    )
    preparation_summary["attach_generated_images"] = attach_info

    densify_info = densify_plotted_pixels(
        folder=generated_images_dir,
        resample_factor=resample_factor,
    )
    preparation_summary["densify_plotted_pixels"] = densify_info

    dataset_info = create_nnunet_dataset(
        input_data=generated_images_dir,
        database_file=Path(manifest["ptbxl_database_file"]),
        output_folder=dataset_output_dir,
        move=move,
        mask=mask,
        mask_multilabel=mask_multilabel,
        rgba_to_rgb=rgba_to_rgb,
        gray_to_rgb=gray_to_rgb,
        rotate_image=rotate_image,
        plotted_pixels_key=plotted_pixels_key,
        no_split=no_split,
    )
    preparation_summary["create_nnunet_dataset"] = dataset_info

    summary_path = work_dir / "run_summary.json"
    write_json(summary_path, preparation_summary)
    console.print(f"[green]Completed ECG digitiser preparation.[/green] Summary: {summary_path}")
