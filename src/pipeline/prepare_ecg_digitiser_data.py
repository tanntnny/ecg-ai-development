from __future__ import annotations

import os
import subprocess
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
    StageProgressTracker,
    default_python,
    normalize_path,
    read_json,
    run_command,
    shell_join,
    write_json,
)
from src.utils.logging import print_kv


SCISPACY_MODEL_NAME = "en_core_sci_sm"
SCISPACY_INSTALL_URL = (
    "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz"
)
HANDWRITING_TRIGGER_FLAGS = {"--fully_random", "--hw_text"}
TRUTHY_VALUES = {"1", "true", "yes", "on"}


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


def coerce_bool(value: Any, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in TRUTHY_VALUES


def _directory_has_any_file(folder: Path, *, suffixes: tuple[str, ...] | None = None) -> bool:
    if not folder.is_dir():
        return False
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if suffixes is None or path.suffix.lower() in suffixes:
            return True
    return False


def _generated_artifacts_exist(folder: Path) -> bool:
    return _directory_has_any_file(folder, suffixes=(".json",)) and _directory_has_any_file(
        folder,
        suffixes=(".png", ".jpg", ".jpeg"),
    )


def _json_outputs_have_key(folder: Path, key: str) -> bool:
    json_paths = sorted(folder.rglob("*.json"))
    if not json_paths:
        return False
    for json_path in json_paths:
        if f'"{key}"' not in json_path.read_text(encoding="utf-8"):
            return False
    return True


def _nnunet_dataset_outputs_exist(output_folder: Path, *, mask: bool) -> bool:
    if not (output_folder / "dataset.json").is_file():
        return False
    required_dirs = ["imagesTr", "imagesTv", "imagesTs"]
    if mask:
        required_dirs.extend(["labelsTr", "labelsTv", "labelsTs"])
    return all((output_folder / dirname).is_dir() for dirname in required_dirs)


def with_parallel_generator_args(
    generator_args: list[str],
    *,
    enable_parallel: bool,
    num_workers: int | None,
) -> list[str]:
    args = [str(arg) for arg in generator_args]
    if not enable_parallel:
        return args

    if "--run_in_parallel" not in args:
        args.append("--run_in_parallel")

    if num_workers is not None and num_workers > 0 and "--num_workers" not in args:
        args.extend(["--num_workers", str(num_workers)])

    return args


def generator_args_require_scispacy(generator_args: list[str]) -> bool:
    return any(str(arg) in HANDWRITING_TRIGGER_FLAGS for arg in generator_args)


def describe_handwriting_trigger(generator_args: list[str]) -> str:
    args = {str(arg) for arg in generator_args}
    if "--fully_random" in args:
        return "--fully_random can randomly enable handwritten-text augmentation."
    return "--hw_text explicitly enables handwritten-text augmentation."


def build_scispacy_install_command(generator_python: str) -> str:
    return (
        f"PYTHON_BIN={generator_python} INSTALL_ROOT_REQUIREMENTS=1 "
        "INSTALL_DIGITISER_REQUIREMENTS=1 INSTALL_SCISPACY_MODEL=1 "
        "bash scripts/install_project_requirements.sh"
    )


def build_scispacy_verify_command(generator_python: str) -> str:
    return f'{generator_python} -c "import spacy; spacy.load(\'{SCISPACY_MODEL_NAME}\'); print(\'OK\')"'


def check_scispacy_model_available(generator_python: str) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            [
                generator_python,
                "-c",
                (
                    "import spacy; "
                    f"spacy.load('{SCISPACY_MODEL_NAME}'); "
                    "print('OK')"
                ),
            ],
            check=False,
            text=True,
            capture_output=True,
        )
    except FileNotFoundError as exc:
        return False, str(exc)

    detail = (completed.stderr or completed.stdout or "").strip()
    if completed.returncode == 0:
        return True, detail or "OK"
    return False, detail or f"Unable to load {SCISPACY_MODEL_NAME}."


def build_missing_scispacy_message(
    *,
    generator_python: str,
    generator_args: list[str],
    detail: str,
) -> str:
    return "\n".join(
        [
            f"Missing required SciSpaCy model: {SCISPACY_MODEL_NAME}",
            describe_handwriting_trigger(generator_args),
            "Install the prepare-stage dependencies in the same environment used for generator_python:",
            build_scispacy_install_command(generator_python),
            "Verify the model is available before rerunning the prepare job:",
            build_scispacy_verify_command(generator_python),
            f"Install source: {SCISPACY_INSTALL_URL}",
            f"Detail: {detail}",
        ]
    )


def ensure_generator_prerequisites(generator_python: str, generator_args: list[str]) -> None:
    if not generator_args_require_scispacy(generator_args):
        return
    ok, detail = check_scispacy_model_available(generator_python)
    if ok:
        return
    raise RuntimeError(
        build_missing_scispacy_message(
            generator_python=generator_python,
            generator_args=generator_args,
            detail=detail,
        )
    )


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


def count_generated_image_artifacts(folder: Path) -> dict[str, int]:
    if not folder.exists():
        return {"png_files": 0, "json_files": 0, "total_files": 0}
    png_files = 0
    json_files = 0
    total_files = 0
    for _, _, files in os.walk(folder):
        for filename in files:
            total_files += 1
            suffix = Path(filename).suffix.lower()
            if suffix == ".json":
                json_files += 1
            elif suffix in {".png", ".jpg", ".jpeg"}:
                png_files += 1
    return {"png_files": png_files, "json_files": json_files, "total_files": total_files}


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
    persist_dense_default = plotted_pixels_key != "dense_plotted_pixels"
    persist_dense_plotted_pixels = coerce_bool(
        os.environ.get(
            "ECG_DIGITISER_PERSIST_DENSE_PLOTTED_PIXELS",
            getattr(pipeline_cfg, "persist_dense_plotted_pixels", None),
        ),
        default=persist_dense_default,
    )
    no_split = bool(getattr(pipeline_cfg, "no_split", False))
    raw_max_records = getattr(pipeline_cfg, "max_records", None)
    max_records = int(raw_max_records) if raw_max_records not in (None, "") else None
    raw_densify_workers = os.environ.get("ECG_DIGITISER_DENSIFY_WORKERS", getattr(pipeline_cfg, "densify_workers", None))
    densify_workers = int(raw_densify_workers) if raw_densify_workers not in (None, "") else 1
    raw_nnunet_workers = os.environ.get("ECG_DIGITISER_NNUNET_WORKERS", getattr(pipeline_cfg, "nnunet_workers", None))
    nnunet_workers = int(raw_nnunet_workers) if raw_nnunet_workers not in (None, "") else 1
    resume_enabled = coerce_bool(os.environ.get("ECG_DIGITISER_RESUME", getattr(pipeline_cfg, "resume", None)), default=False)

    generator_cfg = getattr(pipeline_cfg, "generator", None)
    generator_args = [str(arg) for arg in getattr(generator_cfg, "args", [])] if generator_cfg is not None else []
    raw_parallel_requested = os.environ.get(
        "ECG_DIGITISER_GENERATOR_PARALLEL",
        getattr(pipeline_cfg, "generator_parallel", None),
    )
    parallel_requested = coerce_bool(raw_parallel_requested, default=False)
    raw_parallel_workers = os.environ.get(
        "ECG_DIGITISER_GENERATOR_WORKERS",
        getattr(pipeline_cfg, "generator_workers", None),
    )
    parallel_workers_text = str(raw_parallel_workers).strip() if raw_parallel_workers not in (None, "") else ""
    parallel_workers = int(parallel_workers_text) if parallel_workers_text else None
    if not parallel_requested and parallel_workers is not None and parallel_workers > 1:
        parallel_requested = True
    generator_args = with_parallel_generator_args(
        generator_args,
        enable_parallel=parallel_requested,
        num_workers=parallel_workers,
    )
    ensure_generator_prerequisites(generator_python, generator_args)

    dataset_cfg = getattr(pipeline_cfg, "dataset", None)
    move = bool(getattr(dataset_cfg, "move", False)) if dataset_cfg is not None else False
    mask = bool(getattr(dataset_cfg, "mask", True)) if dataset_cfg is not None else True
    mask_multilabel = bool(getattr(dataset_cfg, "mask_multilabel", True)) if dataset_cfg is not None else True
    rgba_to_rgb = bool(getattr(dataset_cfg, "rgba_to_rgb", True)) if dataset_cfg is not None else True
    rgb_to_gray = bool(getattr(dataset_cfg, "rgb_to_gray", False)) if dataset_cfg is not None else False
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
        ("Generator Parallel", parallel_requested),
        ("Generator Workers", parallel_workers if parallel_requested else "<preset/default>"),
        ("Densify Workers", densify_workers),
        ("Persist Dense Pixels", persist_dense_plotted_pixels),
        ("nnUNet Workers", nnunet_workers),
        ("Resume", resume_enabled),
        ("Max Records", max_records if max_records is not None else "<all>"),
    ]:
        table.add_row(field, str(value))
    console.print(table)

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow="prepare_ecg_digitiser_data",
        stage_names=[
            "prepare_ptbxl_records",
            "generate_images",
            "attach_generated_images",
            "densify_plotted_pixels",
            "create_nnunet_dataset",
            "write_summary",
        ],
        console=console,
        metadata={
            "source_manifest": source_manifest,
            "repo_dir": repo_dir,
            "generator_python": generator_python,
            "generator_parallel": parallel_requested,
            "generator_workers": parallel_workers,
            "densify_workers": densify_workers,
            "persist_dense_plotted_pixels": persist_dense_plotted_pixels,
            "nnunet_workers": nnunet_workers,
            "resume_enabled": resume_enabled,
            "max_records": max_records,
        },
        resume_existing=resume_enabled,
    )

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

    def dataset_progress_logger(stage_name: str, label: str):
        def callback(payload: dict[str, Any]) -> None:
            completed = int(payload.get("completed", 0))
            total = int(payload.get("total", 0))
            percent = payload.get("percent")
            message = f"{label}: {completed}/{total}"
            if percent is not None:
                message += f" ({percent}%)"
            tracker.update_stage(
                stage_name,
                result={"progress": payload},
                message=message,
            )

        return callback

    def generator_heartbeat() -> None:
        counts = count_generated_image_artifacts(generated_images_dir)
        tracker.update_stage(
            "generate_images",
            result={"generated_artifacts": counts},
            message=(
                "generate_images heartbeat: "
                f"{counts['png_files']} image files, {counts['json_files']} json files"
            ),
        )

    def prepare_outputs_exist() -> bool:
        return _directory_has_any_file(prepared_records_dir, suffixes=(".hea", ".dat", ".json"))

    def generated_outputs_exist() -> bool:
        return _generated_artifacts_exist(generated_images_dir)

    def attached_outputs_exist() -> bool:
        return generated_outputs_exist()

    def dataset_outputs_exist() -> bool:
        return _nnunet_dataset_outputs_exist(dataset_output_dir, mask=mask)

    prep_info = tracker.run_stage(
        "prepare_ptbxl_records",
        lambda: prepare_ptbxl_records(
            input_folder=Path(manifest["records_input_dir"]),
            ptbxl_database_file=Path(manifest["ptbxl_database_file"]),
            ptbxl_mapping_file=Path(manifest["ptbxl_mapping_file"]),
            sl_database_file=sl_database_file,
            sl_mapping_file=sl_mapping_file,
            output_folder=prepared_records_dir,
            max_records=max_records,
            progress_callback=dataset_progress_logger("prepare_ptbxl_records", "prepare_ptbxl_records"),
        ),
        detail={"output_folder": prepared_records_dir},
        resume_validator=prepare_outputs_exist if resume_enabled else None,
    )
    preparation_summary["prepare_ptbxl_records"] = prep_info

    generator_command = build_generator_command(
        generator_python=generator_python,
        input_dir=prepared_records_dir,
        output_dir=generated_images_dir,
        extra_args=generator_args,
    )
    preparation_summary["generator_command"] = shell_join(generator_command)
    tracker.run_stage(
        "generate_images",
        lambda: run_command(
            generator_command,
            cwd=generator_dir,
            stream_output=True,
            heartbeat_interval_sec=30.0,
            heartbeat=generator_heartbeat,
        ),
        detail={"cwd": generator_dir, "command": shell_join(generator_command)},
        resume_validator=generated_outputs_exist if resume_enabled else None,
    )

    attach_info = tracker.run_stage(
        "attach_generated_images",
        lambda: attach_generated_images(
            input_folder=generated_images_dir,
            output_folder=generated_images_dir,
            progress_callback=dataset_progress_logger("attach_generated_images", "attach_generated_images"),
        ),
        detail={"output_folder": generated_images_dir},
        resume_validator=attached_outputs_exist if resume_enabled else None,
    )
    preparation_summary["attach_generated_images"] = attach_info

    if persist_dense_plotted_pixels:
        densify_info = tracker.run_stage(
            "densify_plotted_pixels",
            lambda: densify_plotted_pixels(
                folder=generated_images_dir,
                resample_factor=resample_factor,
                num_workers=densify_workers,
                progress_callback=dataset_progress_logger("densify_plotted_pixels", "densify_plotted_pixels"),
            ),
            detail={"folder": generated_images_dir, "resample_factor": resample_factor, "num_workers": densify_workers},
            resume_validator=(
                lambda: _json_outputs_have_key(generated_images_dir, plotted_pixels_key)
            ) if resume_enabled else None,
        )
    else:
        densify_info = {
            "skipped": True,
            "reason": "Masks derive dense pixels lazily during dataset creation.",
            "resample_factor": resample_factor,
            "persist_dense_plotted_pixels": False,
        }
        tracker.skip_stage(
            "densify_plotted_pixels",
            detail={"reason": densify_info["reason"]},
            result=densify_info,
        )
    preparation_summary["densify_plotted_pixels"] = densify_info

    dataset_info = tracker.run_stage(
        "create_nnunet_dataset",
        lambda: create_nnunet_dataset(
            input_data=generated_images_dir,
            database_file=Path(manifest["ptbxl_database_file"]),
            output_folder=dataset_output_dir,
            move=move,
            mask=mask,
            mask_multilabel=mask_multilabel,
            rgba_to_rgb=rgba_to_rgb,
            rgb_to_gray=rgb_to_gray,
            gray_to_rgb=gray_to_rgb,
            rotate_image=rotate_image,
            plotted_pixels_key=plotted_pixels_key,
            dense_resample_factor=resample_factor,
            no_split=no_split,
            num_workers=nnunet_workers,
            progress_callback=dataset_progress_logger("create_nnunet_dataset", "create_nnunet_dataset"),
        ),
        detail={"output_folder": dataset_output_dir, "num_workers": nnunet_workers},
        resume_validator=dataset_outputs_exist if resume_enabled else None,
    )
    preparation_summary["create_nnunet_dataset"] = dataset_info

    summary_path = work_dir / "run_summary.json"
    tracker.run_stage("write_summary", lambda: write_json(summary_path, preparation_summary), detail={"path": summary_path})
    tracker.complete_run(summary=preparation_summary)
    print_kv(
        "workflow.summary",
        {"workflow": "prepare_ecg_digitiser_data", "summary_path": summary_path},
        style="green",
        target_console=console,
    )
