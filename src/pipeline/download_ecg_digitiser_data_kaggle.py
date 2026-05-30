from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline import download_ecg_digitiser_data as physio_download_module
from src.pipeline.ecg_digitiser_support import StageProgressTracker
from src.utils.logging import print_kv


KAGGLE_DATASET = "khyeh0719/ptb-xl-dataset"
EXPECTED_DATASET_ROOT = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"


class KaggleDownloadError(RuntimeError):
    """Raised when the Kaggle-backed PTB-XL download cannot be completed."""


def _count_records(records_input_dir: Path) -> int:
    if not records_input_dir.exists():
        return 0
    return sum(1 for _ in records_input_dir.rglob("*.hea"))


def _find_dataset_root(download_dir: Path) -> Path:
    preferred_root = download_dir / EXPECTED_DATASET_ROOT
    if _is_dataset_root(preferred_root):
        return preferred_root

    candidates = sorted(
        {path.parent for path in download_dir.rglob("ptbxl_database.csv")},
        key=lambda path: (len(path.parts), str(path)),
    )
    for candidate in candidates:
        if _is_dataset_root(candidate):
            return candidate
    raise KaggleDownloadError(
        "Kaggle download completed, but the extracted PTB-XL layout was not found. "
        "Expected ptbxl_database.csv, scp_statements.csv, and records500/."
    )


def _is_dataset_root(candidate: Path) -> bool:
    return (
        candidate.is_dir()
        and (candidate / "ptbxl_database.csv").is_file()
        and (candidate / "scp_statements.csv").is_file()
        and (candidate / "records500").is_dir()
    )


def _stage_dataset(source_root: Path, target_root: Path, overwrite: bool) -> None:
    if overwrite and target_root.exists():
        shutil.rmtree(target_root)
    target_root.mkdir(parents=True, exist_ok=True)

    for item in sorted(source_root.iterdir(), key=lambda path: path.name):
        destination = target_root / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)


def _write_temp_kaggle_config(config_dir: Path, username: str, key: str) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "kaggle.json"
    config_path.write_text(json.dumps({"username": username, "key": key}), encoding="utf-8")
    config_path.chmod(stat.S_IRUSR | stat.S_IWUSR)


def _build_kaggle_env(work_dir: Path) -> tuple[dict[str, str], tempfile.TemporaryDirectory[str] | None]:
    env = os.environ.copy()
    if env.get("KAGGLE_CONFIG_DIR"):
        return env, None

    username = env.get("KAGGLE_USERNAME")
    key = env.get("KAGGLE_KEY")
    if username and key:
        temp_dir = tempfile.TemporaryDirectory(prefix="kaggle-config-", dir=work_dir)
        _write_temp_kaggle_config(Path(temp_dir.name), username, key)
        env["KAGGLE_CONFIG_DIR"] = temp_dir.name
        return env, temp_dir

    raise KaggleDownloadError(
        "Kaggle credentials are not configured. Set KAGGLE_CONFIG_DIR or provide "
        "KAGGLE_USERNAME and KAGGLE_KEY."
    )


def _download_ptbxl_from_kaggle(
    *,
    ptbxl_dir: Path,
    records_input_dir: Path,
    records_subdir: str,
    work_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    kaggle_cli = shutil.which("kaggle")
    if kaggle_cli is None:
        raise KaggleDownloadError(
            "Kaggle CLI is not installed or not on PATH. Install it first, for example with `pip install kaggle`."
        )

    if not overwrite and records_input_dir.exists() and (ptbxl_dir / "ptbxl_database.csv").exists():
        return {
            "source": "kaggle",
            "dataset": KAGGLE_DATASET,
            "downloaded": False,
            "reused_existing": True,
            "records_subdir": records_subdir,
            "record_count": _count_records(records_input_dir),
            "target_dir": str(ptbxl_dir),
        }

    env, temp_config_dir = _build_kaggle_env(work_dir)
    try:
        with tempfile.TemporaryDirectory(prefix="ptbxl-kaggle-", dir=work_dir) as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            command = [
                kaggle_cli,
                "datasets",
                "download",
                "-d",
                KAGGLE_DATASET,
                "-p",
                str(temp_dir),
                "--unzip",
                "-o",
            ]
            subprocess.run(command, check=True, env=env)
            dataset_root = _find_dataset_root(temp_dir)
            _stage_dataset(dataset_root, ptbxl_dir, overwrite=overwrite)
    except subprocess.CalledProcessError as exc:
        raise KaggleDownloadError(
            f"`kaggle datasets download` failed with exit code {exc.returncode}."
        ) from exc
    finally:
        if temp_config_dir is not None:
            temp_config_dir.cleanup()

    return {
        "source": "kaggle",
        "dataset": KAGGLE_DATASET,
        "downloaded": True,
        "reused_existing": False,
        "records_subdir": records_subdir,
        "record_count": _count_records(records_input_dir),
        "target_dir": str(ptbxl_dir),
    }


def run(cfg: Any) -> None:
    console = Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))
    work_dir = physio_download_module._resolve_dir(str(cfg.pipeline.work_dir), project_root)
    work_dir.mkdir(parents=True, exist_ok=True)

    required = physio_download_module._required_paths(cfg, project_root)
    overwrite = bool(getattr(cfg.pipeline, "overwrite", False))
    download_enabled = bool(getattr(cfg.pipeline, "download", True))
    records_subdir = str(getattr(cfg.pipeline, "records_subdir", "records500"))

    physio_download_module._print_table(
        console,
        "ECG Digitiser Data Download (Kaggle)",
        [
            ("ptbxl_dir", required["ptbxl_dir"]),
            ("ptbxl_plus_dir", required["ptbxl_plus_dir"] or "<disabled>"),
            ("records_input_dir", required["records_input_dir"]),
            ("work_dir", work_dir),
            ("download", download_enabled),
            ("overwrite", overwrite),
            ("source", KAGGLE_DATASET),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow="download_ecg_digitiser_data_kaggle",
        stage_names=[
            "download_ptbxl_from_kaggle",
            "download_ptbxl_plus_labels",
            "validate_inputs",
            "write_manifest",
        ],
        console=console,
        summary_filename="source_manifest.json",
        metadata={
            "records_subdir": records_subdir,
            "download_enabled": download_enabled,
            "overwrite": overwrite,
            "source": KAGGLE_DATASET,
        },
    )

    download_summary: dict[str, Any] = {
        "work_dir": str(work_dir),
        "download_enabled": download_enabled,
        "overwrite": overwrite,
        "source": "kaggle",
        "downloads": [],
    }

    if download_enabled:
        required["ptbxl_dir"].mkdir(parents=True, exist_ok=True)
        if required["ptbxl_plus_dir"] is not None:
            required["ptbxl_plus_dir"].mkdir(parents=True, exist_ok=True)

        download_summary["records_download"] = tracker.run_stage(
            "download_ptbxl_from_kaggle",
            lambda: _download_ptbxl_from_kaggle(
                ptbxl_dir=required["ptbxl_dir"],
                records_input_dir=required["records_input_dir"],
                records_subdir=records_subdir,
                work_dir=work_dir,
                overwrite=overwrite,
            ),
            detail={"target_dir": required["ptbxl_dir"], "records_subdir": records_subdir},
        )

        if required["sl_database_file"] is not None and required["sl_mapping_file"] is not None:
            def download_ptbxl_plus_labels() -> list[dict[str, Any]]:
                return [
                    physio_download_module._download_file(
                        physio_download_module._ptbxl_plus_url(
                            physio_download_module.PTBXL_PLUS_VERSION,
                            "labels/12sl_statements.csv",
                        ),
                        required["sl_database_file"],
                        overwrite=overwrite,
                    ),
                    physio_download_module._download_file(
                        physio_download_module._ptbxl_plus_url(
                            physio_download_module.PTBXL_PLUS_VERSION,
                            "labels/mapping/12slv23ToSNOMED.csv",
                        ),
                        required["sl_mapping_file"],
                        overwrite=overwrite,
                    ),
                ]

            download_summary["downloads"].extend(
                tracker.run_stage(
                    "download_ptbxl_plus_labels",
                    download_ptbxl_plus_labels,
                    detail={"target_dir": required["ptbxl_plus_dir"]},
                )
            )
        else:
            tracker.skip_stage("download_ptbxl_plus_labels", detail="ptbxl_plus_dir disabled")
    else:
        tracker.skip_stage("download_ptbxl_from_kaggle", detail="download disabled")
        tracker.skip_stage("download_ptbxl_plus_labels", detail="download disabled")

    tracker.run_stage("validate_inputs", lambda: physio_download_module._assert_required_paths(required))

    manifest_path = tracker.run_stage(
        "write_manifest",
        lambda: physio_download_module._write_manifest(required, work_dir, download_summary),
        detail={"work_dir": work_dir},
    )
    tracker.complete_run(
        summary={
            "manifest_path": str(manifest_path),
            "download_summary": download_summary,
        }
    )
    print_kv(
        "workflow.summary",
        {"workflow": "download_ecg_digitiser_data_kaggle", "manifest_path": manifest_path},
        style="green",
        target_console=console,
    )
