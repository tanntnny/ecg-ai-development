from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import rootutils
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TransferSpeedColumn,
)
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pipeline.ecg_digitiser_support import StageProgressTracker, write_json
from src.utils.logging import print_kv


PTBXL_VERSION = "1.0.3"
PTBXL_PLUS_VERSION = "1.0.1"


def _resolve_dir(raw_value: str, project_root: Path) -> Path:
    path = Path(str(raw_value)).expanduser()
    if not path.is_absolute():
        path = (project_root / path).resolve()
    return path


def _resolve_optional_dir(raw_value: Any, project_root: Path) -> Path | None:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    return _resolve_dir(text, project_root)


def _required_paths(cfg: Any, project_root: Path) -> dict[str, Path]:
    ptbxl_dir = _resolve_dir(str(cfg.pipeline.ptbxl_dir), project_root)
    ptbxl_plus_dir = _resolve_optional_dir(getattr(cfg.pipeline, "ptbxl_plus_dir", None), project_root)
    records_subdir = str(getattr(cfg.pipeline, "records_subdir", "records500"))
    required: dict[str, Path | None] = {
        "ptbxl_dir": ptbxl_dir,
        "ptbxl_plus_dir": ptbxl_plus_dir,
        "ptbxl_database_file": ptbxl_dir / "ptbxl_database.csv",
        "ptbxl_mapping_file": ptbxl_dir / "scp_statements.csv",
        "records_input_dir": ptbxl_dir / records_subdir,
    }
    if ptbxl_plus_dir is not None:
        required["sl_database_file"] = ptbxl_plus_dir / "labels" / "12sl_statements.csv"
        required["sl_mapping_file"] = ptbxl_plus_dir / "labels" / "mapping" / "12slv23ToSNOMED.csv"
    else:
        required["sl_database_file"] = None
        required["sl_mapping_file"] = None
    return required  # type: ignore[return-value]


def _ptbxl_url(version: str, relative_path: str) -> str:
    return f"https://physionet.org/files/ptb-xl/{version}/{relative_path}"


def _ptbxl_plus_url(version: str, relative_path: str) -> str:
    return f"https://physionet.org/files/ptb-xl-plus/{version}/{relative_path}"


def _download_file(url: str, target_path: Path, overwrite: bool) -> dict[str, Any]:
    console = Console()
    chunk_size = 1024 * 1024
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and not overwrite:
        size_bytes = target_path.stat().st_size
        console.print(f"[cyan]Reusing existing file:[/cyan] {target_path} ({size_bytes} bytes)")
        return {"url": url, "target_path": str(target_path), "downloaded": False, "size_bytes": size_bytes}

    console.print(f"[cyan]Downloading:[/cyan] {url}")
    with urllib.request.urlopen(url) as response, target_path.open("wb") as output:
        total_header = response.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else None
        downloaded_bytes = 0

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task(
                f"-> {target_path.name}",
                total=total_bytes,
            )
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                output.write(chunk)
                downloaded_bytes += len(chunk)
                progress.update(task_id, advance=len(chunk))

    console.print(
        f"[green]Saved[/green] {target_path} "
        f"({downloaded_bytes if downloaded_bytes > 0 else target_path.stat().st_size} bytes)"
    )
    return {
        "url": url,
        "target_path": str(target_path),
        "downloaded": True,
        "size_bytes": downloaded_bytes if downloaded_bytes > 0 else target_path.stat().st_size,
    }


def _fetch_ptbxl_record_index() -> list[str]:
    with urllib.request.urlopen(_ptbxl_url(PTBXL_VERSION, "RECORDS")) as response:
        content = response.read().decode("utf-8")
    return [line.strip() for line in content.splitlines() if line.strip()]


def _filter_record_index(record_index: list[str], records_subdir: str) -> list[str]:
    prefix = f"{records_subdir.strip('/')}/"
    return [record for record in record_index if record.startswith(prefix)]


def _download_records(records_subdir: str, ptbxl_dir: Path, overwrite: bool) -> dict[str, Any]:
    import wfdb

    console = Console()
    record_index = _fetch_ptbxl_record_index()
    record_selector = _filter_record_index(record_index, records_subdir)
    if not record_selector:
        raise ValueError(
            f"No PTB-XL records matched records_subdir='{records_subdir}' in the root RECORDS index."
        )
    console.print(
        f"[cyan]Downloading PTB-XL records via wfdb:[/cyan] "
        f"{len(record_selector)} records from '{records_subdir}' into {ptbxl_dir}"
    )
    wfdb.dl_database(
        "ptb-xl",
        str(ptbxl_dir),
        records=record_selector,
        annotators=None,
        keep_subdirs=True,
        overwrite=overwrite,
    )
    console.print("[green]Completed PTB-XL record download.[/green]")
    return {
        "dataset": "ptb-xl",
        "dataset_version": PTBXL_VERSION,
        "records_subdir": records_subdir,
        "record_count": len(record_selector),
        "records": record_selector,
        "target_dir": str(ptbxl_dir),
    }


def _validate_required_paths(required: dict[str, Path | None]) -> dict[str, str]:
    return {name: str(path) for name, path in required.items() if path is not None and not path.exists()}


def _assert_required_paths(required: dict[str, Path | None]) -> dict[str, str]:
    missing = _validate_required_paths(required)
    if missing:
        raise FileNotFoundError(
            "Missing required PTB-XL inputs after download/validation:\n"
            + "\n".join(f"- {name}: {path}" for name, path in missing.items())
        )
    return missing


def _print_table(console: Console, title: str, rows: list[tuple[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Field")
    table.add_column("Value")
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


def _build_manifest(required: dict[str, Path | None], work_dir: Path, download_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "workflow": "ecg_digitiser_data",
        "ptbxl_dir": str(required["ptbxl_dir"]),
        "ptbxl_plus_dir": str(required["ptbxl_plus_dir"]) if required["ptbxl_plus_dir"] is not None else None,
        "records_input_dir": str(required["records_input_dir"]),
        "ptbxl_database_file": str(required["ptbxl_database_file"]),
        "ptbxl_mapping_file": str(required["ptbxl_mapping_file"]),
        "sl_database_file": str(required["sl_database_file"]) if required["sl_database_file"] is not None else None,
        "sl_mapping_file": str(required["sl_mapping_file"]) if required["sl_mapping_file"] is not None else None,
        "work_dir": str(work_dir),
        "validated": True,
        "download_summary": download_summary,
    }


def _write_manifest(required: dict[str, Path | None], work_dir: Path, download_summary: dict[str, Any]) -> Path:
    manifest = _build_manifest(required, work_dir, download_summary)
    manifest_path = work_dir / "source_manifest.json"
    write_json(manifest_path, manifest)
    return manifest_path


def run(cfg: Any) -> None:
    console = Console()
    project_root = Path(rootutils.find_root(search_from=__file__, indicator=".project-root"))
    work_dir = _resolve_dir(str(cfg.pipeline.work_dir), project_root)
    work_dir.mkdir(parents=True, exist_ok=True)

    required = _required_paths(cfg, project_root)
    overwrite = bool(getattr(cfg.pipeline, "overwrite", False))
    download_enabled = bool(getattr(cfg.pipeline, "download", True))
    records_subdir = str(getattr(cfg.pipeline, "records_subdir", "records500"))

    _print_table(
        console,
        "ECG Digitiser Data Download",
        [
            ("ptbxl_dir", required["ptbxl_dir"]),
            ("ptbxl_plus_dir", required["ptbxl_plus_dir"] or "<disabled>"),
            ("records_input_dir", required["records_input_dir"]),
            ("work_dir", work_dir),
            ("download", download_enabled),
            ("overwrite", overwrite),
        ],
    )

    tracker = StageProgressTracker(
        work_dir=work_dir,
        workflow="download_ecg_digitiser_data",
        stage_names=[
            "download_ptbxl_metadata",
            "download_ptbxl_plus_labels",
            "download_records",
            "validate_inputs",
            "write_manifest",
        ],
        console=console,
        summary_filename="source_manifest.json",
        metadata={
            "records_subdir": records_subdir,
            "download_enabled": download_enabled,
            "overwrite": overwrite,
        },
    )

    download_summary: dict[str, Any] = {
        "work_dir": str(work_dir),
        "download_enabled": download_enabled,
        "overwrite": overwrite,
        "downloads": [],
    }

    if download_enabled:
        required["ptbxl_dir"].mkdir(parents=True, exist_ok=True)
        if required["ptbxl_plus_dir"] is not None:
            required["ptbxl_plus_dir"].mkdir(parents=True, exist_ok=True)

        def download_ptbxl_metadata() -> list[dict[str, Any]]:
            return [
                _download_file(
                    _ptbxl_url(PTBXL_VERSION, "ptbxl_database.csv"),
                    required["ptbxl_database_file"],
                    overwrite=overwrite,
                ),
                _download_file(
                    _ptbxl_url(PTBXL_VERSION, "scp_statements.csv"),
                    required["ptbxl_mapping_file"],
                    overwrite=overwrite,
                ),
            ]

        download_summary["downloads"].extend(
            tracker.run_stage(
                "download_ptbxl_metadata",
                download_ptbxl_metadata,
                detail={"target_dir": required["ptbxl_dir"]},
            )
        )

        if required["sl_database_file"] is not None and required["sl_mapping_file"] is not None:
            def download_ptbxl_plus_labels() -> list[dict[str, Any]]:
                return [
                    _download_file(
                        _ptbxl_plus_url(PTBXL_PLUS_VERSION, "labels/12sl_statements.csv"),
                        required["sl_database_file"],
                        overwrite=overwrite,
                    ),
                    _download_file(
                        _ptbxl_plus_url(PTBXL_PLUS_VERSION, "labels/mapping/12slv23ToSNOMED.csv"),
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

        download_summary["records_download"] = tracker.run_stage(
            "download_records",
            lambda: _download_records(
                records_subdir=records_subdir,
                ptbxl_dir=required["ptbxl_dir"],
                overwrite=overwrite,
            ),
            detail={"records_subdir": records_subdir},
        )
    else:
        tracker.skip_stage("download_ptbxl_metadata", detail="download disabled")
        tracker.skip_stage("download_ptbxl_plus_labels", detail="download disabled")
        tracker.skip_stage("download_records", detail="download disabled")

    tracker.run_stage("validate_inputs", lambda: _assert_required_paths(required))

    manifest_path = tracker.run_stage(
        "write_manifest",
        lambda: _write_manifest(required, work_dir, download_summary),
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
        {"workflow": "download_ecg_digitiser_data", "manifest_path": manifest_path},
        style="green",
        target_console=console,
    )
