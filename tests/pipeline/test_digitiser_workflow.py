from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

import src.pipeline.download_ecg_digitiser_data as download_module
import src.pipeline.download_ecg_digitiser_data_kaggle as kaggle_download_module
from src.pipeline.ecg_digitiser_dataset import (
    create_nnunet_dataset,
    densify_plotted_pixels,
    prepare_ptbxl_records,
)
from src.pipeline.prepare_ecg_digitiser_data import build_generator_command


def _write_sample_header(record_dir: Path, record_name: str) -> None:
    header = "\n".join(
        [
            f"{record_name} 2 500 1000",
            f"{record_name}.dat 16 1000/mV 0 0 0 0 I",
            f"{record_name}.dat 16 1000/mV 0 0 0 0 II",
            "",
        ]
    )
    (record_dir / f"{record_name}.hea").write_text(header, encoding="utf-8")
    (record_dir / f"{record_name}.dat").write_bytes(b"1234")


def test_download_ecg_digitiser_data_writes_manifest(tmp_path: Path, monkeypatch) -> None:
    ptbxl_dir = tmp_path / "ptb-xl"
    ptbxl_plus_dir = tmp_path / "ptb-xl-plus"
    work_dir = tmp_path / "outputs"

    def fake_download_file(url: str, target_path: Path, overwrite: bool) -> dict[str, object]:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(f"downloaded from {url}\n", encoding="utf-8")
        return {"url": url, "target_path": str(target_path), "downloaded": True}

    def fake_download_records(records_subdir: str, ptbxl_dir: Path, overwrite: bool) -> dict[str, object]:
        record_dir = ptbxl_dir / records_subdir
        record_dir.mkdir(parents=True, exist_ok=True)
        return {
            "dataset": "ptb-xl",
            "dataset_version": "1.0.3",
            "records_subdir": records_subdir,
            "record_count": 1,
            "records": [f"{records_subdir}/00000/00001_hr"],
            "target_dir": str(ptbxl_dir),
        }

    monkeypatch.setattr(download_module, "_download_file", fake_download_file)
    monkeypatch.setattr(download_module, "_download_records", fake_download_records)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            ptbxl_dir=str(ptbxl_dir),
            ptbxl_plus_dir=str(ptbxl_plus_dir),
            records_subdir="records500",
            work_dir=str(work_dir),
            download=True,
            overwrite=False,
        )
    )

    download_module.run(cfg)

    manifest = json.loads((work_dir / "source_manifest.json").read_text(encoding="utf-8"))
    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    assert manifest["validated"] is True
    assert manifest["records_input_dir"] == str((ptbxl_dir / "records500").resolve())
    assert manifest["download_summary"]["download_enabled"] is True
    assert manifest["download_summary"]["records_download"]["record_count"] == 1
    assert progress["status"] == "completed"
    assert [stage["name"] for stage in progress["stages"]] == [
        "download_ptbxl_metadata",
        "download_ptbxl_plus_labels",
        "download_records",
        "validate_inputs",
        "write_manifest",
    ]


def test_download_ecg_digitiser_data_allows_ptbxl_only_manifest(tmp_path: Path, monkeypatch) -> None:
    ptbxl_dir = tmp_path / "ptb-xl"
    work_dir = tmp_path / "outputs"

    def fake_download_file(url: str, target_path: Path, overwrite: bool) -> dict[str, object]:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(f"downloaded from {url}\n", encoding="utf-8")
        return {"url": url, "target_path": str(target_path), "downloaded": True}

    def fake_download_records(records_subdir: str, ptbxl_dir: Path, overwrite: bool) -> dict[str, object]:
        record_dir = ptbxl_dir / records_subdir
        record_dir.mkdir(parents=True, exist_ok=True)
        return {
            "dataset": "ptb-xl",
            "dataset_version": "1.0.3",
            "records_subdir": records_subdir,
            "record_count": 1,
            "records": [f"{records_subdir}/00000/00001_hr"],
            "target_dir": str(ptbxl_dir),
        }

    monkeypatch.setattr(download_module, "_download_file", fake_download_file)
    monkeypatch.setattr(download_module, "_download_records", fake_download_records)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            ptbxl_dir=str(ptbxl_dir),
            ptbxl_plus_dir="",
            records_subdir="records500",
            work_dir=str(work_dir),
            download=True,
            overwrite=False,
        )
    )

    download_module.run(cfg)

    manifest = json.loads((work_dir / "source_manifest.json").read_text(encoding="utf-8"))
    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    assert manifest["validated"] is True
    assert manifest["ptbxl_plus_dir"] is None
    assert manifest["sl_database_file"] is None
    assert manifest["sl_mapping_file"] is None
    assert len(manifest["download_summary"]["downloads"]) == 2
    stage_status = {stage["name"]: stage["status"] for stage in progress["stages"]}
    assert stage_status["download_ptbxl_plus_labels"] == "skipped"


def test_filter_record_index_keeps_only_requested_subdir() -> None:
    record_index = [
        "records100/00000/00001_lr",
        "records500/00000/00001_hr",
        "records500/00000/00002_hr",
        "records100/00000/00003_lr",
    ]

    selected = download_module._filter_record_index(record_index, "records500")

    assert selected == [
        "records500/00000/00001_hr",
        "records500/00000/00002_hr",
    ]


def test_download_records_calls_wfdb_with_explicit_filtered_records(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    class FakeWfdb:
        @staticmethod
        def dl_database(db_dir, dl_dir, records="all", annotators="all", keep_subdirs=True, overwrite=False):
            calls["db_dir"] = db_dir
            calls["dl_dir"] = dl_dir
            calls["records"] = records
            calls["annotators"] = annotators
            calls["keep_subdirs"] = keep_subdirs
            calls["overwrite"] = overwrite

    monkeypatch.setitem(__import__("sys").modules, "wfdb", FakeWfdb)
    monkeypatch.setattr(
        download_module,
        "_fetch_ptbxl_record_index",
        lambda: [
            "records100/00000/00001_lr",
            "records500/00000/00001_hr",
            "records500/00000/00002_hr",
        ],
    )

    summary = download_module._download_records("records500", tmp_path / "ptb-xl", overwrite=False)

    assert calls["db_dir"] == "ptb-xl"
    assert calls["records"] == [
        "records500/00000/00001_hr",
        "records500/00000/00002_hr",
    ]
    assert calls["annotators"] is None
    assert calls["keep_subdirs"] is True
    assert calls["overwrite"] is False
    assert summary["dataset"] == "ptb-xl"
    assert summary["dataset_version"] == download_module.PTBXL_VERSION
    assert summary["records_subdir"] == "records500"
    assert summary["record_count"] == 2


def _write_sample_ptbxl_dataset(dataset_root: Path, record_name: str = "00001_hr") -> None:
    records_dir = dataset_root / "records500" / "00000"
    records_dir.mkdir(parents=True, exist_ok=True)
    _write_sample_header(records_dir, record_name)
    (dataset_root / "ptbxl_database.csv").write_text("ecg_id,recording_date,age,sex,height,weight,scp_codes\n", encoding="utf-8")
    (dataset_root / "scp_statements.csv").write_text("code,diagnostic,diagnostic_class\n", encoding="utf-8")


def test_download_ecg_digitiser_data_kaggle_writes_manifest(tmp_path: Path, monkeypatch) -> None:
    ptbxl_dir = tmp_path / "ptb-xl"
    ptbxl_plus_dir = tmp_path / "ptb-xl-plus"
    work_dir = tmp_path / "outputs"

    def fake_download_file(url: str, target_path: Path, overwrite: bool) -> dict[str, object]:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(f"downloaded from {url}\n", encoding="utf-8")
        return {"url": url, "target_path": str(target_path), "downloaded": True}

    def fake_run(command: list[str], check: bool, env: dict[str, str]) -> None:
        download_dir = Path(command[command.index("-p") + 1])
        dataset_root = download_dir / kaggle_download_module.EXPECTED_DATASET_ROOT
        _write_sample_ptbxl_dataset(dataset_root)

    monkeypatch.setattr(kaggle_download_module.physio_download_module, "_download_file", fake_download_file)
    monkeypatch.setattr(kaggle_download_module.shutil, "which", lambda name: "/usr/bin/kaggle")
    monkeypatch.setattr(kaggle_download_module.subprocess, "run", fake_run)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle-config"))

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            ptbxl_dir=str(ptbxl_dir),
            ptbxl_plus_dir=str(ptbxl_plus_dir),
            records_subdir="records500",
            work_dir=str(work_dir),
            download=True,
            overwrite=False,
        )
    )

    kaggle_download_module.run(cfg)

    manifest = json.loads((work_dir / "source_manifest.json").read_text(encoding="utf-8"))
    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    assert manifest["validated"] is True
    assert manifest["records_input_dir"] == str((ptbxl_dir / "records500").resolve())
    assert manifest["download_summary"]["source"] == "kaggle"
    assert manifest["download_summary"]["records_download"]["record_count"] == 1
    assert (ptbxl_dir / "records500" / "00000" / "00001_hr.dat").is_file()
    assert progress["status"] == "completed"
    assert [stage["name"] for stage in progress["stages"]] == [
        "download_ptbxl_from_kaggle",
        "download_ptbxl_plus_labels",
        "validate_inputs",
        "write_manifest",
    ]


def test_download_ecg_digitiser_data_kaggle_creates_temp_config_from_env(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(command: list[str], check: bool, env: dict[str, str]) -> None:
        config_dir = Path(env["KAGGLE_CONFIG_DIR"])
        captured["config"] = json.loads((config_dir / "kaggle.json").read_text(encoding="utf-8"))
        download_dir = Path(command[command.index("-p") + 1])
        dataset_root = download_dir / kaggle_download_module.EXPECTED_DATASET_ROOT
        _write_sample_ptbxl_dataset(dataset_root)

    monkeypatch.setattr(kaggle_download_module.shutil, "which", lambda name: "/usr/bin/kaggle")
    monkeypatch.setattr(kaggle_download_module.subprocess, "run", fake_run)
    monkeypatch.delenv("KAGGLE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("KAGGLE_USERNAME", "demo-user")
    monkeypatch.setenv("KAGGLE_KEY", "demo-key")

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            ptbxl_dir=str(tmp_path / "ptb-xl"),
            ptbxl_plus_dir="",
            records_subdir="records500",
            work_dir=str(tmp_path / "outputs"),
            download=True,
            overwrite=False,
        )
    )

    kaggle_download_module.run(cfg)

    assert captured["config"] == {"username": "demo-user", "key": "demo-key"}


def test_download_ecg_digitiser_data_kaggle_reuses_existing_layout(tmp_path: Path, monkeypatch) -> None:
    ptbxl_dir = tmp_path / "ptb-xl"
    _write_sample_ptbxl_dataset(ptbxl_dir)

    def fail_run(command: list[str], check: bool, env: dict[str, str]) -> None:
        raise AssertionError("Kaggle CLI should not run when reusing an existing layout.")

    monkeypatch.setattr(kaggle_download_module.shutil, "which", lambda name: "/usr/bin/kaggle")
    monkeypatch.setattr(kaggle_download_module.subprocess, "run", fail_run)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            ptbxl_dir=str(ptbxl_dir),
            ptbxl_plus_dir="",
            records_subdir="records500",
            work_dir=str(tmp_path / "outputs"),
            download=True,
            overwrite=False,
        )
    )

    kaggle_download_module.run(cfg)

    manifest = json.loads((tmp_path / "outputs" / "source_manifest.json").read_text(encoding="utf-8"))
    assert manifest["download_summary"]["records_download"]["downloaded"] is False
    assert manifest["download_summary"]["records_download"]["reused_existing"] is True


def test_download_ecg_digitiser_data_kaggle_requires_auth(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(kaggle_download_module.shutil, "which", lambda name: "/usr/bin/kaggle")
    monkeypatch.delenv("KAGGLE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            ptbxl_dir=str(tmp_path / "ptb-xl"),
            ptbxl_plus_dir="",
            records_subdir="records500",
            work_dir=str(tmp_path / "outputs"),
            download=True,
            overwrite=False,
        )
    )

    with pytest.raises(kaggle_download_module.KaggleDownloadError, match="Kaggle credentials are not configured"):
        kaggle_download_module.run(cfg)


def test_prepare_ptbxl_records_enriches_headers(tmp_path: Path) -> None:
    input_dir = tmp_path / "records500" / "00000"
    input_dir.mkdir(parents=True)
    _write_sample_header(input_dir, "00001_hr")

    ptbxl_database = tmp_path / "ptbxl_database.csv"
    pd.DataFrame(
        [
            {
                "ecg_id": 1,
                "recording_date": "2020-01-02 03:04:05",
                "age": 52,
                "sex": 0,
                "height": 175,
                "weight": 80,
                "scp_codes": '{"NORM": 100, "PAC": 100}',
            }
        ]
    ).to_csv(ptbxl_database, index=False)
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    pd.DataFrame([{"code": "NORM", "diagnostic": 1, "diagnostic_class": "NORM"}]).set_index("code").to_csv(ptbxl_mapping)
    sl_database = tmp_path / "12sl_statements.csv"
    pd.DataFrame([{"ecg_id": 1, "statements": "[]"}]).to_csv(sl_database, index=False)
    sl_mapping = tmp_path / "12slv23ToSNOMED.csv"
    pd.DataFrame([{"StatementNumber": 821, "Acronym": "AMI"}]).to_csv(sl_mapping, index=False)

    output_dir = tmp_path / "prepared"
    summary = prepare_ptbxl_records(
        input_folder=tmp_path / "records500",
        ptbxl_database_file=ptbxl_database,
        ptbxl_mapping_file=ptbxl_mapping,
        sl_database_file=sl_database,
        sl_mapping_file=sl_mapping,
        output_folder=output_dir,
    )

    header_text = (output_dir / "00000" / "00001_hr.hea").read_text(encoding="utf-8")
    assert summary["record_count"] == 1
    assert "# Age: 52" in header_text
    assert "# Sex: Male" in header_text
    assert "# Labels: NORM, PAC" in header_text


def test_prepare_ptbxl_records_works_without_ptbxl_plus(tmp_path: Path) -> None:
    input_dir = tmp_path / "records500" / "00000"
    input_dir.mkdir(parents=True)
    _write_sample_header(input_dir, "00001_hr")

    ptbxl_database = tmp_path / "ptbxl_database.csv"
    pd.DataFrame(
        [
            {
                "ecg_id": 1,
                "recording_date": "2020-01-02 03:04:05",
                "age": 52,
                "sex": 0,
                "height": 175,
                "weight": 80,
                "scp_codes": '{"MI": 100}',
            }
        ]
    ).to_csv(ptbxl_database, index=False)
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    pd.DataFrame([{"code": "MI", "diagnostic": 1, "diagnostic_class": "MI"}]).set_index("code").to_csv(ptbxl_mapping)

    output_dir = tmp_path / "prepared"
    summary = prepare_ptbxl_records(
        input_folder=tmp_path / "records500",
        ptbxl_database_file=ptbxl_database,
        ptbxl_mapping_file=ptbxl_mapping,
        sl_database_file=None,
        sl_mapping_file=None,
        output_folder=output_dir,
    )

    header_text = (output_dir / "00000" / "00001_hr.hea").read_text(encoding="utf-8")
    assert summary["record_count"] == 1
    assert summary["available_record_count"] == 1
    assert summary["used_ptbxl_plus"] is False
    assert "# Labels: MI" in header_text


def test_prepare_ptbxl_records_respects_max_records(tmp_path: Path) -> None:
    input_dir = tmp_path / "records500" / "00000"
    input_dir.mkdir(parents=True)
    _write_sample_header(input_dir, "00001_hr")
    _write_sample_header(input_dir, "00002_hr")

    ptbxl_database = tmp_path / "ptbxl_database.csv"
    pd.DataFrame(
        [
            {
                "ecg_id": 1,
                "recording_date": "2020-01-02 03:04:05",
                "age": 52,
                "sex": 0,
                "height": 175,
                "weight": 80,
                "scp_codes": '{"NORM": 100}',
            },
            {
                "ecg_id": 2,
                "recording_date": "2020-01-03 03:04:05",
                "age": 61,
                "sex": 1,
                "height": 168,
                "weight": 67,
                "scp_codes": '{"MI": 100}',
            },
        ]
    ).to_csv(ptbxl_database, index=False)
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    pd.DataFrame(
        [
            {"code": "NORM", "diagnostic": 1, "diagnostic_class": "NORM"},
            {"code": "MI", "diagnostic": 1, "diagnostic_class": "MI"},
        ]
    ).set_index("code").to_csv(ptbxl_mapping)

    output_dir = tmp_path / "prepared"
    summary = prepare_ptbxl_records(
        input_folder=tmp_path / "records500",
        ptbxl_database_file=ptbxl_database,
        ptbxl_mapping_file=ptbxl_mapping,
        sl_database_file=None,
        sl_mapping_file=None,
        output_folder=output_dir,
        max_records=1,
    )

    assert summary["available_record_count"] == 2
    assert summary["record_count"] == 1
    assert summary["max_records"] == 1
    assert (output_dir / "00000" / "00001_hr.hea").is_file()
    assert not (output_dir / "00000" / "00002_hr.hea").exists()


def test_prepare_ptbxl_records_reports_progress(tmp_path: Path) -> None:
    input_dir = tmp_path / "records500" / "00000"
    input_dir.mkdir(parents=True)
    _write_sample_header(input_dir, "00001_hr")

    ptbxl_database = tmp_path / "ptbxl_database.csv"
    pd.DataFrame(
        [
            {
                "ecg_id": 1,
                "recording_date": "2020-01-02 03:04:05",
                "age": 52,
                "sex": 0,
                "height": 175,
                "weight": 80,
                "scp_codes": '{"NORM": 100}',
            }
        ]
    ).to_csv(ptbxl_database, index=False)
    ptbxl_mapping = tmp_path / "scp_statements.csv"
    pd.DataFrame([{"code": "NORM", "diagnostic": 1, "diagnostic_class": "NORM"}]).set_index("code").to_csv(ptbxl_mapping)

    events: list[dict[str, object]] = []
    prepare_ptbxl_records(
        input_folder=tmp_path / "records500",
        ptbxl_database_file=ptbxl_database,
        ptbxl_mapping_file=ptbxl_mapping,
        sl_database_file=None,
        sl_mapping_file=None,
        output_folder=tmp_path / "prepared",
        progress_callback=events.append,
    )

    assert events
    assert events[-1]["stage"] == "prepare_ptbxl_records"
    assert events[-1]["completed"] == 1
    assert events[-1]["total"] == 1


def test_densify_plotted_pixels_adds_dense_key(tmp_path: Path) -> None:
    sample_json = tmp_path / "sample.json"
    sample_json.write_text(
        json.dumps(
            {
                "height": 10,
                "width": 10,
                "full_mode_lead": "II",
                "leads": [{"lead_name": "I", "plotted_pixels": [[0, 0], [2, 2]], "start_sample": 0, "end_sample": 10}],
            }
        ),
        encoding="utf-8",
    )

    summary = densify_plotted_pixels(folder=tmp_path, resample_factor=3)

    updated = json.loads(sample_json.read_text(encoding="utf-8"))
    assert summary["json_files_processed"] == 1
    assert summary["num_workers"] == 1
    assert len(updated["leads"][0]["dense_plotted_pixels"]) == 3


def test_densify_plotted_pixels_supports_parallel_workers(tmp_path: Path) -> None:
    for index in range(3):
        sample_json = tmp_path / f"sample_{index}.json"
        sample_json.write_text(
            json.dumps(
                {
                    "height": 10,
                    "width": 10,
                    "full_mode_lead": "II",
                    "leads": [{"lead_name": "I", "plotted_pixels": [[0, 0], [2, 2]], "start_sample": 0, "end_sample": 10}],
                }
            ),
            encoding="utf-8",
        )

    summary = densify_plotted_pixels(folder=tmp_path, resample_factor=3, num_workers=2)

    assert summary["json_files_processed"] == 3
    assert summary["num_workers"] == 2
    for sample_json in sorted(tmp_path.glob("*.json")):
        updated = json.loads(sample_json.read_text(encoding="utf-8"))
        assert len(updated["leads"][0]["dense_plotted_pixels"]) == 3


def test_create_nnunet_dataset_writes_images_labels_and_dataset_json(tmp_path: Path) -> None:
    input_dir = tmp_path / "generated"
    input_dir.mkdir()
    image_name = "00001_hr_0000.png"
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(input_dir / image_name)
    (input_dir / "00001_hr_0000.hea").write_text("00001_hr 1 500 1000\n", encoding="utf-8")
    (input_dir / "00001_hr_0000.dat").write_bytes(b"12")
    (input_dir / "00001_hr_0000.json").write_text(
        json.dumps(
            {
                "height": 8,
                "width": 8,
                "full_mode_lead": "II",
                "rotate": 0,
                "leads": [
                    {
                        "lead_name": "I",
                        "plotted_pixels": [[1, 1], [1, 2]],
                        "dense_plotted_pixels": [[1, 1], [1, 2]],
                        "start_sample": 0,
                        "end_sample": 10,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    database_file = tmp_path / "ptbxl_database.csv"
    pd.DataFrame([{"ecg_id": 1, "strat_fold": 1}]).to_csv(database_file, index=False)

    output_dir = tmp_path / "Dataset500_Signals"
    summary = create_nnunet_dataset(
        input_data=input_dir,
        database_file=database_file,
        output_folder=output_dir,
        move=False,
        mask=True,
        mask_multilabel=True,
        rgba_to_rgb=True,
        rgb_to_gray=True,
        gray_to_rgb=False,
        rotate_image=False,
        plotted_pixels_key="dense_plotted_pixels",
        no_split=False,
    )

    assert summary["num_training_images"] == 1
    assert summary["num_workers"] == 1
    assert (output_dir / "imagesTr" / image_name).is_file()
    assert (output_dir / "labelsTr" / "00001_hr.png").is_file()
    assert Image.open(output_dir / "imagesTr" / image_name).mode == "L"
    assert Image.open(output_dir / "labelsTr" / "00001_hr.png").mode == "L"
    dataset_json = json.loads((output_dir / "dataset.json").read_text(encoding="utf-8"))
    assert dataset_json["labels"]["I"] == 1
    assert summary["validation"]["validated_image_channels"] == 1
    assert summary["validation"]["validated_label_channels"] == 1


def test_create_nnunet_dataset_supports_parallel_workers(tmp_path: Path) -> None:
    input_dir = tmp_path / "generated"
    input_dir.mkdir()
    for ecg_id in ("00001", "00002"):
        image_name = f"{ecg_id}_hr_0000.png"
        Image.new("RGB", (8, 8), color=(255, 255, 255)).save(input_dir / image_name)
        (input_dir / f"{ecg_id}_hr_0000.hea").write_text(f"{ecg_id}_hr 1 500 1000\n", encoding="utf-8")
        (input_dir / f"{ecg_id}_hr_0000.dat").write_bytes(b"12")
        (input_dir / f"{ecg_id}_hr_0000.json").write_text(
            json.dumps(
                {
                    "height": 8,
                    "width": 8,
                    "full_mode_lead": "II",
                    "rotate": 0,
                    "leads": [
                        {
                            "lead_name": "I",
                            "plotted_pixels": [[1, 1], [1, 2]],
                            "dense_plotted_pixels": [[1, 1], [1, 2]],
                            "start_sample": 0,
                            "end_sample": 10,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    database_file = tmp_path / "ptbxl_database.csv"
    pd.DataFrame([{"ecg_id": 1, "strat_fold": 1}, {"ecg_id": 2, "strat_fold": 9}]).to_csv(database_file, index=False)

    output_dir = tmp_path / "Dataset500_Signals"
    summary = create_nnunet_dataset(
        input_data=input_dir,
        database_file=database_file,
        output_folder=output_dir,
        move=False,
        mask=True,
        mask_multilabel=True,
        rgba_to_rgb=True,
        rgb_to_gray=True,
        gray_to_rgb=False,
        rotate_image=False,
        plotted_pixels_key="dense_plotted_pixels",
        no_split=False,
        num_workers=2,
    )

    assert summary["num_training_images"] == 1
    assert summary["num_validation_images"] == 1
    assert summary["num_workers"] == 2
    assert (output_dir / "imagesTr" / "00001_hr_0000.png").is_file()
    assert (output_dir / "imagesTv" / "00002_hr_0000.png").is_file()
    assert (output_dir / "labelsTr" / "00001_hr.png").is_file()
    assert (output_dir / "labelsTv" / "00002_hr.png").is_file()


def test_create_nnunet_dataset_rejects_rgb_images_for_single_channel_dataset(tmp_path: Path) -> None:
    input_dir = tmp_path / "generated"
    input_dir.mkdir()
    image_name = "00001_hr_0000.png"
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(input_dir / image_name)
    (input_dir / "00001_hr_0000.hea").write_text("00001_hr 1 500 1000\n", encoding="utf-8")
    (input_dir / "00001_hr_0000.dat").write_bytes(b"12")
    (input_dir / "00001_hr_0000.json").write_text(
        json.dumps(
            {
                "height": 8,
                "width": 8,
                "full_mode_lead": "II",
                "rotate": 0,
                "leads": [
                    {
                        "lead_name": "I",
                        "plotted_pixels": [[1, 1], [1, 2]],
                        "dense_plotted_pixels": [[1, 1], [1, 2]],
                        "start_sample": 0,
                        "end_sample": 10,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    database_file = tmp_path / "ptbxl_database.csv"
    pd.DataFrame([{"ecg_id": 1, "strat_fold": 1}]).to_csv(database_file, index=False)

    output_dir = tmp_path / "Dataset500_Signals"
    with pytest.raises(RuntimeError, match="rgb_to_gray = true"):
        create_nnunet_dataset(
            input_data=input_dir,
            database_file=database_file,
            output_folder=output_dir,
            move=False,
            mask=True,
            mask_multilabel=True,
            rgba_to_rgb=True,
            rgb_to_gray=False,
            gray_to_rgb=False,
            rotate_image=False,
            plotted_pixels_key="dense_plotted_pixels",
            no_split=False,
        )


def test_build_generator_command_uses_expected_shape(tmp_path: Path) -> None:
    command = build_generator_command(
        generator_python="python3",
        input_dir=tmp_path / "in",
        output_dir=tmp_path / "out",
        extra_args=["--print_header", "--store_config", "2"],
    )

    assert command[:4] == ["python3", "gen_ecg_images_from_data_batch.py", "-i", str(tmp_path / "in")]
    assert command[-3:] == ["--print_header", "--store_config", "2"]
