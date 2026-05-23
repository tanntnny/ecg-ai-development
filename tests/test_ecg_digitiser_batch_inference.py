from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pandas as pd
import pytest
import torch

import src.inferences.ecg_digitiser_batch as batch_module


class FakeDigitizeHelper:
    LEAD_LABEL_MAPPING = {"I": 1}
    LONG_SIGNAL_LENGTH_SEC = 10
    FREQUENCY = 2
    Y_SHIFT_RATIO = {"full": 0.5, "I": 0.5}
    SIGNAL_UNITS = "mV"
    FMT = "16"
    ADC_GAIN = 1000
    BASELINE = 0

    @staticmethod
    def get_rotation_angle(_np_image):
        return 0.0

    @staticmethod
    def cut_binary(mask_to_use, image_rotated):
        binary_mask = torch.where(mask_to_use == 1, 1, 0)
        return {"I": binary_mask}, {"I": {"y1": 0, "x1": 0}}, {"I": image_rotated}

    @staticmethod
    def vectorise(image_rotated, mask, signal_cropped, sec_per_pixel, mV_per_pixel, y_shift_ratio, lead):
        _ = (image_rotated, mask, signal_cropped, sec_per_pixel, mV_per_pixel, y_shift_ratio, lead)
        return torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)


def create_png(path: Path, *, value: int) -> None:
    array = np.full((8, 8, 3), value, dtype=np.uint8)
    Image.fromarray(array).save(path)


def test_load_digitize_helper_module_supports_repo_root_config(tmp_path: Path) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "src" / "run").mkdir(parents=True)
    (repo_dir / "config.py").write_text("DATASET_NAME = 'Dataset500_Signals'\n", encoding="utf-8")
    (repo_dir / "src" / "run" / "digitize.py").write_text(
        "from config import DATASET_NAME\n"
        "LOADED_DATASET_NAME = DATASET_NAME\n",
        encoding="utf-8",
    )

    module = batch_module.load_digitize_helper_module(repo_dir)

    assert module.LOADED_DATASET_NAME == "Dataset500_Signals"


def test_batched_inference_writes_summary_and_profiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "src" / "run").mkdir(parents=True)
    (repo_dir / "src" / "run" / "digitize.py").write_text("print('stub')\n", encoding="utf-8")

    input_image_dir = tmp_path / "images"
    input_image_dir.mkdir()
    create_png(input_image_dir / "sample_a.png", value=10)
    create_png(input_image_dir / "sample_b.png", value=40)
    create_png(input_image_dir / "sample_c.png", value=70)

    monkeypatch.setattr(batch_module, "load_digitize_helper_module", lambda repo_dir: FakeDigitizeHelper())
    monkeypatch.setattr(
        batch_module,
        "compute_batch_preflight_table",
        lambda **kwargs: pd.DataFrame(
            [
                {"check": "repo_dir_exists", "ok": True, "value": str(repo_dir), "detail": ""},
                {"check": "nnunet_cli_found", "ok": True, "value": "/usr/bin/nnUNetv2_predict", "detail": ""},
            ]
        ),
    )
    monkeypatch.setattr(batch_module, "query_gpu_snapshot", lambda device_text: {"available": device_text == "cuda"})

    wfdb_calls: list[dict[str, object]] = []

    def fake_write_digitized_record(*, record_id: str, signals, sig_names, output_dir: Path, helper_module) -> None:
        _ = helper_module
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{record_id}.hea").write_text("header\n", encoding="utf-8")
        (output_dir / f"{record_id}.dat").write_bytes(b"wfdb")
        wfdb_calls.append({"record_id": record_id, "shape": tuple(signals.shape), "sig_names": list(sig_names)})

    monkeypatch.setattr(batch_module, "write_digitized_record", fake_write_digitized_record)

    command_calls: list[list[str]] = []

    def fake_run_command(command, cwd=None, env=None, check=True, **kwargs):
        _ = (cwd, env, check, kwargs)
        command_calls.append([str(part) for part in command])
        command_list = [str(part) for part in command]
        input_dir = Path(command_list[command_list.index("-i") + 1])
        output_dir = Path(command_list[command_list.index("-o") + 1])
        part_id = int(command_list[command_list.index("-part_id") + 1])
        num_parts = int(command_list[command_list.index("-num_parts") + 1])
        files = sorted(input_dir.glob("*_0000.png"))
        for path in files[part_id::num_parts]:
            mask = np.zeros((8, 8), dtype=np.uint8)
            mask[2:6, 2:6] = 1
            Image.fromarray(mask).save(output_dir / f"{path.stem[:-5]}.png")
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(batch_module, "run_command", fake_run_command)

    cfg = {
        "repo_dir": str(repo_dir),
        "input_image_dir": str(input_image_dir),
        "work_dir": str(tmp_path / "work"),
        "model_dir": str(tmp_path / "model"),
        "dataset_name": "Dataset500_Signals",
        "trainer_name": "nnUNetTrainer",
        "configuration": "2d",
        "plans_name": "nnUNetPlans",
        "checkpoint_name": "checkpoint_final.pth",
        "images_per_chunk": 2,
        "allow_failures": False,
        "profiling_enabled": True,
        "profiling_mode": "stage+gpu",
        "device": "cuda",
    }

    batch_module.run(cfg, preset_path=tmp_path / "preset.toml")

    work_dir = tmp_path / "work"
    summary = json.loads((work_dir / "run_summary.json").read_text(encoding="utf-8"))
    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    profiling = json.loads((work_dir / "profiling.json").read_text(encoding="utf-8"))

    assert progress["status"] == "completed"
    assert summary["selected_images"] == 3
    assert summary["digitized_images"] == 3
    assert len(command_calls) == 2
    assert len(profiling["segmentation_chunks"]) == 2
    assert profiling["totals"]["successful_digitized_images"] == 3
    assert len(wfdb_calls) == 3
    assert (work_dir / "segmentation_overlay").is_dir()
    assert (work_dir / "segmentation_raw").is_dir()
    assert (work_dir / "digitized").is_dir()


def test_batched_inference_supports_torch_profiler_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "src" / "run").mkdir(parents=True)
    (repo_dir / "src" / "run" / "digitize.py").write_text("print('stub')\n", encoding="utf-8")

    input_image_dir = tmp_path / "images"
    input_image_dir.mkdir()
    create_png(input_image_dir / "sample.png", value=10)

    monkeypatch.setattr(batch_module, "load_digitize_helper_module", lambda repo_dir: FakeDigitizeHelper())
    monkeypatch.setattr(
        batch_module,
        "compute_batch_preflight_table",
        lambda **kwargs: pd.DataFrame([{"check": "ok", "ok": True, "value": "ok", "detail": ""}]),
    )
    monkeypatch.setattr(batch_module, "query_gpu_snapshot", lambda device_text: None)
    monkeypatch.setattr(
        batch_module,
        "write_digitized_record",
        lambda **kwargs: (
            Path(kwargs["output_dir"]).mkdir(parents=True, exist_ok=True),
            (Path(kwargs["output_dir"]) / f'{kwargs["record_id"]}.hea').write_text("header\n", encoding="utf-8"),
            (Path(kwargs["output_dir"]) / f'{kwargs["record_id"]}.dat').write_bytes(b"wfdb"),
        ),
    )
    monkeypatch.setattr(
        batch_module,
        "run_command",
        lambda command, **kwargs: (
            Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(
                Path(command[command.index("-o") + 1]) / "00000_sample.png"
            ),
            SimpleNamespace(returncode=0, stdout="ok\n", stderr=""),
        )[1],
    )

    exported_traces: list[Path] = []

    class FakeProfile:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def export_chrome_trace(self, path: str) -> None:
            trace_path = Path(path)
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text("{}", encoding="utf-8")
            exported_traces.append(trace_path)

    monkeypatch.setattr(batch_module.torch.profiler, "profile", lambda **kwargs: FakeProfile())
    monkeypatch.setattr(batch_module.torch.cuda, "is_available", lambda: False)

    cfg = {
        "repo_dir": str(repo_dir),
        "input_image_dir": str(input_image_dir),
        "work_dir": str(tmp_path / "work"),
        "model_dir": str(tmp_path / "model"),
        "profiling_enabled": True,
        "profiling_mode": "torch",
        "torch_profiler_max_images": 1,
        "allow_failures": False,
    }

    batch_module.run(cfg, preset_path=tmp_path / "preset.toml")

    assert len(exported_traces) == 1
    assert exported_traces[0].is_file()


def test_batched_inference_supports_hybrid_refiner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "src" / "run").mkdir(parents=True)
    (repo_dir / "src" / "run" / "digitize.py").write_text("print('stub')\n", encoding="utf-8")

    input_image_dir = tmp_path / "images"
    input_image_dir.mkdir()
    create_png(input_image_dir / "sample.png", value=10)

    monkeypatch.setattr(batch_module, "load_digitize_helper_module", lambda repo_dir: FakeDigitizeHelper())
    monkeypatch.setattr(
        batch_module,
        "compute_batch_preflight_table",
        lambda **kwargs: pd.DataFrame([{"check": "ok", "ok": True, "value": "ok", "detail": ""}]),
    )
    monkeypatch.setattr(batch_module, "query_gpu_snapshot", lambda device_text: None)
    monkeypatch.setattr(batch_module, "load_hybrid_refiner_bundle", lambda checkpoint_path, device_text: {"ok": True})
    monkeypatch.setattr(
        batch_module,
        "run_hybrid_refiner",
        lambda *, bundle, provisional_waveform, provisional_visibility: (
            np.ones_like(provisional_waveform, dtype=np.float32),
            np.full((provisional_waveform.shape[0],), 0.75, dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        batch_module,
        "run_command",
        lambda command, **kwargs: (
            Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(
                Path(command[command.index("-o") + 1]) / "00000_sample.png"
            ),
            SimpleNamespace(returncode=0, stdout="ok\n", stderr=""),
        )[1],
    )

    cfg = {
        "repo_dir": str(repo_dir),
        "input_image_dir": str(input_image_dir),
        "work_dir": str(tmp_path / "work"),
        "model_dir": str(tmp_path / "model"),
        "profiling_enabled": False,
        "allow_failures": False,
        "hybrid_refiner_checkpoint": str(tmp_path / "hybrid.ckpt"),
    }
    (tmp_path / "hybrid.ckpt").write_text("stub", encoding="utf-8")

    batch_module.run(cfg, preset_path=tmp_path / "preset.toml")

    metadata_dir = tmp_path / "work" / "hybrid_metadata"
    metadata_files = sorted(metadata_dir.glob("*.json"))
    assert len(metadata_files) == 1
    payload = json.loads(metadata_files[0].read_text(encoding="utf-8"))
    assert payload["lead_count"] == 1
    assert payload["leads"][0]["confidence"] == pytest.approx(0.75)
