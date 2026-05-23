from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pandas as pd
import pytest
import torch
import wfdb

import src.pipeline.prepare_hybrid_ecg_digitiser_data as prep_module


class FakeDigitizeHelper:
    LEAD_LABEL_MAPPING = {"I": 1, "II": 2}
    LONG_SIGNAL_LENGTH_SEC = 10
    FREQUENCY = 500
    Y_SHIFT_RATIO = {"full": 0.5, "I": 0.5, "II": 0.5}

    @staticmethod
    def get_rotation_angle(_np_image):
        return 0.0

    @staticmethod
    def cut_binary(mask_to_use, image_rotated):
        _ = image_rotated
        outputs = {}
        positions = {}
        images = {}
        for lead_name, value in FakeDigitizeHelper.LEAD_LABEL_MAPPING.items():
            binary_mask = torch.where(mask_to_use == value, 1, 0)
            if int(binary_mask.sum()) > 0:
                outputs[lead_name] = binary_mask
                positions[lead_name] = {"y1": 0, "x1": 0}
                images[lead_name] = image_rotated
            else:
                outputs[lead_name] = None
                positions[lead_name] = None
                images[lead_name] = None
        return outputs, positions, images

    @staticmethod
    def vectorise(image_rotated, mask, signal_cropped, sec_per_pixel, mV_per_pixel, y_shift_ratio, lead):
        _ = (image_rotated, mask, signal_cropped, sec_per_pixel, mV_per_pixel, y_shift_ratio)
        if lead == "I":
            return torch.linspace(0.0, 1.0, steps=8)
        return torch.linspace(1.0, 0.0, steps=6)


def _write_png(path: Path, *, size: tuple[int, int] = (16, 16), value: int = 30) -> None:
    Image.fromarray(np.full(size, value, dtype=np.uint8)).save(path)


def test_prepare_hybrid_synthetic_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generated_dir = tmp_path / "generated"
    prepared_dir = tmp_path / "prepared"
    generated_dir.mkdir()
    prepared_dir.mkdir()
    image_path = generated_dir / "sample.png"
    json_path = generated_dir / "sample.json"
    _write_png(image_path, value=80)
    json_path.write_text(
        json.dumps(
            {
                "height": 16,
                "width": 16,
                "leads": [
                    {"lead_name": "I", "plotted_pixels": [[2, 2], [2, 3], [2, 4]]},
                    {"lead_name": "II", "plotted_pixels": [[5, 2], [5, 3], [5, 4]]},
                ],
            }
        ),
        encoding="utf-8",
    )
    wfdb.wrsamp(
        record_name="sample",
        fs=500,
        units=["mV", "mV"],
        sig_name=["I", "II"],
        p_signal=np.stack([np.linspace(0.0, 1.0, 5000), np.linspace(1.0, 0.0, 5000)], axis=1),
        write_dir=str(prepared_dir),
        fmt=["16", "16"],
        adc_gain=[1000.0, 1000.0],
        baseline=[0, 0],
    )

    monkeypatch.setattr(prep_module, "load_digitize_helper_module", lambda repo_dir: FakeDigitizeHelper())

    cfg = prep_module.build_runtime_namespace(
        {
            "source_type": "synthetic_pretrain",
            "repo_dir": str(tmp_path / "repo"),
            "generated_images_dir": str(generated_dir),
            "prepared_records_dir": str(prepared_dir),
            "artifact_dir": str(tmp_path / "artifacts"),
            "work_dir": str(tmp_path / "work"),
            "split_seed": 42,
        }
    )

    prep_module.run(cfg)

    manifest = pd.read_csv(tmp_path / "work" / "manifest.csv")
    assert len(manifest) == 1
    artifact = np.load(manifest.iloc[0]["artifact_path"])
    assert artifact["provisional_waveform"].shape == (12, 5000)
    assert artifact["target_waveform"].shape == (12, 5000)
    assert artifact["target_visibility"].shape == (12, 5000)


def test_prepare_hybrid_extracted_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image_dir = tmp_path / "images"
    points_dir = tmp_path / "csv"
    image_dir.mkdir()
    points_dir.mkdir()
    image_path = image_dir / "case_a.png"
    points_path = points_dir / "case_a.csv"
    extract_preset = tmp_path / "extract.toml"
    _write_png(image_path, value=55)
    points_path.write_text("lead,x,y\nI,1,1\n", encoding="utf-8")
    extract_preset.write_text("name='stub'\n", encoding="utf-8")

    monkeypatch.setattr(prep_module, "load_digitize_helper_module", lambda repo_dir: FakeDigitizeHelper())
    monkeypatch.setattr(prep_module, "load_transform_config", lambda preset_path: {"ok": True})
    monkeypatch.setattr(
        prep_module,
        "recompute_transformed_case",
        lambda image_path, points_csv, config: {
            "image": np.full((16, 16), 100, dtype=np.uint8),
            "points": {
                "I": np.array([[2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=np.float32),
                "II": np.array([[10.0, 2.0], [11.0, 3.0]], dtype=np.float32),
            },
            "input_coordinate_space": "image_space",
        },
    )

    cfg = prep_module.build_runtime_namespace(
        {
            "source_type": "extracted_finetune",
            "repo_dir": str(tmp_path / "repo"),
            "source_image_dir": str(image_dir),
            "source_points_dir": str(points_dir),
            "extract_preset_path": str(extract_preset),
            "artifact_dir": str(tmp_path / "artifacts"),
            "work_dir": str(tmp_path / "work"),
            "split_seed": 42,
        }
    )

    prep_module.run(cfg)

    manifest = pd.read_csv(tmp_path / "work" / "manifest.csv")
    assert len(manifest) == 1
    artifact = np.load(manifest.iloc[0]["artifact_path"])
    assert artifact["provisional_waveform"].shape == (12, 5000)
    assert artifact["target_visibility"].shape == (12, 5000)
    assert float(artifact["target_visibility"][0].sum()) > 0.0
