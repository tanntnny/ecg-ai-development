from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import src.check_ecg_digitiser_finetune_v2_env as check_module


def test_check_finetune_v2_env_succeeds_when_sources_and_clis_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_dir = tmp_path / "images"
    points_dir = tmp_path / "csv"
    image_dir.mkdir()
    points_dir.mkdir()
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L").save(image_dir / "sample.png")
    (points_dir / "sample.csv").write_text("lead,x,y\nI,1,1\n", encoding="utf-8")
    extract_preset = tmp_path / "extract.toml"
    extract_preset.write_text("[extract_ecg]\n", encoding="utf-8")
    pretrained = tmp_path / "checkpoint_best.pth"
    pretrained.write_text("weights", encoding="utf-8")
    nnunet_dir = tmp_path / "external" / "ECG-Digitiser" / "nnUNet"
    nnunet_dir.mkdir(parents=True)

    monkeypatch.setattr(check_module, "default_python", lambda: "python")
    monkeypatch.setattr(check_module, "missing_nnunet_clis", lambda required_clis: [])
    monkeypatch.setattr(check_module, "validate_nnunet_trainer_available", lambda cfg, project_root: object)

    check_module.run(
        {
            "source_image_dir": str(image_dir),
            "source_points_dir": str(points_dir),
            "extract_preset_path": str(extract_preset),
        },
        {
            "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
            "pretrained_weights": str(pretrained),
            "run_find_best_configuration": False,
        },
        preset_path=tmp_path / "preset.toml",
    )


def test_check_finetune_v2_env_reports_missing_pretrained_weights(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    points_dir = tmp_path / "csv"
    image_dir.mkdir()
    points_dir.mkdir()
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L").save(image_dir / "sample.png")
    (points_dir / "sample.csv").write_text("lead,x,y\nI,1,1\n", encoding="utf-8")
    extract_preset = tmp_path / "extract.toml"
    extract_preset.write_text("[extract_ecg]\n", encoding="utf-8")
    (tmp_path / "external" / "ECG-Digitiser" / "nnUNet").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="Pretrained weights not found"):
        check_module.run(
            {
                "source_image_dir": str(image_dir),
                "source_points_dir": str(points_dir),
                "extract_preset_path": str(extract_preset),
            },
            {
                "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
                "pretrained_weights": str(tmp_path / "missing.pth"),
                "run_find_best_configuration": False,
            },
            preset_path=tmp_path / "preset.toml",
        )
