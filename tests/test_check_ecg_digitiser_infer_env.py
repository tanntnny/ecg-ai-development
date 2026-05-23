from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import src.check_ecg_digitiser_infer_env as check_module


def test_check_infer_env_succeeds_when_inputs_and_preflight_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "src" / "run").mkdir(parents=True)
    (repo_dir / "src" / "run" / "digitize.py").write_text("print('stub')\n", encoding="utf-8")

    input_image_dir = tmp_path / "images"
    input_image_dir.mkdir()

    monkeypatch.setattr(check_module, "load_digitize_helper_module", lambda repo_dir: object())
    monkeypatch.setattr(
        check_module,
        "compute_batch_preflight_table",
        lambda **kwargs: pd.DataFrame([{"check": "ok", "ok": True, "value": "ok", "detail": ""}]),
    )

    check_module.run(
        {
            "repo_dir": str(repo_dir),
            "input_image_dir": str(input_image_dir),
            "work_dir": str(tmp_path / "work"),
            "model_dir": str(tmp_path / "model"),
        },
        preset_path=tmp_path / "preset.toml",
    )


def test_check_infer_env_reports_missing_input_dir(tmp_path: Path) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    repo_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="Input image dir"):
        check_module.run(
            {
                "repo_dir": str(repo_dir),
                "input_image_dir": str(tmp_path / "missing-images"),
                "work_dir": str(tmp_path / "work"),
                "model_dir": str(tmp_path / "model"),
            },
            preset_path=tmp_path / "preset.toml",
        )
