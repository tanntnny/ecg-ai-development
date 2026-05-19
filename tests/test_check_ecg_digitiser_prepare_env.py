from __future__ import annotations

from pathlib import Path

import pytest

import src.check_ecg_digitiser_prepare_env as check_module


def test_check_prepare_env_succeeds_without_scispacy_requirement(tmp_path: Path) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)

    cfg = {
        "repo_dir": str(repo_dir),
        "generator_python": "python",
        "generator": {"args": ["--print_header"]},
    }

    check_module.run(cfg, preset_path=tmp_path / "preset.toml")


def test_check_prepare_env_reports_missing_scispacy_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "ecg-image-generator").mkdir(parents=True)

    monkeypatch.setattr(
        check_module,
        "ensure_generator_prerequisites",
        lambda generator_python, generator_args: (_ for _ in ()).throw(
            RuntimeError("INSTALL_SCISPACY_MODEL=1")
        ),
    )

    cfg = {
        "repo_dir": str(repo_dir),
        "generator_python": "python",
        "generator": {"args": ["--fully_random"]},
    }

    with pytest.raises(RuntimeError, match="INSTALL_SCISPACY_MODEL=1"):
        check_module.run(cfg, preset_path=tmp_path / "preset.toml")


def test_check_prepare_env_reports_missing_generator_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="git submodule update --init --recursive"):
        check_module.run(
            {
                "repo_dir": str(tmp_path / "external" / "ECG-Digitiser"),
                "generator_python": "python",
                "generator": {"args": []},
            },
            preset_path=tmp_path / "preset.toml",
        )
