from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.kaggle_submission import (
    KaggleSubmissionError,
    build_kernel_metadata,
    bundle_notebook_submission,
)


def test_build_kernel_metadata_uses_owner_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_KERNEL_OWNER", "demo-owner")

    metadata = build_kernel_metadata(
        {
            "kernel": {
                "owner": "",
                "slug": "demo-slug",
                "title": "Demo Title",
                "dataset_sources": ["owner/dataset"],
            }
        },
        notebook_filename="demo.ipynb",
    )

    assert metadata["id"] == "demo-owner/demo-slug"
    assert metadata["code_file"] == "demo.ipynb"
    assert metadata["dataset_sources"] == ["owner/dataset"]


def test_bundle_notebook_submission_writes_expected_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = tmp_path / "repo"
    notebook_dir = repo_root / "notebooks"
    config_dir = repo_root / "conf" / "kaggle"
    notebook_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)

    notebook_path = notebook_dir / "demo.ipynb"
    notebook_path.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}\n', encoding="utf-8")

    config_path = config_dir / "demo.json"
    config_path.write_text(
        json.dumps(
            {
                "notebook_path": "notebooks/demo.ipynb",
                "bundle_dir": "build/kaggle/demo",
                "kernel": {
                    "owner": "",
                    "slug": "demo-slug",
                    "title": "Demo Title",
                    "dataset_sources": ["owner/dataset"],
                },
                "runtime": {
                    "prepare_preset_path": "conf/presets/prepare.toml",
                    "train_preset_path": "conf/presets/train.toml",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("KAGGLE_KERNEL_OWNER", "demo-owner")
    bundle_dir = bundle_notebook_submission(config_path)

    assert (bundle_dir / "demo.ipynb").is_file()
    metadata = json.loads((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == "demo-owner/demo-slug"
    assert metadata["title"] == "Demo Title"
    summary = json.loads((bundle_dir / "bundle-summary.json").read_text(encoding="utf-8"))
    assert summary["prepare_preset_path"] == "conf/presets/prepare.toml"


def test_bundle_notebook_submission_requires_owner_when_not_configured(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    notebook_dir = repo_root / "notebooks"
    config_dir = repo_root / "conf" / "kaggle"
    notebook_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)

    (notebook_dir / "demo.ipynb").write_text(
        '{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}\n',
        encoding="utf-8",
    )
    config_path = config_dir / "demo.json"
    config_path.write_text(
        json.dumps(
            {
                "notebook_path": "notebooks/demo.ipynb",
                "bundle_dir": "build/kaggle/demo",
                "kernel": {
                    "owner": "",
                    "slug": "demo-slug",
                    "title": "Demo Title",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(KaggleSubmissionError):
        bundle_notebook_submission(config_path)
