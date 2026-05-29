from __future__ import annotations

from pathlib import Path

from utils.logging import _matching_logs


def test_matching_logs_supports_name_glob_pattern(tmp_path: Path) -> None:
    (tmp_path / "ecg-digitiser-infer-batch-inference-5812578.out").write_text("ok", encoding="utf-8")
    (tmp_path / "ecg-digitiser-infer-batch-inference-5812578.err").write_text("ok", encoding="utf-8")
    (tmp_path / "ecg-digitiser-train-smoke-train-123.out").write_text("ok", encoding="utf-8")

    matches = _matching_logs(
        tmp_path,
        extensions={"out", "err"},
        name_pattern="*5812578*",
        name_include=None,
        name_exclude=None,
    )

    assert [path.name for path in matches] == [
        "ecg-digitiser-infer-batch-inference-5812578.err",
        "ecg-digitiser-infer-batch-inference-5812578.out",
    ]


def test_matching_logs_combines_name_pattern_with_include_and_exclude(tmp_path: Path) -> None:
    (tmp_path / "job-5812578.out").write_text("ok", encoding="utf-8")
    (tmp_path / "job-5812578.err").write_text("ok", encoding="utf-8")
    (tmp_path / "job-5812578-debug.out").write_text("ok", encoding="utf-8")

    matches = _matching_logs(
        tmp_path,
        extensions={"out", "err"},
        name_pattern="*5812578*",
        name_include="job-",
        name_exclude="debug",
    )

    assert [path.name for path in matches] == [
        "job-5812578.err",
        "job-5812578.out",
    ]
