from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.logs import LogFile, filter_log_files


def _log(path: Path) -> LogFile:
    return LogFile(path=path, mtime=0.0, size=0)


def test_filter_log_files_supports_name_glob_pattern(tmp_path: Path) -> None:
    files = [
        _log(tmp_path / "ecg-digitiser-infer-batch-inference-5812578.err"),
        _log(tmp_path / "ecg-digitiser-infer-batch-inference-5812578.out"),
        _log(tmp_path / "ecg-digitiser-train-smoke-train-123.out"),
    ]

    matches = filter_log_files(files, "*5812578*")

    assert [path.path.name for path in matches] == [
        "ecg-digitiser-infer-batch-inference-5812578.err",
        "ecg-digitiser-infer-batch-inference-5812578.out",
    ]


def test_filter_log_files_returns_all_when_name_pattern_missing(tmp_path: Path) -> None:
    files = [
        _log(tmp_path / "job-1.out"),
        _log(tmp_path / "job-2.err"),
    ]

    matches = filter_log_files(files, None)

    assert [path.path.name for path in matches] == ["job-1.out", "job-2.err"]
