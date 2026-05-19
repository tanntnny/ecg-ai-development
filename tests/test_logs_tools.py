from __future__ import annotations

import os
import time
from pathlib import Path

import tools.logs as logs


def _write_log(path: Path, content: str, mtime_offset_sec: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    timestamp = time.time() + mtime_offset_sec
    path.chmod(0o644)
    os.utime(path, (timestamp, timestamp))


def test_discover_log_files_returns_newest_first(tmp_path: Path) -> None:
    older = tmp_path / "older.out"
    newer = tmp_path / "newer.out"
    _write_log(older, "old\n", -10)
    _write_log(newer, "new\n", 0)

    files = logs.discover_log_files(tmp_path, "*.out")

    assert [item.path.name for item in files] == ["newer.out", "older.out"]


def test_command_latest_prints_matching_logs(capsys, tmp_path: Path) -> None:
    _write_log(tmp_path / "run-1.out", "alpha\n", -10)
    _write_log(tmp_path / "run-2.out", "beta\n", 0)

    exit_code = logs.main(["latest", "--dir", str(tmp_path), "--pattern", "*.out", "--count", "1"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "run-2.out" in captured.out
    assert "run-1.out" not in captured.out


def test_command_tail_prints_end_of_newest_log(capsys, tmp_path: Path) -> None:
    _write_log(tmp_path / "a.out", "1\n2\n3\n", -10)
    _write_log(tmp_path / "b.out", "x\ny\nz\n", 0)

    exit_code = logs.main(["tail", "--dir", str(tmp_path), "--pattern", "*.out", "--lines", "2"])

    captured = capsys.readouterr()
    assert exit_code == 0
    output_lines = captured.out.splitlines()
    assert output_lines[0].startswith("==> ")
    assert output_lines[-2:] == ["y", "z"]


def test_command_monitor_validates_interval(capsys, tmp_path: Path) -> None:
    exit_code = logs.main(["monitor", "--dir", str(tmp_path), "--interval", "0", "--lines", "10"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "--interval must be greater than 0" in captured.err
