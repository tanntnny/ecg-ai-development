from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import tools.logs as logs
import tools.monitor as monitor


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


def test_command_monitor_reports_missing_out_and_err_once(capsys, tmp_path: Path, monkeypatch) -> None:
    sleep_calls = {"count": 0}

    def fake_sleep(_: float) -> None:
        sleep_calls["count"] += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(logs.time, "sleep", fake_sleep)

    exit_code = logs.main(["monitor", "--dir", str(tmp_path), "--interval", "1", "--lines", "10"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "[OUT] no *.out files found" in captured.out
    assert "[ERR] no *.err files found" in captured.out
    assert "Stopped monitor." in captured.out


def test_command_monitor_switches_to_newer_out_file(capsys, tmp_path: Path, monkeypatch) -> None:
    old_out = tmp_path / "old.out"
    new_out = tmp_path / "new.out"
    old_err = tmp_path / "old.err"
    _write_log(old_out, "old out\n", -10)
    _write_log(new_out, "new out\n", 0)
    _write_log(old_err, "old err\n", -10)

    sleep_calls = {"count": 0}

    class FakeProcess:
        def __init__(self, command: list[str]) -> None:
            self.command = command
            self.stdout: list[str] = []
            self._terminated = False

        def poll(self) -> int | None:
            return 0 if self._terminated else None

        def terminate(self) -> None:
            self._terminated = True

        def wait(self, timeout: float | None = None) -> int:
            self._terminated = True
            return 0

        def kill(self) -> None:
            self._terminated = True

    class FakeThread:
        def __init__(self, target, args, daemon: bool) -> None:
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self) -> None:
            return None

        def join(self, timeout: float | None = None) -> None:
            return None

    def fake_discover_log_files(log_dir: Path, pattern: str | None = None) -> list[logs.LogFile]:
        if pattern == "*.out":
            chosen = old_out if sleep_calls["count"] == 0 else new_out
            return [logs.LogFile(path=chosen, mtime=chosen.stat().st_mtime, size=chosen.stat().st_size)]
        if pattern == "*.err":
            return [logs.LogFile(path=old_err, mtime=old_err.stat().st_mtime, size=old_err.stat().st_size)]
        return []

    def fake_popen(command: list[str], stdout, stderr, text: bool, bufsize: int) -> FakeProcess:
        return FakeProcess(command)

    def fake_sleep(_: float) -> None:
        sleep_calls["count"] += 1
        if sleep_calls["count"] >= 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(logs, "discover_log_files", fake_discover_log_files)
    monkeypatch.setattr(logs.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(logs.threading, "Thread", FakeThread)
    monkeypatch.setattr(logs.time, "sleep", fake_sleep)

    exit_code = logs.main(["monitor", "--dir", str(tmp_path), "--interval", "1", "--lines", "10"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert f"[OUT] following {old_out}" in captured.out
    assert f"[ERR] following {old_err}" in captured.out
    assert f"[OUT] switching to {new_out}" in captured.out
    assert "Stopped monitor." in captured.out


def test_monitor_module_help_runs() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "tools.monitor", "-h"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "latest modified .out and .err files" in completed.stdout


def test_monitor_module_delegates_to_logs(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_command_monitor(args) -> int:
        captured["dir"] = args.dir
        captured["lines"] = args.lines
        captured["interval"] = args.interval
        return 0

    monkeypatch.setattr(monitor.logs, "command_monitor", fake_command_monitor)

    exit_code = monitor.main(["--dir", str(tmp_path), "--lines", "25", "--interval", "3"])

    assert exit_code == 0
    assert captured == {"dir": str(tmp_path), "lines": 25, "interval": 3.0}


def test_monitor_module_supports_legacy_cat_alias_shape(capsys, tmp_path: Path) -> None:
    older = tmp_path / "older.err"
    newer = tmp_path / "newer.out"
    _write_log(older, "older line\n", -10)
    _write_log(newer, "abcdefghijklmnopqrstuvwxyz\n", 0)

    exit_code = monitor.main(
        ["--dir", str(tmp_path), "--ext", ".err", ".out", "--select", "latest", "--n", "1", "--max-char", "5", "--cat"]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.splitlines() == [
        f"==> {older} <==",
        "older",
        "",
        f"==> {newer} <==",
        "abcde",
    ]


def test_monitor_module_supports_legacy_path_listing(capsys, tmp_path: Path) -> None:
    target = tmp_path / "latest.err"
    _write_log(target, "err line\n", 0)

    exit_code = monitor.main(["--dir", str(tmp_path), "--ext", ".err", "--select", "latest", "--n", "1"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.strip() == str(target)


def test_monitor_module_groups_latest_selection_per_extension(capsys, tmp_path: Path) -> None:
    oldest_err = tmp_path / "oldest.err"
    latest_err = tmp_path / "latest.err"
    oldest_out = tmp_path / "oldest.out"
    latest_out = tmp_path / "latest.out"
    _write_log(oldest_err, "older err\n", -20)
    _write_log(oldest_out, "older out\n", -10)
    _write_log(latest_out, "latest out\n", -5)
    _write_log(latest_err, "latest err\n", 0)

    exit_code = monitor.main(["--dir", str(tmp_path), "--ext", ".err", ".out", "--select", "latest", "--n", "1"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert [line for line in captured.out.splitlines() if line] == [str(latest_err), str(latest_out)]


def test_monitor_module_applies_n_per_extension(capsys, tmp_path: Path) -> None:
    err_one = tmp_path / "one.err"
    err_two = tmp_path / "two.err"
    err_three = tmp_path / "three.err"
    out_one = tmp_path / "one.out"
    out_two = tmp_path / "two.out"
    out_three = tmp_path / "three.out"
    _write_log(err_one, "err one\n", -30)
    _write_log(out_one, "out one\n", -25)
    _write_log(err_two, "err two\n", -20)
    _write_log(out_two, "out two\n", -15)
    _write_log(err_three, "err three\n", -10)
    _write_log(out_three, "out three\n", 0)

    exit_code = monitor.main(["--dir", str(tmp_path), "--ext", ".err", ".out", "--select", "latest", "--n", "2"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert [line for line in captured.out.splitlines() if line] == [
        str(err_three),
        str(err_two),
        str(out_three),
        str(out_two),
    ]


def test_monitor_module_watch_mode_renders_latest_err_and_out(capsys, tmp_path: Path, monkeypatch) -> None:
    latest_err = tmp_path / "latest.err"
    latest_out = tmp_path / "latest.out"
    _write_log(latest_err, "err one\nerr two\n", -5)
    _write_log(latest_out, "out one\nout two\n", 0)

    def fake_system(command: str) -> int:
        assert command == "clear"
        return 0

    def fake_sleep(_: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(monitor.os, "system", fake_system)
    monkeypatch.setattr(monitor.time, "sleep", fake_sleep)

    exit_code = monitor.main(
        [
            "--dir",
            str(tmp_path),
            "--ext",
            ".err",
            ".out",
            "--select",
            "latest",
            "--n",
            "1",
            "--cat",
            "--watch",
            "--lines",
            "1",
            "--interval",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "watching latest selected logs" in captured.out
    assert f"==> {latest_err} <==" in captured.out
    assert f"==> {latest_out} <==" in captured.out
    assert "err two" in captured.out
    assert "out two" in captured.out
    assert "Stopped monitor." in captured.out
