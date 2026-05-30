from __future__ import annotations

from datetime import datetime, timezone
import json
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from utils.logging import print_kv


def normalize_path(raw_value: str | Path | None, base_dir: Path) -> Path | None:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def natural_sort_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _coerce_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_coerce_json_value(item) for item in value]
    return str(value)


def _merge_json_value(current: Any, update: Any) -> Any:
    if isinstance(current, dict) and isinstance(update, dict):
        merged = dict(current)
        for key, value in update.items():
            merged[str(key)] = _merge_json_value(merged.get(str(key)), value)
        return merged
    return _coerce_json_value(update)


class StageProgressTracker:
    def __init__(
        self,
        *,
        work_dir: Path,
        workflow: str,
        stage_names: list[str],
        console: Any | None = None,
        summary_filename: str = "run_summary.json",
        metadata: dict[str, Any] | None = None,
        resume_existing: bool = False,
    ) -> None:
        self.work_dir = work_dir
        self.workflow = workflow
        self.console = console
        self.progress_path = work_dir / "progress.json"
        self.summary_path = work_dir / summary_filename
        self.started_at = time.time()
        self.stage_order = list(stage_names)
        self.resume_existing = resume_existing
        self.state = self._build_initial_state(workflow=workflow, metadata=metadata)
        if self.resume_existing and self.progress_path.is_file():
            previous_state = read_json(self.progress_path)
            self.state = self._restore_state(previous_state, workflow=workflow, metadata=metadata)
        self._write()

    def _build_initial_state(self, *, workflow: str, metadata: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "workflow": workflow,
            "status": "running",
            "started_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "finished_at": None,
            "duration_sec": None,
            "summary_path": str(self.summary_path),
            "current_stage": None,
            "completed_stages": 0,
            "total_stages": len(self.stage_order),
            "metadata": _coerce_json_value(metadata or {}),
            "stages": [
                {
                    "name": stage_name,
                    "status": "pending",
                    "started_at": None,
                    "finished_at": None,
                    "duration_sec": None,
                    "detail": None,
                    "result": None,
                    "error": None,
                }
                for stage_name in self.stage_order
            ],
        }

    def _restore_state(self, previous_state: dict[str, Any], *, workflow: str, metadata: dict[str, Any] | None) -> dict[str, Any]:
        restored = self._build_initial_state(workflow=workflow, metadata=metadata)
        previous_stage_map = {str(stage.get("name")): stage for stage in previous_state.get("stages", [])}
        for stage_name in self.stage_order:
            restored_stage = next(stage for stage in restored["stages"] if stage["name"] == stage_name)
            previous_stage = previous_stage_map.get(stage_name)
            if previous_stage is None:
                continue
            if previous_stage.get("status") in {"completed", "skipped", "running", "failed"}:
                restored_stage.update(
                    {
                        "status": previous_stage.get("status"),
                        "started_at": previous_stage.get("started_at"),
                        "finished_at": previous_stage.get("finished_at"),
                        "duration_sec": previous_stage.get("duration_sec"),
                        "detail": previous_stage.get("detail"),
                        "result": previous_stage.get("result"),
                        "error": previous_stage.get("error"),
                    }
                )
        restored["metadata"] = _merge_json_value(
            restored.get("metadata"),
            {
                "resume_enabled": True,
                "resumed_from_progress": True,
                "previous_status": previous_state.get("status"),
                "previous_updated_at": previous_state.get("updated_at"),
            },
        )
        return restored

    def _stage(self, name: str) -> dict[str, Any]:
        for stage in self.state["stages"]:
            if stage["name"] == name:
                return stage
        raise KeyError(f"Unknown stage: {name}")

    def stage_state(self, name: str) -> dict[str, Any]:
        return dict(self._stage(name))

    def _write(self) -> None:
        self.state["updated_at"] = utc_now_iso()
        self.state["completed_stages"] = sum(
            1 for stage in self.state["stages"] if stage["status"] in {"completed", "skipped"}
        )
        write_json(self.progress_path, self.state)

    def _print(self, label: str, fields: dict[str, Any] | None = None, *, style: str = "cyan") -> None:
        if self.console is None:
            return
        print_kv(label, fields, style=style, target_console=self.console)

    def start_stage(self, name: str, *, detail: Any | None = None) -> None:
        stage = self._stage(name)
        stage["status"] = "running"
        stage["started_at"] = utc_now_iso()
        stage["finished_at"] = None
        stage["duration_sec"] = None
        stage["detail"] = _coerce_json_value(detail)
        stage["result"] = None
        stage["error"] = None
        self.state["current_stage"] = name
        index = self.stage_order.index(name) + 1
        self._print(
            "stage.start",
            {
                "workflow": self.workflow,
                "stage": name,
                "position": f"{index}/{len(self.stage_order)}",
            },
        )
        self._write()

    def reset_stages_from(self, name: str) -> None:
        start_index = self.stage_order.index(name)
        for stage_name in self.stage_order[start_index:]:
            stage = self._stage(stage_name)
            stage["status"] = "pending"
            stage["started_at"] = None
            stage["finished_at"] = None
            stage["duration_sec"] = None
            stage["detail"] = None
            stage["result"] = None
            stage["error"] = None
        self.state["status"] = "running"
        self.state["current_stage"] = None
        self.state["finished_at"] = None
        self.state["duration_sec"] = None
        self._write()

    def update_stage(
        self,
        name: str,
        *,
        detail: Any | None = None,
        result: Any | None = None,
        message: str | None = None,
        style: str = "cyan",
    ) -> None:
        stage = self._stage(name)
        if detail is not None:
            stage["detail"] = _merge_json_value(stage.get("detail"), detail)
        if result is not None:
            stage["result"] = _merge_json_value(stage.get("result"), result)
        if message:
            self._print(message, {"workflow": self.workflow, "stage": name}, style=style)
        self._write()

    def complete_stage(self, name: str, *, result: Any | None = None, detail: Any | None = None) -> None:
        stage = self._stage(name)
        started_at = stage["started_at"]
        stage["status"] = "completed"
        stage["finished_at"] = utc_now_iso()
        stage["detail"] = _coerce_json_value(detail) if detail is not None else stage["detail"]
        stage["result"] = _coerce_json_value(result)
        stage["error"] = None
        if started_at:
            start_dt = datetime.fromisoformat(started_at)
            finish_dt = datetime.fromisoformat(stage["finished_at"])
            stage["duration_sec"] = round((finish_dt - start_dt).total_seconds(), 4)
        self.state["current_stage"] = None
        self._print(
            "stage.complete",
            {
                "workflow": self.workflow,
                "stage": name,
                "duration_sec": stage["duration_sec"],
            },
            style="green",
        )
        self._write()

    def reuse_stage(self, name: str, *, detail: Any | None = None, message: str | None = None) -> Any:
        stage = self._stage(name)
        if detail is not None:
            stage["detail"] = _merge_json_value(stage.get("detail"), detail)
        self.state["current_stage"] = None
        if message:
            self._print(message, {"workflow": self.workflow, "stage": name}, style="yellow")
        self._write()
        return stage.get("result")

    def skip_stage(self, name: str, *, detail: Any | None = None, result: Any | None = None) -> None:
        stage = self._stage(name)
        stage["status"] = "skipped"
        stage["started_at"] = None
        stage["finished_at"] = utc_now_iso()
        stage["duration_sec"] = 0.0
        stage["detail"] = _coerce_json_value(detail)
        stage["result"] = _coerce_json_value(result)
        stage["error"] = None
        self._print(
            "stage.skip",
            {
                "workflow": self.workflow,
                "stage": name,
                "detail": _coerce_json_value(detail),
            },
            style="yellow",
        )
        self._write()

    def fail_stage(self, name: str, error: BaseException) -> None:
        stage = self._stage(name)
        started_at = stage["started_at"]
        stage["status"] = "failed"
        stage["finished_at"] = utc_now_iso()
        stage["error"] = {
            "type": error.__class__.__name__,
            "message": str(error),
        }
        if started_at:
            start_dt = datetime.fromisoformat(started_at)
            finish_dt = datetime.fromisoformat(stage["finished_at"])
            stage["duration_sec"] = round((finish_dt - start_dt).total_seconds(), 4)
        self.state["status"] = "failed"
        self.state["current_stage"] = name
        self.state["finished_at"] = utc_now_iso()
        self.state["duration_sec"] = round(time.time() - self.started_at, 4)
        self._print(
            "stage.fail",
            {
                "workflow": self.workflow,
                "stage": name,
                "error_type": error.__class__.__name__,
                "error": str(error),
                "duration_sec": stage["duration_sec"],
            },
            style="red",
        )
        self._write()

    def run_stage(self, name: str, func: Any, *, detail: Any | None = None, resume_validator: Any | None = None) -> Any:
        stage = self._stage(name)
        if resume_validator is not None and stage["status"] in {"completed", "skipped"}:
            if resume_validator():
                return self.reuse_stage(
                    name,
                    detail={"resume": {"reused": True, "validated_at": utc_now_iso()}},
                    message="stage.reuse",
                )
            self._print(
                "stage.resume_invalid",
                {"workflow": self.workflow, "stage": name},
                style="yellow",
            )
            self.reset_stages_from(name)
        elif stage["status"] in {"running", "failed"}:
            self._print(
                "stage.rerun",
                {"workflow": self.workflow, "stage": name, "previous_status": stage["status"]},
                style="yellow",
            )
            self.reset_stages_from(name)
        self.start_stage(name, detail=detail)
        try:
            result = func()
        except Exception as exc:
            self.fail_stage(name, exc)
            raise
        self.complete_stage(name, result=result)
        return result

    def complete_run(self, *, summary: Any | None = None) -> None:
        self.state["status"] = "completed"
        self.state["current_stage"] = None
        self.state["finished_at"] = utc_now_iso()
        self.state["duration_sec"] = round(time.time() - self.started_at, 4)
        if summary is not None:
            self.state["summary"] = _coerce_json_value(summary)
        self._print(
            "workflow.complete",
            {
                "workflow": self.workflow,
                "duration_sec": self.state["duration_sec"],
                "summary_path": self.summary_path,
            },
            style="green",
        )
        self._write()


def run_command(
    parts: list[str | Path],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    stream_output: bool = False,
    log_output: bool = True,
    heartbeat_interval_sec: float | None = None,
    heartbeat: Any | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd_text = shell_join(parts)
    started_at = time.time()
    cwd_text = str(cwd) if cwd is not None else None
    if log_output:
        print_kv(
            "command.start",
            {"cmd": cmd_text, "cwd": cwd_text, "stream_output": stream_output},
            style="cyan",
        )
    if stream_output:
        process = subprocess.Popen(
            [str(part) for part in parts],
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        line_queue: queue.Queue[tuple[str, str | None]] = queue.Queue()

        def reader(stream: Any, label: str, sink: list[str]) -> None:
            try:
                assert stream is not None
                for line in iter(stream.readline, ""):
                    sink.append(line)
                    line_queue.put((label, line))
            finally:
                if stream is not None:
                    stream.close()
                line_queue.put((label, None))

        stdout_thread = threading.Thread(target=reader, args=(process.stdout, "stdout", stdout_lines), daemon=True)
        stderr_thread = threading.Thread(target=reader, args=(process.stderr, "stderr", stderr_lines), daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        open_streams = {"stdout", "stderr"}
        next_heartbeat = time.time() + heartbeat_interval_sec if heartbeat_interval_sec else None
        while open_streams:
            timeout = None
            if next_heartbeat is not None:
                timeout = max(0.1, next_heartbeat - time.time())
            try:
                label, line = line_queue.get(timeout=timeout)
                if line is None:
                    open_streams.discard(label)
                    continue
                if log_output:
                    stream_label = "command.stdout" if label == "stdout" else "command.stderr"
                    stream_style = "dim" if label == "stdout" else "yellow"
                    print_kv(
                        stream_label,
                        {"line": line.rstrip()},
                        style=stream_style,
                    )
            except queue.Empty:
                if heartbeat is not None and heartbeat_interval_sec:
                    heartbeat()
                    next_heartbeat = time.time() + heartbeat_interval_sec

        stdout_thread.join()
        stderr_thread.join()
        returncode = process.wait()
        completed = subprocess.CompletedProcess(
            [str(part) for part in parts],
            returncode,
            stdout="".join(stdout_lines),
            stderr="".join(stderr_lines),
        )
    else:
        completed = subprocess.run(
            [str(part) for part in parts],
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            check=False,
            text=True,
            capture_output=True,
        )
    duration_sec = round(time.time() - started_at, 4)
    stdout_lines = len((completed.stdout or "").splitlines())
    stderr_lines = len((completed.stderr or "").splitlines())
    if log_output:
        log_style = "green" if completed.returncode == 0 else "red"
        print_kv(
            "command.complete" if completed.returncode == 0 else "command.fail",
            {
                "cmd": cmd_text,
                "returncode": completed.returncode,
                "duration_sec": duration_sec,
                "stdout_lines": stdout_lines,
                "stderr_lines": stderr_lines,
            },
            style=log_style,
        )
        if completed.returncode != 0:
            if completed.stdout:
                print_kv("command.stdout_tail", {"line": completed.stdout.strip()[-2000:]}, style="yellow")
            if completed.stderr:
                print_kv("command.stderr_tail", {"line": completed.stderr.strip()[-2000:]}, style="red")
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode,
            [str(part) for part in parts],
            output=completed.stdout,
            stderr=completed.stderr,
        )
    return completed


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def default_python() -> str:
    return sys.executable
