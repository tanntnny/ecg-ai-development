from __future__ import annotations

from datetime import datetime, timezone
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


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
    ) -> None:
        self.work_dir = work_dir
        self.console = console
        self.progress_path = work_dir / "progress.json"
        self.summary_path = work_dir / summary_filename
        self.started_at = time.time()
        self.stage_order = list(stage_names)
        self.state: dict[str, Any] = {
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
        self._write()

    def _stage(self, name: str) -> dict[str, Any]:
        for stage in self.state["stages"]:
            if stage["name"] == name:
                return stage
        raise KeyError(f"Unknown stage: {name}")

    def _write(self) -> None:
        self.state["updated_at"] = utc_now_iso()
        self.state["completed_stages"] = sum(
            1 for stage in self.state["stages"] if stage["status"] in {"completed", "skipped"}
        )
        write_json(self.progress_path, self.state)

    def _print(self, message: str, style: str = "cyan") -> None:
        if self.console is not None:
            self.console.print(f"[{style}]{message}[/{style}]")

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
        self._print(f"[{index}/{len(self.stage_order)}] Starting {name}")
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
        self._print(f"Completed {name}", style="green")
        self._write()

    def skip_stage(self, name: str, *, detail: Any | None = None, result: Any | None = None) -> None:
        stage = self._stage(name)
        stage["status"] = "skipped"
        stage["started_at"] = None
        stage["finished_at"] = utc_now_iso()
        stage["duration_sec"] = 0.0
        stage["detail"] = _coerce_json_value(detail)
        stage["result"] = _coerce_json_value(result)
        stage["error"] = None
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
        self._print(f"Failed {name}: {error}", style="red")
        self._write()

    def run_stage(self, name: str, func: Any, *, detail: Any | None = None) -> Any:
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
        self._write()


def run_command(
    parts: list[str | Path],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd_text = shell_join(parts)
    print(f"$ {cmd_text}")
    completed = subprocess.run(
        [str(part) for part in parts],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.stdout:
        print(completed.stdout)
    if completed.stderr:
        print(completed.stderr)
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
