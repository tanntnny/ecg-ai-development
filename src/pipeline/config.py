from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    import tomli as tomllib


class PipelineConfigError(ValueError):
    """Raised when a pipeline preset is malformed."""


def load_preset(path: str | Path) -> dict[str, Any]:
    preset_path = Path(path).expanduser().resolve()
    if not preset_path.is_file():
        raise FileNotFoundError(f"Preset file not found: {preset_path}")

    raw_bytes = preset_path.read_bytes()
    try:
        raw = tomllib.loads(raw_bytes.decode("utf-8"))
    except tomllib.TOMLDecodeError as exc:
        preview = raw_bytes.decode("utf-8", errors="replace").splitlines()[:1]
        first_line = preview[0] if preview else ""
        raise PipelineConfigError(
            f"Failed to parse preset {preset_path}: {exc}. First line: {first_line!r}"
        ) from exc

    if not isinstance(raw, dict):
        raise PipelineConfigError(f"Preset must decode to a table: {preset_path}")

    return raw


def merge_stage_config(preset: dict[str, Any], pipeline_name: str) -> dict[str, Any]:
    shared = preset.get("shared", {})
    stage = preset.get(pipeline_name)

    if stage is None:
        raise PipelineConfigError(
            f"Preset is missing the [{pipeline_name}] section."
        )
    if not isinstance(shared, dict) or not isinstance(stage, dict):
        raise PipelineConfigError("Preset sections must be TOML tables.")

    merged = deepcopy(shared)
    _deep_update(merged, stage)
    merged["preset_name"] = preset.get("name", Path(str(preset.get("_path", ""))).stem)
    return merged


def to_namespace(data: Any) -> Any:
    if isinstance(data, dict):
        return SimpleNamespace(**{key: to_namespace(value) for key, value in data.items()})
    if isinstance(data, list):
        return [to_namespace(item) for item in data]
    return data


def _deep_update(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)
