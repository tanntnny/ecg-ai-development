from __future__ import annotations

from importlib import import_module
from types import ModuleType


def normalize_component_name(name: str) -> str:
    return name.replace("-", "_")


def resolve_data_module(name: str) -> ModuleType:
    module_name = normalize_component_name(name)
    try:
        return import_module(f"data.{module_name}")
    except ModuleNotFoundError as exc:
        if exc.name == f"data.{module_name}":
            raise ValueError(
                f"Unknown data.name: {name}. Expected implementation at src/data/{module_name}.py"
            ) from exc
        raise
