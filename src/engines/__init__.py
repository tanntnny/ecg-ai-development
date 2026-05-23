from __future__ import annotations

from importlib import import_module
from types import ModuleType


def normalize_component_name(name: str) -> str:
    return name.replace("-", "_")


def resolve_engine(name: str) -> ModuleType:
    module_name = normalize_component_name(name)
    try:
        return import_module(f"engines.{module_name}")
    except ModuleNotFoundError as exc:
        if exc.name == f"engines.{module_name}":
            raise ValueError(
                f"Unknown engine: {name}. Expected implementation at src/engines/{module_name}.py"
            ) from exc
        raise
