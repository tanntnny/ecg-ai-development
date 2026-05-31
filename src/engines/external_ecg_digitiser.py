from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.configs import PresetConfig


TRAIN_STAGES = {
    "ecg_digitiser_train": ("train_digitiser", "run"),
}

EVAL_STAGES = {
    "ecg_digitiser": ("evals.ecg_digitiser", "run"),
}

INFERENCE_STAGES = {
    "ecg_digitiser_batch": ("inferences.ecg_digitiser_batch", "run"),
    "ecg_digitiser_hybrid": ("inferences.ecg_digitiser_hybrid", "run"),
}


def train(cfg: PresetConfig) -> None:
    _run_train_named(cfg.train.name, cfg, TRAIN_STAGES)


def evaluate(cfg: PresetConfig) -> None:
    _run_named(cfg.eval.name, cfg.eval.params, cfg, EVAL_STAGES)


def inference(cfg: PresetConfig) -> None:
    _run_named(cfg.inference.name, cfg.inference.params, cfg, INFERENCE_STAGES)


def _run_named(
    name: str | None,
    params: dict[str, Any],
    cfg: PresetConfig,
    registry: dict[str, tuple[str, str]],
) -> None:
    if not name:
        raise ValueError("Enabled external ECG-Digitiser stages must set `name`.")
    if name not in registry:
        raise ValueError(f"Unsupported external ECG-Digitiser stage: {name}")

    import importlib

    module_name, function_name = registry[name]
    runner = getattr(importlib.import_module(module_name), function_name)
    runner(_with_preset_name(params, cfg), preset_path=_preset_path(cfg))


def _run_train_named(
    name: str | None,
    cfg: PresetConfig,
    registry: dict[str, tuple[str, str]],
) -> None:
    if not name:
        raise ValueError("Enabled external ECG-Digitiser train stages must set `name`.")
    if name not in registry:
        raise ValueError(f"Unsupported external ECG-Digitiser train stage: {name}")

    import importlib

    module_name, function_name = registry[name]
    runner = getattr(importlib.import_module(module_name), function_name)
    runner(cfg)


def _with_preset_name(params: dict[str, Any], cfg: PresetConfig) -> dict[str, Any]:
    merged = dict(params)
    merged.setdefault("preset_name", cfg.id)
    return merged


def _preset_path(cfg: PresetConfig) -> Path:
    if cfg.runtime.preset_path:
        return Path(cfg.runtime.preset_path)
    return Path(cfg.runtime.output_dir) / "resolved.yaml"
