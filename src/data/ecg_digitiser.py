from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.configs import PresetConfig


PIPELINE_STAGES = {
    "download_ecg_digitiser_data": "src.pipeline.download_ecg_digitiser_data",
    "download_ecg_digitiser_data_kaggle": "src.pipeline.download_ecg_digitiser_data_kaggle",
    "prepare_ecg_digitiser_data": "src.pipeline.prepare_ecg_digitiser_data",
    "prepare_ecg_digitiser_finetune_v2": "src.pipeline.prepare_ecg_digitiser_finetune_v2",
    "prepare_hybrid_ecg_digitiser_data": "src.pipeline.prepare_hybrid_ecg_digitiser_data",
    "extract_ecg": "src.pipeline.extract_ecg",
    "build_ecg_data_csv": "src.pipeline.build_ecg_data_csv",
    "preprocess_ecg": "src.pipeline.preprocess_ecg",
}


def download_data(cfg: PresetConfig) -> None:
    _run_stage(cfg.download.name, cfg.download.params, cfg)


def prepare_data(cfg: PresetConfig) -> None:
    if cfg.prepare.name == "pipeline_sequence":
        for step in cfg.prepare.params.get("steps", []):
            _run_stage(step["name"], step.get("params", {}), cfg)
        return
    if cfg.prepare.name == "extract_ecg_v2_notebook":
        from src.run_extract_ecg_v2_notebook import run

        run(_with_preset_name(cfg.prepare.params, cfg), _preset_path(cfg))
        return
    _run_stage(cfg.prepare.name, cfg.prepare.params, cfg)


def build_datamodule(cfg: PresetConfig):
    if cfg.data.params.get("manifest_csv"):
        from src.data.hybrid_ecg_digitiser_datamodule import HybridEcgDigitiserDataModule

        return HybridEcgDigitiserDataModule(**cfg.data.params)
    raise NotImplementedError(
        "ECG-Digitiser presets use external engines for train/eval/inference. "
        "Set data.params.manifest_csv only for Lightning hybrid-refiner training."
    )


def _run_stage(name: str | None, params: dict[str, Any], cfg: PresetConfig) -> None:
    if not name:
        raise ValueError("Enabled ECG-Digitiser stages must set `name`.")
    if name not in PIPELINE_STAGES:
        raise ValueError(f"Unsupported ECG-Digitiser data stage: {name}")

    import importlib

    from src.pipeline.config import to_namespace

    module = importlib.import_module(PIPELINE_STAGES[name])
    module.run(to_namespace({"pipeline": _with_preset_name(params, cfg)}))


def _with_preset_name(params: dict[str, Any], cfg: PresetConfig) -> dict[str, Any]:
    merged = dict(params)
    merged.setdefault("preset_name", cfg.id)
    return merged


def _preset_path(cfg: PresetConfig) -> Path:
    if cfg.runtime.preset_path:
        return Path(cfg.runtime.preset_path)
    return Path(cfg.runtime.output_dir) / "resolved.yaml"
