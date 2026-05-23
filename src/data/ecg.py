from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.configs import PresetConfig


def download_data(cfg: PresetConfig) -> None:
    _ = cfg
    raise NotImplementedError("ECG signal datasets are local; put raw assets under data/<dataset>/raw.")


def prepare_data(cfg: PresetConfig) -> None:
    if cfg.prepare.name != "preprocess_ecg":
        raise ValueError("ECG prepare currently supports name: preprocess_ecg")

    from src.pipeline.config import to_namespace
    from src.pipeline.preprocess_ecg import run

    params = dict(cfg.prepare.params)
    params.setdefault("output_dir", cfg.data.preprocessed_dir)
    run(to_namespace({"pipeline": params}))


def build_datamodule(cfg: PresetConfig):
    from src.data.ecg_datamodule import ECGDataModule

    params: dict[str, Any] = dict(cfg.data.params)
    params.setdefault("metadata_csv", str(Path(cfg.data.preprocessed_dir) / "data_config.csv"))
    params.setdefault("preprocessed_dir", cfg.data.preprocessed_dir)
    params.setdefault("batch_size", cfg.data.batch_size)
    params.setdefault("num_workers", cfg.data.num_workers)
    return ECGDataModule(**params)
