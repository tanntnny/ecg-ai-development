from __future__ import annotations

from pathlib import Path
from typing import Any

from .extracted_ecg_v2 import EcgWaveformDataModule, run_preprocess
from utils.configs import PresetConfig

ECGDataModule = EcgWaveformDataModule


def download_data(cfg: PresetConfig) -> None:
    _ = cfg
    raise NotImplementedError("ECG signal datasets are local; put raw assets under data/ecg-old/raw.")


def prepare_data(cfg: PresetConfig) -> None:
    if cfg.prepare.name != "preprocess_ecg":
        raise ValueError("ECG old prepare currently supports name: preprocess_ecg")

    params = dict(cfg.prepare.params)
    params.setdefault("output_dir", cfg.data.preprocessed_dir)
    run_preprocess(_to_namespace(params))


def build_datamodule(cfg: PresetConfig):
    params: dict[str, Any] = dict(cfg.data.params)
    params.setdefault("metadata_csv", str(Path(cfg.data.preprocessed_dir) / "data_config.csv"))
    params.setdefault("preprocessed_dir", cfg.data.preprocessed_dir)
    params.setdefault("batch_size", cfg.data.batch_size)
    params.setdefault("num_workers", cfg.data.num_workers)
    return EcgWaveformDataModule(**params)


def preprocess_and_save(
    metadata_csv: str = "data/ecg-old/preprocessed/data_config.csv",
    output_dir: str = "data/ecg-old/preprocessed",
    target_fs: int = 100,
    duration_sec: float = 2.5,
) -> None:
    cfg = _to_namespace(
        {
            "source_type": "points_csv",
            "metadata_csv": metadata_csv,
            "output_dir": output_dir,
            "data_config_path": metadata_csv,
            "target_fs": target_fs,
            "duration_sec": duration_sec,
            "target_length": int(round(target_fs * 5.0)),
        }
    )
    run_preprocess(cfg)


def _to_namespace(data: Any) -> Any:
    if isinstance(data, dict):
        from types import SimpleNamespace

        return SimpleNamespace(**{key: _to_namespace(value) for key, value in data.items()})
    if isinstance(data, list):
        return [_to_namespace(item) for item in data]
    return data
