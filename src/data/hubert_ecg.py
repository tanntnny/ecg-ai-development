from __future__ import annotations

from utils.configs import PresetConfig


MESSAGE = (
    "HubERT-ECG presets are placeholders until a source dataset is configured. "
    "Set data.name: ecg for local preprocessed ECG tensors."
)


def download_data(cfg: PresetConfig) -> None:
    _ = cfg
    raise NotImplementedError(MESSAGE)


def prepare_data(cfg: PresetConfig) -> None:
    _ = cfg
    raise NotImplementedError(MESSAGE)


def build_datamodule(cfg: PresetConfig):
    _ = cfg
    raise NotImplementedError(MESSAGE)
