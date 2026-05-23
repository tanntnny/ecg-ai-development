from __future__ import annotations

from utils.configs import PresetConfig


def build_model(cfg: PresetConfig):
    _ = cfg
    raise NotImplementedError(
        "ECG-Digitiser nnUNet models are driven by engine: external_ecg_digitiser, "
        "not the Lightning model builder."
    )
