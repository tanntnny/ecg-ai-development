from __future__ import annotations

from functools import partial

from utils.configs import PresetConfig


def build_model(cfg: PresetConfig):
    import torch

    from src.models.hybrid_ecg_digitiser_module import (
        HybridEcgDigitiserLitModule,
        HybridWaveformRefiner,
    )

    params = cfg.model.params
    net = HybridWaveformRefiner(
        num_leads=int(params.get("num_leads", 12)),
        hidden_channels=int(params.get("hidden_channels", 64)),
        num_blocks=int(params.get("num_blocks", 4)),
    )
    return HybridEcgDigitiserLitModule(
        net=net,
        optimizer=partial(torch.optim.Adam, lr=cfg.model.learning_rate),
        scheduler=None,
        smoothness_weight=float(params.get("smoothness_weight", 0.05)),
        confidence_weight=float(params.get("confidence_weight", 0.1)),
        compile=bool(params.get("compile", False)),
    )
