from __future__ import annotations

import torch

from src.models.hybrid_ecg_digitiser_module import (
    HybridEcgDigitiserLitModule,
    HybridWaveformRefiner,
)


def test_hybrid_waveform_refiner_shapes() -> None:
    net = HybridWaveformRefiner(num_leads=12, hidden_channels=32, num_blocks=2)
    provisional_waveform = torch.zeros(2, 12, 5000)
    provisional_visibility = torch.ones(2, 12, 5000)

    refined, confidence = net(
        provisional_waveform=provisional_waveform,
        provisional_visibility=provisional_visibility,
    )

    assert refined.shape == (2, 12, 5000)
    assert confidence.shape == (2, 12)


def test_hybrid_lit_module_computes_loss() -> None:
    module = HybridEcgDigitiserLitModule(
        net=HybridWaveformRefiner(num_leads=12, hidden_channels=16, num_blocks=1),
        optimizer=torch.optim.Adam,
        scheduler=None,
    )
    batch = {
        "provisional_waveform": torch.zeros(2, 12, 5000),
        "provisional_visibility": torch.ones(2, 12, 5000),
        "target_waveform": torch.ones(2, 12, 5000),
        "target_visibility": torch.ones(2, 12, 5000),
    }
    loss, metrics = module._compute_losses(batch)
    assert loss.ndim == 0
    assert float(loss.item()) >= 0.0
    assert set(metrics) == {"waveform_l1", "smoothness", "confidence_loss"}
