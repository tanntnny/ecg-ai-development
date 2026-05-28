from __future__ import annotations

from functools import partial

from utils.configs import PresetConfig


def build_model(cfg: PresetConfig):
    """Build the HuBERT-ECG downstream prediction model.

    Description:
        Fine-tunes a pretrained HuBERT-ECG backbone for age, sex, or CV-risk prediction.

    Input:
        signal: `(batch, leads, time)` or `(batch, time)` depending on the datamodule.

    Output:
        prediction: `(batch,)`
    """
    import torch
    from transformers import AutoModel

    from .hubert_ecg_module import HubertEcgLitModule

    params = cfg.model.params
    backbone_name = params.get("backbone_name", "Edoardo-BS/hubert-ecg-small")
    optimizer = partial(torch.optim.Adam, lr=cfg.model.learning_rate)
    scheduler = None
    if params.get("scheduler") == "reduce_on_plateau":
        scheduler = partial(torch.optim.lr_scheduler.ReduceLROnPlateau, mode="min")

    return HubertEcgLitModule(
        backbone=AutoModel.from_pretrained(backbone_name),
        target=params.get("target", "age"),
        optimizer=optimizer,
        scheduler=scheduler,
        dropout=cfg.model.dropout,
        compile=bool(params.get("compile", False)),
        freeze_backbone=bool(params.get("freeze_backbone", True)),
    )
