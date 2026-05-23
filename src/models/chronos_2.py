from __future__ import annotations

from functools import partial

from utils.configs import PresetConfig


def build_model(cfg: PresetConfig):
    import torch
    from chronos import Chronos2Pipeline

    from src.models.chronos_2_module import Chronos2LitModule

    params = cfg.model.params
    pipeline_name = params.get("pipeline_name", "amazon/chronos-2")
    optimizer = partial(torch.optim.Adam, lr=cfg.model.learning_rate)
    scheduler = None
    if params.get("scheduler") == "reduce_on_plateau":
        scheduler = partial(torch.optim.lr_scheduler.ReduceLROnPlateau, mode="min")

    return Chronos2LitModule(
        pipeline=Chronos2Pipeline.from_pretrained(pipeline_name),
        target=params.get("target", "age"),
        optimizer=optimizer,
        scheduler=scheduler,
        batch_size=int(params.get("embed_batch_size", cfg.data.batch_size)),
        dropout=cfg.model.dropout,
        compile=bool(params.get("compile", False)),
    )
