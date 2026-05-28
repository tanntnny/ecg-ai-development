from __future__ import annotations

from functools import partial

from utils.configs import PresetConfig


def build_model(cfg: PresetConfig):
    """Build the Chronos-2 downstream prediction model.

    Description:
        Uses Chronos-2 embeddings and a lightweight prediction head for age, sex, or
        CV-risk prediction from ECG lead sequences.

    Input:
        signal: `(batch, leads, time)` or `(batch, time)` depending on the datamodule.

    Output:
        prediction: `(batch,)`
    """
    import torch
    from chronos import Chronos2Pipeline

    from .chronos_2_module import Chronos2LitModule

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
