from __future__ import annotations

from functools import partial
from pathlib import Path

import torch

from .ecg_digitiser_module import EcgDigitiserLitModule, EcgDigitiserUNet, load_model_checkpoint
from utils.configs import PresetConfig


def build_model(cfg: PresetConfig):
    """Build the ECG digitiser segmentation model.

    Description:
        U-Net style 2D segmentation model for raster ECG images.

    Input:
        image: `(batch, in_channels=1, height, width)`

    Output:
        logits: `(batch, num_classes, height, width)`
    """
    params = cfg.model.params
    net = EcgDigitiserUNet(
        in_channels=int(params.get("in_channels", 1)),
        num_classes=int(params.get("num_classes", cfg.model.num_classes)),
        encoder_channels=tuple(int(value) for value in params.get("encoder_channels", [32, 64, 128, 256])),
    )
    model = EcgDigitiserLitModule(
        net=net,
        optimizer=partial(
            torch.optim.AdamW,
            lr=cfg.model.learning_rate,
            weight_decay=float(params.get("weight_decay", 1e-4)),
        ),
        scheduler=None,
        num_classes=int(params.get("num_classes", cfg.model.num_classes)),
        class_weights=params.get("class_weights"),
        compile=bool(params.get("compile", False)),
    )
    pretrained_checkpoint = str(params.get("pretrained_checkpoint", "")).strip()
    if pretrained_checkpoint:
        checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve()
        if checkpoint_path.is_file():
            load_model_checkpoint(model, checkpoint_path)
    return model
