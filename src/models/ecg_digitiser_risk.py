from __future__ import annotations

from functools import partial
from pathlib import Path

import torch

from .ecg_digitiser_module import (
    EcgDigitiserRiskLitModule,
    EcgDigitiserRiskNet,
    EcgDigitiserUNet,
    load_model_checkpoint,
)
from utils.configs import PresetConfig


def _load_target_stats(cfg: PresetConfig) -> dict[str, float]:
    target_stats_path = str(cfg.data.params.get("target_stats_json", "")).strip()
    if not target_stats_path:
        raise ValueError("ecg_digitiser_risk requires data.params.target_stats_json.")
    stats_path = Path(target_stats_path).expanduser().resolve()
    if not stats_path.is_file():
        raise FileNotFoundError(f"Target stats JSON not found: {stats_path}")
    import json

    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    age_stats = payload.get("age", {})
    cv_risk_stats = payload.get("cv_risk", {})
    return {
        "age_mean": float(age_stats.get("mean", 0.0)),
        "age_std": float(age_stats.get("std", 1.0)) or 1.0,
        "cv_risk_mean": float(cv_risk_stats.get("mean", 0.0)),
        "cv_risk_std": float(cv_risk_stats.get("std", 1.0)) or 1.0,
    }


def build_model(cfg: PresetConfig):
    """Build the multitask ECG digitiser risk model.

    Description:
        Shared ECG image encoder and segmentation backbone with prediction heads for
        segmentation, age, sex, and CV risk.

    Input:
        image: `(batch, in_channels=1, height, width)`

    Output:
        dict with:
        - `segmentation_logits`: `(batch, num_classes, height, width)`
        - `segmentation_probabilities`: `(batch, num_classes, height, width)`
        - `age`: `(batch,)`
        - `sex`: `(batch,)`
        - `cv_risk`: `(batch,)`
    """
    params = cfg.model.params
    num_classes = int(params.get("num_classes", cfg.model.num_classes))
    segmentation_net = EcgDigitiserUNet(
        in_channels=int(params.get("in_channels", 1)),
        num_classes=num_classes,
        encoder_channels=tuple(int(value) for value in params.get("encoder_channels", [32, 64, 128, 256])),
    )
    pretrained_checkpoint = str(params.get("pretrained_checkpoint", "")).strip()
    if pretrained_checkpoint:
        checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve()
        if checkpoint_path.is_file():
            load_model_checkpoint(segmentation_net, checkpoint_path)

    net = EcgDigitiserRiskNet(
        segmentation_net=segmentation_net,
        num_classes=num_classes,
        probability_encoder_channels=tuple(int(value) for value in params.get("probability_encoder_channels", [32, 64, 128])),
        fusion_hidden_dim=int(params.get("fusion_hidden_dim", 256)),
        head_hidden_dim=int(params.get("head_hidden_dim", 128)),
        dropout=float(params.get("dropout", cfg.model.dropout)),
    )
    target_stats = _load_target_stats(cfg)
    return EcgDigitiserRiskLitModule(
        net=net,
        optimizer=partial(
            torch.optim.AdamW,
            lr=cfg.model.learning_rate,
            weight_decay=float(params.get("weight_decay", 1e-4)),
        ),
        scheduler=None,
        num_classes=num_classes,
        class_weights=params.get("class_weights"),
        segmentation_loss_weight=float(params.get("segmentation_loss_weight", 1.0)),
        age_loss_weight=float(params.get("age_loss_weight", 1.0)),
        sex_loss_weight=float(params.get("sex_loss_weight", 1.0)),
        cv_risk_loss_weight=float(params.get("cv_risk_loss_weight", 1.0)),
        age_mean=target_stats["age_mean"],
        age_std=target_stats["age_std"],
        cv_risk_mean=target_stats["cv_risk_mean"],
        cv_risk_std=target_stats["cv_risk_std"],
        compile=bool(params.get("compile", False)),
        segmentation_ce_weight=float(params.get("segmentation_ce_weight", 0.5)),
        segmentation_dice_weight=float(params.get("segmentation_dice_weight", 0.5)),
        fusion_hidden_dim=int(params.get("fusion_hidden_dim", 256)),
        backbone_freeze_epochs=int(params.get("backbone_freeze_epochs", 5)),
        backbone_lr_scale=float(params.get("backbone_lr_scale", 0.1)),
    )
