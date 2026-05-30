from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from lightning import LightningModule
from sklearn.metrics import r2_score
from torch import nn
from torchmetrics import MeanMetric
from torchmetrics.classification import BinaryAUROC, BinaryAccuracy, BinaryF1Score
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError


def _foreground_mask(mask: torch.Tensor) -> torch.Tensor:
    return mask > 0


def _foreground_iou_from_masks(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_fg = _foreground_mask(pred)
    target_fg = _foreground_mask(target)
    intersection = torch.logical_and(pred_fg, target_fg).sum().to(torch.float32)
    union = torch.logical_or(pred_fg, target_fg).sum().to(torch.float32)
    if union <= 0:
        return torch.tensor(1.0, device=pred.device)
    return intersection / union


def _foreground_dice_from_masks(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_fg = _foreground_mask(pred)
    target_fg = _foreground_mask(target)
    intersection = torch.logical_and(pred_fg, target_fg).sum().to(torch.float32)
    cardinality = pred_fg.sum().to(torch.float32) + target_fg.sum().to(torch.float32)
    if cardinality <= 0:
        return torch.tensor(1.0, device=pred.device)
    return (2.0 * intersection) / cardinality


def _foreground_dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    foreground_probability = probabilities[:, 1:, :, :].sum(dim=1)
    foreground_target = (target > 0).to(probabilities.dtype)
    intersection = (foreground_probability * foreground_target).sum(dim=(1, 2))
    denominator = foreground_probability.sum(dim=(1, 2)) + foreground_target.sum(dim=(1, 2))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def _compose_validation_score(*, fg_dice: float, sex_auroc: float, age_r2: float | None, cv_risk_r2: float | None) -> float:
    def clamp(value: float | None) -> float:
        if value is None or not np.isfinite(value):
            return 0.0
        return float(np.clip(value, -1.0, 1.0))

    return (
        0.4 * clamp(fg_dice)
        + 0.2 * clamp(sex_auroc)
        + 0.2 * clamp(age_r2)
        + 0.2 * clamp(cv_risk_r2)
    )


class ConvBlock(nn.Module):
    """Two-layer convolution block for image features.

    Input:
        `x`: `(batch, in_channels, height, width)`

    Output:
        feature map: `(batch, out_channels, height, width)`
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map `(batch, in_channels, height, width)` to `(batch, out_channels, height, width)`."""
        return self.block(x)


class DownBlock(nn.Module):
    """Downsampling block with pooling then convolution.

    Input:
        `x`: `(batch, in_channels, height, width)`

    Output:
        feature map: `(batch, out_channels, height/2, width/2)` approximately
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample and project to `(batch, out_channels, height/2, width/2)`."""
        return self.block(self.pool(x))


class UpBlock(nn.Module):
    """Upsampling block with skip fusion.

    Input:
        `x`: `(batch, in_channels, h, w)`
        `skip`: `(batch, skip_channels, H, W)`

    Output:
        fused feature map: `(batch, out_channels, H, W)`
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.block = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample `x`, align to `skip`, and return `(batch, out_channels, H, W)`."""
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([skip, x], dim=1))


class EcgDigitiserUNet(nn.Module):
    """U-Net style ECG image segmentation network.

    Input:
        `x`: `(batch, in_channels=1, height, width)`

    Output:
        logits: `(batch, num_classes, height, width)`
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        num_classes: int = 13,
        encoder_channels: tuple[int, int, int, int] = (32, 64, 128, 256),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        self.stem = ConvBlock(in_channels, c1)
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.bottleneck = DownBlock(c4, c4)
        self.up3 = UpBlock(c4, c4, c4)
        self.up2 = UpBlock(c4, c3, c3)
        self.up1 = UpBlock(c3, c2, c2)
        self.up0 = UpBlock(c2, c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)
        self.global_feature_dim = c1 + c4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict per-pixel logits `(batch, num_classes, height, width)`."""
        logits, _ = self.forward_with_features(x)
        return logits

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict logits and expose decoder/bottleneck features for downstream heads."""
        skip0 = self.stem(x)
        skip1 = self.down1(skip0)
        skip2 = self.down2(skip1)
        skip3 = self.down3(skip2)
        bottleneck = self.bottleneck(skip3)
        decoded = self.up3(bottleneck, skip3)
        decoded = self.up2(decoded, skip2)
        decoded = self.up1(decoded, skip1)
        decoded = self.up0(decoded, skip0)
        return self.head(decoded), {
            "decoder": decoded,
            "bottleneck": bottleneck,
        }


class EcgDigitiserLitModule(LightningModule):
    """Lightning wrapper for ECG segmentation training and inference.

    Input:
        batch dict with:
        - `image`: `(batch, 1, height, width)`
        - `mask`: `(batch, height, width)`

    Output:
        segmentation logits `(batch, num_classes, height, width)` during forward,
        plus saved mask paths during prediction.
    """

    def __init__(
        self,
        *,
        net: nn.Module,
        optimizer: Any,
        scheduler: Any | None = None,
        num_classes: int = 13,
        class_weights: list[float] | None = None,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.net = net
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.train_pixel_acc = MeanMetric()
        self.val_pixel_acc = MeanMetric()
        self.test_pixel_acc = MeanMetric()
        self.train_fg_iou = MeanMetric()
        self.val_fg_iou = MeanMetric()
        self.test_fg_iou = MeanMetric()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Map ECG images `(batch, 1, height, width)` to logits `(batch, num_classes, height, width)`."""
        return self.net(image)

    def _loss(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = self.hparams.class_weights
        class_weights = None
        if weights:
            class_weights = torch.tensor(weights, dtype=torch.float32, device=logits.device)
        return F.cross_entropy(logits, mask.long(), weight=class_weights)

    def _pixel_accuracy(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred == target).to(torch.float32).mean()

    def _foreground_iou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_fg = pred > 0
        target_fg = target > 0
        intersection = torch.logical_and(pred_fg, target_fg).sum().to(torch.float32)
        union = torch.logical_or(pred_fg, target_fg).sum().to(torch.float32)
        if union <= 0:
            return torch.tensor(1.0, device=pred.device)
        return intersection / union

    def _shared_step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits = self(batch["image"])
        mask = batch["mask"]
        loss = self._loss(logits, mask)
        pred = logits.argmax(dim=1)
        return loss, {
            "pixel_acc": self._pixel_accuracy(pred, mask).detach(),
            "fg_iou": self._foreground_iou(pred, mask).detach(),
        }

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        _ = batch_idx
        loss, metrics = self._shared_step(batch)
        self.train_loss(loss)
        self.train_pixel_acc(metrics["pixel_acc"])
        self.train_fg_iou(metrics["fg_iou"])
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/pixel_acc", self.train_pixel_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/fg_iou", self.train_fg_iou, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        _ = batch_idx
        loss, metrics = self._shared_step(batch)
        self.val_loss(loss)
        self.val_pixel_acc(metrics["pixel_acc"])
        self.val_fg_iou(metrics["fg_iou"])
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/pixel_acc", self.val_pixel_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/fg_iou", self.val_fg_iou, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        _ = batch_idx
        loss, metrics = self._shared_step(batch)
        self.test_loss(loss)
        self.test_pixel_acc(metrics["pixel_acc"])
        self.test_fg_iou(metrics["fg_iou"])
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True)
        self.log("test/pixel_acc", self.test_pixel_acc, on_step=False, on_epoch=True)
        self.log("test/fg_iou", self.test_fg_iou, on_step=False, on_epoch=True)

    def predict_step(
        self,
        batch: dict[str, torch.Tensor | list[str]],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> list[dict[str, Any]]:
        _ = (batch_idx, dataloader_idx)
        logits = self(batch["image"])
        probabilities = torch.softmax(logits, dim=1)
        pred_masks = probabilities.argmax(dim=1).detach().cpu()
        confidence = probabilities.max(dim=1).values.detach().cpu()
        case_ids = list(batch["case_id"])
        image_paths = list(batch["image_path"])
        original_heights = batch["original_height"].detach().cpu().tolist()
        original_widths = batch["original_width"].detach().cpu().tolist()
        output_dir = Path(self.trainer.default_root_dir) / "predictions" / "masks"
        output_dir.mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        for case_id, image_path, pred_mask, mask_confidence, original_height, original_width in zip(
            case_ids,
            image_paths,
            pred_masks,
            confidence,
            original_heights,
            original_widths,
            strict=True,
        ):
            pred_image = Image.fromarray(pred_mask.to(torch.uint8).numpy(), mode="L")
            pred_image = pred_image.resize((int(original_width), int(original_height)), resample=Image.NEAREST)
            prediction_path = output_dir / f"{case_id}.png"
            pred_image.save(prediction_path)
            records.append(
                {
                    "case_id": str(case_id),
                    "image_path": str(image_path),
                    "prediction_path": str(prediction_path),
                    "confidence_mean": float(mask_confidence.mean().item()),
                }
            )
        return records

    def configure_optimizers(self) -> dict[str, Any]:
        segmentation_backbone = getattr(self.net, "segmentation_net", None)
        if segmentation_backbone is None:
            optimizer = self.hparams.optimizer(params=self.net.parameters())
        else:
            backbone_params = list(segmentation_backbone.parameters())
            backbone_ids = {id(param) for param in backbone_params}
            head_params = [param for param in self.net.parameters() if id(param) not in backbone_ids]
            optimizer = self.hparams.optimizer(
                params=[
                    {
                        "params": backbone_params,
                        "lr": float(self.hparams.optimizer.keywords["lr"]) * float(self.hparams.backbone_lr_scale),
                    },
                    {
                        "params": head_params,
                    },
                ]
            )
        if self.hparams.scheduler is None:
            return {"optimizer": optimizer}
        scheduler = self.hparams.scheduler(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)


class ProbabilityEncoder(nn.Module):
    """Encode segmentation probability maps into a pooled feature vector.

    Input:
        `x`: `(batch, num_classes, height, width)`

    Output:
        embedding: `(batch, output_dim)`
    """

    def __init__(self, in_channels: int, hidden_channels: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_channels = in_channels
        for index, out_channels in enumerate(hidden_channels):
            layers.extend(
                [
                    nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.SiLU(),
                ]
            )
            if index < len(hidden_channels) - 1:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            current_channels = out_channels
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.output_dim = current_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map probability maps `(batch, num_classes, height, width)` to `(batch, output_dim)`."""
        encoded = self.encoder(x)
        return self.pool(encoded).flatten(1)


class PredictionHead(nn.Module):
    """Small MLP head for scalar prediction.

    Input:
        `x`: `(batch, in_features)`

    Output:
        scalar prediction: `(batch,)`
    """

    def __init__(self, in_features: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map `(batch, in_features)` to scalar outputs `(batch,)`."""
        return self.layers(x).squeeze(-1)


class EcgDigitiserRiskNet(nn.Module):
    """Multitask ECG image model for segmentation and structured targets.

    Input:
        `image`: `(batch, 1, height, width)`

    Output:
        dict with:
        - `segmentation_logits`: `(batch, num_classes, height, width)`
        - `segmentation_probabilities`: `(batch, num_classes, height, width)`
        - `age`: `(batch,)`
        - `sex`: `(batch,)`
        - `cv_risk`: `(batch,)`
    """

    def __init__(
        self,
        *,
        segmentation_net: nn.Module,
        num_classes: int,
        probability_encoder_channels: tuple[int, ...] = (32, 64, 128),
        fusion_hidden_dim: int = 256,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.segmentation_net = segmentation_net
        self.probability_encoder = ProbabilityEncoder(num_classes, probability_encoder_channels)
        self.image_pool = nn.AdaptiveAvgPool2d(1)
        image_feature_dim = int(getattr(segmentation_net, "global_feature_dim", 0))
        if image_feature_dim <= 0:
            raise ValueError("EcgDigitiserRiskNet requires a segmentation_net with global_feature_dim > 0.")
        fused_input_dim = self.probability_encoder.output_dim + image_feature_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_input_dim, fusion_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.age_head = PredictionHead(fusion_hidden_dim, head_hidden_dim, dropout)
        self.sex_head = PredictionHead(fusion_hidden_dim, head_hidden_dim, dropout)
        self.cv_risk_head = PredictionHead(fusion_hidden_dim, head_hidden_dim, dropout)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict segmentation plus age/sex/CV-risk from `(batch, 1, height, width)` images."""
        if not hasattr(self.segmentation_net, "forward_with_features"):
            raise AttributeError("segmentation_net must define forward_with_features(image) for risk training.")
        segmentation_logits, image_features = self.segmentation_net.forward_with_features(image)
        segmentation_probabilities = torch.softmax(segmentation_logits, dim=1)
        probability_features = self.probability_encoder(segmentation_probabilities)
        pooled_decoder = self.image_pool(image_features["decoder"]).flatten(1)
        pooled_bottleneck = self.image_pool(image_features["bottleneck"]).flatten(1)
        fused_features = self.fusion(torch.cat([probability_features, pooled_decoder, pooled_bottleneck], dim=1))
        return {
            "segmentation_logits": segmentation_logits,
            "segmentation_probabilities": segmentation_probabilities,
            "age": self.age_head(fused_features),
            "sex": self.sex_head(fused_features),
            "cv_risk": self.cv_risk_head(fused_features),
        }


class EcgDigitiserRiskLitModule(LightningModule):
    """Lightning wrapper for multitask ECG image prediction.

    Input:
        batch dict with:
        - `image`: `(batch, 1, height, width)`
        - `mask`: `(batch, height, width)`
        - `age_target`: `(batch,)`
        - `sex_target`: `(batch,)`
        - `cv_risk_target`: `(batch,)`

    Output:
        forward dict containing segmentation logits/probabilities and scalar age,
        sex, and CV-risk predictions.
    """

    def __init__(
        self,
        *,
        net: nn.Module,
        optimizer: Any,
        scheduler: Any | None = None,
        num_classes: int = 13,
        class_weights: list[float] | None = None,
        segmentation_loss_weight: float = 1.0,
        age_loss_weight: float = 1.0,
        sex_loss_weight: float = 1.0,
        cv_risk_loss_weight: float = 1.0,
        age_mean: float = 0.0,
        age_std: float = 1.0,
        cv_risk_mean: float = 0.0,
        cv_risk_std: float = 1.0,
        compile: bool = False,
        segmentation_ce_weight: float = 0.5,
        segmentation_dice_weight: float = 0.5,
        fusion_hidden_dim: int = 256,
        backbone_freeze_epochs: int = 0,
        backbone_lr_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.net = net
        self.sex_loss_fn = nn.BCEWithLogitsLoss()
        self.regression_loss_fn = nn.MSELoss()

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.train_seg_loss = MeanMetric()
        self.val_seg_loss = MeanMetric()
        self.test_seg_loss = MeanMetric()
        self.train_age_loss = MeanMetric()
        self.val_age_loss = MeanMetric()
        self.test_age_loss = MeanMetric()
        self.train_sex_loss = MeanMetric()
        self.val_sex_loss = MeanMetric()
        self.test_sex_loss = MeanMetric()
        self.train_cv_risk_loss = MeanMetric()
        self.val_cv_risk_loss = MeanMetric()
        self.test_cv_risk_loss = MeanMetric()
        self.train_pixel_acc = MeanMetric()
        self.val_pixel_acc = MeanMetric()
        self.test_pixel_acc = MeanMetric()
        self.train_fg_iou = MeanMetric()
        self.val_fg_iou = MeanMetric()
        self.test_fg_iou = MeanMetric()
        self.train_fg_dice = MeanMetric()
        self.val_fg_dice = MeanMetric()
        self.test_fg_dice = MeanMetric()

        self.train_sex_acc = BinaryAccuracy()
        self.val_sex_acc = BinaryAccuracy()
        self.test_sex_acc = BinaryAccuracy()
        self.val_sex_auroc = BinaryAUROC()
        self.test_sex_auroc = BinaryAUROC()
        self.val_sex_f1 = BinaryF1Score()
        self.test_sex_f1 = BinaryF1Score()
        self.train_age_mae = MeanAbsoluteError()
        self.val_age_mae = MeanAbsoluteError()
        self.test_age_mae = MeanAbsoluteError()
        self.train_age_rmse = MeanSquaredError(squared=False)
        self.val_age_rmse = MeanSquaredError(squared=False)
        self.test_age_rmse = MeanSquaredError(squared=False)
        self.train_cv_risk_mae = MeanAbsoluteError()
        self.val_cv_risk_mae = MeanAbsoluteError()
        self.test_cv_risk_mae = MeanAbsoluteError()
        self.train_cv_risk_rmse = MeanSquaredError(squared=False)
        self.val_cv_risk_rmse = MeanSquaredError(squared=False)
        self.test_cv_risk_rmse = MeanSquaredError(squared=False)
        self._train_age_predictions: list[torch.Tensor] = []
        self._train_age_targets: list[torch.Tensor] = []
        self._val_age_predictions: list[torch.Tensor] = []
        self._val_age_targets: list[torch.Tensor] = []
        self._test_age_predictions: list[torch.Tensor] = []
        self._test_age_targets: list[torch.Tensor] = []
        self._train_cv_risk_predictions: list[torch.Tensor] = []
        self._train_cv_risk_targets: list[torch.Tensor] = []
        self._val_cv_risk_predictions: list[torch.Tensor] = []
        self._val_cv_risk_targets: list[torch.Tensor] = []
        self._test_cv_risk_predictions: list[torch.Tensor] = []
        self._test_cv_risk_targets: list[torch.Tensor] = []
        self._backbone_is_frozen = False

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map ECG images `(batch, 1, height, width)` to multitask prediction outputs."""
        return self.net(image)

    def _segmentation_loss(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = self.hparams.class_weights
        class_weights = None
        if weights:
            class_weights = torch.tensor(weights, dtype=torch.float32, device=logits.device)
        ce_loss = F.cross_entropy(logits, mask.long(), weight=class_weights)
        dice_loss = _foreground_dice_loss_from_logits(logits, mask)
        return (
            float(self.hparams.segmentation_ce_weight) * ce_loss
            + float(self.hparams.segmentation_dice_weight) * dice_loss
        )

    def _pixel_accuracy(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred == target).to(torch.float32).mean()

    def _foreground_iou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return _foreground_iou_from_masks(pred, target)

    def _foreground_dice(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return _foreground_dice_from_masks(pred, target)

    def _denormalize(self, values: torch.Tensor, *, mean: float, std: float) -> torch.Tensor:
        return values * float(std) + float(mean)

    def _shared_step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        outputs = self(batch["image"])
        segmentation_logits = outputs["segmentation_logits"]
        segmentation_loss = self._segmentation_loss(segmentation_logits, batch["mask"])
        age_loss = self.regression_loss_fn(outputs["age"], batch["age_target"])
        sex_loss = self.sex_loss_fn(outputs["sex"], batch["sex_target"])
        cv_risk_loss = self.regression_loss_fn(outputs["cv_risk"], batch["cv_risk_target"])
        total_loss = (
            float(self.hparams.segmentation_loss_weight) * segmentation_loss
            + float(self.hparams.age_loss_weight) * age_loss
            + float(self.hparams.sex_loss_weight) * sex_loss
            + float(self.hparams.cv_risk_loss_weight) * cv_risk_loss
        )

        pred_mask = segmentation_logits.argmax(dim=1)
        age_prediction = self._denormalize(outputs["age"], mean=self.hparams.age_mean, std=self.hparams.age_std)
        cv_risk_prediction = self._denormalize(
            outputs["cv_risk"],
            mean=self.hparams.cv_risk_mean,
            std=self.hparams.cv_risk_std,
        )
        sex_probability = torch.sigmoid(outputs["sex"])
        return total_loss, {
            "segmentation_loss": segmentation_loss.detach(),
            "age_loss": age_loss.detach(),
            "sex_loss": sex_loss.detach(),
            "cv_risk_loss": cv_risk_loss.detach(),
            "pixel_acc": self._pixel_accuracy(pred_mask, batch["mask"]).detach(),
            "fg_iou": self._foreground_iou(pred_mask, batch["mask"]).detach(),
            "fg_dice": self._foreground_dice(pred_mask, batch["mask"]).detach(),
            "age_prediction": age_prediction.detach(),
            "cv_risk_prediction": cv_risk_prediction.detach(),
            "sex_probability": sex_probability.detach(),
            "age_target": batch["age_raw"].detach(),
            "cv_risk_target": batch["cv_risk_raw"].detach(),
            "sex_target": batch["sex_target"].detach(),
            "segmentation_probabilities": outputs["segmentation_probabilities"].detach(),
            "segmentation_logits": segmentation_logits.detach(),
        }

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        _ = batch_idx
        loss, metrics = self._shared_step(batch)
        self.train_loss(loss)
        self.train_seg_loss(metrics["segmentation_loss"])
        self.train_age_loss(metrics["age_loss"])
        self.train_sex_loss(metrics["sex_loss"])
        self.train_cv_risk_loss(metrics["cv_risk_loss"])
        self.train_pixel_acc(metrics["pixel_acc"])
        self.train_fg_iou(metrics["fg_iou"])
        self.train_fg_dice(metrics["fg_dice"])
        self.train_sex_acc(metrics["sex_probability"], metrics["sex_target"].int())
        self.train_age_mae(metrics["age_prediction"], metrics["age_target"])
        self.train_age_rmse(metrics["age_prediction"], metrics["age_target"])
        self.train_cv_risk_mae(metrics["cv_risk_prediction"], metrics["cv_risk_target"])
        self.train_cv_risk_rmse(metrics["cv_risk_prediction"], metrics["cv_risk_target"])
        self._train_age_predictions.append(metrics["age_prediction"].cpu())
        self._train_age_targets.append(metrics["age_target"].cpu())
        self._train_cv_risk_predictions.append(metrics["cv_risk_prediction"].cpu())
        self._train_cv_risk_targets.append(metrics["cv_risk_target"].cpu())

        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/segmentation_loss", self.train_seg_loss, on_step=False, on_epoch=True)
        self.log("train/age_loss", self.train_age_loss, on_step=False, on_epoch=True)
        self.log("train/sex_loss", self.train_sex_loss, on_step=False, on_epoch=True)
        self.log("train/cv_risk_loss", self.train_cv_risk_loss, on_step=False, on_epoch=True)
        self.log("train/pixel_acc", self.train_pixel_acc, on_step=False, on_epoch=True)
        self.log("train/fg_iou", self.train_fg_iou, on_step=False, on_epoch=True)
        self.log("train/fg_dice", self.train_fg_dice, on_step=False, on_epoch=True)
        self.log("train/sex_acc", self.train_sex_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/age_mae", self.train_age_mae, on_step=False, on_epoch=True)
        self.log("train/age_rmse", self.train_age_rmse, on_step=False, on_epoch=True)
        self.log("train/cv_risk_mae", self.train_cv_risk_mae, on_step=False, on_epoch=True)
        self.log("train/cv_risk_rmse", self.train_cv_risk_rmse, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        _ = batch_idx
        loss, metrics = self._shared_step(batch)
        self.val_loss(loss)
        self.val_seg_loss(metrics["segmentation_loss"])
        self.val_age_loss(metrics["age_loss"])
        self.val_sex_loss(metrics["sex_loss"])
        self.val_cv_risk_loss(metrics["cv_risk_loss"])
        self.val_pixel_acc(metrics["pixel_acc"])
        self.val_fg_iou(metrics["fg_iou"])
        self.val_fg_dice(metrics["fg_dice"])
        self.val_sex_acc(metrics["sex_probability"], metrics["sex_target"].int())
        self.val_sex_auroc(metrics["sex_probability"], metrics["sex_target"].int())
        self.val_sex_f1(metrics["sex_probability"], metrics["sex_target"].int())
        self.val_age_mae(metrics["age_prediction"], metrics["age_target"])
        self.val_age_rmse(metrics["age_prediction"], metrics["age_target"])
        self.val_cv_risk_mae(metrics["cv_risk_prediction"], metrics["cv_risk_target"])
        self.val_cv_risk_rmse(metrics["cv_risk_prediction"], metrics["cv_risk_target"])
        self._val_age_predictions.append(metrics["age_prediction"].cpu())
        self._val_age_targets.append(metrics["age_target"].cpu())
        self._val_cv_risk_predictions.append(metrics["cv_risk_prediction"].cpu())
        self._val_cv_risk_targets.append(metrics["cv_risk_target"].cpu())

        self.log("val_loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/segmentation_loss", self.val_seg_loss, on_step=False, on_epoch=True)
        self.log("val/age_loss", self.val_age_loss, on_step=False, on_epoch=True)
        self.log("val/sex_loss", self.val_sex_loss, on_step=False, on_epoch=True)
        self.log("val/cv_risk_loss", self.val_cv_risk_loss, on_step=False, on_epoch=True)
        self.log("val/pixel_acc", self.val_pixel_acc, on_step=False, on_epoch=True)
        self.log("val/fg_iou", self.val_fg_iou, on_step=False, on_epoch=True)
        self.log("val/fg_dice", self.val_fg_dice, on_step=False, on_epoch=True)
        self.log("val/sex_acc", self.val_sex_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/sex_auroc", self.val_sex_auroc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/sex_f1", self.val_sex_f1, on_step=False, on_epoch=True)
        self.log("val/age_mae", self.val_age_mae, on_step=False, on_epoch=True)
        self.log("val/age_rmse", self.val_age_rmse, on_step=False, on_epoch=True)
        self.log("val/cv_risk_mae", self.val_cv_risk_mae, on_step=False, on_epoch=True)
        self.log("val/cv_risk_rmse", self.val_cv_risk_rmse, on_step=False, on_epoch=True)

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        _ = batch_idx
        loss, metrics = self._shared_step(batch)
        self.test_loss(loss)
        self.test_seg_loss(metrics["segmentation_loss"])
        self.test_age_loss(metrics["age_loss"])
        self.test_sex_loss(metrics["sex_loss"])
        self.test_cv_risk_loss(metrics["cv_risk_loss"])
        self.test_pixel_acc(metrics["pixel_acc"])
        self.test_fg_iou(metrics["fg_iou"])
        self.test_fg_dice(metrics["fg_dice"])
        self.test_sex_acc(metrics["sex_probability"], metrics["sex_target"].int())
        self.test_sex_auroc(metrics["sex_probability"], metrics["sex_target"].int())
        self.test_sex_f1(metrics["sex_probability"], metrics["sex_target"].int())
        self.test_age_mae(metrics["age_prediction"], metrics["age_target"])
        self.test_age_rmse(metrics["age_prediction"], metrics["age_target"])
        self.test_cv_risk_mae(metrics["cv_risk_prediction"], metrics["cv_risk_target"])
        self.test_cv_risk_rmse(metrics["cv_risk_prediction"], metrics["cv_risk_target"])
        self._test_age_predictions.append(metrics["age_prediction"].cpu())
        self._test_age_targets.append(metrics["age_target"].cpu())
        self._test_cv_risk_predictions.append(metrics["cv_risk_prediction"].cpu())
        self._test_cv_risk_targets.append(metrics["cv_risk_target"].cpu())

        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True)
        self.log("test/segmentation_loss", self.test_seg_loss, on_step=False, on_epoch=True)
        self.log("test/age_loss", self.test_age_loss, on_step=False, on_epoch=True)
        self.log("test/sex_loss", self.test_sex_loss, on_step=False, on_epoch=True)
        self.log("test/cv_risk_loss", self.test_cv_risk_loss, on_step=False, on_epoch=True)
        self.log("test/pixel_acc", self.test_pixel_acc, on_step=False, on_epoch=True)
        self.log("test/fg_iou", self.test_fg_iou, on_step=False, on_epoch=True)
        self.log("test/fg_dice", self.test_fg_dice, on_step=False, on_epoch=True)
        self.log("test/sex_acc", self.test_sex_acc, on_step=False, on_epoch=True)
        self.log("test/sex_auroc", self.test_sex_auroc, on_step=False, on_epoch=True)
        self.log("test/sex_f1", self.test_sex_f1, on_step=False, on_epoch=True)
        self.log("test/age_mae", self.test_age_mae, on_step=False, on_epoch=True)
        self.log("test/age_rmse", self.test_age_rmse, on_step=False, on_epoch=True)
        self.log("test/cv_risk_mae", self.test_cv_risk_mae, on_step=False, on_epoch=True)
        self.log("test/cv_risk_rmse", self.test_cv_risk_rmse, on_step=False, on_epoch=True)

    def predict_step(
        self,
        batch: dict[str, torch.Tensor | list[str]],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> list[dict[str, Any]]:
        _ = (batch_idx, dataloader_idx)
        outputs = self(batch["image"])
        probabilities = outputs["segmentation_probabilities"].detach().cpu()
        sex_probability = torch.sigmoid(outputs["sex"]).detach().cpu()
        age_prediction = self._denormalize(outputs["age"].detach().cpu(), mean=self.hparams.age_mean, std=self.hparams.age_std)
        cv_risk_prediction = self._denormalize(
            outputs["cv_risk"].detach().cpu(),
            mean=self.hparams.cv_risk_mean,
            std=self.hparams.cv_risk_std,
        )
        confidence = probabilities.max(dim=1).values.mean(dim=(1, 2))
        case_ids = list(batch["case_id"])
        image_paths = list(batch["image_path"])
        output_dir = Path(self.trainer.default_root_dir) / "predictions"
        probability_dir = output_dir / "probabilities"
        probability_dir.mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        for row_index, (case_id, image_path) in enumerate(zip(case_ids, image_paths, strict=True)):
            probability_path = probability_dir / f"{case_id}.npz"
            np.savez_compressed(
                probability_path,
                probabilities=probabilities[row_index].numpy().astype(np.float16),
            )
            record: dict[str, Any] = {
                "case_id": str(case_id),
                "image_path": str(image_path),
                "age": float(age_prediction[row_index].item()),
                "sex_probability": float(sex_probability[row_index].item()),
                "sex_prediction": int(sex_probability[row_index].item() >= 0.5),
                "cv_risk": float(cv_risk_prediction[row_index].item()),
                "segmentation_confidence_mean": float(confidence[row_index].item()),
                "segmentation_probability_path": str(probability_path),
            }
            if "age_raw" in batch:
                record["age_target"] = float(batch["age_raw"][row_index].detach().cpu().item())
            if "sex_target" in batch:
                record["sex_target"] = int(batch["sex_target"][row_index].detach().cpu().item())
            if "cv_risk_raw" in batch:
                record["cv_risk_target"] = float(batch["cv_risk_raw"][row_index].detach().cpu().item())
            records.append(record)
        return records

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is None:
            return {"optimizer": optimizer}
        scheduler = self.hparams.scheduler(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def _set_backbone_trainable(self, enabled: bool) -> None:
        for parameter in self.net.segmentation_net.parameters():
            parameter.requires_grad = enabled
        self._backbone_is_frozen = not enabled

    def on_fit_start(self) -> None:
        if int(self.hparams.backbone_freeze_epochs) > 0:
            self._set_backbone_trainable(False)

    def on_train_epoch_start(self) -> None:
        freeze_epochs = int(self.hparams.backbone_freeze_epochs)
        should_freeze = freeze_epochs > 0 and self.current_epoch < freeze_epochs
        if should_freeze:
            self._set_backbone_trainable(False)
            self.net.segmentation_net.eval()
            self.log("train/backbone_frozen", 1.0, on_step=False, on_epoch=True)
            return
        if self._backbone_is_frozen:
            self._set_backbone_trainable(True)
        self.log("train/backbone_frozen", 0.0, on_step=False, on_epoch=True)

    def _log_r2(self, *, prefix: str, predictions: list[torch.Tensor], targets: list[torch.Tensor], metric_name: str) -> float | None:
        if not predictions or not targets:
            return None
        pred_values = torch.cat(predictions).numpy()
        target_values = torch.cat(targets).numpy()
        score = float(r2_score(target_values, pred_values))
        self.log(f"{prefix}/{metric_name}", score, prog_bar=False)
        predictions.clear()
        targets.clear()
        return score

    def _safe_metric_scalar(self, metric: Any) -> float:
        value = metric.compute() if hasattr(metric, "compute") else metric
        scalar = float(value.detach().cpu().item() if hasattr(value, "detach") else value)
        if not np.isfinite(scalar):
            return 0.0
        return scalar

    def on_train_epoch_end(self) -> None:
        self._log_r2(
            prefix="train",
            predictions=self._train_age_predictions,
            targets=self._train_age_targets,
            metric_name="age_r2",
        )
        self._log_r2(
            prefix="train",
            predictions=self._train_cv_risk_predictions,
            targets=self._train_cv_risk_targets,
            metric_name="cv_risk_r2",
        )

    def on_validation_epoch_end(self) -> None:
        age_r2 = self._log_r2(
            prefix="val",
            predictions=self._val_age_predictions,
            targets=self._val_age_targets,
            metric_name="age_r2",
        )
        cv_risk_r2 = self._log_r2(
            prefix="val",
            predictions=self._val_cv_risk_predictions,
            targets=self._val_cv_risk_targets,
            metric_name="cv_risk_r2",
        )
        score = _compose_validation_score(
            fg_dice=self._safe_metric_scalar(self.val_fg_dice),
            sex_auroc=self._safe_metric_scalar(self.val_sex_auroc),
            age_r2=age_r2,
            cv_risk_r2=cv_risk_r2,
        )
        self.log("val/score", score, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self) -> None:
        self._log_r2(
            prefix="test",
            predictions=self._test_age_predictions,
            targets=self._test_age_targets,
            metric_name="age_r2",
        )
        self._log_r2(
            prefix="test",
            predictions=self._test_cv_risk_predictions,
            targets=self._test_cv_risk_targets,
            metric_name="cv_risk_r2",
        )


def load_model_checkpoint(module: nn.Module, checkpoint_path: Path) -> None:
    state = torch.load(checkpoint_path, map_location="cpu")
    state_dict = state.get("state_dict", state)
    candidates = []
    base_state = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith("optimizer") and not key.startswith("lr_scheduler")
    }
    candidates.append(base_state)
    candidates.append({key.removeprefix("net."): value for key, value in base_state.items()})

    target_state = module.state_dict()
    for candidate in candidates:
        if set(candidate) == set(target_state):
            module.load_state_dict(candidate)
            return

    best_candidate: dict[str, Any] = {}
    best_size = -1
    for candidate in candidates:
        compatible_state = {
            key: value
            for key, value in candidate.items()
            if key in target_state and target_state[key].shape == value.shape
        }
        if len(compatible_state) > best_size:
            best_candidate = compatible_state
            best_size = len(compatible_state)
    if best_candidate:
        module.load_state_dict(best_candidate, strict=False)
