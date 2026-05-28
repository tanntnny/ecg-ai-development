from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import nn
from torchmetrics import MeanMetric


class ResidualTemporalBlock(nn.Module):
    """Residual 1D convolution block that preserves `(batch, channels, samples)`."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        padding = dilation
        norm_groups = max(1, min(8, channels))
        while channels % norm_groups != 0 and norm_groups > 1:
            norm_groups -= 1
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GroupNorm(norm_groups, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GroupNorm(norm_groups, channels),
        )
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map `(batch, channels, samples)` to `(batch, channels, samples)`."""
        return self.activation(x + self.net(x))


class HybridWaveformRefiner(nn.Module):
    """Refine provisional ECG waveforms with temporal convolutions.

    Input:
        `provisional_waveform`: `(batch, num_leads, samples)`
        `provisional_visibility`: `(batch, num_leads, samples)`

    Output:
        tuple of:
        - refined waveform `(batch, num_leads, samples)`
        - per-lead confidence `(batch, num_leads)`
    """

    def __init__(
        self,
        *,
        num_leads: int = 12,
        hidden_channels: int = 64,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        input_channels = num_leads * 2
        norm_groups = max(1, min(8, hidden_channels))
        while hidden_channels % norm_groups != 0 and norm_groups > 1:
            norm_groups -= 1
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, hidden_channels, kernel_size=7, padding=3),
            nn.GroupNorm(norm_groups, hidden_channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualTemporalBlock(hidden_channels, dilation=2 ** block_idx) for block_idx in range(num_blocks)]
        )
        self.delta_head = nn.Conv1d(hidden_channels, num_leads, kernel_size=1)
        self.confidence_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_channels, num_leads),
        )

    def forward(
        self,
        *,
        provisional_waveform: torch.Tensor,
        provisional_visibility: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine waveforms from `(batch, leads, samples)` inputs."""
        features = torch.cat([provisional_waveform, provisional_visibility], dim=1)
        encoded = self.blocks(self.stem(features))
        delta = self.delta_head(encoded)
        refined = provisional_waveform + delta
        confidence = torch.sigmoid(self.confidence_head(encoded))
        return refined, confidence


class HybridEcgDigitiserLitModule(LightningModule):
    """Lightning wrapper for the hybrid ECG waveform refiner.

    Input:
        batch dict with waveform and visibility tensors shaped `(batch, num_leads, samples)`.

    Output:
        training/validation/test loss scalars, or prediction dict containing:
        - `refined_waveform`: `(batch, num_leads, samples)`
        - `confidence`: `(batch, num_leads)`
    """

    def __init__(
        self,
        *,
        net: nn.Module,
        optimizer: Any,
        scheduler: Any | None = None,
        smoothness_weight: float = 0.05,
        confidence_weight: float = 0.1,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.net = net
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.train_waveform_mae = MeanMetric()
        self.val_waveform_mae = MeanMetric()
        self.test_waveform_mae = MeanMetric()

    def forward(
        self,
        *,
        provisional_waveform: torch.Tensor,
        provisional_visibility: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map waveform inputs `(batch, leads, samples)` to refined waveform and confidence."""
        return self.net(
            provisional_waveform=provisional_waveform,
            provisional_visibility=provisional_visibility,
        )

    def _compute_losses(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        provisional_waveform = batch["provisional_waveform"]
        provisional_visibility = batch["provisional_visibility"]
        target_waveform = batch["target_waveform"]
        target_visibility = batch["target_visibility"]

        refined, confidence = self(
            provisional_waveform=provisional_waveform,
            provisional_visibility=provisional_visibility,
        )
        mask = target_visibility
        denom = mask.sum().clamp_min(1.0)
        waveform_l1 = (torch.abs(refined - target_waveform) * mask).sum() / denom

        smoothness = torch.tensor(0.0, device=refined.device)
        if refined.shape[-1] > 1:
            delta = refined[..., 1:] - refined[..., :-1]
            smoothness = delta.abs().mean()

        confidence_target = target_visibility.mean(dim=-1)
        confidence_loss = F.l1_loss(confidence, confidence_target)
        total = waveform_l1 + self.hparams.smoothness_weight * smoothness + self.hparams.confidence_weight * confidence_loss
        return total, {
            "waveform_l1": waveform_l1.detach(),
            "smoothness": smoothness.detach(),
            "confidence_loss": confidence_loss.detach(),
        }

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        _ = batch_idx
        loss, metrics = self._compute_losses(batch)
        self.train_loss(loss)
        self.train_waveform_mae(metrics["waveform_l1"])
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/waveform_mae", self.train_waveform_mae, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/smoothness", metrics["smoothness"], on_step=False, on_epoch=True)
        self.log("train/confidence_loss", metrics["confidence_loss"], on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        _ = batch_idx
        loss, metrics = self._compute_losses(batch)
        self.val_loss(loss)
        self.val_waveform_mae(metrics["waveform_l1"])
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/waveform_mae", self.val_waveform_mae, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/smoothness", metrics["smoothness"], on_step=False, on_epoch=True)
        self.log("val/confidence_loss", metrics["confidence_loss"], on_step=False, on_epoch=True)

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        _ = batch_idx
        loss, metrics = self._compute_losses(batch)
        self.test_loss(loss)
        self.test_waveform_mae(metrics["waveform_l1"])
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True)
        self.log("test/waveform_mae", self.test_waveform_mae, on_step=False, on_epoch=True)
        self.log("test/smoothness", metrics["smoothness"], on_step=False, on_epoch=True)
        self.log("test/confidence_loss", metrics["confidence_loss"], on_step=False, on_epoch=True)

    def predict_step(self, batch: dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0) -> dict[str, torch.Tensor]:
        _ = (batch_idx, dataloader_idx)
        refined, confidence = self(
            provisional_waveform=batch["provisional_waveform"],
            provisional_visibility=batch["provisional_visibility"],
        )
        return {"refined_waveform": refined, "confidence": confidence}

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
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
        return {"optimizer": optimizer}

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)
