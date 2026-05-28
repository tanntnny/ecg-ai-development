from typing import Tuple, Literal

import torch
import torch.nn as nn
from lightning import LightningModule
from torchmetrics import MeanMetric, MaxMetric
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryPrecision,
    BinaryRecall,
    BinaryF1Score
)
from sklearn.metrics import r2_score


class HubertEcgLitModule(LightningModule):
    """
    LightningModule for fine-tuning HuBERT-ECG on age / sex / cv_risk prediction.
    
    Supports three targets:
      - "age"       → regression
      - "sex"       → binary classification
      - "cv_risk"   → regression

    Input:
      - signal batch `(batch, leads, time)` or `(batch, time)`

    Output:
      - scalar prediction `(batch,)`
    """

    def __init__(
        self,
        backbone: nn.Module,
        target: Literal["age", "sex", "cv_risk"],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        dropout: float = 0.1,
        compile: bool = False,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()

        # Save hyperparameters (logged & checkpointed)
        self.save_hyperparameters(logger=True, ignore=["backbone"])

        self.backbone = backbone
        self.target = target

        hidden_size = backbone.config.hidden_size

        # Simple classification / regression head
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # ── Loss & Metrics ──────────────────────────────────────────────────
        if target == "sex":
            self.criterion = nn.BCEWithLogitsLoss()
            self.train_acc = BinaryAccuracy()
            self.val_acc   = BinaryAccuracy()
            self.test_acc  = BinaryAccuracy()
            self.val_auroc = BinaryAUROC()
            self.test_auroc = BinaryAUROC()

            self.val_precision_female = BinaryPrecision()
            self.val_recall_female    = BinaryRecall()
            self.val_f1_female        = BinaryF1Score()

            self.val_precision_male   = BinaryPrecision()
            self.val_recall_male      = BinaryRecall()
            self.val_f1_male          = BinaryF1Score()

            self.test_precision_female = BinaryPrecision()
            self.test_recall_female    = BinaryRecall()
            self.test_f1_female        = BinaryF1Score()

            self.test_precision_male   = BinaryPrecision()
            self.test_recall_male      = BinaryRecall()
            self.test_f1_male          = BinaryF1Score()
        else:
            # regression: age or cv_risk
            self.criterion = nn.MSELoss()
            self.train_mae = MeanAbsoluteError()
            self.val_mae   = MeanAbsoluteError()
            self.test_mae  = MeanAbsoluteError()

            self.train_rmse = MeanSquaredError(squared=False)
            self.val_rmse   = MeanSquaredError(squared=False)
            self.test_rmse  = MeanSquaredError(squared=False)

            self.train_mse = MeanSquaredError(squared=True)
            self.val_mse   = MeanSquaredError(squared=True)
            self.test_mse  = MeanSquaredError(squared=True)

            # Buffers for R2 computation
            self.train_preds = []
            self.train_targets = []

            self.val_preds = []
            self.val_targets = []

            self.test_preds = []
            self.test_targets = []


        # Loss averaging
        self.train_loss = MeanMetric()
        self.val_loss   = MeanMetric()

        # Best val metric tracking
        self.val_best = MaxMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ECG signals `(batch, leads, time)` or `(batch, time)` to scalar outputs `(batch,)`."""
        # If multi-lead input → simple average across leads (you can improve this later)
        # (B, C=12, T) → [B, T*12]
        x = x.reshape(x.shape[0], -1)

        # HuBERT forward
        outputs = self.backbone(x, output_hidden_states=False)

        # Mean pooling over sequence dimension
        pooled = outputs.last_hidden_state.mean(dim=1)  # (B, hidden_size)

        # Head → single scalar per sample
        out = self.head(pooled).squeeze(-1)  # (B,)
        return out

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward + loss + predictions"""
        signals, targets = batch
        logits = self.forward(signals)

        if self.target == "sex":
            loss = self.criterion(logits, targets.float())
            preds = torch.sigmoid(logits)  # probabilities
        else:
            loss = self.criterion(logits, targets.float())
            preds = logits  # direct regression output

        return loss, preds, targets

    # ── Training ────────────────────────────────────────────────────────────
    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        loss, preds, targets = self.model_step(batch)

        self.train_loss(loss)

        if self.target == "sex":
            self.train_acc(preds, targets.int())
            self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        else:
            self.train_mae(preds, targets)
            self.train_mse(preds, targets)
            self.train_rmse(preds, targets)

            self.train_preds.append(preds.detach().cpu())
            self.train_targets.append(targets.detach().cpu())

            self.log("train/mae",  self.train_mae, on_step=False, on_epoch=True, prog_bar=True)
            self.log("train/mse", self.train_mse, on_step=False, on_epoch=True)
            self.log("train/rmse", self.train_rmse, on_step=False, on_epoch=True)

        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss
    
    def on_train_epoch_end(self):
        if self.target != "sex":
            preds = torch.cat(self.train_preds).numpy()
            targets = torch.cat(self.train_targets).numpy()

            r2 = r2_score(targets, preds)
            self.log("train/r2", r2, prog_bar=False)

            self.train_preds.clear()
            self.train_targets.clear()

    # ── Validation ──────────────────────────────────────────────────────────
    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        loss, preds, targets = self.model_step(batch)

        self.val_loss(loss)

        if self.target == "sex":
            self.val_acc(preds, targets.int())
            self.val_auroc(preds, targets.int())

            # Female = positive class (1)
            self.val_precision_female(preds, targets.int())
            self.val_recall_female(preds, targets.int())
            self.val_f1_female(preds, targets.int())

            # Male = negative class → invert
            self.val_precision_male(1 - preds, 1 - targets.int())
            self.val_recall_male(1 - preds, 1 - targets.int())
            self.val_f1_male(1 - preds, 1 - targets.int())

            self.log("val/acc",   self.val_acc,   on_epoch=True, prog_bar=True)
            self.log("val/auroc", self.val_auroc, on_epoch=True, prog_bar=True)
            self.log("val/precision_female", self.val_precision_female, on_epoch=True)
            self.log("val/recall_female", self.val_recall_female, on_epoch=True)
            self.log("val/f1_female", self.val_f1_female, on_epoch=True)
            self.log("val/precision_male", self.val_precision_male, on_epoch=True)
            self.log("val/recall_male", self.val_recall_male, on_epoch=True)
            self.log("val/f1_male", self.val_f1_male, on_epoch=True)

        else:
            self.val_mae(preds, targets)
            self.val_mse(preds, targets)
            self.val_rmse(preds, targets)
            self.val_preds.append(preds.detach().cpu())
            self.val_targets.append(targets.detach().cpu())

            self.log("val/mae",  self.val_mae,  on_epoch=True, prog_bar=True)
            self.log("val/mse", self.val_mse, on_epoch=True)
            self.log("val/rmse", self.val_rmse, on_epoch=True)

        self.log("val/loss", self.val_loss, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        if self.target == "sex":
            current = self.val_auroc.compute()
        else:
            preds = torch.cat(self.val_preds).numpy()
            targets = torch.cat(self.val_targets).numpy()

            current = r2_score(targets, preds)

            self.log("val/r2", current, prog_bar=True)

            self.val_preds.clear()
            self.val_targets.clear()

        self.val_best(current)
        self.log("val/best", self.val_best.compute(), sync_dist=True, prog_bar=True)

    # ── Test ────────────────────────────────────────────────────────────────
    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        loss, preds, targets = self.model_step(batch)

        if self.target == "sex":
            self.test_acc(preds, targets.int())
            self.test_auroc(preds, targets.int())
            # Female = positive class (1)
            self.test_precision_female(preds, targets.int())
            self.test_recall_female(preds, targets.int())
            self.test_f1_female(preds, targets.int())

            # Male = negative class → invert
            self.test_precision_male(1 - preds, 1 - targets.int())
            self.test_recall_male(1 - preds, 1 - targets.int())
            self.test_f1_male(1 - preds, 1 - targets.int())

            self.log("test/acc",   self.test_acc,   on_epoch=True)
            self.log("test/auroc", self.test_auroc, on_epoch=True)
            self.log("test/precision_female", self.test_precision_female, on_epoch=True)
            self.log("test/recall_female", self.test_recall_female, on_epoch=True)
            self.log("test/f1_female", self.test_f1_female, on_epoch=True)
            self.log("test/precision_male", self.test_precision_male, on_epoch=True)
            self.log("test/recall_male", self.test_recall_male, on_epoch=True)
            self.log("test/f1_male", self.test_f1_male, on_epoch=True)
        else:
            self.test_mae(preds, targets)
            self.test_mse(preds, targets)
            self.test_rmse(preds, targets)
            self.test_preds.append(preds.detach().cpu())
            self.test_targets.append(targets.detach().cpu())

            self.log("test/mae",  self.test_mae,  on_epoch=True)
            self.log("test/mse", self.test_mse, on_epoch=True)
            self.log("test/rmse", self.test_rmse, on_epoch=True)

    def on_test_epoch_end(self):
        if self.target != "sex":
            preds = torch.cat(self.test_preds).numpy()
            targets = torch.cat(self.test_targets).numpy()

            r2 = r2_score(targets, preds)

            self.log("test/r2", r2, prog_bar=True)

            self.test_preds.clear()
            self.test_targets.clear()

    # ── Optimizer & Scheduler ───────────────────────────────────────────────
    def configure_optimizers(self):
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

    # Optional: compile for speed (Lightning 2.0+)
    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.backbone = torch.compile(self.backbone)


# ── Example instantiation (for testing) ─────────────────────────────────
if __name__ == "__main__":
    from transformers import AutoModel
    from torch.optim import Adam
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    backbone = AutoModel.from_pretrained(
        "Edoardo-BS/hubert-ecg-small",
        trust_remote_code=True
    )

    model = HubertEcgLitModule(
        backbone=backbone,
        target="age",           # or "sex" / "cv_risk"
        optimizer=Adam,
        scheduler=ReduceLROnPlateau,
        dropout=0.1
    )

    print(model)
