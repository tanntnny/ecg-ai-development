from __future__ import annotations

from utils.configs import PresetConfig


def build_model(cfg: PresetConfig):
    """Build the simple MNIST CNN classifier.

    Description:
        Two-convolution baseline for MNIST classification.

    Input:
        image: `(batch, 1, 28, 28)`

    Output:
        logits: `(batch, num_classes)`
    """
    import lightning as L
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

    hidden_channels = cfg.model.hidden_channels or [16, 32]

    class MNISTCNN(L.LightningModule):
        """Simple convolutional image classifier for MNIST-sized inputs."""

        def __init__(self) -> None:
            super().__init__()
            self.save_hyperparameters(
                {
                    "learning_rate": cfg.model.learning_rate,
                    "num_classes": cfg.model.num_classes,
                    "hidden_channels": hidden_channels,
                    "dropout": cfg.model.dropout,
                }
            )
            self.conv1 = nn.Conv2d(1, hidden_channels[0], kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(hidden_channels[0], hidden_channels[1], kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(2)
            self.dropout = nn.Dropout(cfg.model.dropout)
            self.fc1 = nn.Linear(hidden_channels[1] * 7 * 7, 128)
            self.fc2 = nn.Linear(128, cfg.model.num_classes)
            self.train_acc = MulticlassAccuracy(num_classes=cfg.model.num_classes)
            self.val_acc = MulticlassAccuracy(num_classes=cfg.model.num_classes)
            self.test_acc = MulticlassAccuracy(num_classes=cfg.model.num_classes)
            self.test_f1 = MulticlassF1Score(num_classes=cfg.model.num_classes, average="macro")

        def forward(self, x):
            """Map MNIST images from `(batch, 1, 28, 28)` to logits `(batch, num_classes)`."""
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = torch.flatten(x, 1)
            x = self.dropout(F.relu(self.fc1(x)))
            return self.fc2(x)

        def training_step(self, batch, batch_idx):
            loss, preds, targets = self._step(batch)
            self.train_acc(preds, targets)
            self.log("train_loss", loss, prog_bar=True)
            self.log("train_acc", self.train_acc, prog_bar=True)
            return loss

        def validation_step(self, batch, batch_idx):
            loss, preds, targets = self._step(batch)
            self.val_acc(preds, targets)
            self.log("val_loss", loss, prog_bar=True)
            self.log("val_acc", self.val_acc, prog_bar=True)

        def test_step(self, batch, batch_idx):
            loss, preds, targets = self._step(batch)
            self.test_acc(preds, targets)
            self.test_f1(preds, targets)
            self.log("test_loss", loss)
            self.log("test_acc", self.test_acc)
            self.log("test_f1_macro", self.test_f1)

        def predict_step(self, batch, batch_idx):
            x, y = batch
            logits = self(x)
            probabilities = torch.softmax(logits, dim=1)
            confidence, preds = torch.max(probabilities, dim=1)
            return {
                "batch_idx": batch_idx,
                "pred": preds.detach().cpu(),
                "target": y.detach().cpu(),
                "confidence": confidence.detach().cpu(),
            }

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=cfg.model.learning_rate)

        def _step(self, batch):
            x, y = batch
            logits = self(x)
            loss = F.cross_entropy(logits, y)
            preds = torch.argmax(logits, dim=1)
            return loss, preds, y

    return MNISTCNN()
