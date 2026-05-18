from typing import Literal, Tuple

import torch
import torch.nn as nn
from lightning import LightningModule


class DummyEcgLitModule(LightningModule):
    def __init__(
        self,
        target: Literal["age", "sex", "cv_risk"] = "age",
        optimizer: torch.optim.Optimizer = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.target = target
        self.model = nn.Sequential(nn.Flatten(), nn.LazyLinear(1))
        self.optimizer_factory = optimizer
        self.loss_fn = nn.BCEWithLogitsLoss() if target == "sex" else nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).squeeze(-1)

    def _step(self, batch: Tuple[torch.Tensor, torch.Tensor], stage: str) -> torch.Tensor:
        signals, targets = batch
        preds = self(signals)
        loss = self.loss_fn(preds, targets.float())
        self.log(f"{stage}/loss", loss, on_step=False, on_epoch=True, prog_bar=(stage != "test"))
        return loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self):
        optimizer_factory = self.optimizer_factory or torch.optim.SGD
        if callable(optimizer_factory):
            return optimizer_factory(params=self.parameters())
        return optimizer_factory
