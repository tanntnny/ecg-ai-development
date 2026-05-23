from __future__ import annotations

from typing import Any, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from src.data.datasets.hybrid_ecg_digitiser_dataset import HybridEcgDigitiserDataset


class HybridEcgDigitiserDataModule(LightningDataModule):
    def __init__(
        self,
        *,
        manifest_csv: str,
        source_type: str | None = None,
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = False,
        max_train_samples: int | None = None,
        max_val_samples: int | None = None,
        max_test_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if self.data_train is None:
            self.data_train = HybridEcgDigitiserDataset(
                manifest_csv=self.hparams.manifest_csv,
                split="train",
                source_type=self.hparams.source_type,
                max_samples=self.hparams.max_train_samples,
            )
        if self.data_val is None:
            self.data_val = HybridEcgDigitiserDataset(
                manifest_csv=self.hparams.manifest_csv,
                split="val",
                source_type=self.hparams.source_type,
                max_samples=self.hparams.max_val_samples,
            )
        if self.data_test is None:
            self.data_test = HybridEcgDigitiserDataset(
                manifest_csv=self.hparams.manifest_csv,
                split="test",
                source_type=self.hparams.source_type,
                max_samples=self.hparams.max_test_samples,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=self.hparams.num_workers > 0,
        )
