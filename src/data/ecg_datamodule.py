from typing import Any, Dict, Optional, Literal

import torch
from lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset, random_split
from src.data.datasets.ecg_dataset import ECGCSVDataset
from torchvision.transforms import transforms


class ECGDataModule(LightningDataModule):
    def __init__(
        self,
        metadata_csv: str = "data/ECG/data_config.csv",
        preprocessed_dir: str = "data/ECG/preprocessed",
        target: Literal["age", "sex", "cv_risk"] = "age",
        val_size: float = 0.1,
        test_size: float = 0.1,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = False,
        random_state: int = 42,
        transform: transforms = None
    ) -> None:

        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        
        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size
            
        if not self.data_train and not self.data_val and not self.data_test:
            self.data_train = ECGCSVDataset(
                metadata_csv=self.hparams.metadata_csv,
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="train",
                target=self.hparams.target,
                val_size=self.hparams.val_size,
                test_size=self.hparams.test_size,
                random_state=self.hparams.random_state,
                transform=None,
            )
            self.data_val = ECGCSVDataset(
                metadata_csv=self.hparams.metadata_csv,
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="val",
                target=self.hparams.target,
                val_size=self.hparams.val_size,
                test_size=self.hparams.test_size,
                random_state=self.hparams.random_state,
                transform=None,
            )
            self.data_test = ECGCSVDataset(
                metadata_csv=self.hparams.metadata_csv,
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="test",
                target=self.hparams.target,
                val_size=self.hparams.val_size,
                test_size=self.hparams.test_size,
                random_state=self.hparams.random_state,
                transform=None,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            persistent_workers=True
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=True
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=True
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass


if __name__ == "__main__":
    _ = ECGDataModule()
