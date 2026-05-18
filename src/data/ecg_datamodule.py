from typing import Any, Dict, Literal, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import transforms

from src.data.datasets.ecg_dataset import ECGCSVDataset, load_ecg_metadata, split_ecg_metadata


class ECGDataModule(LightningDataModule):
    def __init__(
        self,
        metadata_csv: str = "data/ecg-old/preprocessed/data_config.csv",
        preprocessed_dir: str = "data/ecg-old/preprocessed",
        target: Literal["age", "sex", "cv_risk"] = "age",
        split_mode: Literal["single_split", "holdout_kfold"] = "single_split",
        val_size: float = 0.1,
        test_size: float = 0.1,
        holdout_test_size: float = 0.1,
        num_folds: int = 5,
        fold_index: int = 0,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = False,
        random_state: int = 42,
        transform: transforms = None,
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
            df = load_ecg_metadata(
                metadata_csv=self.hparams.metadata_csv,
                target=self.hparams.target,
            )
            train_df, val_df, test_df = split_ecg_metadata(
                df=df,
                target=self.hparams.target,
                split_mode=self.hparams.split_mode,
                val_size=self.hparams.val_size,
                test_size=self.hparams.test_size,
                holdout_test_size=self.hparams.holdout_test_size,
                num_folds=self.hparams.num_folds,
                fold_index=self.hparams.fold_index,
                random_state=self.hparams.random_state,
            )
            self.data_train = ECGCSVDataset(
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="train",
                target=self.hparams.target,
                transform=self.hparams.transform,
                dataframe=train_df,
            )
            self.data_val = ECGCSVDataset(
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="val",
                target=self.hparams.target,
                transform=self.hparams.transform,
                dataframe=val_df,
            )
            self.data_test = ECGCSVDataset(
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="test",
                target=self.hparams.target,
                transform=self.hparams.transform,
                dataframe=test_df,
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
            persistent_workers=self.hparams.num_workers > 0,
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
            persistent_workers=self.hparams.num_workers > 0,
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
            persistent_workers=self.hparams.num_workers > 0,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass


if __name__ == "__main__":
    _ = ECGDataModule()
