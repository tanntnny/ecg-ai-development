from __future__ import annotations

import json
from pathlib import Path

from utils.configs import PresetConfig


def _ensure_dirs(cfg: PresetConfig) -> None:
    for value in (
        cfg.data.root,
        cfg.data.raw_dir,
        cfg.data.cleaned_dir,
        cfg.data.preprocessed_dir,
        cfg.data.features_dir,
        cfg.data.splits_dir,
        cfg.data.external_dir,
    ):
        if value is not None:
            Path(value).mkdir(parents=True, exist_ok=True)


def download_data(cfg: PresetConfig) -> None:
    _ensure_dirs(cfg)
    from torchvision import datasets

    datasets.MNIST(root=cfg.data.raw_dir, train=True, download=True)
    datasets.MNIST(root=cfg.data.raw_dir, train=False, download=True)


def prepare_data(cfg: PresetConfig) -> None:
    _ensure_dirs(cfg)
    from torchvision import datasets

    try:
        train_data = datasets.MNIST(root=cfg.data.raw_dir, train=True, download=False)
        test_data = datasets.MNIST(root=cfg.data.raw_dir, train=False, download=False)
    except RuntimeError as exc:
        raise RuntimeError(
            "MNIST raw files are missing. Run `python src/main.py download --preset ...` first."
        ) from exc

    val_count = int(len(train_data) * cfg.data.val_split)
    train_count = len(train_data) - val_count
    manifest = {
        "dataset": "mnist",
        "raw_dir": cfg.data.raw_dir,
        "preprocessed_dir": cfg.data.preprocessed_dir,
        "splits": {
            "train": train_count,
            "val": val_count,
            "test": len(test_data),
        },
    }
    split_path = Path(cfg.data.splits_dir) / "mnist_splits.json"
    split_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def build_datamodule(cfg: PresetConfig):
    import lightning as L
    import torch
    from torch.utils.data import DataLoader, Subset, random_split
    from torchvision import datasets, transforms

    class MNISTDataModule(L.LightningDataModule):
        def __init__(self, preset: PresetConfig) -> None:
            super().__init__()
            self.cfg = preset
            self.transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,)),
                ]
            )
            self.train_dataset = None
            self.val_dataset = None
            self.test_dataset = None
            self.predict_dataset = None

        def setup(self, stage: str | None = None) -> None:
            try:
                full_train = datasets.MNIST(
                    root=self.cfg.data.raw_dir,
                    train=True,
                    download=False,
                    transform=self.transform,
                )
                test_dataset = datasets.MNIST(
                    root=self.cfg.data.raw_dir,
                    train=False,
                    download=False,
                    transform=self.transform,
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    "MNIST raw files are missing. Run `python src/main.py download --preset ...` first."
                ) from exc

            val_count = max(1, int(len(full_train) * self.cfg.data.val_split))
            train_count = len(full_train) - val_count
            generator = torch.Generator().manual_seed(self.cfg.runtime.seed)
            train_dataset, val_dataset = random_split(
                full_train,
                [train_count, val_count],
                generator=generator,
            )

            self.train_dataset = _limit(train_dataset, self.cfg.data.max_train_samples)
            self.val_dataset = _limit(val_dataset, self.cfg.data.max_val_samples)
            self.test_dataset = _limit(test_dataset, self.cfg.data.max_test_samples)
            self.predict_dataset = _limit(test_dataset, self.cfg.data.max_predict_samples)

        def train_dataloader(self):
            return self._loader(self.train_dataset, shuffle=True)

        def val_dataloader(self):
            return self._loader(self.val_dataset, shuffle=False)

        def test_dataloader(self):
            return self._loader(self.test_dataset, shuffle=False)

        def predict_dataloader(self):
            return self._loader(self.predict_dataset, shuffle=False)

        def _loader(self, dataset, shuffle: bool):
            return DataLoader(
                dataset,
                batch_size=self.cfg.data.batch_size,
                shuffle=shuffle,
                num_workers=self.cfg.data.num_workers,
                persistent_workers=self.cfg.data.num_workers > 0,
            )

    def _limit(dataset, limit: int | None):
        if limit is None:
            return dataset
        return Subset(dataset, range(min(limit, len(dataset))))

    return MNISTDataModule(cfg)
