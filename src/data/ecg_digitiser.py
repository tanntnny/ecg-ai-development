from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from lightning import LightningDataModule
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from utils.configs import PresetConfig


WORKFLOW_MODULES = {
    "download_ecg_digitiser_data": "src.pipeline.download_ecg_digitiser_data",
    "download_ecg_digitiser_data_kaggle": "src.pipeline.download_ecg_digitiser_data_kaggle",
    "prepare_ecg_digitiser_data": "src.pipeline.prepare_ecg_digitiser_data",
    "prepare_ecg_digitiser_infer_inputs": "src.pipeline.prepare_ecg_digitiser_infer_inputs",
    "prepare_ecg_digitiser_finetune_v2": "src.pipeline.prepare_ecg_digitiser_finetune_v2",
    "prepare_hybrid_ecg_digitiser_data": "src.pipeline.prepare_hybrid_ecg_digitiser_data",
}

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def download_data(cfg: PresetConfig) -> None:
    _run_named_workflow(cfg.download.name, cfg.download.params, cfg)


def prepare_data(cfg: PresetConfig) -> None:
    _run_named_workflow(cfg.prepare.name, cfg.prepare.params, cfg)


def artifacts_ready(cfg: PresetConfig) -> bool:
    if cfg.data.params.get("supervised_manifest_csv"):
        manifest_path = Path(str(cfg.data.params["supervised_manifest_csv"])).expanduser()
        stats_path = Path(str(cfg.data.params.get("target_stats_json", ""))).expanduser() if cfg.data.params.get("target_stats_json") else None
        return manifest_path.is_file() and stats_path is not None and stats_path.is_file()

    if cfg.data.params.get("manifest_csv"):
        return Path(str(cfg.data.params["manifest_csv"])).expanduser().is_file()

    dataset_root_value = cfg.data.params.get("dataset_root") or cfg.data.params.get("dataset_output_dir")
    if not dataset_root_value:
        return False
    dataset_root = Path(str(dataset_root_value)).expanduser()
    expected_dirs = [dataset_root / "imagesTr", dataset_root / "labelsTr"]
    return all(path.is_dir() for path in expected_dirs)


def build_datamodule(cfg: PresetConfig):
    if cfg.data.params.get("supervised_manifest_csv"):
        params: dict[str, Any] = dict(cfg.data.params)
        params.setdefault("predict_image_dir", cfg.inference.params.get("input_image_dir"))
        params.setdefault("predict_split", cfg.inference.params.get("predict_split", "test"))
        params.setdefault("image_size", params.get("image_size", [512, 512]))
        params.setdefault("batch_size", cfg.data.batch_size)
        params.setdefault("num_workers", cfg.data.num_workers)
        params.setdefault("max_train_samples", cfg.data.max_train_samples)
        params.setdefault("max_val_samples", cfg.data.max_val_samples)
        params.setdefault("max_test_samples", cfg.data.max_test_samples)
        params.setdefault("max_predict_samples", cfg.data.max_predict_samples)
        return EcgDigitiserSupervisedDataModule(**params)

    if cfg.data.params.get("manifest_csv"):
        return HybridEcgDigitiserDataModule(
            manifest_csv=cfg.data.params["manifest_csv"],
            source_type=cfg.data.params.get("source_type"),
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.params.get("pin_memory", False),
            max_train_samples=cfg.data.max_train_samples,
            max_val_samples=cfg.data.max_val_samples,
            max_test_samples=cfg.data.max_test_samples,
        )

    params: dict[str, Any] = dict(cfg.data.params)
    params.setdefault("dataset_root", params.get("dataset_output_dir"))
    params.setdefault("splits_file", resolve_splits_file(cfg))
    params.setdefault("predict_image_dir", cfg.inference.params.get("input_image_dir"))
    params.setdefault("image_size", params.get("image_size", [512, 512]))
    params.setdefault("batch_size", cfg.data.batch_size)
    params.setdefault("num_workers", cfg.data.num_workers)
    params.setdefault("max_train_samples", cfg.data.max_train_samples)
    params.setdefault("max_val_samples", cfg.data.max_val_samples)
    params.setdefault("max_test_samples", cfg.data.max_test_samples)
    params.setdefault("max_predict_samples", cfg.data.max_predict_samples)
    return EcgDigitiserDataModule(**params)


def resolve_splits_file(cfg: PresetConfig) -> str | None:
    candidates = [
        cfg.data.params.get("splits_file"),
        cfg.prepare.params.get("splits_file"),
        cfg.train.params.get("splits_file"),
    ]
    for candidate in candidates:
        if candidate:
            return str(Path(candidate))
    dataset_root = cfg.data.params.get("dataset_root")
    if dataset_root:
        dataset_root_path = Path(str(dataset_root)).expanduser()
        splits_path = dataset_root_path.parent / "splits_final.json"
        if splits_path.is_file():
            return str(splits_path)
    return None


def _run_named_workflow(name: str | None, params: dict[str, Any], cfg: PresetConfig) -> None:
    if not name:
        raise ValueError("Enabled ECG digitiser stages must set `name`.")
    if name not in WORKFLOW_MODULES:
        raise ValueError(f"Unsupported ECG digitiser data workflow: {name}")
    module = _import_workflow_module(WORKFLOW_MODULES[name])
    module.run(_to_namespace({"pipeline": _with_preset_name(params, cfg)}))


def _import_workflow_module(module_name: str):
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        fallback_name: str | None = None
        if module_name.startswith("src."):
            fallback_name = module_name[4:]
        elif not module_name.startswith("src."):
            fallback_name = f"src.{module_name}"
        if fallback_name is None or exc.name != module_name:
            raise
        return import_module(fallback_name)


def _to_namespace(data: Any) -> Any:
    if isinstance(data, dict):
        return SimpleNamespace(**{key: _to_namespace(value) for key, value in data.items()})
    if isinstance(data, list):
        return [_to_namespace(item) for item in data]
    return data


def _with_preset_name(params: dict[str, Any], cfg: PresetConfig) -> dict[str, Any]:
    merged = dict(params)
    merged.setdefault("preset_name", cfg.id)
    return merged


def _normalize_image_size(image_size: int | list[int] | tuple[int, int]) -> tuple[int, int]:
    if isinstance(image_size, int):
        return (image_size, image_size)
    if len(image_size) != 2:
        raise ValueError(f"image_size must have exactly two dimensions, got {image_size!r}")
    height, width = int(image_size[0]), int(image_size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image_size dimensions must be positive, got {image_size!r}")
    return (height, width)


def _case_id_from_image_name(name: str) -> str:
    return name[:-9] if name.endswith("_0000.png") else Path(name).stem


def _load_split_assignments(splits_file: Path | None) -> dict[str, set[str]]:
    assignments = {"train": set(), "val": set()}
    if splits_file is None or not splits_file.is_file():
        return assignments

    payload = json.loads(splits_file.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        return assignments
    fold_zero = payload[0]
    if not isinstance(fold_zero, dict):
        return assignments
    for split_name in ("train", "val"):
        values = fold_zero.get(split_name, [])
        if isinstance(values, list):
            assignments[split_name] = {str(value) for value in values}
    return assignments


def _load_target_stats(target_stats_json: str | None, supervised_manifest_csv: str | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if target_stats_json:
        candidates.append(Path(target_stats_json).expanduser().resolve())
    if supervised_manifest_csv:
        manifest_path = Path(supervised_manifest_csv).expanduser().resolve()
        candidates.append((manifest_path.parent / "target_stats.json").resolve())

    for candidate in candidates:
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "Target stats JSON not found. Provide data.params.target_stats_json or place target_stats.json next to supervised_manifest_csv."
    )


def _encode_sex_value(value: Any) -> float:
    if isinstance(value, (int, float)) and not pd.isna(value):
        numeric = float(value)
        if numeric in (0.0, 1.0):
            return numeric
    text = str(value).strip().lower()
    if text in {"m", "male", "0", "0.0"}:
        return 0.0
    if text in {"f", "female", "1", "1.0"}:
        return 1.0
    raise ValueError(f"Unsupported sex label: {value!r}")


def _standardize_value(value: float, stats: dict[str, Any], field: str) -> float:
    field_stats = stats.get(field, {})
    mean_value = float(field_stats.get("mean", 0.0))
    std_value = float(field_stats.get("std", 1.0)) or 1.0
    return (float(value) - mean_value) / std_value


class EcgDigitiserSegmentationDataset(Dataset):
    def __init__(
        self,
        *,
        split: str,
        image_size: int | list[int] | tuple[int, int],
        dataset_root: str | None = None,
        splits_file: str | None = None,
        predict_image_dir: str | None = None,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.split = str(split)
        self.image_size = _normalize_image_size(image_size)
        self.dataset_root = Path(dataset_root).expanduser().resolve() if dataset_root else None
        self.splits_file = Path(splits_file).expanduser().resolve() if splits_file else None
        self.predict_image_dir = Path(predict_image_dir).expanduser().resolve() if predict_image_dir else None
        self.records = self._build_records()
        if max_samples is not None and max_samples > 0:
            self.records = self.records[: int(max_samples)]
        if not self.records:
            raise RuntimeError(f"No ECG digitiser samples found for split={self.split!r}")

    def _build_records(self) -> list[dict[str, Any]]:
        if self.split == "predict" and self.predict_image_dir is not None:
            return self._build_predict_records(self.predict_image_dir)
        if self.dataset_root is None:
            raise RuntimeError("dataset_root is required unless predict_image_dir is provided.")

        if self.split == "test":
            return self._build_labeled_records("imagesTs", "labelsTs")

        if self.split == "val" and (self.dataset_root / "imagesTv").is_dir():
            explicit_val_records = self._build_labeled_records("imagesTv", "labelsTv")
            if explicit_val_records:
                return explicit_val_records

        if self.split in {"train", "val"}:
            assignments = _load_split_assignments(self.splits_file)
            if assignments["train"] or assignments["val"]:
                allowed = assignments[self.split]
                return self._build_labeled_records("imagesTr", "labelsTr", allowed_case_ids=allowed)
            return self._build_partitioned_records(self.split)

        if self.split == "predict":
            return self._build_predict_records(self.dataset_root / "imagesTs")

        raise ValueError(f"Unsupported split: {self.split}")

    def _build_predict_records(self, image_dir: Path) -> list[dict[str, Any]]:
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Predict image dir not found: {image_dir}")
        records: list[dict[str, Any]] = []
        for image_path in sorted(
            [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES]
        ):
            records.append(
                {
                    "case_id": _case_id_from_image_name(image_path.name),
                    "image_path": image_path,
                    "label_path": None,
                }
            )
        return records

    def _build_partitioned_records(self, split: str) -> list[dict[str, Any]]:
        all_records = self._build_labeled_records("imagesTr", "labelsTr")
        if len(all_records) <= 1:
            return all_records
        val_count = max(1, int(round(len(all_records) * 0.1)))
        if split == "val":
            return all_records[-val_count:]
        return all_records[:-val_count]

    def _build_labeled_records(
        self,
        image_folder: str,
        label_folder: str,
        *,
        allowed_case_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        image_dir = self.dataset_root / image_folder
        label_dir = self.dataset_root / label_folder
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Dataset image dir not found: {image_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Dataset label dir not found: {label_dir}")

        records: list[dict[str, Any]] = []
        for image_path in sorted(image_dir.glob("*_0000.png")):
            case_id = _case_id_from_image_name(image_path.name)
            if allowed_case_ids is not None and case_id not in allowed_case_ids:
                continue
            label_path = label_dir / f"{case_id}.png"
            if not label_path.is_file():
                continue
            records.append(
                {
                    "case_id": case_id,
                    "image_path": image_path,
                    "label_path": label_path,
                }
            )
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_path = Path(record["image_path"])
        with Image.open(image_path) as image:
            grayscale = image.convert("L")
            original_width, original_height = grayscale.size
            resized_image = grayscale.resize((self.image_size[1], self.image_size[0]), resample=Image.BILINEAR)
            image_array = np.asarray(resized_image, dtype=np.float32) / 255.0

        sample: dict[str, Any] = {
            "case_id": str(record["case_id"]),
            "image_path": str(image_path.resolve()),
            "image": torch.from_numpy(image_array).unsqueeze(0),
            "original_height": int(original_height),
            "original_width": int(original_width),
        }

        label_path = record.get("label_path")
        if label_path is not None:
            with Image.open(Path(label_path)) as mask_image:
                grayscale_mask = mask_image.convert("L")
                resized_mask = grayscale_mask.resize((self.image_size[1], self.image_size[0]), resample=Image.NEAREST)
                mask_array = np.asarray(resized_mask, dtype=np.int64)
            sample["mask"] = torch.from_numpy(mask_array)
            sample["label_path"] = str(Path(label_path).resolve())
        return sample


class EcgDigitiserSupervisedDataset(Dataset):
    def __init__(
        self,
        *,
        split: str,
        supervised_manifest_csv: str,
        image_size: int | list[int] | tuple[int, int],
        target_stats_json: str | None = None,
        predict_image_dir: str | None = None,
        predict_split: str = "test",
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.split = str(split)
        self.image_size = _normalize_image_size(image_size)
        self.predict_image_dir = Path(predict_image_dir).expanduser().resolve() if predict_image_dir else None
        self.predict_split = str(predict_split)
        self.records = self._build_records(supervised_manifest_csv)
        self.target_stats = None if self._is_unlabeled_predict() else _load_target_stats(target_stats_json, supervised_manifest_csv)
        if max_samples is not None and max_samples > 0:
            self.records = self.records[: int(max_samples)]
        if not self.records:
            raise RuntimeError(f"No supervised ECG digitiser samples found for split={self.split!r}")

    def _is_unlabeled_predict(self) -> bool:
        return self.split == "predict" and self.predict_image_dir is not None

    def _build_records(self, supervised_manifest_csv: str) -> list[dict[str, Any]]:
        if self._is_unlabeled_predict():
            records: list[dict[str, Any]] = []
            image_dir = self.predict_image_dir
            if image_dir is None or not image_dir.is_dir():
                raise FileNotFoundError(f"Predict image dir not found: {image_dir}")
            for image_path in sorted(
                [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES]
            ):
                records.append({"case_id": _case_id_from_image_name(image_path.name), "image_path": str(image_path.resolve())})
            return records

        manifest_path = Path(supervised_manifest_csv).expanduser().resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Supervised manifest not found: {manifest_path}")
        df = pd.read_csv(manifest_path)
        required = {"case_name", "split", "image_path", "label_path", "age", "sex", "cv_risk"}
        missing = required.difference(df.columns)
        if missing:
            raise RuntimeError(f"Supervised manifest missing columns {sorted(missing)}: {manifest_path}")
        target_split = self.predict_split if self.split == "predict" else self.split
        df = df[df["split"] == target_split].copy()
        if df.empty:
            raise RuntimeError(f"No supervised ECG digitiser rows found for split={target_split!r}: {manifest_path}")
        records = df.to_dict(orient="records")
        for record in records:
            record["case_id"] = str(record["case_name"])
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_path = Path(str(record["image_path"]))
        with Image.open(image_path) as image:
            grayscale = image.convert("L")
            original_width, original_height = grayscale.size
            resized_image = grayscale.resize((self.image_size[1], self.image_size[0]), resample=Image.BILINEAR)
            image_array = np.asarray(resized_image, dtype=np.float32) / 255.0

        sample: dict[str, Any] = {
            "case_id": str(record["case_id"]),
            "image_path": str(image_path.resolve()),
            "image": torch.from_numpy(image_array).unsqueeze(0),
            "original_height": int(original_height),
            "original_width": int(original_width),
        }

        label_path_value = record.get("label_path")
        if label_path_value:
            label_path = Path(str(label_path_value))
            with Image.open(label_path) as mask_image:
                grayscale_mask = mask_image.convert("L")
                resized_mask = grayscale_mask.resize((self.image_size[1], self.image_size[0]), resample=Image.NEAREST)
                mask_array = np.asarray(resized_mask, dtype=np.int64)
            sample["mask"] = torch.from_numpy(mask_array)
            sample["label_path"] = str(label_path.resolve())

        if self.target_stats is not None:
            age_raw = float(record["age"])
            cv_risk_raw = float(record["cv_risk"])
            sex_target = _encode_sex_value(record["sex"])
            sample["age_raw"] = torch.tensor(age_raw, dtype=torch.float32)
            sample["cv_risk_raw"] = torch.tensor(cv_risk_raw, dtype=torch.float32)
            sample["sex_target"] = torch.tensor(sex_target, dtype=torch.float32)
            sample["age_target"] = torch.tensor(_standardize_value(age_raw, self.target_stats, "age"), dtype=torch.float32)
            sample["cv_risk_target"] = torch.tensor(
                _standardize_value(cv_risk_raw, self.target_stats, "cv_risk"),
                dtype=torch.float32,
            )
        return sample


class EcgDigitiserDataModule(LightningDataModule):
    def __init__(
        self,
        *,
        dataset_root: str | None = None,
        splits_file: str | None = None,
        predict_image_dir: str | None = None,
        image_size: int | list[int] | tuple[int, int] = (512, 512),
        batch_size: int = 4,
        num_workers: int = 0,
        pin_memory: bool = False,
        max_train_samples: int | None = None,
        max_val_samples: int | None = None,
        max_test_samples: int | None = None,
        max_predict_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.data_train: Dataset | None = None
        self.data_val: Dataset | None = None
        self.data_test: Dataset | None = None
        self.data_predict: Dataset | None = None
        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if stage in (None, "fit") and self.data_train is None:
            self.data_train = EcgDigitiserSegmentationDataset(
                split="train",
                dataset_root=self.hparams.dataset_root,
                splits_file=self.hparams.splits_file,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_train_samples,
            )
            self.data_val = EcgDigitiserSegmentationDataset(
                split="val",
                dataset_root=self.hparams.dataset_root,
                splits_file=self.hparams.splits_file,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_val_samples,
            )

        if stage in (None, "test") and self.data_test is None:
            self.data_test = EcgDigitiserSegmentationDataset(
                split="test",
                dataset_root=self.hparams.dataset_root,
                splits_file=self.hparams.splits_file,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_test_samples,
            )

        if stage in (None, "predict") and self.data_predict is None:
            self.data_predict = EcgDigitiserSegmentationDataset(
                split="predict",
                dataset_root=self.hparams.dataset_root,
                predict_image_dir=self.hparams.predict_image_dir,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_predict_samples,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_test, shuffle=False)

    def predict_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_predict, shuffle=False)

    def _loader(self, dataset: Dataset | None, *, shuffle: bool) -> DataLoader[Any]:
        if dataset is None:
            raise RuntimeError("Requested dataloader before dataset setup.")
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            persistent_workers=self.hparams.num_workers > 0,
        )


class EcgDigitiserSupervisedDataModule(LightningDataModule):
    def __init__(
        self,
        *,
        supervised_manifest_csv: str,
        target_stats_json: str | None = None,
        predict_image_dir: str | None = None,
        predict_split: str = "test",
        image_size: int | list[int] | tuple[int, int] = (512, 512),
        batch_size: int = 4,
        num_workers: int = 0,
        pin_memory: bool = False,
        max_train_samples: int | None = None,
        max_val_samples: int | None = None,
        max_test_samples: int | None = None,
        max_predict_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.data_train: Dataset | None = None
        self.data_val: Dataset | None = None
        self.data_test: Dataset | None = None
        self.data_predict: Dataset | None = None
        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if stage in (None, "fit") and self.data_train is None:
            self.data_train = EcgDigitiserSupervisedDataset(
                split="train",
                supervised_manifest_csv=self.hparams.supervised_manifest_csv,
                target_stats_json=self.hparams.target_stats_json,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_train_samples,
            )
            self.data_val = EcgDigitiserSupervisedDataset(
                split="val",
                supervised_manifest_csv=self.hparams.supervised_manifest_csv,
                target_stats_json=self.hparams.target_stats_json,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_val_samples,
            )

        if stage in (None, "test") and self.data_test is None:
            self.data_test = EcgDigitiserSupervisedDataset(
                split="test",
                supervised_manifest_csv=self.hparams.supervised_manifest_csv,
                target_stats_json=self.hparams.target_stats_json,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_test_samples,
            )

        if stage in (None, "predict") and self.data_predict is None:
            self.data_predict = EcgDigitiserSupervisedDataset(
                split="predict",
                supervised_manifest_csv=self.hparams.supervised_manifest_csv,
                target_stats_json=self.hparams.target_stats_json,
                predict_image_dir=self.hparams.predict_image_dir,
                predict_split=self.hparams.predict_split,
                image_size=self.hparams.image_size,
                max_samples=self.hparams.max_predict_samples,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_test, shuffle=False)

    def predict_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_predict, shuffle=False)

    def _loader(self, dataset: Dataset | None, *, shuffle: bool) -> DataLoader[Any]:
        if dataset is None:
            raise RuntimeError("Requested dataloader before dataset setup.")
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            persistent_workers=self.hparams.num_workers > 0,
        )


class HybridEcgDigitiserDataset(Dataset):
    def __init__(
        self,
        *,
        manifest_csv: str,
        split: str,
        source_type: str | None = None,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        manifest_path = Path(manifest_csv)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Hybrid manifest not found: {manifest_path}")

        df = pd.read_csv(manifest_path)
        if "split" not in df.columns:
            raise RuntimeError(f"Hybrid manifest is missing the split column: {manifest_path}")
        df = df[df["split"] == split].copy()
        if source_type:
            df = df[df["source_type"] == source_type].copy()
        if max_samples is not None and max_samples > 0:
            df = df.head(int(max_samples)).copy()
        if df.empty:
            raise RuntimeError(
                f"No hybrid samples found for split={split!r}"
                + (f", source_type={source_type!r}" if source_type else "")
            )
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        artifact_path = Path(str(row["artifact_path"]))
        payload = np.load(artifact_path)
        return {
            "record_id": str(row["record_id"]),
            "source_type": str(row.get("source_type", "")),
            "provisional_waveform": torch.from_numpy(payload["provisional_waveform"]).to(torch.float32),
            "provisional_visibility": torch.from_numpy(payload["provisional_visibility"]).to(torch.float32),
            "target_waveform": torch.from_numpy(payload["target_waveform"]).to(torch.float32),
            "target_visibility": torch.from_numpy(payload["target_visibility"]).to(torch.float32),
        }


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
        self.data_predict: Optional[Dataset] = None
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
        if self.data_predict is None:
            self.data_predict = HybridEcgDigitiserDataset(
                manifest_csv=self.hparams.manifest_csv,
                split="test",
                source_type=self.hparams.source_type,
                max_samples=self.hparams.max_test_samples,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_test, shuffle=False)

    def predict_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_predict, shuffle=False)

    def _loader(self, dataset: Dataset | None, *, shuffle: bool) -> DataLoader[Any]:
        if dataset is None:
            raise RuntimeError("Requested dataloader before dataset setup.")
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            persistent_workers=self.hparams.num_workers > 0,
        )
