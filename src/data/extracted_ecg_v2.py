from __future__ import annotations

from importlib import import_module
from math import gcd
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Literal, Optional

from lightning import LightningDataModule
import logging
import os

import numpy as np
import pandas as pd
import scipy.signal as sp_signal
from scipy.interpolate import interp1d
from scipy.io import wavfile
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.pipeline.shared import (
    LEAD_ORDER,
    LEAD_SET,
    ensure_required_columns,
    first_present,
    resolve_path,
    sanitize_name,
)
from utils.configs import PresetConfig
from utils.logging import print_kv


WORKFLOW_MODULES = {
    "extract_ecg": "src.pipeline.extract_ecg",
    "build_ecg_data_csv": "src.pipeline.build_ecg_data_csv",
    "preprocess_ecg": "src.pipeline.preprocess_ecg",
}

SplitMode = Literal["single_split", "holdout_kfold"]


def download_data(cfg: PresetConfig) -> None:
    _ = cfg
    raise NotImplementedError("Extracted ECG datasets are local; put raw assets under data/extracted-ecg-v2/raw.")


def prepare_data(cfg: PresetConfig) -> None:
    name = cfg.prepare.name
    params = dict(cfg.prepare.params)
    if name == "extract_ecg_dataset":
        _run_extract_ecg_dataset(params, cfg)
        return
    _run_named_workflow(name, params, cfg)


def build_datamodule(cfg: PresetConfig):
    params: dict[str, Any] = dict(cfg.data.params)
    preprocessed_dir = _resolve_preprocessed_dir(cfg, params)
    params.setdefault("preprocessed_dir", preprocessed_dir)
    params.setdefault("metadata_csv", str(Path(preprocessed_dir) / "data_config.csv"))
    params.setdefault("batch_size", cfg.data.batch_size)
    params.setdefault("num_workers", cfg.data.num_workers)
    params.setdefault("max_train_samples", cfg.data.max_train_samples)
    params.setdefault("max_val_samples", cfg.data.max_val_samples)
    params.setdefault("max_test_samples", cfg.data.max_test_samples)
    return EcgWaveformDataModule(**params)


def run_preprocess(cfg: Any) -> None:
    source_type = str(getattr(cfg, "source_type", "points_csv")).strip().lower()
    if source_type == "points_csv":
        run_points_csv_mode(cfg)
        return
    if source_type == "wav_manifest":
        run_wav_manifest_mode(cfg)
        return
    raise ValueError(f"Unsupported preprocess_ecg source_type: {source_type}")


def _resolve_preprocessed_dir(cfg: PresetConfig, params: dict[str, Any]) -> str:
    preprocessed_dir = params.get("preprocessed_dir")
    if preprocessed_dir:
        return str(preprocessed_dir)

    try:
        configured_dir = cfg.data.preprocessed_dir
    except AttributeError:
        configured_dir = None
    if configured_dir:
        return str(configured_dir)

    preprocess_params = dict(cfg.prepare.params.get("preprocess_ecg", {}))
    output_dir = preprocess_params.get("output_dir") or preprocess_params.get("save_folder")
    if output_dir:
        return str(output_dir)

    return "data/extracted-ecg-v2/preprocessed"


def _run_extract_ecg_dataset(params: dict[str, Any], cfg: PresetConfig) -> None:
    extract_params = dict(params.get("extract_ecg", {}))
    build_params = dict(params.get("build_ecg_data_csv", {}))
    preprocess_params = dict(params.get("preprocess_ecg", {}))
    for name, stage_params in (
        ("extract_ecg", extract_params),
        ("build_ecg_data_csv", build_params),
        ("preprocess_ecg", preprocess_params),
    ):
        _run_named_workflow(name, stage_params, cfg)


def _run_named_workflow(name: str | None, params: dict[str, Any], cfg: PresetConfig) -> None:
    if not name:
        raise ValueError("Enabled extracted ECG stages must set `name`.")
    if name == "preprocess_ecg":
        run_preprocess(_to_namespace(_with_preset_name(params, cfg)))
        return
    if name not in WORKFLOW_MODULES:
        raise ValueError(f"Unsupported extracted ECG data workflow: {name}")
    module = import_module(WORKFLOW_MODULES[name])
    module.run(_to_namespace({"pipeline": _with_preset_name(params, cfg)}))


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


def _bandpass_filter(signal: np.ndarray, fs: int, low_hz: float, high_hz: float, order: int) -> np.ndarray:
    nyq = fs / 2.0
    low = max(low_hz / nyq, 1e-6)
    high = min(high_hz / nyq, 0.999999)
    if low >= high:
        return signal.astype(np.float32)
    taps = sp_signal.firwin(order, [low, high], pass_zero=False, window="hamming")
    padlen = min(100, max(0, len(signal) // 2 - 1))
    if len(signal) <= max(len(taps), 3):
        return signal.astype(np.float32)
    return sp_signal.filtfilt(taps, 1.0, signal, padlen=padlen).astype(np.float32)


def _normalize_to_minus_one_to_one(signal: np.ndarray) -> np.ndarray:
    signal_min = float(signal.min())
    signal_max = float(signal.max())
    if signal_max <= signal_min:
        return np.zeros_like(signal, dtype=np.float32)
    normalized = 2.0 * (signal - signal_min) / (signal_max - signal_min) - 1.0
    return normalized.astype(np.float32)


def _repeat_or_crop(signal: np.ndarray, target_length: int) -> np.ndarray:
    current_length = int(signal.shape[0])
    if current_length <= 0:
        return np.zeros((target_length,), dtype=np.float32)
    if current_length < target_length:
        repeats = (target_length // current_length) + 1
        signal = np.tile(signal, repeats)
    return signal[:target_length].astype(np.float32)


def _to_float32_waveform(waveform: np.ndarray) -> np.ndarray:
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if np.issubdtype(waveform.dtype, np.integer):
        info = np.iinfo(waveform.dtype)
        scale = float(max(abs(info.min), info.max)) or 1.0
        waveform = waveform.astype(np.float32) / scale
    else:
        waveform = waveform.astype(np.float32)
    return waveform


def _resample(signal: np.ndarray, src_fs: int, dst_fs: int) -> np.ndarray:
    if src_fs == dst_fs:
        return signal.astype(np.float32)
    div = gcd(src_fs, dst_fs)
    up = dst_fs // div
    down = src_fs // div
    return sp_signal.resample_poly(signal, up=up, down=down).astype(np.float32)


def _clean_and_interpolate_per_lead(df_lead: pd.DataFrame, target_fs: int, duration_sec: float) -> np.ndarray:
    df_clean = df_lead.groupby("x", as_index=False)["y"].mean()
    df_clean = df_clean.sort_values("x").reset_index(drop=True)
    x_orig = df_clean["x"].to_numpy()
    y_orig = -df_clean["y"].to_numpy(dtype=np.float32)

    target_len = int(duration_sec * target_fs)
    if len(x_orig) < 2:
        return np.zeros(target_len, dtype=np.float32)

    x_min, x_max = x_orig.min(), x_orig.max()
    x_regular = np.linspace(x_min, x_max, len(x_orig) * 2)
    interpolator = interp1d(x_orig, y_orig, kind="linear", fill_value="extrapolate", bounds_error=False)
    y_interp = interpolator(x_regular)

    duration_estimated = (x_max - x_min) / 1000.0
    if duration_estimated <= 0:
        y_resampled = np.zeros(target_len, dtype=np.float32)
    else:
        y_resampled = sp_signal.resample(y_interp, target_len).astype(np.float32)

    y_filtered = _bandpass_filter(y_resampled, fs=target_fs, low_hz=0.05, high_hz=47.0, order=101)
    return _normalize_to_minus_one_to_one(y_filtered)


def run_points_csv_mode(cfg: Any) -> None:
    metadata_csv = Path(str(cfg.metadata_csv)).expanduser().resolve()
    output_dir = Path(str(cfg.output_dir)).expanduser().resolve()
    data_config_path = Path(str(getattr(cfg, "data_config_path", metadata_csv))).expanduser().resolve()
    target_fs = int(getattr(cfg, "target_fs", 100))
    duration_sec = float(getattr(cfg, "duration_sec", 2.5))
    target_length = int(getattr(cfg, "target_length", 500))

    output_dir.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_csv(metadata_csv)
    ensure_required_columns(df_meta, {"file"}, str(metadata_csv))

    if data_config_path != metadata_csv:
        normalized_df = df_meta.copy()
        for column in ("age", "sex", "name", "cv_risk"):
            if column not in normalized_df.columns:
                normalized_df[column] = None
        normalized_df.to_csv(data_config_path, index=False)

    processed_count = 0
    skipped_count = 0
    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Preprocessing ECG points"):
        orig_path = Path(str(row["file"])).expanduser()
        if not orig_path.is_absolute():
            orig_path = (metadata_csv.parent / orig_path).resolve()
        save_path = output_dir / f"{orig_path.stem}.pt"

        try:
            df_ecg = pd.read_csv(orig_path)
            ensure_required_columns(df_ecg, {"lead", "x", "y"}, str(orig_path))
        except Exception:
            skipped_count += 1
            continue

        signals_per_lead = []
        for lead in LEAD_ORDER:
            df_lead = df_ecg.loc[df_ecg["lead"] == lead, ["x", "y"]]
            signals_per_lead.append(_clean_and_interpolate_per_lead(df_lead, target_fs, duration_sec))

        tensor = torch.from_numpy(np.stack(signals_per_lead, axis=0)).float()
        tensor = torch.from_numpy(np.stack([_repeat_or_crop(lead.numpy(), target_length) for lead in tensor], axis=0))
        torch.save(tensor.float(), save_path)
        processed_count += 1

    print_kv(
        "stage.summary",
        {
            "stage": "preprocess_ecg.points_csv",
            "samples_written": processed_count,
            "samples_skipped": skipped_count,
            "output_dir": output_dir,
        },
        style="green",
    )


def run_wav_manifest_mode(cfg: Any) -> None:
    manifest_csv = Path(str(getattr(cfg, "manifest_csv", getattr(cfg, "data_source", "")))).expanduser().resolve()
    output_dir_value = getattr(cfg, "output_dir", getattr(cfg, "save_folder", ""))
    output_dir = Path(str(output_dir_value)).expanduser().resolve()
    if str(output_dir) == "":
        raise ValueError("preprocess_ecg output_dir is required for source_type=wav_manifest")
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"manifest_csv not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv)
    ensure_required_columns(df, {"id", "wav", "lead"}, str(manifest_csv))

    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir = output_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    target_fs = int(getattr(cfg, "target_fs", 100))
    target_length = int(getattr(cfg, "target_length", 500))
    bandpass_low_hz = float(getattr(cfg, "bandpass_low_hz", 0.05))
    bandpass_high_hz = float(getattr(cfg, "bandpass_high_hz", 47.0))
    bandpass_order = int(getattr(cfg, "bandpass_order", 101))
    cv_col = "cv_risk" if "cv_risk" in df.columns else "cv"

    output_rows: list[dict[str, Any]] = []
    skipped_missing_leads = 0
    skipped_missing_wav = 0

    for raw_id, sample_rows in tqdm(df.groupby("id", sort=True), desc="Preprocessing ECG wavs"):
        sample_id = str(raw_id).strip()
        if sample_id == "":
            continue

        unique_leads = set(sample_rows["lead"].astype(str))
        if len(sample_rows) != len(LEAD_ORDER) or unique_leads != LEAD_SET:
            skipped_missing_leads += 1
            continue

        stacked_leads: list[np.ndarray] = []
        missing_wav = False

        for lead in LEAD_ORDER:
            lead_row = sample_rows.loc[sample_rows["lead"] == lead].iloc[0]
            wav_src = resolve_path(manifest_csv.parent, lead_row["wav"])
            if not wav_src.is_file():
                missing_wav = True
                break

            src_fs, waveform = wavfile.read(str(wav_src))
            processed = _to_float32_waveform(waveform)
            processed = _resample(processed, src_fs=int(src_fs), dst_fs=target_fs)
            processed = _bandpass_filter(
                processed,
                fs=target_fs,
                low_hz=bandpass_low_hz,
                high_hz=bandpass_high_hz,
                order=bandpass_order,
            )
            processed = _normalize_to_minus_one_to_one(processed)
            processed = _repeat_or_crop(processed, target_length=target_length)
            stacked_leads.append(processed)

        if missing_wav:
            skipped_missing_wav += 1
            continue

        basename = sanitize_name(sample_id)
        record_path = records_dir / f"{basename}.csv"
        tensor_path = output_dir / f"{basename}.pt"

        sample_rows.to_csv(record_path, index=False)
        tensor = torch.from_numpy(np.stack(stacked_leads, axis=0)).float()
        torch.save(tensor, tensor_path)

        output_rows.append(
            {
                "file": str(record_path.relative_to(output_dir)),
                "age": first_present(sample_rows, "age"),
                "sex": first_present(sample_rows, "sex"),
                "name": sample_id,
                "cv_risk": first_present(sample_rows, cv_col),
            }
        )

    out_df = pd.DataFrame(output_rows, columns=["file", "age", "sex", "name", "cv_risk"])
    out_path = output_dir / "data_config.csv"
    out_df.to_csv(out_path, index=False)

    print_kv(
        "stage.summary",
        {
            "stage": "preprocess_ecg.wav_manifest",
            "input_rows": len(df),
            "samples_written": len(out_df),
            "skipped_missing_leads": skipped_missing_leads,
            "skipped_missing_wav": skipped_missing_wav,
            "metadata_csv": out_path,
            "records_dir": records_dir,
            "output_dir": output_dir,
        },
        style="green",
    )


def load_ecg_metadata(
    metadata_csv: str,
    target: Literal["age", "sex", "cv_risk"],
) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    df = df.dropna(subset=["file", target if target != "sex" else "sex"]).copy()

    if target == "sex":
        df["label"] = df["sex"].map({"M": 0, "F": 1, "Male": 0, "Female": 1}).astype(np.int64)
    elif target == "age":
        df["label"] = df["age"].astype(np.float32)
    elif target == "cv_risk":
        df["label"] = df["cv_risk"].astype(np.float32)
    else:
        raise ValueError("target must be one of: 'age', 'sex', 'cv_risk'")

    df["basename"] = df["file"].apply(lambda p: PurePosixPath(str(p).replace("\\", "/")).stem + ".pt")
    return df.reset_index(drop=True)


def split_ecg_metadata(
    df: pd.DataFrame,
    target: Literal["age", "sex", "cv_risk"],
    split_mode: SplitMode = "single_split",
    val_size: float = 0.1,
    test_size: float = 0.1,
    holdout_test_size: float = 0.1,
    num_folds: int = 5,
    fold_index: int = 0,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if split_mode == "single_split":
        if target == "sex":
            train_df, temp_df = train_test_split(
                df,
                test_size=(val_size + test_size),
                stratify=df["label"],
                random_state=random_state,
            )
            val_df, test_df = train_test_split(
                temp_df,
                test_size=test_size / (val_size + test_size),
                stratify=temp_df["label"],
                random_state=random_state,
            )
        else:
            train_df, temp_df = train_test_split(
                df,
                test_size=(val_size + test_size),
                random_state=random_state,
            )
            val_df, test_df = train_test_split(
                temp_df,
                test_size=test_size / (val_size + test_size),
                random_state=random_state,
            )
        return _reset_frames(train_df, val_df, test_df)

    if split_mode != "holdout_kfold":
        raise ValueError(f"Unsupported split mode: {split_mode}")
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2 for holdout_kfold mode")
    if not 0.0 < holdout_test_size < 1.0:
        raise ValueError("holdout_test_size must be between 0 and 1")
    if not 0 <= fold_index < num_folds:
        raise ValueError(f"fold_index must be in [0, {num_folds - 1}]")

    stratify_labels = df["label"] if target == "sex" else None
    train_val_df, test_df = train_test_split(
        df,
        test_size=holdout_test_size,
        stratify=stratify_labels,
        random_state=random_state,
    )

    if target == "sex":
        splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=random_state)
        split_iter = splitter.split(train_val_df, train_val_df["label"])
    else:
        splitter = KFold(n_splits=num_folds, shuffle=True, random_state=random_state)
        split_iter = splitter.split(train_val_df)

    train_df = None
    val_df = None
    for current_fold, (train_idx, val_idx) in enumerate(split_iter):
        if current_fold == fold_index:
            train_df = train_val_df.iloc[train_idx]
            val_df = train_val_df.iloc[val_idx]
            break

    if train_df is None or val_df is None:
        raise ValueError(f"Failed to resolve fold_index={fold_index}")

    return _reset_frames(train_df, val_df, test_df)


def _reset_frames(*frames: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    return tuple(frame.reset_index(drop=True) for frame in frames)


class ECGWaveformDataset(Dataset):
    def __init__(
        self,
        metadata_csv: str = "data/extracted-ecg-v2/preprocessed/data_config.csv",
        preprocessed_dir: str = "data/extracted-ecg-v2/preprocessed",
        phase: Literal["train", "val", "test"] = "train",
        target: Literal["age", "sex", "cv_risk"] = "age",
        val_size: float = 0.1,
        test_size: float = 0.1,
        random_state: int = 42,
        transform: Any = None,
        dataframe: Optional[pd.DataFrame] = None,
        split_mode: SplitMode = "single_split",
        holdout_test_size: float = 0.1,
        num_folds: int = 5,
        fold_index: int = 0,
    ) -> None:
        super().__init__()
        self.preprocessed_dir = preprocessed_dir.rstrip("/") + "/"
        self.transform = transform
        self.target = target

        if dataframe is None:
            df = load_ecg_metadata(metadata_csv=metadata_csv, target=target)
            train_df, val_df, test_df = split_ecg_metadata(
                df=df,
                target=target,
                split_mode=split_mode,
                val_size=val_size,
                test_size=test_size,
                holdout_test_size=holdout_test_size,
                num_folds=num_folds,
                fold_index=fold_index,
                random_state=random_state,
            )

            if phase == "train":
                self.df = train_df
            elif phase == "val":
                self.df = val_df
            elif phase == "test":
                self.df = test_df
            else:
                raise ValueError("phase must be train/val/test")
        else:
            self.df = dataframe.reset_index(drop=True)

        logging.info("[%s] Loaded %s samples (target=%s)", phase.upper(), len(self.df), target)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        filepath = self.preprocessed_dir + row["basename"]

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessed file not found: {filepath}\nRun the relevant data prepare stage first.")

        signal = torch.load(filepath)
        if self.transform is not None:
            signal = self.transform(signal)
        label = torch.tensor(row["label"])
        return signal, label


class EcgWaveformDataModule(LightningDataModule):
    def __init__(
        self,
        metadata_csv: str = "data/extracted-ecg-v2/preprocessed/data_config.csv",
        preprocessed_dir: str = "data/extracted-ecg-v2/preprocessed",
        target: Literal["age", "sex", "cv_risk"] = "age",
        split_mode: SplitMode = "single_split",
        val_size: float = 0.1,
        test_size: float = 0.1,
        holdout_test_size: float = 0.1,
        num_folds: int = 5,
        fold_index: int = 0,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = False,
        random_state: int = 42,
        transform: Any = None,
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
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            df = load_ecg_metadata(metadata_csv=self.hparams.metadata_csv, target=self.hparams.target)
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
            self.data_train = ECGWaveformDataset(
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="train",
                target=self.hparams.target,
                transform=self.hparams.transform,
                dataframe=train_df,
            )
            self.data_val = ECGWaveformDataset(
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="val",
                target=self.hparams.target,
                transform=self.hparams.transform,
                dataframe=val_df,
            )
            self.data_test = ECGWaveformDataset(
                preprocessed_dir=self.hparams.preprocessed_dir,
                phase="test",
                target=self.hparams.target,
                transform=self.hparams.transform,
                dataframe=test_df,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_test, shuffle=False)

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
