from pathlib import PurePosixPath
from typing import Literal, Optional, Tuple

import logging
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from torch.utils.data import Dataset

SplitMode = Literal["single_split", "holdout_kfold"]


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

    df["basename"] = df["file"].apply(
        lambda p: PurePosixPath(str(p).replace("\\", "/")).stem + ".pt"
    )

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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
        splitter = StratifiedKFold(
            n_splits=num_folds,
            shuffle=True,
            random_state=random_state,
        )
        split_iter = splitter.split(train_val_df, train_val_df["label"])
    else:
        splitter = KFold(
            n_splits=num_folds,
            shuffle=True,
            random_state=random_state,
        )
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


def _reset_frames(*frames: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
    return tuple(frame.reset_index(drop=True) for frame in frames)


class ECGCSVDataset(Dataset):
    def __init__(
        self,
        metadata_csv: str = "data/ecg-old/preprocessed/data_config.csv",
        preprocessed_dir: str = "data/ecg-old/preprocessed",
        phase: Literal["train", "val", "test"] = "train",
        target: Literal["age", "sex", "cv_risk"] = "age",
        val_size: float = 0.1,
        test_size: float = 0.1,
        random_state: int = 42,
        transform=None,
        dataframe: Optional[pd.DataFrame] = None,
        split_mode: SplitMode = "single_split",
        holdout_test_size: float = 0.1,
        num_folds: int = 5,
        fold_index: int = 0,
    ):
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

        logging.info(f"[{phase.upper()}] Loaded {len(self.df)} samples (target={target})")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = self.preprocessed_dir + row['basename']

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessed file not found: {filepath}\n"
                                    "Run preprocessing first: python src/data/preprocess_ecg.py")

        signal = torch.load(filepath)          # (num_leads, time)

        if self.transform is not None:
            signal = self.transform(signal)

        label = torch.tensor(row['label'])

        return signal, label
