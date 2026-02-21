from typing import Literal

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import logging
from pathlib import Path


class ECGCSVDataset(Dataset):
    def __init__(
        self,
        metadata_csv: str = "data/ECG/data_config.csv",
        preprocessed_dir: str = "data/ECG/preprocessed",
        phase: Literal["train", "val", "test"] = "train",
        target: Literal["age", "sex", "cv_risk"] = "age",
        val_size: float = 0.1,
        test_size: float = 0.1,
        random_state: int = 42,
        transform=None,
    ):
        super().__init__()
        self.preprocessed_dir = preprocessed_dir.rstrip("/") + "/"
        self.transform = transform
        self.target = target

        df = pd.read_csv(metadata_csv)

        df = df.dropna(subset=['file', target if target != 'sex' else 'sex']).copy()

        if target == "sex":
            df['label'] = df['sex'].map({'M': 0, 'F': 1, 'Male': 0, 'Female': 1}).astype(np.int64)
        elif target == "age":
            df['label'] = df['age'].astype(np.float32)
        elif target == "cv_risk":
            df['label'] = df['cv_risk'].astype(np.float32)
        else:
            raise ValueError("target must be one of: 'age', 'sex', 'cv_risk'")

        # Use basename without extension for matching .pt files
        df['basename'] = df['file'].apply(
            lambda p: Path(p).stem + ".pt"   # 1000_6586263.pt
        )

        # Stratified or random split
        if target == "sex":
            train_df, temp_df = train_test_split(
                df, test_size=(val_size + test_size),
                stratify=df['label'], random_state=random_state
            )
            val_df, test_df = train_test_split(
                temp_df, test_size=test_size / (val_size + test_size),
                stratify=temp_df['label'], random_state=random_state
            )
        else:
            train_df, temp_df = train_test_split(
                df, test_size=(val_size + test_size), random_state=random_state
            )
            val_df, test_df = train_test_split(
                temp_df, test_size=test_size / (val_size + test_size),
                random_state=random_state
            )

        if phase == "train":
            self.df = train_df
        elif phase == "val":
            self.df = val_df
        elif phase == "test":
            self.df = test_df
        else:
            raise ValueError("phase must be train/val/test")

        self.df = self.df.reset_index(drop=True)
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