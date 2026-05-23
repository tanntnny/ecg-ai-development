from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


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
        record = {
            "record_id": str(row["record_id"]),
            "source_type": str(row.get("source_type", "")),
            "provisional_waveform": torch.from_numpy(payload["provisional_waveform"]).to(torch.float32),
            "provisional_visibility": torch.from_numpy(payload["provisional_visibility"]).to(torch.float32),
            "target_waveform": torch.from_numpy(payload["target_waveform"]).to(torch.float32),
            "target_visibility": torch.from_numpy(payload["target_visibility"]).to(torch.float32),
        }
        return record
