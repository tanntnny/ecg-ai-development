from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image
import torch

from data.ecg_digitiser import EcgDigitiserSupervisedDataset
from models.ecg_digitiser_module import EcgDigitiserRiskNet, EcgDigitiserUNet


def test_supervised_digitiser_dataset_returns_multitask_targets(tmp_path) -> None:
    image_path = tmp_path / "case-a_0000.png"
    label_path = tmp_path / "case-a.png"
    Image.fromarray(np.full((12, 16), 127, dtype=np.uint8), mode="L").save(image_path)
    Image.fromarray(np.zeros((12, 16), dtype=np.uint8), mode="L").save(label_path)

    manifest_path = tmp_path / "supervised_manifest.csv"
    pd.DataFrame(
        [
            {
                "case_name": "case-a",
                "split": "train",
                "image_path": str(image_path),
                "label_path": str(label_path),
                "age": 60.0,
                "sex": "F",
                "cv_risk": 15.0,
            }
        ]
    ).to_csv(manifest_path, index=False)

    stats_path = tmp_path / "target_stats.json"
    stats_path.write_text(
        json.dumps(
            {
                "age": {"mean": 50.0, "std": 10.0},
                "cv_risk": {"mean": 10.0, "std": 5.0},
            }
        ),
        encoding="utf-8",
    )

    dataset = EcgDigitiserSupervisedDataset(
        split="train",
        supervised_manifest_csv=str(manifest_path),
        target_stats_json=str(stats_path),
        image_size=(12, 16),
    )
    sample = dataset[0]

    assert sample["image"].shape == (1, 12, 16)
    assert sample["mask"].shape == (12, 16)
    assert float(sample["age_raw"]) == 60.0
    assert float(sample["cv_risk_raw"]) == 15.0
    assert float(sample["sex_target"]) == 1.0
    assert float(sample["age_target"]) == 1.0
    assert float(sample["cv_risk_target"]) == 1.0


def test_risk_net_produces_segmentation_and_target_outputs() -> None:
    segmentation_net = EcgDigitiserUNet(
        in_channels=1,
        num_classes=13,
        encoder_channels=(8, 16, 24, 32),
    )
    net = EcgDigitiserRiskNet(
        segmentation_net=segmentation_net,
        num_classes=13,
        probability_encoder_channels=(8, 16),
        head_hidden_dim=16,
        dropout=0.0,
    )

    outputs = net(torch.randn(2, 1, 32, 32))

    assert outputs["segmentation_logits"].shape == (2, 13, 32, 32)
    assert outputs["segmentation_probabilities"].shape == (2, 13, 32, 32)
    assert outputs["age"].shape == (2,)
    assert outputs["sex"].shape == (2,)
    assert outputs["cv_risk"].shape == (2,)
