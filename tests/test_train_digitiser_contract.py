from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from train_digitiser import _preflight_table


def _write_dataset(dataset_root: Path, *, labels: dict[str, int]) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    (dataset_root / "imagesTr").mkdir()
    (dataset_root / "labelsTr").mkdir()
    (dataset_root / "splits_final.json").write_text("[]\n", encoding="utf-8")
    (dataset_root / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "Signals"},
                "labels": labels,
                "numTraining": 1,
                "file_ending": ".png",
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_dataset_without_splits(dataset_root: Path, *, labels: dict[str, int]) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    (dataset_root / "imagesTr").mkdir()
    (dataset_root / "labelsTr").mkdir()
    (dataset_root / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "Signals"},
                "labels": labels,
                "numTraining": 1,
                "file_ending": ".png",
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_checkpoint(path: Path, *, num_classes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "network_weights": {
                "encoder.stages.0.0.convs.0.conv.weight": torch.zeros((32, 1, 3, 3)),
                "decoder.seg_layers.0.weight": torch.zeros((num_classes, 32, 1, 1)),
                "decoder.seg_layers.0.bias": torch.zeros((num_classes,)),
            }
        },
        path,
    )


def test_preflight_rejects_mismatched_pretrained_segmentation_heads_when_required(tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset502_ExtractedECGV2SingleLabel"
    _write_dataset(dataset_root, labels={"background": 0, "signal": 1})

    pretrained_weights = tmp_path / "checkpoint_final.pth"
    _write_checkpoint(pretrained_weights, num_classes=13)

    preflight_df = _preflight_table(
        dataset_root=dataset_root,
        dataset_name=dataset_root.name,
        fold="0",
        raw_root=tmp_path / "raw",
        preprocessed_root=tmp_path / "preprocessed",
        results_root=tmp_path / "results",
        vendored_nnunet_root=tmp_path / "vendored-nnunet",
        pretrained_weights=pretrained_weights,
        require_matching_pretrained_seg_heads=True,
    )

    row = preflight_df.set_index("check").loc["pretrained_seg_head_classes_match"]
    assert bool(row["ok"]) is False
    assert "dataset.json labels=2; checkpoint segmentation head classes=13" in str(row["detail"])


def test_preflight_allows_matching_pretrained_segmentation_heads_when_required(tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset500_Signals"
    _write_dataset(dataset_root, labels={"background": 0, "signal": 1})

    pretrained_weights = tmp_path / "checkpoint_final.pth"
    _write_checkpoint(pretrained_weights, num_classes=2)

    preflight_df = _preflight_table(
        dataset_root=dataset_root,
        dataset_name=dataset_root.name,
        fold="0",
        raw_root=tmp_path / "raw",
        preprocessed_root=tmp_path / "preprocessed",
        results_root=tmp_path / "results",
        vendored_nnunet_root=tmp_path / "vendored-nnunet",
        pretrained_weights=pretrained_weights,
        require_matching_pretrained_seg_heads=True,
    )

    row = preflight_df.set_index("check").loc["pretrained_seg_head_classes_match"]
    assert bool(row["ok"]) is True
    assert "checkpoint segmentation head classes=2" in str(row["detail"])


def test_preflight_allows_missing_splits_for_fold_all_pretraining(tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset500_Signals"
    _write_dataset_without_splits(dataset_root, labels={"background": 0, "signal": 1})

    preflight_df = _preflight_table(
        dataset_root=dataset_root,
        dataset_name=dataset_root.name,
        fold="all",
        raw_root=tmp_path / "raw",
        preprocessed_root=tmp_path / "preprocessed",
        results_root=tmp_path / "results",
        vendored_nnunet_root=tmp_path / "vendored-nnunet",
        pretrained_weights=None,
    )

    row = preflight_df.set_index("check").loc["splits_final_exists"]
    assert bool(row["ok"]) is True
    assert "Optional for fold=all pretraining" in str(row["detail"])


def test_preflight_requires_splits_for_folded_training(tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset502_ExtractedECGV2SingleLabel"
    _write_dataset_without_splits(dataset_root, labels={"background": 0, "signal": 1})

    preflight_df = _preflight_table(
        dataset_root=dataset_root,
        dataset_name=dataset_root.name,
        fold="0",
        raw_root=tmp_path / "raw",
        preprocessed_root=tmp_path / "preprocessed",
        results_root=tmp_path / "results",
        vendored_nnunet_root=tmp_path / "vendored-nnunet",
        pretrained_weights=None,
    )

    row = preflight_df.set_index("check").loc["splits_final_exists"]
    assert bool(row["ok"]) is False
    assert "stable train/val fold" in str(row["detail"])
