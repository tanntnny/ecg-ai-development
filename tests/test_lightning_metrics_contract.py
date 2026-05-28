from __future__ import annotations

import csv
from pathlib import Path

from engines.lightning import _extract_epoch_metric_rows, _write_train_metrics_csv


def test_extract_epoch_metric_rows_merges_sparse_logger_rows_by_epoch(tmp_path: Path) -> None:
    metrics_csv = tmp_path / "metrics.csv"
    metrics_csv.write_text(
        "\n".join(
            [
                "epoch,step,train/loss,train/acc,val/loss,val/acc,test/loss",
                "0,1,1.2,0.3,,,",
                "0,1,,,1.5,0.2,",
                "1,2,0.9,0.4,,,",
                "1,2,,,1.1,0.5,9.9",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = _extract_epoch_metric_rows(metrics_csv)

    assert rows == [
        {"epoch": 0, "train_acc": 0.3, "train_loss": 1.2, "val_acc": 0.2, "val_loss": 1.5},
        {"epoch": 1, "train_acc": 0.4, "train_loss": 0.9, "val_acc": 0.5, "val_loss": 1.1},
    ]


def test_write_train_metrics_csv_writes_long_epoch_metric_rows(tmp_path: Path) -> None:
    logger_metrics_path = tmp_path / "metrics.csv"
    logger_metrics_path.write_text(
        "\n".join(
            [
                "epoch,step,train/loss,train/acc,val/loss,val/acc",
                "0,1,1.2,0.3,,",
                "0,1,,,1.5,0.2",
                "1,2,0.9,0.4,,",
                "1,2,,,1.1,0.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "train-metrics.csv"

    _write_train_metrics_csv(
        path=output_path,
        logger_metrics_path=logger_metrics_path,
        final_metrics={"train/loss": 0.8},
        final_epoch=3,
    )

    with output_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows == [
        {"epoch": "0", "split": "train", "metric": "acc", "value": "0.3"},
        {"epoch": "0", "split": "train", "metric": "loss", "value": "1.2"},
        {"epoch": "0", "split": "val", "metric": "acc", "value": "0.2"},
        {"epoch": "0", "split": "val", "metric": "loss", "value": "1.5"},
        {"epoch": "1", "split": "train", "metric": "acc", "value": "0.4"},
        {"epoch": "1", "split": "train", "metric": "loss", "value": "0.9"},
        {"epoch": "1", "split": "val", "metric": "acc", "value": "0.5"},
        {"epoch": "1", "split": "val", "metric": "loss", "value": "1.1"},
    ]


def test_write_train_metrics_csv_falls_back_to_final_metrics_when_logger_output_missing(tmp_path: Path) -> None:
    output_path = tmp_path / "train-metrics.csv"

    _write_train_metrics_csv(
        path=output_path,
        logger_metrics_path=tmp_path / "missing.csv",
        final_metrics={"train/loss": 0.8, "val_loss": 0.6, "test/loss": 9.9},
        final_epoch=3,
    )

    with output_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows == [
        {"epoch": "3", "split": "train", "metric": "loss", "value": "0.8"},
        {"epoch": "3", "split": "val", "metric": "loss", "value": "0.6"},
    ]
