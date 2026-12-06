from __future__ import annotations

import csv
from pathlib import Path

from utils.configs import load_config
from engines.lightning import (
    _build_train_callbacks,
    _epoch_summary_metrics,
    _extract_epoch_metric_rows,
    _extract_loss_for_progress,
    _format_epoch_summary,
    _select_best_epoch_row,
    _resolve_batch_total,
    _trainer_monitor_settings,
    _write_best_epoch_summary,
    _write_train_metrics_csv,
)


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


def test_write_train_metrics_csv_writes_epoch_split_rows(tmp_path: Path) -> None:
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
        {"epoch": "0", "split": "train", "acc": "0.3", "loss": "1.2"},
        {"epoch": "0", "split": "val", "acc": "0.2", "loss": "1.5"},
        {"epoch": "1", "split": "train", "acc": "0.4", "loss": "0.9"},
        {"epoch": "1", "split": "val", "acc": "0.5", "loss": "1.1"},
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
        {"epoch": "3", "split": "train", "loss": "0.8"},
        {"epoch": "3", "split": "val", "loss": "0.6"},
    ]


def test_best_epoch_summary_uses_monitored_validation_metric(tmp_path: Path) -> None:
    train_metrics_path = tmp_path / "train-metrics.csv"
    train_metrics_path.write_text(
        "\n".join(
            [
                "epoch,split,loss,score,sex_auroc",
                "0,train,3.0,,",
                "0,val,2.9,0.10,0.51",
                "1,train,2.8,,",
                "1,val,2.7,0.25,0.62",
                "2,val,3.1,0.20,0.58",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path = tmp_path / "best_metrics.yaml"

    best_row = _select_best_epoch_row(train_metrics_path, monitor="val/score", mode="max")
    _write_best_epoch_summary(
        path=summary_path,
        train_metrics_csv_path=train_metrics_path,
        monitor="val/score",
        mode="max",
    )

    assert best_row == {"epoch": "1", "split": "val", "loss": "2.7", "score": "0.25", "sex_auroc": "0.62"}
    summary = summary_path.read_text(encoding="utf-8")
    assert "best_epoch: 1" in summary
    assert "best_split: val" in summary
    assert "monitor: val/score" in summary
    assert "monitor_value: 0.25" in summary
    assert "sex_auroc: 0.62" in summary


def test_progress_helpers_handle_common_lightning_shapes() -> None:
    assert _resolve_batch_total(12) == 12
    assert _resolve_batch_total([3, 4]) == 7
    assert _resolve_batch_total("unknown") is None
    assert _extract_loss_for_progress(1.25) == 1.25
    assert _extract_loss_for_progress({"loss": 2.5}) == 2.5
    assert _extract_loss_for_progress({"not_loss": 1.0}) is None


def test_epoch_summary_helpers_only_include_logged_stage_metrics() -> None:
    callback_metrics = {
        "train/loss": 1.25,
        "val/score": 0.75,
        "epoch": 3,
        "other_metric": 9.0,
    }

    assert _epoch_summary_metrics(callback_metrics) == [
        ("train/loss", 1.25),
        ("val/score", 0.75),
    ]
    assert _format_epoch_summary(3, callback_metrics) == "epoch_summary epoch=3 train/loss=1.250000 val/score=0.750000"


def test_trainer_monitor_settings_follow_preset() -> None:
    cfg = load_config(Path("conf/presets/ecg-digitiser-risk-train.yaml"))

    assert _trainer_monitor_settings(cfg) == {
        "monitor": "val/score",
        "mode": "max",
    }


def test_build_train_callbacks_uses_monitor_for_checkpoint_and_early_stopping() -> None:
    cfg = load_config(Path("conf/presets/ecg-digitiser-risk-train.yaml"))
    checkpoint_calls: list[dict[str, object]] = []
    early_stopping_calls: list[dict[str, object]] = []

    callbacks = _build_train_callbacks(
        cfg,
        callback_base=object,
        checkpoint_factory=lambda **kwargs: checkpoint_calls.append(kwargs) or ("checkpoint", kwargs),
        early_stopping_factory=lambda **kwargs: early_stopping_calls.append(kwargs) or ("early_stopping", kwargs),
    )

    # progress-bar callback, then checkpoint, then early stopping
    assert len(callbacks) == 3
    assert callbacks[1] == ("checkpoint", checkpoint_calls[0])
    assert callbacks[2] == ("early_stopping", early_stopping_calls[0])
    assert checkpoint_calls == [
        {
            "dirpath": Path(cfg.runtime.output_dir) / "checkpoints",
            "filename": "best",
            "monitor": "val/score",
            "mode": "max",
            "save_top_k": 1,
            "save_last": True,
        }
    ]
    assert early_stopping_calls == [
        {
            "monitor": "val/score",
            "mode": "max",
            "patience": int(cfg.train.trainer.early_stopping_patience),
            "min_delta": float(cfg.train.trainer.early_stopping_min_delta),
        }
    ]
