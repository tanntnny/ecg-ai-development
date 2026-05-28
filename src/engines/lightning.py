from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import yaml

from data import resolve_data_module
from models import resolve_model_module
from utils.configs import PresetConfig
from utils.paths import ensure_run_dirs
from utils.rich import console
from utils.seed import seed_everything


def train(cfg: PresetConfig) -> None:
    ensure_run_dirs(cfg)
    _prepare_runtime_environment(cfg)
    seed_everything(cfg.runtime.seed)

    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    datamodule = _build_datamodule(cfg)
    model = _build_model(cfg)
    checkpoint_callback = ModelCheckpoint(
        dirpath=Path(cfg.runtime.output_dir) / "checkpoints",
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    logger = CSVLogger(save_dir=Path(cfg.runtime.output_dir) / "logs", name="csv")
    trainer = _build_trainer(
        cfg,
        L,
        callbacks=[checkpoint_callback],
        logger=logger,
        enable_checkpointing=cfg.train.trainer.enable_checkpointing,
    )
    trainer.fit(model, datamodule=datamodule)
    _write_train_metrics_csv(
        Path(cfg.runtime.output_dir) / "metrics" / "train-metrics.csv",
        Path(logger.log_dir) / "metrics.csv",
        trainer.callback_metrics,
        final_epoch=max(trainer.current_epoch - 1, 0),
    )
    _write_metrics(Path(cfg.runtime.output_dir) / "metrics" / "train_metrics.yaml", trainer.callback_metrics)
    console.print(f"[green]Training complete.[/green] Outputs: {cfg.runtime.output_dir}")


def evaluate(cfg: PresetConfig) -> None:
    ensure_run_dirs(cfg)
    _prepare_runtime_environment(cfg)
    seed_everything(cfg.runtime.seed)

    import lightning as L

    datamodule = _build_datamodule(cfg)
    model = _build_model(cfg)
    checkpoint = _resolve_checkpoint(cfg, cfg.eval.checkpoint)
    _load_checkpoint_state(model, checkpoint)
    trainer = _build_trainer(cfg, L, callbacks=[], logger=False, enable_checkpointing=False)
    metrics = trainer.test(model=model, datamodule=datamodule)
    metrics_path = Path(cfg.runtime.output_dir) / "metrics" / "eval_metrics.yaml"
    metrics_path.write_text(yaml.safe_dump(metrics, sort_keys=False), encoding="utf-8")
    console.print(f"[green]Evaluation complete.[/green] Metrics: {metrics_path}")


def inference(cfg: PresetConfig) -> None:
    ensure_run_dirs(cfg)
    _prepare_runtime_environment(cfg)
    seed_everything(cfg.runtime.seed)

    import lightning as L

    datamodule = _build_datamodule(cfg)
    model = _build_model(cfg)
    checkpoint = _resolve_checkpoint(cfg, cfg.inference.checkpoint)
    _load_checkpoint_state(model, checkpoint)
    trainer = _build_trainer(cfg, L, callbacks=[], logger=False, enable_checkpointing=False)
    predictions = trainer.predict(model=model, datamodule=datamodule)
    prediction_path = Path(cfg.runtime.output_dir) / "predictions" / "predictions.jsonl"
    _write_predictions(prediction_path, predictions)
    console.print(f"[green]Inference complete.[/green] Predictions: {prediction_path}")


def _build_datamodule(cfg: PresetConfig):
    module = resolve_data_module(cfg.data.name)
    if not hasattr(module, "build_datamodule"):
        raise AttributeError(f"Data module data.{cfg.data.name} must define build_datamodule(cfg).")
    return module.build_datamodule(cfg)


def _prepare_runtime_environment(cfg: PresetConfig) -> None:
    matplotlib_cache = Path(cfg.runtime.output_dir) / "logs" / "matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))


def _build_model(cfg: PresetConfig):
    module = resolve_model_module(cfg.model.name)
    if not hasattr(module, "build_model"):
        raise AttributeError(f"Model module models.{cfg.model.name} must define build_model(cfg).")
    return module.build_model(cfg)


def _build_trainer(
    cfg: PresetConfig,
    lightning_module: Any,
    callbacks: list[Any],
    logger: Any,
    enable_checkpointing: bool,
):
    trainer_cfg = cfg.train.trainer
    return lightning_module.Trainer(
        max_epochs=trainer_cfg.max_epochs,
        accelerator=trainer_cfg.accelerator,
        devices=trainer_cfg.devices,
        precision=trainer_cfg.precision,
        strategy=_build_strategy(trainer_cfg.strategy),
        deterministic=cfg.runtime.deterministic,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=trainer_cfg.log_every_n_steps,
        enable_checkpointing=enable_checkpointing,
        fast_dev_run=trainer_cfg.fast_dev_run,
        default_root_dir=cfg.runtime.output_dir,
    )


def _build_strategy(strategy_cfg):
    name = strategy_cfg.name
    if name in (None, "", "auto"):
        return "auto"
    if name == "deepspeed":
        from lightning.pytorch.strategies import DeepSpeedStrategy

        return DeepSpeedStrategy(
            stage=strategy_cfg.stage,
            offload_optimizer=strategy_cfg.offload_optimizer,
            offload_parameters=strategy_cfg.offload_parameters,
            cpu_checkpointing=strategy_cfg.cpu_checkpointing,
        )
    return name


def _resolve_checkpoint(cfg: PresetConfig, checkpoint: str) -> Path:
    checkpoint_dir = Path(cfg.runtime.output_dir) / "checkpoints"
    if checkpoint == "best":
        candidates = [
            checkpoint_dir / "best.ckpt",
            checkpoint_dir / "last.ckpt",
            *sorted(checkpoint_dir.glob("*.ckpt"), key=lambda path: path.stat().st_mtime, reverse=True),
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"No checkpoint found in {checkpoint_dir}. Run `python src/main.py train --preset ...` first."
        )

    path = Path(checkpoint)
    if not path.is_absolute():
        path = Path(cfg.runtime.project_root) / path
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _load_checkpoint_state(model, checkpoint: Path) -> None:
    import torch

    state = torch.load(checkpoint, map_location="cpu")
    state_dict = state.get("state_dict", state)
    model.load_state_dict(state_dict)


def _write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    serializable = {
        key: _to_python(value)
        for key, value in metrics.items()
        if key.startswith(("train_", "val_", "test_", "train/", "val/", "test/"))
    }
    path.write_text(yaml.safe_dump(serializable, sort_keys=False), encoding="utf-8")


def _write_train_metrics_csv(
    path: Path,
    logger_metrics_path: Path,
    final_metrics: dict[str, Any],
    final_epoch: int,
) -> None:
    rows = _flatten_epoch_metric_rows(_extract_epoch_metric_rows(logger_metrics_path))
    if not rows:
        fallback_rows: list[dict[str, Any]] = []
        for key, value in final_metrics.items():
            if not _is_train_or_val_metric(key):
                continue
            normalized_key = _normalize_metric_name(key)
            fallback_rows.append(
                {
                    "epoch": final_epoch,
                    "split": _metric_split(normalized_key),
                    "metric": _metric_base_name(normalized_key),
                    "value": _to_python(value),
                }
            )
        rows = fallback_rows

    fieldnames = ["epoch", "split", "metric", "value"]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _extract_epoch_metric_rows(logger_metrics_path: Path) -> list[dict[str, Any]]:
    if not logger_metrics_path.exists():
        return []

    rows_by_epoch: dict[int, dict[str, Any]] = {}
    with logger_metrics_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            epoch = _parse_epoch(raw_row.get("epoch"))
            if epoch is None:
                continue

            row = rows_by_epoch.setdefault(epoch, {"epoch": epoch})
            for key, value in raw_row.items():
                if key in {"epoch", "step"} or not _is_train_or_val_metric(key):
                    continue
                parsed_value = _parse_metric_value(value)
                if parsed_value is None:
                    continue
                row[_normalize_metric_name(key)] = parsed_value

    return [rows_by_epoch[epoch] for epoch in sorted(rows_by_epoch)]


def _parse_epoch(value: str | None) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _parse_metric_value(value: str | None) -> Any | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return value


def _is_train_or_val_metric(key: str) -> bool:
    return key.startswith(("train_", "val_", "train/", "val/"))


def _normalize_metric_name(key: str) -> str:
    return key.replace("/", "_")


def _flatten_epoch_metric_rows(epoch_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flattened_rows: list[dict[str, Any]] = []
    for row in epoch_rows:
        epoch = row["epoch"]
        for key, value in sorted(row.items()):
            if key == "epoch":
                continue
            flattened_rows.append(
                {
                    "epoch": epoch,
                    "split": _metric_split(key),
                    "metric": _metric_base_name(key),
                    "value": value,
                }
            )
    return flattened_rows


def _metric_split(metric_name: str) -> str:
    return metric_name.split("_", 1)[0]


def _metric_base_name(metric_name: str) -> str:
    parts = metric_name.split("_", 1)
    if len(parts) == 2:
        return parts[1]
    return metric_name


def _write_predictions(path: Path, predictions: list[Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for batch in predictions:
            for record in _iter_prediction_records(batch):
                handle.write(json.dumps(_to_python(record)) + "\n")


def _iter_prediction_records(batch: Any) -> list[Any]:
    if isinstance(batch, list):
        return batch
    if isinstance(batch, dict) and {"pred", "target", "confidence", "batch_idx"} <= set(batch):
        preds = batch["pred"].tolist()
        targets = batch["target"].tolist()
        confidences = batch["confidence"].tolist()
        batch_idx = int(batch["batch_idx"])
        return [
            {
                "batch_idx": batch_idx,
                "row_idx": row_idx,
                "prediction": int(pred),
                "target": int(target),
                "confidence": float(confidence),
            }
            for row_idx, (pred, target, confidence) in enumerate(zip(preds, targets, confidences, strict=True))
        ]
    return [batch]


def _to_python(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.numel() == 1:
            return value.item()
        return value.tolist()
    return value
