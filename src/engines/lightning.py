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
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    datamodule = _build_datamodule(cfg)
    model = _build_model(cfg)
    logger = CSVLogger(save_dir=Path(cfg.runtime.output_dir) / "logs", name="csv")
    callbacks = _build_train_callbacks(
        cfg,
        callback_base=Callback,
        checkpoint_factory=ModelCheckpoint,
        early_stopping_factory=EarlyStopping,
    )
    trainer = _build_trainer(
        cfg,
        L,
        callbacks=callbacks,
        logger=logger,
        enable_checkpointing=cfg.train.trainer.enable_checkpointing,
    )
    trainer.fit(model, datamodule=datamodule)
    metrics_dir = Path(cfg.runtime.output_dir) / "metrics"
    train_metrics_csv_path = metrics_dir / "train-metrics.csv"
    logger_metrics_path = Path(logger.log_dir) / "metrics.csv"
    final_epoch = max(trainer.current_epoch - 1, 0)
    _write_train_metrics_csv(
        train_metrics_csv_path,
        logger_metrics_path,
        trainer.callback_metrics,
        final_epoch=final_epoch,
    )
    _write_metrics(metrics_dir / "train_metrics.yaml", trainer.callback_metrics)
    _write_best_epoch_summary(
        path=metrics_dir / "best_metrics.yaml",
        train_metrics_csv_path=train_metrics_csv_path,
        monitor=cfg.train.trainer.monitor,
        mode=cfg.train.trainer.monitor_mode,
    )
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
    try:
        import torch

        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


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


def _build_train_callbacks(
    cfg: PresetConfig,
    *,
    callback_base: type[Any],
    checkpoint_factory: Any,
    early_stopping_factory: Any,
) -> list[Any]:
    trainer_cfg = cfg.train.trainer
    callbacks: list[Any] = [_StepProgressCallback(callback_base)]
    monitor_settings = _trainer_monitor_settings(cfg)
    if trainer_cfg.enable_checkpointing:
        callbacks.append(
            checkpoint_factory(
                dirpath=Path(cfg.runtime.output_dir) / "checkpoints",
                filename="best",
                monitor=monitor_settings["monitor"],
                mode=monitor_settings["mode"],
                save_top_k=1,
                save_last=True,
            )
        )
    if trainer_cfg.early_stopping_patience is not None:
        callbacks.append(
            early_stopping_factory(
                monitor=monitor_settings["monitor"],
                mode=monitor_settings["mode"],
                patience=int(trainer_cfg.early_stopping_patience),
                min_delta=float(trainer_cfg.early_stopping_min_delta),
            )
        )
    return callbacks


def _trainer_monitor_settings(cfg: PresetConfig) -> dict[str, Any]:
    trainer_cfg = cfg.train.trainer
    return {
        "monitor": str(trainer_cfg.monitor),
        "mode": str(trainer_cfg.monitor_mode),
    }


def _resolve_batch_total(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, list) and value and all(isinstance(item, int) for item in value):
        return sum(value)
    return None


def _extract_loss_for_progress(outputs: Any) -> float | None:
    if outputs is None:
        return None
    if isinstance(outputs, dict):
        candidate = outputs.get("loss")
        return _extract_loss_for_progress(candidate)
    value = _to_python(outputs)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _epoch_summary_metrics(callback_metrics: dict[str, Any]) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, value in callback_metrics.items():
        if not isinstance(key, str):
            continue
        if not key.startswith(("train_", "val_", "test_", "train/", "val/", "test/")):
            continue
        python_value = _to_python(value)
        if isinstance(python_value, (int, float)):
            items.append((key, float(python_value)))
    return sorted(items, key=lambda item: item[0])


def _format_epoch_summary(epoch: int, callback_metrics: dict[str, Any]) -> str:
    metrics = _epoch_summary_metrics(callback_metrics)
    if not metrics:
        return f"epoch_summary epoch={epoch} metrics=none"
    payload = " ".join(f"{key}={value:.6f}" for key, value in metrics)
    return f"epoch_summary epoch={epoch} {payload}"


def _StepProgressCallback(callback_base: type[Any]) -> Any:
    class StepProgressCallback(callback_base):
        def on_fit_start(self, trainer, pl_module) -> None:
            train_batches = _resolve_batch_total(trainer.num_training_batches)
            val_batches = _resolve_batch_total(trainer.num_val_batches)
            console.print(
                "[cyan]fit_start[/cyan] "
                f"epochs={trainer.max_epochs} "
                f"train_batches={train_batches if train_batches is not None else '?'} "
                f"val_batches={val_batches if val_batches is not None else '?'}"
            )

        def on_train_epoch_start(self, trainer, pl_module) -> None:
            total = _resolve_batch_total(trainer.num_training_batches)
            console.print(
                "[cyan]train_epoch_start[/cyan] "
                f"epoch={trainer.current_epoch} "
                f"batches={total if total is not None else '?'}"
            )

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
            loss = _extract_loss_for_progress(outputs)
            total = _resolve_batch_total(trainer.num_training_batches)
            loss_text = f" loss={loss:.6f}" if loss is not None else ""
            console.print(
                "[cyan]train_step[/cyan] "
                f"epoch={trainer.current_epoch} "
                f"step={trainer.global_step} "
                f"batch={batch_idx + 1}/{total if total is not None else '?'}"
                f"{loss_text}"
            )

        def on_validation_epoch_start(self, trainer, pl_module) -> None:
            total = _resolve_batch_total(trainer.num_val_batches)
            phase = "sanity_val_start" if trainer.sanity_checking else "val_epoch_start"
            console.print(
                f"[magenta]{phase}[/magenta] "
                f"epoch={trainer.current_epoch} "
                f"batches={total if total is not None else '?'}"
            )

        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
            total = _resolve_batch_total(trainer.num_val_batches)
            phase = "sanity_val_step" if trainer.sanity_checking else "val_step"
            console.print(
                f"[magenta]{phase}[/magenta] "
                f"epoch={trainer.current_epoch} "
                f"batch={batch_idx + 1}/{total if total is not None else '?'}"
            )

        def on_validation_epoch_end(self, trainer, pl_module) -> None:
            phase = "sanity_val_end" if trainer.sanity_checking else "val_epoch_end"
            console.print(f"[magenta]{phase}[/magenta] epoch={trainer.current_epoch}")

        def on_train_epoch_end(self, trainer, pl_module) -> None:
            console.print(f"[cyan]train_epoch_end[/cyan] epoch={trainer.current_epoch}")
            console.print(f"[bold cyan]{_format_epoch_summary(trainer.current_epoch, trainer.callback_metrics)}[/bold cyan]")

    return StepProgressCallback()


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
    rows = _pivot_epoch_metric_rows(_extract_epoch_metric_rows(logger_metrics_path))
    if not rows:
        fallback_rows_by_split: dict[str, dict[str, Any]] = {}
        for key, value in final_metrics.items():
            if not _is_train_or_val_metric(key):
                continue
            normalized_key = _normalize_metric_name(key)
            split = _metric_split(normalized_key)
            metric_name = _metric_base_name(normalized_key)
            row = fallback_rows_by_split.setdefault(
                split,
                {
                    "epoch": final_epoch,
                    "split": split,
                },
            )
            row[metric_name] = _to_python(value)
        rows = [fallback_rows_by_split[split] for split in sorted(fallback_rows_by_split)]

    fieldnames = ["epoch", "split"]
    metric_names = sorted({key for row in rows for key in row if key not in {"epoch", "split"}})
    fieldnames.extend(metric_names)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_best_epoch_summary(
    *,
    path: Path,
    train_metrics_csv_path: Path,
    monitor: str,
    mode: str,
) -> None:
    best_row = _select_best_epoch_row(train_metrics_csv_path, monitor=monitor, mode=mode)
    if best_row is None:
        return
    payload = {
        "monitor": monitor,
        "mode": mode,
        "best_epoch": int(best_row["epoch"]),
        "best_split": str(best_row["split"]),
        "monitor_value": _monitor_value_from_row(best_row, monitor),
        "metrics": {
            key: _parse_metric_value(value)
            for key, value in best_row.items()
            if key not in {"epoch", "split"} and _parse_metric_value(value) is not None
        },
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _select_best_epoch_row(train_metrics_csv_path: Path, *, monitor: str, mode: str) -> dict[str, str] | None:
    if not train_metrics_csv_path.exists():
        return None
    candidates: list[dict[str, str]] = []
    with train_metrics_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            monitor_value = _monitor_value_from_row(row, monitor)
            if monitor_value is None:
                continue
            candidates.append(row)
    if not candidates:
        return None
    reverse = str(mode).lower() == "max"
    candidates.sort(
        key=lambda row: (_monitor_value_from_row(row, monitor), -int(row["epoch"])) if reverse else (_monitor_value_from_row(row, monitor), int(row["epoch"])),
        reverse=reverse,
    )
    return candidates[0]


def _monitor_value_from_row(row: dict[str, Any], monitor: str) -> float | None:
    split, metric_name = _monitor_parts(monitor)
    if row.get("split") != split:
        return None
    value = _parse_metric_value(row.get(metric_name))
    if not isinstance(value, (int, float)):
        return None
    return float(value)


def _monitor_parts(monitor: str) -> tuple[str, str]:
    normalized = _normalize_metric_name(str(monitor))
    split = _metric_split(normalized)
    return split, _metric_base_name(normalized)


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


def _pivot_epoch_metric_rows(epoch_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pivoted_rows: list[dict[str, Any]] = []
    for row in epoch_rows:
        epoch = row["epoch"]
        rows_by_split: dict[str, dict[str, Any]] = {}
        for key, value in sorted(row.items()):
            if key == "epoch":
                continue
            split = _metric_split(key)
            metric_name = _metric_base_name(key)
            split_row = rows_by_split.setdefault(
                split,
                {
                    "epoch": epoch,
                    "split": split,
                },
            )
            split_row[metric_name] = value
        pivoted_rows.extend(rows_by_split[split] for split in sorted(rows_by_split))
    return pivoted_rows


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
