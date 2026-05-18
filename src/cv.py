import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import rootutils
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.train import train
from src.utils import RankedLogger, extras

log = RankedLogger(__name__, rank_zero_only=True)


def cross_validate(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not cfg.cv.enabled:
        raise ValueError("Cross-validation is disabled. Set cv.enabled=True to run src/cv.py.")
    if cfg.data._target_ != "src.data.ecg_datamodule.ECGDataModule":
        raise ValueError("src/cv.py currently supports only the ECGDataModule.")

    base_output_dir = Path(cfg.paths.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    selection_metric, selection_mode = _get_selection_metric(cfg)

    fold_results: List[Dict[str, Any]] = []
    for fold_index in range(cfg.cv.num_folds):
        fold_cfg = _build_fold_cfg(cfg=cfg, fold_index=fold_index, base_output_dir=base_output_dir)
        log.info(f"Starting fold {fold_index + 1}/{cfg.cv.num_folds}")

        metric_dict, object_dict = train(fold_cfg)
        scalar_metrics = _extract_scalar_metrics(metric_dict)
        fold_results.append(
            {
                "fold": fold_index,
                "output_dir": fold_cfg.paths.output_dir,
                "best_ckpt_path": _get_best_ckpt_path(object_dict),
                **scalar_metrics,
            }
        )

    summary = _build_summary(
        fold_results=fold_results,
        num_folds=cfg.cv.num_folds,
        holdout_test_size=cfg.cv.holdout_test_size,
        report_test_metrics=cfg.cv.report_test_metrics,
        selection_metric=selection_metric,
        selection_mode=selection_mode,
    )
    _write_summary_files(base_output_dir=base_output_dir, summary=summary, fold_results=fold_results)

    return summary, {"fold_results": fold_results}


def _build_fold_cfg(cfg: DictConfig, fold_index: int, base_output_dir: Path) -> DictConfig:
    fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with open_dict(fold_cfg):
        fold_cfg.task_name = f"{cfg.task_name}_fold_{fold_index}"
        fold_cfg.test = bool(cfg.cv.report_test_metrics)
        fold_cfg.data.split_mode = "holdout_kfold"
        fold_cfg.data.holdout_test_size = float(cfg.cv.holdout_test_size)
        fold_cfg.data.num_folds = int(cfg.cv.num_folds)
        fold_cfg.data.fold_index = int(fold_index)
        fold_cfg.data.random_state = int(cfg.cv.seed)
        fold_cfg.paths.output_dir = str(base_output_dir / f"fold_{fold_index}")
        fold_cfg.tags = _append_fold_tag(fold_cfg.get("tags"), fold_index)
    return fold_cfg


def _append_fold_tag(tags: Optional[List[str]], fold_index: int) -> List[str]:
    seen = set()
    combined = list(tags or []) + [f"cv_fold_{fold_index}"]
    unique_tags = []
    for tag in combined:
        if tag not in seen:
            seen.add(tag)
            unique_tags.append(tag)
    return unique_tags


def _extract_scalar_metrics(metric_dict: Dict[str, Any]) -> Dict[str, float]:
    scalar_metrics = {}
    for name, value in metric_dict.items():
        scalar_value = _to_float(value)
        if scalar_value is not None:
            scalar_metrics[name] = scalar_value
    return scalar_metrics


def _to_float(value: Any) -> Optional[float]:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        return float(value.detach().cpu().item())
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _get_best_ckpt_path(object_dict: Dict[str, Any]) -> str:
    trainer = object_dict.get("trainer")
    checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
    if checkpoint_callback is None:
        return ""
    return str(getattr(checkpoint_callback, "best_model_path", ""))


def _get_selection_metric(cfg: DictConfig) -> Tuple[str, str]:
    callbacks_cfg = cfg.get("callbacks")
    if callbacks_cfg and callbacks_cfg.get("model_checkpoint"):
        return (
            str(callbacks_cfg.model_checkpoint.monitor),
            str(callbacks_cfg.model_checkpoint.mode),
        )
    return "val/best", "max"


def _build_summary(
    fold_results: List[Dict[str, Any]],
    num_folds: int,
    holdout_test_size: float,
    report_test_metrics: bool,
    selection_metric: str,
    selection_mode: str,
) -> Dict[str, Any]:
    metric_names = sorted(
        {
            key
            for result in fold_results
            for key in result.keys()
            if key not in {"fold", "output_dir", "best_ckpt_path"}
        }
    )

    aggregates = {}
    for metric_name in metric_names:
        values = [result[metric_name] for result in fold_results if metric_name in result]
        if not values:
            continue
        aggregates[metric_name] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }

    if selection_mode == "min":
        default_score = float("inf")
        best_fold = min(
            fold_results,
            key=lambda result: result.get(selection_metric, default_score),
        )
    else:
        default_score = float("-inf")
        best_fold = max(
            fold_results,
            key=lambda result: result.get(selection_metric, default_score),
        )

    return {
        "num_folds": num_folds,
        "holdout_test_size": holdout_test_size,
        "report_test_metrics": report_test_metrics,
        "selection_metric": selection_metric,
        "selection_mode": selection_mode,
        "best_fold": best_fold["fold"],
        "best_ckpt_path": best_fold["best_ckpt_path"],
        "per_fold": fold_results,
        "aggregate": aggregates,
    }


def _write_summary_files(
    base_output_dir: Path,
    summary: Dict[str, Any],
    fold_results: List[Dict[str, Any]],
) -> None:
    summary_path = base_output_dir / "cv_summary.json"
    results_path = base_output_dir / "cv_results.csv"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, sort_keys=True)

    fieldnames = sorted({key for result in fold_results for key in result.keys()})
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fold_results)


@hydra.main(version_base="1.3", config_path="../configs", config_name="cv.yaml")
def main(cfg: DictConfig) -> None:
    extras(cfg)
    cross_validate(cfg)


if __name__ == "__main__":
    main()
