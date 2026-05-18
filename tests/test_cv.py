import json
from pathlib import Path

import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

from src.cv import cross_validate
from src.data.datasets.ecg_dataset import load_ecg_metadata, split_ecg_metadata


def test_split_ecg_metadata_holdout_kfold_is_stable_and_non_overlapping(tmp_path: Path) -> None:
    metadata_path = tmp_path / "metadata.csv"
    rows = []
    for index in range(30):
        rows.append(
            {
                "file": f"sample_{index}.csv",
                "age": 30 + index,
                "sex": "M" if index % 2 == 0 else "F",
                "name": f"sample_{index}",
                "cv_risk": index / 10,
            }
        )
    pd.DataFrame(rows).to_csv(metadata_path, index=False)

    df = load_ecg_metadata(metadata_csv=str(metadata_path), target="sex")

    holdout_basenames = None
    validation_basenames = []
    expected_train_val_pool = None

    for fold_index in range(3):
        train_df, val_df, test_df = split_ecg_metadata(
            df=df,
            target="sex",
            split_mode="holdout_kfold",
            holdout_test_size=0.2,
            num_folds=3,
            fold_index=fold_index,
            random_state=7,
        )

        train_set = set(train_df["basename"])
        val_set = set(val_df["basename"])
        test_set = set(test_df["basename"])

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert set(val_df["label"]) == {0, 1}
        assert set(test_df["label"]) == {0, 1}

        if holdout_basenames is None:
            holdout_basenames = test_set
            expected_train_val_pool = set(df["basename"]) - holdout_basenames
        else:
            assert test_set == holdout_basenames

        validation_basenames.extend(val_df["basename"].tolist())

    assert set(validation_basenames) == expected_train_val_pool
    assert len(validation_basenames) == len(expected_train_val_pool)


def test_cross_validate_fast_dev_run(cfg_cv: DictConfig) -> None:
    HydraConfig().set_config(cfg_cv)
    with open_dict(cfg_cv):
        cfg_cv.trainer.fast_dev_run = True

    summary, object_dict = cross_validate(cfg_cv)

    summary_path = Path(cfg_cv.paths.output_dir) / "cv_summary.json"
    results_path = Path(cfg_cv.paths.output_dir) / "cv_results.csv"

    assert len(object_dict["fold_results"]) == cfg_cv.cv.num_folds
    assert summary["num_folds"] == cfg_cv.cv.num_folds
    assert summary_path.exists()
    assert results_path.exists()

    persisted_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert persisted_summary["best_fold"] in {0, 1}
