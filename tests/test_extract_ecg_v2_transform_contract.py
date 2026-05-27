from __future__ import annotations

from pipeline.extract_ecg_v2_transform import load_transform_config


def test_load_transform_config_supports_extract_ecg_dataset_presets() -> None:
    config = load_transform_config("conf/presets/ecg-extracted-alpha-v1.yaml")

    assert config["points_reference_width"] == 1000.0
    assert config["points_reference_height"] == 600.0
    assert config["bsearch_mode"] == "score_search"
