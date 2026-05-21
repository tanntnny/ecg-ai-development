from __future__ import annotations

from pathlib import Path

import src.run_extract_ecg_v2_notebook as runner


def test_prepare_notebook_document_rewrites_runtime_cells() -> None:
    notebook_doc = {
        "cells": [
            {
                "cell_type": "code",
                "source": [
                    "PRESET_PATH = '../conf/presets/ecg-extracted-alpha-v1.toml'\n",
                    "TARGET_BINARY_DIR = '../data/extracted-ecg-v2/binary'\n",
                ],
            },
            {
                "cell_type": "code",
                "source": [
                    "INVENTORY_DF = collect_inventory()\n",
                    "SELECTED_DF = INVENTORY_DF.copy()\n",
                ],
            },
            {
                "cell_type": "code",
                "source": [
                    "def process_inventory_row(row):\n",
                    "    return row\n",
                ],
            },
        ]
    }
    runtime = {
        "preset_path": Path("/tmp/preset.toml"),
        "source_image_dir": Path("/tmp/images"),
        "source_points_dir": Path("/tmp/csv"),
        "target_raw_dir": Path("/tmp/raw"),
        "target_binary_dir": Path("/tmp/binary"),
        "max_raw_create": -1,
        "max_workers": 8,
        "overwrite": False,
        "save_debugs": True,
        "only_pairable": True,
        "sort_by": "name",
        "debug_stage_names": (
            "03_crop_dense_20_feature",
            "06_crop_vertical_via_transpose",
            "06_crop_vertical_via_transpose_annotated",
        ),
    }

    prepared = runner.prepare_notebook_document(notebook_doc, runtime)

    config_source = "".join(prepared["cells"][0]["source"])
    assert "MAX_RAW_CREATE = None" in config_source
    assert "MAX_WORKERS = 8" in config_source
    assert "TARGET_BINARY_DIR = '/tmp/binary'" in config_source

    override_source = "".join(prepared["cells"][2]["source"])
    assert "AVAILABLE_DEBUG_STAGE_NAMES" in override_source
    assert "03_crop_dense_20_feature" in override_source

    process_source = "".join(prepared["cells"][3]["source"])
    assert "def process_inventory_row" in process_source
