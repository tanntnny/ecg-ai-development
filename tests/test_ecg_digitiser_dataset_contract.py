from __future__ import annotations

import json

import numpy as np
from PIL import Image

from src.pipeline.ecg_digitiser_dataset import _create_mask_from_json


def test_create_mask_densifies_plotted_pixels_without_rewriting_json(tmp_path) -> None:
    json_path = tmp_path / "sample_0000.json"
    mask_path = tmp_path / "sample.png"
    json_path.write_text(
        json.dumps(
            {
                "height": 4,
                "width": 4,
                "full_mode_lead": "I",
                "leads": [
                    {
                        "lead_name": "I",
                        "start_sample": 0,
                        "end_sample": 2,
                        "plotted_pixels": [[1, 0], [1, 2]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    _create_mask_from_json(
        json_path=json_path,
        mask_path=mask_path,
        rgb=False,
        multilabel=False,
        plotted_pixels_key="dense_plotted_pixels",
        dense_resample_factor=3,
    )

    mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
    assert mask.shape == (4, 4)
    np.testing.assert_array_equal(mask[1, :3], np.asarray([1, 1, 1], dtype=np.uint8))
    assert '"dense_plotted_pixels"' not in json_path.read_text(encoding="utf-8")
