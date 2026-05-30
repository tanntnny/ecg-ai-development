from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline.segmentation_trace import (
    _filter_local_y_outliers,
    _trace_path_to_signal,
    build_trace_config,
    build_trace_debug_config,
    extract_waveforms_from_segmentation_mask,
)
from pipeline.ecg_digitiser_dataset import LEAD_LABEL_MAPPING


class _HelperStub:
    LEAD_LABEL_MAPPING = LEAD_LABEL_MAPPING
    SHORT_SIGNAL_LENGTH_SEC = 2.5
    LONG_SIGNAL_LENGTH_SEC = 10.0
    FREQUENCY = 500

    @staticmethod
    def cut_binary(mask_tensor: torch.Tensor, rotated_image: torch.Tensor):
        _ = rotated_image
        mask_np = mask_tensor.squeeze(0).detach().cpu().numpy()
        signal_masks: dict[str, torch.Tensor | None] = {}
        signal_positions: dict[str, dict[str, int] | None] = {}
        signal_images: dict[str, None] = {}
        for lead, label_value in LEAD_LABEL_MAPPING.items():
            coords = np.where(mask_np == label_value)
            if coords[0].size == 0:
                signal_masks[lead] = None
                signal_positions[lead] = None
                signal_images[lead] = None
                continue
            y0 = int(coords[0].min())
            y1 = int(coords[0].max()) + 1
            x0 = int(coords[1].min())
            x1 = int(coords[1].max()) + 1
            cropped = (mask_np[y0:y1, x0:x1] == label_value).astype(np.uint8)
            signal_masks[lead] = torch.from_numpy(cropped).unsqueeze(0)
            signal_positions[lead] = {"y1": y0, "x1": x0}
            signal_images[lead] = None
        return signal_masks, signal_positions, signal_images


def test_filter_local_y_outliers_removes_large_vertical_stray_points() -> None:
    points = np.asarray(
        [[0.0, 10.0], [1.0, 10.0], [2.0, 10.0], [3.0, 45.0], [4.0, 10.0], [5.0, 10.0]],
        dtype=np.float32,
    )
    filtered, removed = _filter_local_y_outliers(
        points,
        window_px=2,
        min_neighbors=3,
        mad_scale=2.0,
        abs_thresh=8.0,
        max_remove_ratio=0.5,
    )

    assert removed == 1
    assert filtered.shape[0] == 5
    assert not np.any(np.isclose(filtered[:, 1], 45.0))


def test_trace_path_to_signal_returns_resampled_waveform() -> None:
    path_xy = np.asarray([[0.0, 10.0], [1.0, 11.0], [2.0, 9.0], [3.0, 10.0]], dtype=np.float32)

    signal = _trace_path_to_signal(
        path_xy,
        sec_per_pixel=0.01,
        mv_per_pixel=0.1,
        short_length_sec=2.5,
        long_length_sec=10.0,
        sampling_rate=500,
    )

    assert signal is not None
    assert signal.shape == (1250,)
    assert np.isfinite(signal).all()


def test_build_trace_debug_config_normalizes_nested_debug_values() -> None:
    cfg = build_trace_debug_config(
        {
            "debug": {
                "enabled": True,
                "record_ids": ["case-a", "case-b", "case-a", ""],
                "max_records": 2,
            }
        }
    )

    assert cfg == {
        "enabled": True,
        "record_ids": ["case-a", "case-b"],
        "max_records": 2,
    }


def test_extract_waveforms_from_segmentation_mask_traces_present_lead_and_marks_missing_ones() -> None:
    image = torch.zeros((3, 32, 32), dtype=torch.uint8)
    mask = torch.zeros((1, 32, 32), dtype=torch.uint8)
    xs = np.arange(4, 28)
    ys = np.full_like(xs, 12)
    mask[0, ys, xs] = int(LEAD_LABEL_MAPPING["I"])
    mask[0, 12, 16] = int(LEAD_LABEL_MAPPING["I"])
    mask[0, 26, 2] = int(LEAD_LABEL_MAPPING["I"])

    signal_values, metadata = extract_waveforms_from_segmentation_mask(
        image,
        mask,
        _HelperStub(),
        build_trace_config({}),
    )

    assert signal_values["I"] is not None
    assert signal_values["I"].shape[0] == 1250
    assert metadata["leads"]["I"]["status"] == "traced"
    assert "II" in metadata["fallback_leads"]
    assert "cut_binary_sec" in metadata["timings_sec"]
    assert "signal_resample_sec" in metadata["leads"]["I"]["timings_sec"]


def test_extract_waveforms_from_segmentation_mask_writes_debug_artifacts(tmp_path: Path) -> None:
    image = torch.zeros((3, 32, 32), dtype=torch.uint8)
    mask = torch.zeros((1, 32, 32), dtype=torch.uint8)
    xs = np.arange(4, 28)
    ys = np.full_like(xs, 12)
    mask[0, ys, xs] = int(LEAD_LABEL_MAPPING["I"])

    signal_values, metadata = extract_waveforms_from_segmentation_mask(
        image,
        mask,
        _HelperStub(),
        {
            **build_trace_config({}),
            "debug": {"enabled": True},
        },
        debug_dir=tmp_path / "case-a",
    )

    debug_dir = tmp_path / "case-a"
    assert signal_values["I"] is not None
    assert metadata["debug_dir"] == str(debug_dir.resolve())
    assert (debug_dir / "trace_debug.json").is_file()
    assert (debug_dir / "segmentation_summary.json").is_file()
    assert (debug_dir / "segmentation_mask.png").is_file()
    assert (debug_dir / "rotated_input.png").is_file()
    assert (debug_dir / "viterbi_trace_overlay.png").is_file()
    assert (debug_dir / "leads" / "I_roi_overlay.png").is_file()
