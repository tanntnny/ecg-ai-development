from __future__ import annotations

import numpy as np

from hybrid_ecg_digitiser import (
    compute_visibility_fraction,
    ensure_dense_waveforms,
    lead_metadata_rows,
    signals_to_dense_matrix,
)


def test_signals_to_dense_matrix_marks_visibility_for_present_samples() -> None:
    waveform, visibility = signals_to_dense_matrix(
        {"I": np.asarray([1.0, 2.0, 3.0], dtype=np.float32), "II": None},
        lead_order=("I", "II"),
        target_samples=5,
    )

    assert waveform.shape == (2, 5)
    assert visibility.shape == (2, 5)
    assert np.allclose(waveform[0, :3], np.asarray([1.0, 2.0, 3.0], dtype=np.float32))
    assert np.isnan(waveform[0, 3:]).all()
    assert np.allclose(visibility[0], np.asarray([1, 1, 1, 0, 0], dtype=np.float32))
    assert np.allclose(visibility[1], np.zeros((5,), dtype=np.float32))


def test_ensure_dense_waveforms_interpolates_missing_spans() -> None:
    dense = ensure_dense_waveforms(
        np.asarray([[0.0, np.nan, 2.0, np.nan]], dtype=np.float32),
        np.asarray([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32),
        fill_missing=True,
    )

    assert np.allclose(dense[0], np.asarray([0.0, 1.0, 2.0, 2.0], dtype=np.float32))


def test_lead_metadata_rows_reports_confidence_visibility_and_fallback_flags() -> None:
    visibility = np.asarray([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    rows = lead_metadata_rows(
        lead_order=("I", "II"),
        confidence=[0.9, 0.2],
        visibility=visibility,
        fallback_used=[False, True],
    )

    np.testing.assert_allclose(compute_visibility_fraction(visibility), np.asarray([2.0 / 3.0, 0.0], dtype=np.float32))
    assert [row["lead"] for row in rows] == ["I", "II"]
    np.testing.assert_allclose(
        np.asarray([row["confidence"] for row in rows], dtype=np.float32),
        np.asarray([0.9, 0.2], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray([row["observed_fraction"] for row in rows], dtype=np.float32),
        np.asarray([2.0 / 3.0, 0.0], dtype=np.float32),
    )
    assert [row["fallback_used"] for row in rows] == [False, True]
