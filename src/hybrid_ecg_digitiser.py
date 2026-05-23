from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import wfdb

from src.pipeline.extract_ecg import LEAD_ORDER


DEFAULT_SIGNAL_FREQUENCY = 500
DEFAULT_SIGNAL_LENGTH_SEC = 10
DEFAULT_SIGNAL_SAMPLES = DEFAULT_SIGNAL_FREQUENCY * DEFAULT_SIGNAL_LENGTH_SEC
EXPECTED_LEADS = tuple(LEAD_ORDER)


def lead_order_from_mapping(mapping: dict[str, int] | None) -> tuple[str, ...]:
    if not mapping:
        return EXPECTED_LEADS
    return tuple(mapping.keys())


def resample_1d(signal: np.ndarray, target_length: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size == target_length:
        return signal.astype(np.float32, copy=True)
    if signal.size == 0:
        return np.zeros(target_length, dtype=np.float32)
    if signal.size == 1:
        return np.full(target_length, float(signal[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, signal.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_length, dtype=np.float32)
    return np.interp(x_new, x_old, signal).astype(np.float32)


def interpolate_missing(signal: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    valid_mask = np.asarray(valid_mask, dtype=bool).reshape(-1)
    if signal.shape != valid_mask.shape:
        raise ValueError("signal and valid_mask must share the same shape")
    if signal.size == 0:
        return signal.astype(np.float32, copy=True)
    if not np.any(valid_mask):
        return np.zeros_like(signal, dtype=np.float32)

    filled = signal.astype(np.float32, copy=True)
    finite_idx = np.flatnonzero(valid_mask)
    if finite_idx.size == 1:
        filled[:] = filled[finite_idx[0]]
        return filled

    missing_idx = np.flatnonzero(~valid_mask)
    filled[missing_idx] = np.interp(
        missing_idx.astype(np.float32),
        finite_idx.astype(np.float32),
        filled[finite_idx],
    ).astype(np.float32)
    return filled


def signals_to_dense_matrix(
    signal_values: dict[str, np.ndarray | None],
    *,
    lead_order: Sequence[str],
    target_samples: int = DEFAULT_SIGNAL_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    dense = np.zeros((len(lead_order), target_samples), dtype=np.float32)
    visibility = np.zeros((len(lead_order), target_samples), dtype=np.float32)

    for lead_idx, lead_name in enumerate(lead_order):
        raw = signal_values.get(str(lead_name))
        if raw is None:
            continue
        values = np.asarray(raw, dtype=np.float32).reshape(-1)
        if values.size == 0:
            continue
        if values.size > target_samples:
            values = values[:target_samples]
        valid = np.isfinite(values)
        dense[lead_idx, : values.size] = np.nan_to_num(values, nan=0.0).astype(np.float32)
        visibility[lead_idx, : values.size] = valid.astype(np.float32)
    return dense, visibility


def ensure_dense_waveforms(
    signals: np.ndarray,
    visibility: np.ndarray,
    *,
    fill_missing: bool,
) -> np.ndarray:
    signals = np.asarray(signals, dtype=np.float32)
    visibility = np.asarray(visibility, dtype=np.float32)
    if signals.shape != visibility.shape:
        raise ValueError("signals and visibility must share the same shape")
    if not fill_missing:
        return np.nan_to_num(signals, nan=0.0).astype(np.float32, copy=False)

    filled = np.zeros_like(signals, dtype=np.float32)
    for idx in range(signals.shape[0]):
        filled[idx] = interpolate_missing(signals[idx], visibility[idx] > 0.5)
    return filled


def load_wfdb_as_lead_matrix(
    record_path_without_suffix: str | Path,
    *,
    lead_order: Sequence[str] = EXPECTED_LEADS,
    target_samples: int = DEFAULT_SIGNAL_SAMPLES,
) -> np.ndarray:
    record = wfdb.rdrecord(str(record_path_without_suffix))
    source = np.asarray(record.p_signal, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError("Expected WFDB record to expose a 2D p_signal matrix")
    if len(record.sig_name) != source.shape[1]:
        raise ValueError("WFDB record lead names do not match signal width")

    mapping = {str(name): source[:, idx] for idx, name in enumerate(record.sig_name)}
    dense = np.zeros((len(lead_order), target_samples), dtype=np.float32)
    for lead_idx, lead_name in enumerate(lead_order):
        signal = mapping.get(str(lead_name))
        if signal is None:
            continue
        dense[lead_idx] = resample_1d(signal, target_samples)
    return dense


def compute_visibility_fraction(visibility: np.ndarray) -> np.ndarray:
    visibility = np.asarray(visibility, dtype=np.float32)
    if visibility.ndim != 2:
        raise ValueError("visibility must have shape (num_leads, num_samples)")
    return visibility.mean(axis=1).astype(np.float32)


def lead_metadata_rows(
    *,
    lead_order: Sequence[str],
    confidence: Iterable[float],
    visibility: np.ndarray,
    fallback_used: Iterable[bool] | None = None,
) -> list[dict[str, float | bool | str]]:
    observed = compute_visibility_fraction(visibility)
    confidence_values = list(float(value) for value in confidence)
    fallback_flags = list(bool(flag) for flag in (fallback_used or [False] * len(lead_order)))
    rows: list[dict[str, float | bool | str]] = []
    for idx, lead_name in enumerate(lead_order):
        observed_fraction = float(observed[idx])
        rows.append(
            {
                "lead": str(lead_name),
                "confidence": confidence_values[idx],
                "observed_fraction": observed_fraction,
                "repaired_fraction": float(max(0.0, 1.0 - observed_fraction)),
                "extrapolated_fraction": float(max(0.0, 1.0 - observed_fraction)),
                "fallback_used": fallback_flags[idx],
            }
        )
    return rows
