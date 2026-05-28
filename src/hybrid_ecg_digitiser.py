from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import wfdb

from src.pipeline.extract_ecg import LEAD_ORDER


EXPECTED_LEADS = tuple(LEAD_ORDER)
DEFAULT_SIGNAL_SAMPLES = 5000


def lead_order_from_mapping(mapping: Mapping[str, int] | None) -> tuple[str, ...]:
    if not mapping:
        return EXPECTED_LEADS
    ordered = sorted(((int(value), str(key)) for key, value in mapping.items()), key=lambda item: item[0])
    return tuple(lead for _, lead in ordered)


def signals_to_dense_matrix(
    signal_values: Mapping[str, np.ndarray | None],
    *,
    lead_order: Iterable[str] = EXPECTED_LEADS,
    target_samples: int = DEFAULT_SIGNAL_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    leads = tuple(str(lead) for lead in lead_order)
    waveform = np.full((len(leads), int(target_samples)), np.nan, dtype=np.float32)
    visibility = np.zeros((len(leads), int(target_samples)), dtype=np.float32)

    for index, lead in enumerate(leads):
        raw = signal_values.get(lead)
        if raw is None:
            continue
        values = np.asarray(raw, dtype=np.float32).reshape(-1)
        if values.size == 0:
            continue
        count = min(int(target_samples), int(values.shape[0]))
        waveform[index, :count] = values[:count]
        visibility[index, :count] = np.isfinite(values[:count]).astype(np.float32)

    return waveform, visibility


def ensure_dense_waveforms(
    waveform: np.ndarray,
    visibility: np.ndarray,
    *,
    fill_missing: bool = True,
) -> np.ndarray:
    dense = np.asarray(waveform, dtype=np.float32).copy()
    vis = np.asarray(visibility, dtype=np.float32)
    if dense.shape != vis.shape:
        raise ValueError(f"waveform and visibility shapes must match, got {dense.shape} vs {vis.shape}")

    finite_mask = np.isfinite(dense) & (vis > 0)
    dense[~finite_mask] = np.nan
    if not fill_missing:
        return dense

    for lead_index in range(dense.shape[0]):
        series = dense[lead_index]
        valid = np.isfinite(series)
        if not bool(np.any(valid)):
            dense[lead_index] = np.zeros((dense.shape[1],), dtype=np.float32)
            continue
        if bool(np.all(valid)):
            continue
        x_valid = np.flatnonzero(valid)
        y_valid = series[valid].astype(np.float32, copy=False)
        x_full = np.arange(series.shape[0], dtype=np.float32)
        dense[lead_index] = np.interp(x_full, x_valid.astype(np.float32), y_valid).astype(np.float32)

    return dense


def compute_visibility_fraction(visibility: np.ndarray) -> np.ndarray:
    vis = np.asarray(visibility, dtype=np.float32)
    if vis.ndim < 2:
        raise ValueError(f"visibility must have at least 2 dimensions, got shape {vis.shape}")
    return vis.mean(axis=-1)


def lead_metadata_rows(
    *,
    lead_order: Iterable[str],
    confidence: Iterable[float],
    visibility: np.ndarray,
    fallback_used: Iterable[bool],
) -> list[dict[str, object]]:
    leads = tuple(str(lead) for lead in lead_order)
    conf = np.asarray(list(confidence), dtype=np.float32).reshape(-1)
    vis = compute_visibility_fraction(np.asarray(visibility, dtype=np.float32)).reshape(-1)
    fallback = np.asarray(list(fallback_used), dtype=bool).reshape(-1)
    if conf.shape[0] != len(leads) or vis.shape[0] != len(leads) or fallback.shape[0] != len(leads):
        raise ValueError("lead metadata inputs must align on lead dimension")
    rows: list[dict[str, object]] = []
    for index, lead in enumerate(leads):
        rows.append(
            {
                "lead": lead,
                "confidence": float(conf[index]),
                "observed_fraction": float(vis[index]),
                "fallback_used": bool(fallback[index]),
            }
        )
    return rows


def load_wfdb_as_lead_matrix(
    record_path: Path | str,
    *,
    lead_order: Iterable[str] = EXPECTED_LEADS,
    target_samples: int = DEFAULT_SIGNAL_SAMPLES,
) -> np.ndarray:
    record = wfdb.rdrecord(str(record_path))
    signal = np.asarray(record.p_signal, dtype=np.float32)
    if signal.ndim != 2:
        raise ValueError(f"Expected 2D WFDB signal matrix, got shape {signal.shape}")
    dense = np.zeros((len(tuple(lead_order)), int(target_samples)), dtype=np.float32)
    lead_names = [str(name) for name in record.sig_name]
    for row_index, lead in enumerate(tuple(lead_order)):
        if lead not in lead_names:
            continue
        source_index = lead_names.index(lead)
        values = signal[:, source_index].reshape(-1)
        count = min(int(target_samples), int(values.shape[0]))
        dense[row_index, :count] = values[:count]
    return dense
