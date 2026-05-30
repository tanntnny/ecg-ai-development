from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.signal as sp_signal
import torch
from scipy.interpolate import interp1d
from scipy.io import wavfile
from tqdm import tqdm

from .shared import LEAD_ORDER, LEAD_SET, ensure_required_columns, first_present, resolve_path, sanitize_name
from utils.logging import print_kv


def _bandpass_filter(signal: np.ndarray, fs: int, low_hz: float, high_hz: float, order: int) -> np.ndarray:
    nyq = fs / 2.0
    low = max(low_hz / nyq, 1e-6)
    high = min(high_hz / nyq, 0.999999)
    if low >= high:
        return signal.astype(np.float32)
    taps = sp_signal.firwin(order, [low, high], pass_zero=False, window="hamming")
    padlen = min(100, max(0, len(signal) // 2 - 1))
    if len(signal) <= max(len(taps), 3):
        return signal.astype(np.float32)
    return sp_signal.filtfilt(taps, 1.0, signal, padlen=padlen).astype(np.float32)


def _normalize_to_minus_one_to_one(signal: np.ndarray) -> np.ndarray:
    signal_min = float(signal.min())
    signal_max = float(signal.max())
    if signal_max <= signal_min:
        return np.zeros_like(signal, dtype=np.float32)
    normalized = 2.0 * (signal - signal_min) / (signal_max - signal_min) - 1.0
    return normalized.astype(np.float32)


def _repeat_or_crop(signal: np.ndarray, target_length: int) -> np.ndarray:
    current_length = int(signal.shape[0])
    if current_length <= 0:
        return np.zeros((target_length,), dtype=np.float32)
    if current_length < target_length:
        repeats = (target_length // current_length) + 1
        signal = np.tile(signal, repeats)
    return signal[:target_length].astype(np.float32)


def _to_float32_waveform(waveform: np.ndarray) -> np.ndarray:
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if np.issubdtype(waveform.dtype, np.integer):
        info = np.iinfo(waveform.dtype)
        scale = float(max(abs(info.min), info.max)) or 1.0
        waveform = waveform.astype(np.float32) / scale
    else:
        waveform = waveform.astype(np.float32)
    return waveform


def _resample(signal: np.ndarray, src_fs: int, dst_fs: int) -> np.ndarray:
    if src_fs == dst_fs:
        return signal.astype(np.float32)
    div = gcd(src_fs, dst_fs)
    up = dst_fs // div
    down = src_fs // div
    return sp_signal.resample_poly(signal, up=up, down=down).astype(np.float32)


def _clean_and_interpolate_per_lead(df_lead: pd.DataFrame, target_fs: int, duration_sec: float) -> np.ndarray:
    df_clean = df_lead.groupby("x", as_index=False)["y"].mean()
    df_clean = df_clean.sort_values("x").reset_index(drop=True)
    x_orig = df_clean["x"].to_numpy()
    y_orig = -df_clean["y"].to_numpy(dtype=np.float32)

    target_len = int(duration_sec * target_fs)
    if len(x_orig) < 2:
        return np.zeros(target_len, dtype=np.float32)

    x_min, x_max = x_orig.min(), x_orig.max()
    x_regular = np.linspace(x_min, x_max, len(x_orig) * 2)
    interpolator = interp1d(x_orig, y_orig, kind="linear", fill_value="extrapolate", bounds_error=False)
    y_interp = interpolator(x_regular)

    duration_estimated = (x_max - x_min) / 1000.0
    if duration_estimated <= 0:
        y_resampled = np.zeros(target_len, dtype=np.float32)
    else:
        y_resampled = sp_signal.resample(y_interp, target_len).astype(np.float32)

    y_filtered = _bandpass_filter(y_resampled, fs=target_fs, low_hz=0.05, high_hz=47.0, order=101)
    return _normalize_to_minus_one_to_one(y_filtered)


def _run_points_csv_mode(cfg: Any) -> None:
    metadata_csv = Path(str(cfg.metadata_csv)).expanduser().resolve()
    output_dir = Path(str(cfg.output_dir)).expanduser().resolve()
    data_config_path = Path(str(getattr(cfg, "data_config_path", metadata_csv))).expanduser().resolve()
    target_fs = int(getattr(cfg, "target_fs", 100))
    duration_sec = float(getattr(cfg, "duration_sec", 2.5))
    target_length = int(getattr(cfg, "target_length", 500))

    output_dir.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_csv(metadata_csv)
    ensure_required_columns(df_meta, {"file"}, str(metadata_csv))

    if data_config_path != metadata_csv:
        normalized_df = df_meta.copy()
        for column in ("age", "sex", "name", "cv_risk"):
            if column not in normalized_df.columns:
                normalized_df[column] = None
        normalized_df.to_csv(data_config_path, index=False)

    processed_count = 0
    skipped_count = 0
    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Preprocessing ECG points"):
        orig_path = Path(str(row["file"])).expanduser()
        if not orig_path.is_absolute():
            orig_path = (metadata_csv.parent / orig_path).resolve()
        save_path = output_dir / f"{orig_path.stem}.pt"

        try:
            df_ecg = pd.read_csv(orig_path)
            ensure_required_columns(df_ecg, {"lead", "x", "y"}, str(orig_path))
        except Exception:
            skipped_count += 1
            continue

        signals_per_lead = []
        for lead in LEAD_ORDER:
            df_lead = df_ecg.loc[df_ecg["lead"] == lead, ["x", "y"]]
            signals_per_lead.append(_clean_and_interpolate_per_lead(df_lead, target_fs, duration_sec))

        tensor = torch.from_numpy(np.stack(signals_per_lead, axis=0)).float()
        tensor = torch.from_numpy(np.stack([_repeat_or_crop(lead.numpy(), target_length) for lead in tensor], axis=0))
        torch.save(tensor.float(), save_path)
        processed_count += 1

    print_kv(
        "stage.summary",
        {
            "stage": "preprocess_ecg.points_csv",
            "samples_written": processed_count,
            "samples_skipped": skipped_count,
            "output_dir": output_dir,
        },
        style="green",
    )


def _run_wav_manifest_mode(cfg: Any) -> None:
    manifest_csv = Path(str(getattr(cfg, "manifest_csv", getattr(cfg, "data_source", "")))).expanduser().resolve()
    output_dir_value = getattr(cfg, "output_dir", getattr(cfg, "save_folder", ""))
    output_dir = Path(str(output_dir_value)).expanduser().resolve()
    if str(output_dir) == "":
        raise ValueError("preprocess_ecg output_dir is required for source_type=wav_manifest")
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"manifest_csv not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv)
    ensure_required_columns(df, {"id", "wav", "lead"}, str(manifest_csv))

    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir = output_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    target_fs = int(getattr(cfg, "target_fs", 100))
    target_length = int(getattr(cfg, "target_length", 500))
    bandpass_low_hz = float(getattr(cfg, "bandpass_low_hz", 0.05))
    bandpass_high_hz = float(getattr(cfg, "bandpass_high_hz", 47.0))
    bandpass_order = int(getattr(cfg, "bandpass_order", 101))
    cv_col = "cv_risk" if "cv_risk" in df.columns else "cv"

    output_rows: list[dict[str, Any]] = []
    skipped_missing_leads = 0
    skipped_missing_wav = 0

    for raw_id, sample_rows in tqdm(df.groupby("id", sort=True), desc="Preprocessing ECG wavs"):
        sample_id = str(raw_id).strip()
        if sample_id == "":
            continue

        unique_leads = set(sample_rows["lead"].astype(str))
        if len(sample_rows) != len(LEAD_ORDER) or unique_leads != LEAD_SET:
            skipped_missing_leads += 1
            continue

        stacked_leads: list[np.ndarray] = []
        missing_wav = False

        for lead in LEAD_ORDER:
            lead_row = sample_rows.loc[sample_rows["lead"] == lead].iloc[0]
            wav_src = resolve_path(manifest_csv.parent, lead_row["wav"])
            if not wav_src.is_file():
                missing_wav = True
                break

            src_fs, waveform = wavfile.read(str(wav_src))
            processed = _to_float32_waveform(waveform)
            processed = _resample(processed, src_fs=int(src_fs), dst_fs=target_fs)
            processed = _bandpass_filter(
                processed,
                fs=target_fs,
                low_hz=bandpass_low_hz,
                high_hz=bandpass_high_hz,
                order=bandpass_order,
            )
            processed = _normalize_to_minus_one_to_one(processed)
            processed = _repeat_or_crop(processed, target_length=target_length)
            stacked_leads.append(processed)

        if missing_wav:
            skipped_missing_wav += 1
            continue

        basename = sanitize_name(sample_id)
        record_path = records_dir / f"{basename}.csv"
        tensor_path = output_dir / f"{basename}.pt"

        sample_rows.to_csv(record_path, index=False)
        tensor = torch.from_numpy(np.stack(stacked_leads, axis=0)).float()
        torch.save(tensor, tensor_path)

        output_rows.append(
            {
                "file": str(record_path.relative_to(output_dir)),
                "age": first_present(sample_rows, "age"),
                "sex": first_present(sample_rows, "sex"),
                "name": sample_id,
                "cv_risk": first_present(sample_rows, cv_col),
            }
        )

    out_df = pd.DataFrame(output_rows, columns=["file", "age", "sex", "name", "cv_risk"])
    out_path = output_dir / "data_config.csv"
    out_df.to_csv(out_path, index=False)

    print_kv(
        "stage.summary",
        {
            "stage": "preprocess_ecg.wav_manifest",
            "input_rows": len(df),
            "samples_written": len(out_df),
            "skipped_missing_leads": skipped_missing_leads,
            "skipped_missing_wav": skipped_missing_wav,
            "metadata_csv": out_path,
            "records_dir": records_dir,
            "output_dir": output_dir,
        },
        style="green",
    )


def run(cfg: Any) -> None:
    pipeline_cfg = cfg.pipeline
    source_type = str(getattr(pipeline_cfg, "source_type", "points_csv")).strip().lower()

    if source_type == "points_csv":
        _run_points_csv_mode(pipeline_cfg)
        return
    if source_type == "wav_manifest":
        _run_wav_manifest_mode(pipeline_cfg)
        return
    raise ValueError(f"Unsupported preprocess_ecg source_type: {source_type}")
