import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import firwin, filtfilt, resample
from scipy.interpolate import interp1d
import argparse
import logging
from pathlib import Path
from tqdm import tqdm

_LEAD_ORDER = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

def bandpass_filter(signal, fs, low=0.05, high=47.0, order=101):
    """FIR bandpass filter [low, high] Hz"""
    nyq = fs / 2.0
    low_norm = low / nyq
    high_norm = high / nyq
    b = firwin(order, [low_norm, high_norm], pass_zero=False, window='hamming')
    return filtfilt(b, 1.0, signal, padlen=min(100, len(signal)//2))


def clean_and_interpolate_per_lead(df_lead, target_fs=100, duration_sec=5.0):
    """
    1. Group by x → mean y if duplicates
    2. Sort by x
    3. Create regular time grid
    4. Interpolate missing values
    5. Resample to target_fs
    6. Crop/pad to exact length
    7. Normalize [-1, 1]
    """
    # 1. Mean y for duplicate x
    df_clean = df_lead.groupby('x', as_index=False)['y'].mean()

    # 2. Sort by x
    df_clean = df_clean.sort_values('x').reset_index(drop=True)

    x_orig = df_clean['x'].values
    y_orig = -df_clean['y'].values.astype(np.float32) # Flip Y value

    if len(x_orig) < 2:
        # too few points → return zero signal
        target_len = int(duration_sec * target_fs)
        return np.zeros(target_len, dtype=np.float32)

    # 3. Create regular grid from min_x to max_x
    x_min, x_max = x_orig.min(), x_orig.max()
    num_points_orig = len(x_orig)
    x_regular = np.linspace(x_min, x_max, num_points_orig * 2)  # denser grid for interpolation

    # 4. Interpolate
    interpolator = interp1d(
        x_orig, y_orig,
        kind='linear',
        fill_value="extrapolate",
        bounds_error=False
    )
    y_interp = interpolator(x_regular)

    # 5. Resample to exact target_fs
    duration_estimated = (x_max - x_min) / 1000.0  # assuming x in ms
    num_samples_target = int(duration_sec * target_fs)
    if duration_estimated <= 0:
        y_res = np.zeros(num_samples_target, dtype=np.float32)
    else:
        y_res = resample(y_interp, num_samples_target)

    # 6. Bandpass filter after resampling
    y_filt = bandpass_filter(y_res, fs=target_fs)

    # 7. Normalize to [-1, 1]
    y_min, y_max = y_filt.min(), y_filt.max()
    if y_max > y_min:
        y_norm = 2 * (y_filt - y_min) / (y_max - y_min) - 1
    else:
        y_norm = np.zeros_like(y_filt)

    return y_norm

def pad_to_5s(signal, target_length=500):  # 5s @ 100 Hz = 500 points
    # signal shape assumed: (leads, time)
    current_len = signal.shape[-1]
    
    if current_len < target_length:
        # Calculate how many times we need to repeat the signal
        # e.g., 500 // 250 = 2 repeats
        n_repeats = (target_length // current_len) + 1
        
        # Repeat the signal along the time dimension
        signal = signal.repeat(1, n_repeats)
        
        # Trim to exactly 500 in case the repeat went over (e.g., 2.5s -> 5s exact, but 3s -> 6s)
        signal = signal[:, :target_length]
        
    elif current_len > target_length:
        signal = signal[:, :target_length]  # Crop if longer
        
    return signal

def preprocess_and_save(
    metadata_csv: str = "data/ECG/data_config.csv",
    output_dir: str = "data/ECG/preprocessed",
    target_fs: int = 100,
    duration_sec: float = 2.5,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_csv(metadata_csv)

    logging.info(f"Processing {len(df_meta)} ECG files...")

    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Preprocessing"):
        orig_path = Path(row['file'])
        basename = orig_path.stem + ".pt"
        save_path = output_dir / basename

        if save_path.exists():
            continue

        try:
            df_ecg = pd.read_csv(orig_path)
            if not all(c in df_ecg.columns for c in ['lead', 'x', 'y']):
                logging.warning(f"Skipping {orig_path} — missing lead/x/y columns")
                continue

            signals_per_lead = []

            for lead in _LEAD_ORDER:
                df_lead = df_ecg[df_ecg['lead'] == lead][['x', 'y']]
                y_clean = clean_and_interpolate_per_lead(df_lead, target_fs, duration_sec)
                signals_per_lead.append(y_clean)

            # Stack → (num_leads, time)
            if not signals_per_lead:
                continue

            signal_array = np.stack(signals_per_lead, axis=0)   # shape: (n_leads, time)
            torch.save(pad_to_5s(torch.from_numpy(signal_array).float()), save_path)
            logging.debug(f"Saved: {save_path}  shape={signal_array.shape}")

        except Exception as e:
            logging.error(f"Failed processing {orig_path}: {str(e)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess ECG pixel data → fixed 12-lead signals")
    parser.add_argument("--metadata", default="data/ECG/data_config.csv", help="Path to data_config.csv")
    parser.add_argument("--output-dir", default="data/ECG/preprocessed")
    parser.add_argument("--fs-target", type=int, default=100, help="Target sampling rate")
    parser.add_argument("--duration", type=float, default=2.5, help="Target duration (seconds)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    preprocess_and_save(
        metadata_csv=args.metadata,
        output_dir=args.output_dir,
        target_fs=args.fs_target,
        duration_sec=args.duration,
    )