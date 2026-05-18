from __future__ import annotations

import argparse
from types import SimpleNamespace

from src.pipeline.preprocess_ecg import run as run_preprocess_pipeline


def preprocess_and_save(
    metadata_csv: str = "data/ecg-old/preprocessed/data_config.csv",
    output_dir: str = "data/ecg-old/preprocessed",
    target_fs: int = 100,
    duration_sec: float = 2.5,
) -> None:
    """Compatibility wrapper around the new preset-driven preprocess pipeline."""
    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(
            source_type="points_csv",
            metadata_csv=metadata_csv,
            output_dir=output_dir,
            data_config_path=metadata_csv,
            target_fs=target_fs,
            duration_sec=duration_sec,
            target_length=int(round(target_fs * 5.0)),
        )
    )
    run_preprocess_pipeline(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ECG point CSV data into tensors.")
    parser.add_argument("--metadata", default="data/ecg-old/preprocessed/data_config.csv", help="Path to data_config.csv")
    parser.add_argument("--output-dir", default="data/ecg-old/preprocessed")
    parser.add_argument("--fs-target", type=int, default=100, help="Target sampling rate")
    parser.add_argument("--duration", type=float, default=2.5, help="Target duration (seconds)")
    args = parser.parse_args()

    preprocess_and_save(
        metadata_csv=args.metadata,
        output_dir=args.output_dir,
        target_fs=args.fs_target,
        duration_sec=args.duration,
    )


if __name__ == "__main__":
    main()
