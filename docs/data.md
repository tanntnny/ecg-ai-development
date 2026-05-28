# Data Modules

The runtime resolves `data.name` to `src/data/<name>.py`. These modules own download and prepare orchestration plus the Lightning datamodule returned to training, evaluation, and inference.

## `ecg_digitiser`

Source: `src/data/ecg_digitiser.py`

Purpose:
- Orchestrates ECG-Digitiser image workflows.
- Builds one of three datamodule modes depending on `data.params`.

Datamodule modes:
- Segmentation dataset mode:
  uses `dataset_root` or `dataset_output_dir` plus `splits_final.json` and returns `EcgDigitiserDataModule`.
- Supervised risk mode:
  activates when `supervised_manifest_csv` is present and returns `EcgDigitiserSupervisedDataModule`.
- Hybrid manifest mode:
  activates when `manifest_csv` is present and returns `HybridEcgDigitiserDataModule`.

Supported workflow names:
- `download_ecg_digitiser_data`
- `download_ecg_digitiser_data_kaggle`
- `prepare_ecg_digitiser_data`
- `prepare_ecg_digitiser_finetune_v2`
- `prepare_hybrid_ecg_digitiser_data`

Typical presets:
- segmentation training and inference
- multitask risk training and inference
- hybrid waveform refiner preparation and inference

## `extracted_ecg_v2`

Source: `src/data/extracted_ecg_v2.py`

Purpose:
- Handles local extracted ECG waveform datasets built from image and point annotations.
- Owns the extracted-v2 preprocessing chain and waveform datamodule.

Datamodule:
- `EcgWaveformDataModule`
- serves lead-time tensors for downstream sequence models such as HuBERT-ECG and Chronos-2

Supported workflow names:
- `extract_ecg`
- `build_ecg_data_csv`
- `preprocess_ecg`
- composite `extract_ecg_dataset`, which runs the three stages above in sequence

Typical presets:
- `ecg-extracted-alpha-v1.yaml`

## `ecg_old`

Source: `src/data/ecg_old.py`

Purpose:
- Legacy ECG waveform data entrypoint kept for older local signal layouts.
- Reuses the extracted-v2 waveform datamodule and preprocessing implementation.

Constraints:
- only supports `prepare.name: preprocess_ecg`
- expects local assets under `data/ecg-old/`

## Common Conventions

- `download_data(cfg)` owns external acquisition when supported.
- `prepare_data(cfg)` owns artifact generation.
- `build_datamodule(cfg)` is the training-time interface used by the Lightning engine.
- `artifacts_ready(cfg)` is used by `train` to fail fast when preparation outputs are missing.
