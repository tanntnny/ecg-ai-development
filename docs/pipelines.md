# Pipelines and Workflows

This repository has two related concepts:

- Main CLI lifecycle stages:
  `download`, `prepare`, `train`, `eval`, `inference` through `src/main.py`
- Lower-level workflow modules:
  Python modules under `src/pipeline/` that are invoked by the data layer during `download` and `prepare`

## Direct Pipeline Registry

Source: `src/pipeline/__init__.py`

Legacy direct pipeline names still registered there:

| Name | Module | Purpose |
| --- | --- | --- |
| `download_ecg_digitiser_data` | `src/pipeline/download_ecg_digitiser_data.py` | Download or stage ECG-Digitiser source data assets into the repo layout. |
| `prepare_ecg_digitiser_data` | `src/pipeline/prepare_ecg_digitiser_data.py` | Build the synthetic ECG-Digitiser nnUNet-style segmentation dataset. |
| `prepare_ecg_digitiser_finetune_v2` | `src/pipeline/prepare_ecg_digitiser_finetune_v2.py` | Build extracted-v2 fine-tuning and supervised risk artifacts from image and point assets. |
| `extract_ecg` | `src/pipeline/extract_ecg.py` | Extract lead waveforms from ECG images and annotation points. |
| (helpers) | `src/pipeline/viterbi_trace.py` | Hint-guided Viterbi path search used by `extract_ecg` and `segmentation_trace`. |
| (helpers) | `src/pipeline/lead_geometry.py` | Rotate/crop/align pages and map lead points. |
| (helpers) | `src/pipeline/qrs_detection.py` | QRS anchors from annotated points. |
| `build_ecg_data_csv` | `src/pipeline/build_ecg_data_csv.py` | Build or normalize waveform metadata manifests. |
| `preprocess_ecg` | `src/pipeline/preprocess_ecg.py` | Convert extracted data into normalized waveform tensors. |

The docs and CLI contract prefer going through `src/main.py` rather than invoking these modules directly.

## Workflow Modules Used by `data.ecg_digitiser`

Configured in `src/data/ecg_digitiser.py`.

| Workflow name | Module | Purpose |
| --- | --- | --- |
| `download_ecg_digitiser_data` | `src/pipeline/download_ecg_digitiser_data.py` | Main ECG-Digitiser asset download path. |
| `download_ecg_digitiser_data_kaggle` | `src/pipeline/download_ecg_digitiser_data_kaggle.py` | Kaggle-based alternative download path. |
| `prepare_ecg_digitiser_data` | `src/pipeline/prepare_ecg_digitiser_data.py` | Synthetic segmentation dataset preparation. |
| `prepare_ecg_digitiser_finetune_v2` | `src/pipeline/prepare_ecg_digitiser_finetune_v2.py` | Extracted-v2 segmentation and supervised risk preparation. |
| `prepare_hybrid_ecg_digitiser_data` | `src/pipeline/prepare_hybrid_ecg_digitiser_data.py` | Hybrid waveform refiner artifact preparation. |

## Workflow Modules Used by `data.extracted_ecg_v2`

Configured in `src/data/extracted_ecg_v2.py`.

| Workflow name | Module | Purpose |
| --- | --- | --- |
| `extract_ecg` | `src/pipeline/extract_ecg.py` | Image-to-waveform extraction. |
| `build_ecg_data_csv` | `src/pipeline/build_ecg_data_csv.py` | Metadata table construction. |
| `preprocess_ecg` | `src/pipeline/preprocess_ecg.py` | Waveform tensor preprocessing. |
| `extract_ecg_dataset` | composite inside `src/data/extracted_ecg_v2.py` | Runs `extract_ecg`, `build_ecg_data_csv`, and `preprocess_ecg` in sequence. |

## Supporting Modules

These are not user-facing stage names, but they are part of the preparation layer:

| Module | Purpose |
| --- | --- |
| `src/pipeline/extract_ecg_v2_transform.py` | Shared transforms for extracted-v2 images and translated point coordinates. |
| `src/pipeline/ecg_digitiser_dataset.py` | Dataset-shape helpers and nnUNet validation utilities. |
| `src/pipeline/ecg_digitiser_support.py` | Shared progress tracking, path normalization, and JSON helpers. |
| `src/pipeline/shared.py` | Shared ECG metadata helpers and lead constants. |
| `src/pipeline/config.py` | Older TOML-style pipeline config support and namespace conversion helpers. |

## Recommended Usage

- Use YAML presets in `conf/presets/`.
- Run lifecycle stages through `uv run python src/main.py ...`.
- Treat `src/pipeline/` as implementation detail unless you are developing or debugging the preparation stack.
