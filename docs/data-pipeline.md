# Data Pipeline

This repository supports two ECG preparation paths:

- Legacy point-CSV preprocessing
- Migrated image-extraction pipeline driven by TOML presets

## 1. Legacy Point-CSV Path

This path expects a metadata CSV with at least a `file` column, and typically the training columns below:

| file | age | sex | name | cv_risk |
| --- | --- | --- | --- | --- |
| `path/to/sample.csv` | 44 | `F` | `sample_1` | 2.62 |

Each sample CSV must contain:

- `lead`
- `x`
- `y`

The preprocessing script interpolates each lead, bandpass-filters it, normalizes it to `[-1, 1]`, and writes a `12 x target_length` tensor per sample.

Run:

```bash
python src/data/preprocess_ecg.py --metadata=path/to/data_config.csv
```

Default legacy output layout:

- `data/ecg-old/preprocessed/data_config.csv`
- `data/ecg-old/preprocessed/*.pt`

## 2. Preset-Driven Extraction Path

The current preset is:

```text
conf/presets/ecg-extracted-alpha-v1.toml
```

It defines three stages:

1. `extract_ecg`
2. `build_ecg_data_csv`
3. `preprocess_ecg`

Run them in order:

```bash
python src/pipeline.py extract_ecg --preset conf/presets/ecg-extracted-alpha-v1.toml
python src/pipeline.py build_ecg_data_csv --preset conf/presets/ecg-extracted-alpha-v1.toml
python src/pipeline.py preprocess_ecg --preset conf/presets/ecg-extracted-alpha-v1.toml
```

## Preset Structure

The preset merges a shared section with a stage-specific section.

- `[shared]`: common output and signal-processing defaults such as `target_fs`, `target_length`, and bandpass parameters
- `[extract_ecg]`: image extraction inputs and algorithm settings
- `[build_ecg_data_csv]`: WAV-to-metadata manifest construction
- `[preprocess_ecg]`: final tensor generation

## Expected Input Layout For The Current Preset

- Raw images: `data/ecg-alpha-v1/raw/images`
- Reference point CSVs: `data/ecg-alpha-v1/raw/csv`
- Excel metadata: `data/ecg-alpha-v1/raw/raw_sheet.xlsx`

## Stage Outputs

### `extract_ecg`

Consumes ECG images and reference points, then writes extraction artifacts under:

- `outputs/extract_ecg_v1`

The downstream `build_ecg_data_csv` stage expects extracted lead WAV files under:

- `outputs/extract_ecg_v1/wavs`

### `build_ecg_data_csv`

Scans extracted WAV files, joins them with Excel metadata, and writes:

- `data/ecg-alpha-v1/cleaned/data.csv`

Important matching rules:

- WAV filenames must match `*_lead_<lead>.wav`
- A valid sample must resolve to exactly 12 standard leads
- The Excel sheet must include `sex`, `age`, and `Thai CV risk`
- The default Excel ID column in the preset is `row.id`

### `preprocess_ecg`

With `source_type = "wav_manifest"`, the stage:

- reads `data/ecg-alpha-v1/cleaned/data.csv`
- loads and resamples each lead WAV
- applies the configured bandpass filter
- normalizes and crops or repeats to `target_length`
- writes training tensors and a normalized `data_config.csv`

Current outputs:

- `data/ecg-alpha-v1/preprocessed/data_config.csv`
- `data/ecg-alpha-v1/preprocessed/*.pt`
- `data/ecg-alpha-v1/preprocessed/records/*.csv`

## Notes On Source Types

`src/pipeline/preprocess_ecg.py` supports:

- `points_csv`
- `wav_manifest`

Use `points_csv` for the legacy per-sample CSV path. Use `wav_manifest` for the migrated preset-based workflow.
