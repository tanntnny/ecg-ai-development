# ECG Age and Sex Predictor
This repository implements deep learning models to predict demographic features (age and sex) and cardiovascular risk from ECG data. It features implementations of HuBERT-ECG and Chronos-2 architectures.

## Getting Started
1. Requirements
Ensure you have the necessary dependencies installed:
```
pip install -r requirements.txt
```
2. Data Preparation
The repo now supports both the original point-CSV preprocessing path and a migrated extraction pipeline for image-based ECG preparation.

**Path A: Existing point-CSV preprocessing**
Create a `data_config.csv` file containing the metadata for your dataset. The expected format is:
| file | age | sex | name | cv_risk |
|--|--|--|--|--|
| path\to\1_xxxxxx.csv | 44 | F | 1_xxxxxx | 2.62 |
| path\to\2_yyyyyy.csv | 46 | M | 2_yyyyyy | 1.32 |

Run the following command to process the raw signals into a format ready for model training:
```
python src/data/preprocess_ecg.py --metadata=path/to/data/ecg-old/preprocessed/data_config.csv
```

**Path B: Migrated extraction pipeline**
Run individual extraction stages from a TOML preset:
```bash
python src/pipeline.py extract_ecg --preset conf/presets/ecg-extracted-alpha-v1.toml
python src/pipeline.py build_ecg_data_csv --preset conf/presets/ecg-extracted-alpha-v1.toml
python src/pipeline.py preprocess_ecg --preset conf/presets/ecg-extracted-alpha-v1.toml
```
The standardized dataset layout is dataset-scoped, for example `data/ecg-alpha-v1/raw`, `data/ecg-alpha-v1/cleaned`, `data/ecg-alpha-v1/preprocessed`, and the legacy local tensors under `data/ecg-old/preprocessed`.

## Running Experiments
This project uses a modular execution system. You can switch between different prediction tasks (experiments) and neural network backbones (models) using command-line arguments.

```
python src/train.py experiment=[TASK] model=[MODEL_TYPE]
```

| Parameter | Options | Description |
|--|--|--|
| experiment | "age, sex, cv_risk" | Defines the target label and loss function. |
| model | "hubert_ecg, chronos_2" | Selects the model backbone architecture. |
