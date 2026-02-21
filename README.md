# ECG Age and Sex Predictor
This repository implements deep learning models to predict demographic features (age and sex) and cardiovascular risk from ECG data. It features implementations of HuBERT-ECG and Chronos-2 architectures.

## Getting Started
1. Requirements
Ensure you have the necessary dependencies installed:
```
pip install -r requirements.txt
```
2. Data Preparation
The preprocessing pipeline follows the methodology established in the HuBERT-ECG paper to ensure signal normalization and sampling consistency.

**Step A: Setup Metadata**
Create a data_config.csv file containing the metadata for your dataset. The expected format is:
| file | age | sex | name | cv_risk |
|--|--|--|--|--|
| path\to\1_xxxxxx.csv | 44 | F | 1_xxxxxx | 2.62 |
| path\to\2_yyyyyy.csv | 46 | M | 2_yyyyyy | 1.32 |

**Step B: Run Preprocessing**
Run the following command to process the raw signals into a format ready for model training:
```
python preprocess_ecg.py --metadata=path/to/data_config.csv
```

## Running Experiments
This project uses a modular execution system. You can switch between different prediction tasks (experiments) and neural network backbones (models) using command-line arguments.

```
python src/train.py experiment=[TASK] model=[MODEL_TYPE]
```

| Parameter | Options | Description |
|--|--|--|
| experiment | "age, sex, cv_risk" | Defines the target label and loss function. |
| model | "hubert_ecg, chronos_2" | Selects the model backbone architecture. |
