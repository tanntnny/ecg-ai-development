# Repository Docs

This project combines two related workflows:

- A Hydra + PyTorch Lightning training stack for ECG prediction tasks.
- A preset-driven ECG extraction and preprocessing pipeline for turning raw assets into training tensors.

## Docs Map

- `setup.md`: environment setup, installation paths, and verification steps.
- `data-pipeline.md`: both supported ECG data preparation paths and the preset structure in `conf/presets/`.
- `digitiser-workflow.md`: PTB-XL validation, synthetic ECG generation, nnUNet packaging, training, and digitizer inference.
- `training-and-evaluation.md`: Hydra-driven training, evaluation, and cross-validation commands.
- `testing.md`: test suites, what they cover, and how to run them.

## Quick Orientation

- `src/train.py` is the main training entrypoint.
- `src/eval.py` evaluates saved checkpoints and dispatches all eval entrypoints.
- `python src/download_ecg_digitiser_data.py --preset conf/presets/ecg-digitiser-download.toml` downloads the PTB-XL/PTB-XL+ assets needed by the digitizer workflow.
- `python src/eval.py ecg_digitiser --preset conf/presets/ecg-digitiser-nnunet.toml` runs external ECG-Digitiser inference.
- `python src/train_digitiser.py --preset conf/presets/ecg-digitiser-train.toml` runs nnUNet digitizer training.
- `src/cv.py` runs ECG cross-validation and writes summary artifacts.
- `src/pipeline.py` dispatches preset-based pipeline stages.
- `configs/` contains Hydra defaults for data, models, loggers, callbacks, trainers, and experiments.
- `conf/presets/ecg-extracted-alpha-v1.toml` is the current image-extraction preset.

## Supported Tasks

- `age`
- `sex`
- `cv_risk`

## Supported Model Backbones

- `hubert_ecg`
- `chronos_2`

## Dataset Modes

- Legacy point-CSV preprocessing into `data/ecg-old/preprocessed`
- Migrated image extraction pipeline into dataset-scoped folders such as `data/ecg-alpha-v1/...`
- PTB-XL plus synthetic page generation into nnUNet-ready folders such as `outputs/ecg-digitiser-prepare/Dataset500_Signals`

Read `setup.md` first if you need to run the repo from scratch. Read `data-pipeline.md` first if your main task is preparing ECG inputs.
