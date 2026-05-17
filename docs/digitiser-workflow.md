# ECG Digitiser Workflow

This repository can now orchestrate the `external/ECG-Digitiser` training path with repo-native preset entrypoints.

## Commands

Download and stage PTB-XL plus PTB-XL+ assets:

```bash
python src/download_ecg_digitiser_data.py --preset conf/presets/ecg-digitiser-download.toml
```

The same step is also available through the preset pipeline dispatcher:

```bash
python src/pipeline.py download_ecg_digitiser_data --preset conf/presets/ecg-digitiser-download.toml
```

Prepare PTB-XL records, generate synthetic ECG pages, densify plotted pixels, and package the nnUNet dataset:

```bash
python src/pipeline.py prepare_ecg_digitiser_data --preset conf/presets/ecg-digitiser-prepare.toml
```

Train the segmentation model with nnUNet:

```bash
python src/train_digitiser.py --preset conf/presets/ecg-digitiser-train.toml
```

Run digitization inference with the trained model:

```bash
python src/eval.py ecg_digitiser --preset conf/presets/ecg-digitiser-nnunet.toml
```

## Environment Assumptions

- The download stage fetches PTB-XL metadata and `records500` from PhysioNet via `wfdb`, and fetches the required PTB-XL+ label CSVs via direct HTTPS URLs.
- The synthetic image generator may run in a different Python environment from this repo. Set `generator_python` in the prepare preset accordingly.
- nnUNet CLIs must already be installed and on `PATH` for `train_digitiser.py`.

## Main Artifacts

- `outputs/ecg-digitiser-data/source_manifest.json`: downloaded and validated PTB-XL/PTB-XL+ source layout
- `outputs/ecg-digitiser-prepare/run_summary.json`: preparation summary
- `outputs/ecg-digitiser-train/run_summary.json`: nnUNet training summary
- `outputs/ecg-digitiser-nnunet/run_summary.json`: inference summary
