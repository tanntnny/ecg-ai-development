# ECG Digitiser Workflow

This repository can now orchestrate the `external/ECG-Digitiser` training path with repo-native preset entrypoints.

## Fresh Checkout Setup

Before running the digitiser prepare/train flow on a new clone, initialize the tracked upstream checkout:

```bash
git submodule update --init --recursive
```

Confirm the generator path exists before you submit the Slurm prepare job:

```bash
test -d external/ECG-Digitiser/ecg-image-generator
```

## Commands

Download and stage PTB-XL plus PTB-XL+ assets locally:

```bash
bash scripts/download_ecg_digitiser_data.sh
```

If PhysioNet or `wfdb` is flaky on the cluster, use the Kaggle-backed PTB-XL mirror instead:

```bash
bash scripts/download_ecg_digitiser_data_kaggle.sh
```

Before running the digitiser prepare stage on a fresh environment, install the unified root dependency set:

```bash
bash scripts/install_project_requirements.sh
```

Before running digitiser training on a fresh environment, install the bundled `nnUNet` package into the same interpreter used by the Slurm job:

```bash
PYTHON_BIN=python INSTALL_ROOT_REQUIREMENTS=1 INSTALL_NNUNET_LOCAL=1 bash scripts/install_project_requirements.sh
```

The default prepare preset is the fast bulk-generation path and does not require the SciSpaCy handwriting model.
Only install `en_core_sci_sm` if you create a custom preset that enables `--fully_random` or `--hw_text`:

```bash
PYTHON_BIN=python INSTALL_ROOT_REQUIREMENTS=1 INSTALL_DIGITISER_REQUIREMENTS=1 INSTALL_SCISPACY_MODEL=1 bash scripts/install_project_requirements.sh
python -c "import spacy; spacy.load('en_core_sci_sm'); print('OK')"
```

## Prepare Preflight

Validate the active prepare preset before you submit the Slurm job:

```bash
python src/check_ecg_digitiser_prepare_env.py --preset conf/presets/ecg-digitiser-prepare.toml
```

If you want the helper to activate the same shell/module flow as the batch scripts, use:

```bash
PYTHON_BIN=python bash scripts/check_ecg_digitiser_prepare_env.sh
```

This helper is non-mutating. It checks:

- the tracked `external/ECG-Digitiser/ecg-image-generator` checkout exists
- the configured `generator_python` can satisfy the SciSpaCy requirement when a custom preset enables `--fully_random` or `--hw_text`

If it fails, fix the environment first rather than resubmitting the prepare job.

The wrapper defaults to `conf/presets/ecg-digitiser-download.toml` and writes:

```text
outputs/ecg-digitiser-data/source_manifest.json
```

You can still call the Python entrypoint directly:

```bash
python src/download_ecg_digitiser_data.py --preset conf/presets/ecg-digitiser-download.toml
python src/download_ecg_digitiser_data_kaggle.py --preset conf/presets/ecg-digitiser-download.toml
```

The same step is also available through the preset pipeline dispatcher:

```bash
python src/pipeline.py download_ecg_digitiser_data --preset conf/presets/ecg-digitiser-download.toml
```

Prepare PTB-XL records, generate synthetic ECG pages, densify plotted pixels, and package the nnUNet dataset:

```bash
sbatch scripts/batch/prepare_ecg_digitiser_data.sh
```

These `sbatch` entrypoints must keep `#!/usr/bin/env bash` as the first line or Slurm will reject them before submission.
The prepare batch wrapper runs the same preflight helper automatically and exits before the expensive generator stage if the upstream checkout is missing or if a handwriting-enabled custom preset lacks the SciSpaCy model.

Train the segmentation model with nnUNet:

```bash
PYTHON_BIN=python bash scripts/check_ecg_digitiser_train_env.sh
sbatch scripts/batch/train_ecg_digitiser.sh
```

The train batch wrapper now runs the same preflight helper automatically and exits before `src/train_digitiser.py` if the dataset metadata is missing or if the `nnUNetv2_*` CLIs are unavailable in the active environment.

Prepare and fine-tune the digitiser on `data/extracted-ecg-v2/raw` with the notebook-equivalent transform path:

```bash
PYTHON_BIN=python bash scripts/check_ecg_digitiser_finetune_v2_env.sh
sbatch scripts/batch/finetune_ecg_digitiser_v2.sh
```

That workflow recomputes the transformed grayscale training image from each raw image plus raw points CSV, writes a dedicated nnUNet dataset under `outputs/ecg-digitiser-finetune-v2/Dataset501_ExtractedECGV2`, generates a deterministic `80/10/10` split with seed `42`, and fine-tunes from the default tiny checkpoint in `outputs/ecg-digitiser-train-tiny/.../checkpoint_best.pth`.

Submit the full Lanta prepare → train chain with an `afterok` dependency:

```bash
bash scripts/batch/submit_ecg_digitiser_pipeline.sh
```

Set `RUN_DOWNLOAD=1` if you also want that wrapper to run the local download step before the `sbatch` submissions:

```bash
RUN_DOWNLOAD=1 bash scripts/batch/submit_ecg_digitiser_pipeline.sh
```

Run digitization inference with the trained model:

```bash
python src/eval.py ecg_digitiser --preset conf/presets/ecg-digitiser-nnunet.toml
```

Inspect recent Slurm and local logs with the same helper surface used in the sibling `development` repo:

```bash
python tools/logs.py latest
python tools/logs.py tail --lines 100
python tools/logs.py monitor --lines 50 --interval 10
python tools/dev.py logs latest
```

`monitor` watches the latest modified `*.out` and latest modified `*.err` files under `logs/`, following both concurrently and auto-switching when newer log files appear.

## Environment Assumptions

- The download stage fetches PTB-XL metadata and `records500` from PhysioNet via `wfdb`, and fetches the required PTB-XL+ label CSVs via direct HTTPS URLs.
- The Kaggle-backed downloader stages PTB-XL from `khyeh0719/ptb-xl-dataset` and still fetches PTB-XL+ label CSVs from PhysioNet.
- The Kaggle-backed downloader requires either `KAGGLE_CONFIG_DIR` or `KAGGLE_USERNAME` plus `KAGGLE_KEY`.
- The synthetic image generator may run in a different Python environment from this repo. Set `generator_python` in the prepare preset accordingly.
- The default prepare preset is the fast training-scale path and does not use handwriting augmentation. Custom presets that enable `--fully_random` or `--hw_text` require the SciSpaCy model `en_core_sci_sm`.
- The default prepare preset now uses `--num_images_per_ecg 1` to keep dataset generation and downstream JSON processing lighter by default.
- `external/ECG-Digitiser` is a tracked git submodule. Fresh checkouts must run `git submodule update --init --recursive` before the prepare/train workflows.
- nnUNet CLIs must come from the vendored `external/ECG-Digitiser/nnUNet` checkout installed into the active environment, for example with `INSTALL_NNUNET_LOCAL=1 bash scripts/install_project_requirements.sh`.
- The batch scripts target a modules + conda Lanta workflow. Override `MODULE_MAMBA`, `MODULE_CUDA`, `MODULE_GCC`, `CONDA_ENV`, `PYTHON_BIN`, and the stage-specific preset variable through the environment if needed. The finetune wrapper prefers `FINETUNE_PRESET_PATH` but still accepts legacy `PRESET_PATH` for compatibility.
- The prepare batch wrapper also exposes `ECG_DIGITISER_DENSIFY_WORKERS` and defaults it to `8` so the `densify_plotted_pixels` stage can run in parallel without saturating shared storage.
- The prepare batch wrapper also exposes `ECG_DIGITISER_NNUNET_WORKERS` and defaults it to `8` so `create_nnunet_dataset` can parallelize transfer, image conversion, and mask generation.
- The prepare batch wrapper defaults `ECG_DIGITISER_RESUME=1`, which reuses previously completed prepare stages when `progress.json` and the expected stage outputs still match.
- `conf/presets/ecg-digitiser-train.toml` now defaults to `device = "cuda"` for the GPU batch job.
- `conf/presets/ecg-digitiser-finetune-v2.toml` initializes nnUNet from the completed tiny checkpoint and installs the generated `splits_final.json` into `nnUNet_preprocessed/<dataset_name>/` before training starts.
- Pretrained upstream `ECG-Digitiser` weights are not part of this flow. Git LFS retrieval is intentionally unsupported here; the supported path is to train new nnU-Net weights from the generated dataset.

## Main Artifacts

- `outputs/ecg-digitiser-data/source_manifest.json`: downloaded and validated PTB-XL/PTB-XL+ source layout
- `outputs/ecg-digitiser-data/progress.json`: incremental download progress and current stage
- `outputs/ecg-digitiser-prepare/progress.json`: incremental prepare progress and current stage
- `outputs/ecg-digitiser-prepare/run_summary.json`: preparation summary
- `outputs/ecg-digitiser-train/progress.json`: incremental nnUNet training progress and current stage
- `outputs/ecg-digitiser-train/run_summary.json`: nnUNet training summary
- `outputs/ecg-digitiser-finetune-v2/progress.json`: extracted-v2 fine-tune dataset preparation progress
- `outputs/ecg-digitiser-finetune-v2/run_summary.json`: extracted-v2 fine-tune dataset preparation summary
- `outputs/ecg-digitiser-finetune-v2/case_manifest.csv`: per-case validity, split, and skip reason manifest
- `outputs/ecg-digitiser-finetune-v2/splits_final.json`: deterministic nnUNet train/val split used for fine-tuning
- `outputs/ecg-digitiser-finetune-v2-train/progress.json`: extracted-v2 fine-tune nnUNet training progress
- `outputs/ecg-digitiser-finetune-v2-train/run_summary.json`: extracted-v2 fine-tune nnUNet training summary
- `outputs/ecg-digitiser-nnunet/progress.json`: incremental inference progress and current stage
- `outputs/ecg-digitiser-nnunet/run_summary.json`: inference summary
