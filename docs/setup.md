# Setup

## Prerequisites

- Python 3.10
- `pip` or Conda
- Optional CUDA-capable GPU for the default `trainer=gpu` configs

The repo uses `rootutils` with `.project-root`, so entrypoints can be run from the repository root without installing the package first.

## Option 1: Pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The root `requirements.txt` now includes the dependency union needed by the main repo and the upstream ECG digitiser image generator. To install into the active environment:

```bash
bash scripts/install_project_requirements.sh
```

Optional toggles:

```bash
INSTALL_DIGITISER_REQUIREMENTS=1 bash scripts/install_project_requirements.sh
INSTALL_NNUNET_LOCAL=1 bash scripts/install_project_requirements.sh
INSTALL_SCISPACY_MODEL=1 bash scripts/install_project_requirements.sh
PYTHON_BIN=python ENABLE_CONDA=1 CONDA_ENV=ai-env bash scripts/install_project_requirements.sh
```

The default ECG-Digitiser prepare preset does not require the SciSpaCy handwriting model.
If you create a custom prepare preset that uses `--fully_random` or `--hw_text`, verify the same interpreter is ready before submitting the job:

```bash
PYTHON_BIN=python bash scripts/check_ecg_digitiser_prepare_env.sh
python -c "import spacy; spacy.load('en_core_sci_sm'); print('OK')"
```

For ECG digitiser training, install the bundled `nnUNet` checkout into the same environment and validate it before submitting the GPU job:

```bash
PYTHON_BIN=python INSTALL_ROOT_REQUIREMENTS=1 INSTALL_NNUNET_LOCAL=1 bash scripts/install_project_requirements.sh
PYTHON_BIN=python bash scripts/check_ecg_digitiser_train_env.sh
```

## Option 2: Conda

`environment.yaml` is the more opinionated environment definition and pins the project around Python 3.10, PyTorch 2.x, Lightning 2.x, and the ECG preprocessing dependencies.

```bash
conda env create -f environment.yaml
conda activate myenv
```

## Environment Variables

The project ships `.env.example`. Create a `.env` only if you need machine-local values or logger credentials. `src/train.py`, `src/eval.py`, and `src/cv.py` load `.env` automatically through `rootutils`.

Example:

```bash
cp .env.example .env
```

## Key Runtime Paths

- `data/`: datasets and preprocessed tensors
- `logs/`: Hydra and Lightning run outputs
- `outputs/`: pipeline artifacts such as extraction outputs

Hydra resolves these from `configs/paths/default.yaml`, with `PROJECT_ROOT` inferred from `.project-root`.

## Recommended First Verification

Validate that the configs instantiate cleanly:

```bash
pytest tests/test_configs.py -q
```

Run a fast CPU smoke test:

```bash
pytest tests/test_train.py -q -k fast_dev_run
```

If you only need the data pipeline, read `data-pipeline.md` next instead of running training immediately.
