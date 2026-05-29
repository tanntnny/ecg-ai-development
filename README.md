# ECG AI Research

This repo follows the `external/ai-research-template` contract: one YAML preset is one full experiment contract, and all supported lifecycle work runs through `src/main.py`.

## Setup

```bash
git submodule update --init --recursive
uv sync
```

Optional extras:

```bash
uv sync --extra notebooks
uv sync --extra deepspeed
```

## CLI

```bash
uv run python src/main.py download --preset conf/presets/ecg-digitiser-download.yaml
uv run python src/main.py prepare --preset conf/presets/ecg-digitiser-prepare-smoke.yaml
uv run python src/main.py prepare --preset conf/presets/ecg-digitiser-infer-batch.yaml
uv run python src/main.py train --preset conf/presets/ecg-digitiser-train-smoke.yaml
uv run python src/main.py eval --preset conf/presets/ecg-digitiser-nnunet.yaml
uv run python src/main.py inference --preset conf/presets/ecg-digitiser-infer-batch.yaml
uv run python src/main.py submit train --preset conf/presets/ecg-digitiser-train-smoke.yaml --dry-run
uv run python src/main.py log --extension out,err --name-include ecg-digitiser
```

Slurm jobs use the repo-local `.venv/bin/python` by default. Run `uv sync` in the cluster checkout before submitting, or explicitly opt into conda with `ENABLE_CONDA=1`.

There is no supported `pipeline` or `run` command, no TOML preset interface, and no ad hoc CLI config override interface. Edit the YAML preset when an experiment changes.

## Presets

Every preset in `conf/presets/*.yaml` contains:

```yaml
id:
engine:
data:
model:
download:
prepare:
train:
eval:
inference:
```

Stages that do not apply remain present with `enabled: false`. ECG-Digitiser presets now use `engine: lightning` for train, eval, and inference, with `data.name: ecg_digitiser` owning download and prepare workflows and `model.name` selecting the native Lightning implementation.

## Outputs

Run artifacts are written under:

```text
outputs/<preset-id>/
  resolved.yaml
  run_info.yaml
  checkpoints/
  metrics/
  predictions/
  logs/
```

Slurm logs use `logs/<job-name>-<job-id>.out` and `.err`.
