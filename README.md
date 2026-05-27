# ECG AI Research

This repo follows the `external/ai-research-template` contract: one YAML preset is one full experiment contract, and all supported lifecycle work runs through `src/main.py`.

## Setup

```bash
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e ".[dev]"
```

## CLI

```bash
python src/main.py download --preset conf/presets/ecg-digitiser-download.yaml
python src/main.py prepare --preset conf/presets/ecg-digitiser-prepare-smoke.yaml
python src/main.py train --preset conf/presets/ecg-digitiser-train-smoke.yaml
python src/main.py eval --preset conf/presets/ecg-digitiser-nnunet.yaml
python src/main.py inference --preset conf/presets/ecg-digitiser-infer-batch.yaml
python src/main.py submit train --preset conf/presets/ecg-digitiser-train-smoke.yaml --dry-run
python src/main.py log --extension out,err --name-include ecg-digitiser
```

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
