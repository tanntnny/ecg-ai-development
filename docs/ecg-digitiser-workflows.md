# ECG-Digitiser Workflows

The former ECG-Digitiser TOML presets are now YAML full contracts in `conf/presets/`.

Common runs:

```bash
uv run python src/main.py download --preset conf/presets/ecg-digitiser-download.yaml
uv run python src/main.py prepare --preset conf/presets/ecg-digitiser-prepare-smoke.yaml
uv run python src/main.py prepare --preset conf/presets/ecg-digitiser-infer-batch.yaml
uv run python src/main.py train --preset conf/presets/ecg-digitiser-train-smoke.yaml
uv run python src/main.py inference --preset conf/presets/ecg-digitiser-infer-batch.yaml
uv run python src/main.py inference --preset conf/presets/ecg-digitiser-infer-batch-smoke.yaml
```

Cluster submission uses the same preset:

```bash
uv run python src/main.py submit train --preset conf/presets/ecg-digitiser-train-smoke.yaml --dry-run
```

Set `SLURM_ACCOUNT` in `.env` or the process environment when a preset leaves `slurm.account` empty.

For Slurm execution, run `uv sync` in the submitted checkout first so `scripts/slurm/run.sh` can use `.venv/bin/python`.

Internally, ECG image extraction and nnUNet helpers are still reused, but callers should not invoke those modules directly. Change stage parameters in the YAML preset and run through `src/main.py`.
