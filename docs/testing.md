# Testing

Run the active contract tests:

```bash
PYTHONPATH=src python -m pytest -q
```

Useful smoke checks:

```bash
uv run python src/main.py --help
uv run python src/main.py submit train --preset conf/presets/ecg-digitiser-train-smoke.yaml --dry-run
uv run python src/main.py log --extension out,err --name-include ecg-digitiser
```

The tests cover the YAML preset contract, CLI command surface, component resolution, and Slurm command construction. They intentionally do not run heavyweight ECG extraction, nnUNet training, or external downloads.
