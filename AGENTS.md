# Repository Guidelines

## Project Structure & Module Organization
Core code lives in `src/` with flat top-level packages: `data/`, `pipeline/`, `models/`, `engines/`, `evals/`, and `inferences/`. The CLI entry point is `src/main.py`. Experiment contracts live in `conf/presets/*.yaml`; treat one preset as one workflow definition. Tests are under `tests/`, notebooks under `notebooks/`, Slurm helpers under `scripts/slurm/`, and vendored dependencies under `external/`.

## Build, Test, and Development Commands
- `uv sync` installs the default dev environment.
- `uv run python src/main.py --help` shows the supported lifecycle commands.
- `make test` runs `pytest` with `PYTHONPATH=src`.
- `make lint` runs `ruff check .`.
- `make compile` runs a quick Python compile pass over `src/`.
- `uv run python src/main.py prepare --preset conf/presets/ecg-digitiser-infer-batch.yaml` runs a concrete stage locally.
- `uv run python src/main.py submit train --preset conf/presets/ecg-digitiser-train-smoke.yaml --dry-run` previews the Slurm command.

## Coding Style & Naming Conventions
Target Python 3.10, 4-space indentation, and a maximum line length of 100. Ruff enforces `E`, `F`, `I`, `UP`, and `B` rules; `E501` is intentionally ignored. Prefer typed functions and small stage-oriented helpers. Use `snake_case` for modules, functions, variables, and preset files.

## Testing Guidelines
Pytest is configured in `pyproject.toml` with `tests/` as the root and a `slow` marker for heavyweight checks. Add or update contract tests when changing CLI behavior, preset resolution, staging, inference, or Slurm submission logic. Run targeted checks like `python -m pytest -q tests/test_ecg_digitiser_batch_contract.py`.

## Commit & Pull Request Guidelines
Recent history is mostly `Auto update`, which is not descriptive enough for review. Prefer short imperative commit subjects such as `Add heartbeat logging to batch digitization`. In pull requests, include the affected preset or stage, the commands you ran, and any changed output paths such as `outputs/<preset-id>/`.

## Configuration & Workflow Tips
Do not add ad hoc runtime overrides; express workflow changes by editing the YAML preset. Keep generated artifacts in `outputs/` and logs in `logs/`. For cluster runs, ensure the remote checkout has `.venv` populated with `uv sync` before submitting jobs.

## LANTA Cluster Guide
Use the cluster checkout at `lanta:projects/ecg`. Preferred sync flow:

- Local: `git add ... && git commit -m "..." && git push origin main`
- Cluster: `lanta 'cd projects/ecg && git pull --ff-only'`
- If dependencies changed: `lanta 'cd projects/ecg && uv sync'`

Common remote commands:

- `lanta 'cd projects/ecg && uv run python src/main.py prepare --preset conf/presets/ecg-digitiser-infer-batch.yaml'`
- `lanta 'cd projects/ecg && uv run python src/main.py submit inference --preset conf/presets/ecg-digitiser-infer-batch.yaml'`
- `lanta 'cd projects/ecg && ls outputs/ecg-digitiser-infer-batch && tail -n 40 logs/ecg-digitiser-infer-batch-*.out'`

Keep large run artifacts on the cluster unless needed locally. Sync source with Git; copy outputs separately with `scp` or `rsync` when required.
