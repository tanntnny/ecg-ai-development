# Repository Guidelines

## Project Structure & Module Organization
Core code lives in `src/`. Use `src/main.py` as the stage-based CLI entrypoint, `src/pipeline/` for data preparation workflows, `src/engines/` for train/eval/inference backends, and `src/utils/` for shared config, logging, and path helpers. Presets live in `conf/presets/*.yaml`; one preset defines one full experiment contract. Tests live in `tests/`. Generated artifacts belong in `outputs/` and Slurm logs in `logs/`. External dependencies checked into the repo live under `external/`.

## Build, Test, and Development Commands
Install the editable environment with `uv sync` or `python -m pip install -e ".[dev]"`. Common commands:

- `make test` or `PYTHONPATH=src python -m pytest -q`: run the test suite.
- `make lint` or `python -m ruff check .`: run the main linter.
- `python src/main.py prepare --preset conf/presets/<preset>.yaml`: run a prepare stage.
- `python src/main.py train --preset conf/presets/<preset>.yaml`: run training after prepare artifacts exist.
- `python src/main.py submit train --preset conf/presets/<preset>.yaml --dry-run`: inspect the Slurm command without submitting.

## Coding Style & Naming Conventions
Target Python 3.10 with 4-space indentation and type hints on new code. Keep lines near the repo standard (`ruff` line length `100`). Modules and functions use `snake_case`; classes use `PascalCase`; presets use kebab-case filenames matching `id`. Prefer small, explicit helpers over dense notebook-style logic in `src/`. Run `pre-commit run --all-files` before opening a PR when practical.

## Testing Guidelines
Use `pytest`; repo config lives in `pyproject.toml`. Add tests under `tests/` with names like `test_<feature>_contract.py`. Favor focused contract tests for presets, CLI behavior, Slurm wiring, and pipeline invariants. When changing presets or stage submission logic, add or update tests alongside the code.

## Commit & Pull Request Guidelines
Recent history includes generic `Auto update` commits; prefer specific, imperative messages instead, for example `Add stage-specific Slurm overrides`. PRs should describe the user-visible workflow change, list affected presets or stages, and note verification (`pytest`, dry-run Slurm command, or cluster job IDs). Include log paths or screenshots only when they clarify failures or UI-like output.

## Security & Configuration Tips
Do not commit secrets, cluster tokens, or large generated artifacts. Treat `data/`, `logs/`, and `outputs/` as runtime state. Initialize submodules with `git submodule update --init --recursive` before workflows that depend on `external/ECG-Digitiser`. For Slurm presets, omit `slurm.mem` unless a workflow has a proven hard memory requirement; let the scheduler choose memory by default.
