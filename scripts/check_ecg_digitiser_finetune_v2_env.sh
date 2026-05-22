#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${PRESET_PATH:=conf/presets/ecg-digitiser-finetune-v2.toml}"
: "${PYTHON_BIN:=python}"
: "${ENABLE_MODULES:=0}"
: "${ENABLE_CONDA:=0}"
: "${CONDA_ENV:=ai-env}"

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

cd "$REPO_ROOT"
"$PYTHON_BIN" src/check_ecg_digitiser_finetune_v2_env.py --preset "$PRESET_PATH"
