#!/usr/bin/env bash

#SBATCH --job-name=finetune-ecg-digitiser-v2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]] && [[ -f "${SLURM_SUBMIT_DIR}/scripts/slurm/common.sh" ]]; then
  REPO_ROOT="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
fi

: "${FINETUNE_PRESET_PATH:=}"
: "${PYTHON_BIN:=python}"
: "${ENABLE_MODULES:=1}"
: "${ENABLE_CONDA:=1}"
: "${CONDA_ENV:=ai-env}"
: "${REQUIRE_CUDA:=1}"

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

if [[ -z "$FINETUNE_PRESET_PATH" ]]; then
  if [[ -n "${PRESET_PATH:-}" ]]; then
    FINETUNE_PRESET_PATH="$PRESET_PATH"
    echo "[finetune_ecg_digitiser_v2.sh] Using legacy PRESET_PATH for finetune preset override: $PRESET_PATH" >&2
  else
    FINETUNE_PRESET_PATH="conf/presets/ecg-digitiser-finetune-v2.toml"
  fi
elif [[ -n "${PRESET_PATH:-}" ]] && [[ "$PRESET_PATH" != "$FINETUNE_PRESET_PATH" ]]; then
  echo "[finetune_ecg_digitiser_v2.sh] Ignoring inherited PRESET_PATH in favor of FINETUNE_PRESET_PATH: $PRESET_PATH" >&2
fi
PRESET_PATH="$FINETUNE_PRESET_PATH"
if [[ "$PRESET_PATH" != *.toml ]]; then
  echo "[finetune_ecg_digitiser_v2.sh] PRESET_PATH must point to a .toml preset, got: $PRESET_PATH" >&2
  exit 2
fi
if [[ ! -f "$PRESET_PATH" ]]; then
  echo "[finetune_ecg_digitiser_v2.sh] Preset file not found: $PRESET_PATH" >&2
  exit 2
fi
echo "[finetune_ecg_digitiser_v2.sh] Using preset: $PRESET_PATH"

"$PYTHON_BIN" src/check_ecg_digitiser_finetune_v2_env.py --preset "$PRESET_PATH"
"$PYTHON_BIN" src/run_finetune_ecg_digitiser_v2.py --preset "$PRESET_PATH"
