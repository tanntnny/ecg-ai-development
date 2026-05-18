#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

: "${DOWNLOAD_PRESET_PATH:=conf/presets/ecg-digitiser-download.toml}"
: "${PREPARE_PRESET_PATH:=conf/presets/ecg-digitiser-prepare.toml}"
: "${TRAIN_PRESET_PATH:=conf/presets/ecg-digitiser-train.toml}"
: "${PYTHON_BIN:=python}"
: "${RUN_DOWNLOAD:=0}"
: "${ENABLE_MODULES:=1}"
: "${ENABLE_CONDA:=1}"
: "${CONDA_ENV:=ai-env}"

DOWNLOAD_SCRIPT="$REPO_ROOT/scripts/download_ecg_digitiser_data.sh"
PREPARE_SCRIPT="$REPO_ROOT/scripts/batch/prepare_ecg_digitiser_data.sh"
TRAIN_SCRIPT="$REPO_ROOT/scripts/batch/train_ecg_digitiser.sh"

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch is required to submit the prepare/train jobs." >&2
  exit 1
fi

if [[ "$RUN_DOWNLOAD" == "1" ]]; then
  PRESET_PATH="$DOWNLOAD_PRESET_PATH" \
  PYTHON_BIN="$PYTHON_BIN" \
  ENABLE_MODULES="${DOWNLOAD_ENABLE_MODULES:-0}" \
  ENABLE_CONDA="${DOWNLOAD_ENABLE_CONDA:-0}" \
  CONDA_ENV="${DOWNLOAD_CONDA_ENV:-$CONDA_ENV}" \
  "$DOWNLOAD_SCRIPT"
fi

prepare_job_id="$(
  sbatch --parsable \
    --export=ALL,PRESET_PATH="$PREPARE_PRESET_PATH",PYTHON_BIN="$PYTHON_BIN",ENABLE_MODULES="$ENABLE_MODULES",ENABLE_CONDA="$ENABLE_CONDA",CONDA_ENV="$CONDA_ENV",MODULE_MAMBA="${MODULE_MAMBA:-}",MODULE_CUDA="${MODULE_CUDA:-}",MODULE_GCC="${MODULE_GCC:-}" \
    "$PREPARE_SCRIPT"
)"

train_job_id="$(
  sbatch --parsable \
    --dependency="afterok:${prepare_job_id}" \
    --export=ALL,PRESET_PATH="$TRAIN_PRESET_PATH",PYTHON_BIN="$PYTHON_BIN",ENABLE_MODULES="$ENABLE_MODULES",ENABLE_CONDA="$ENABLE_CONDA",CONDA_ENV="$CONDA_ENV",MODULE_MAMBA="${MODULE_MAMBA:-}",MODULE_CUDA="${MODULE_CUDA:-}",MODULE_GCC="${MODULE_GCC:-}" \
    "$TRAIN_SCRIPT"
)"

echo "Prepare job: $prepare_job_id"
echo "Train job:   $train_job_id (afterok:${prepare_job_id})"
