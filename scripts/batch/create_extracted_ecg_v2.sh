#!/usr/bin/env bash

#SBATCH --job-name=create-extracted-ecg-v2
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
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

: "${PRESET_PATH:=conf/presets/ecg-extracted-v2-notebook.toml}"
: "${PYTHON_BIN:=python}"
: "${ENABLE_MODULES:=1}"
: "${ENABLE_CONDA:=1}"
: "${CONDA_ENV:=ai-env}"

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

export EXTRACT_ECG_V2_MAX_WORKERS="${EXTRACT_ECG_V2_MAX_WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"

"$PYTHON_BIN" src/check_extract_ecg_v2_env.py --preset "$PRESET_PATH"
"$PYTHON_BIN" src/run_extract_ecg_v2_notebook.py --preset "$PRESET_PATH"
