#!/usr/bin/env bash

#SBATCH --job-name=prepare-ecg-digitiser-data
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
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

: "${PRESET_PATH:=conf/presets/ecg-digitiser-prepare.toml}"
: "${PYTHON_BIN:=python}"
: "${ENABLE_MODULES:=1}"
: "${ENABLE_CONDA:=1}"
: "${CONDA_ENV:=ai-env}"

GENERATOR_DIR="$REPO_ROOT/external/ECG-Digitiser/ecg-image-generator"
if [[ ! -d "$GENERATOR_DIR" ]]; then
  cat >&2 <<EOF
Missing ECG-Digitiser generator directory: $GENERATOR_DIR
Initialize the tracked submodule before submitting or rerunning this job:
git submodule update --init --recursive
If submodules are unavailable, manually clone https://github.com/felixkrones/ECG-Digitiser.git into $REPO_ROOT/external/ECG-Digitiser
EOF
  exit 1
fi

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

export ECG_DIGITISER_GENERATOR_PARALLEL="${ECG_DIGITISER_GENERATOR_PARALLEL:-1}"
export ECG_DIGITISER_GENERATOR_WORKERS="${ECG_DIGITISER_GENERATOR_WORKERS:-${SLURM_CPUS_PER_TASK:-64}}"
export ECG_DIGITISER_DENSIFY_WORKERS="${ECG_DIGITISER_DENSIFY_WORKERS:-8}"
export ECG_DIGITISER_NNUNET_WORKERS="${ECG_DIGITISER_NNUNET_WORKERS:-8}"
export ECG_DIGITISER_RESUME="${ECG_DIGITISER_RESUME:-1}"

if ! "$PYTHON_BIN" src/check_ecg_digitiser_prepare_env.py --preset "$PRESET_PATH"; then
  exit 1
fi

"$PYTHON_BIN" src/pipeline.py prepare_ecg_digitiser_data --preset "$PRESET_PATH"
