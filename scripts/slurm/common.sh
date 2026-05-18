#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
export REPO_ROOT

: "${ENABLE_MODULES:=0}"
: "${ENABLE_CONDA:=0}"
: "${REQUIRE_CUDA:=0}"

cd "$REPO_ROOT"
mkdir -p "$REPO_ROOT/logs"

if [[ "$ENABLE_MODULES" == "1" ]] && command -v module >/dev/null 2>&1; then
  module purge || true
  [[ -n "${MODULE_MAMBA:-}" ]] && module load "$MODULE_MAMBA"
  [[ -n "${MODULE_CUDA:-}" ]] && module load "$MODULE_CUDA"
  [[ -n "${MODULE_GCC:-}" ]] && module load "$MODULE_GCC"
fi

if [[ "$ENABLE_CONDA" == "1" ]] && command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV:-ai-env}"
fi

export PYTHONPATH="${PYTHONPATH:-$REPO_ROOT}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export HYDRA_ERROR_ON_UNDEFINED_CONFIG=True

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"

if [[ -n "${CUDA_HOME:-}" ]] && [[ -d "${CUDA_HOME}" ]]; then
  :
elif command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
elif [[ -d "/usr/local/cuda" ]]; then
  export CUDA_HOME="/usr/local/cuda"
fi

if [[ -n "${CUDA_HOME:-}" ]] && [[ -d "${CUDA_HOME}" ]]; then
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
  export LIBRARY_PATH="${CUDA_HOME}/lib64:${LIBRARY_PATH:-}"
  export CPLUS_INCLUDE_PATH="${CPLUS_INCLUDE_PATH:-}:${CUDA_HOME}/include"
  export CPATH="${CPATH:-}:${CUDA_HOME}/include"
else
  if [[ "$REQUIRE_CUDA" == "1" ]]; then
    echo "[common.sh] WARNING: CUDA_HOME not found. GPU jobs may fail if CUDA is required." >&2
  fi
fi

if [[ -n "${SLURM_NODELIST:-}" ]] && command -v scontrol >/dev/null 2>&1; then
  export MASTER_ADDR="$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)"
else
  export MASTER_ADDR="${MASTER_ADDR:-$(hostname)}"
fi

if [[ -z "${MASTER_PORT:-}" ]]; then
  job_id="${SLURM_JOB_ID:-0}"
  step_id="${SLURM_STEP_ID:-0}"
  export MASTER_PORT="$((20000 + ((job_id * 17 + step_id * 13) % 40000)))"
fi

export WORLD_SIZE="${WORLD_SIZE:-${SLURM_NTASKS:-1}}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
