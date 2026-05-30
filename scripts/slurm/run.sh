#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]] && [[ -f "${SLURM_SUBMIT_DIR}/src/main.py" ]]; then
  REPO_ROOT="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
fi

cd "$REPO_ROOT"
mkdir -p "$REPO_ROOT/logs"

: "${ML_STAGE:?Set ML_STAGE to one of download, prepare, train, eval, inference.}"
: "${ML_PRESET:?Set ML_PRESET to a preset path.}"
: "${ML_USE_SRUN:=0}"
: "${ML_PYTHON_BIN:=}"

export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

if [[ "$ML_STAGE" == "inference" ]]; then
  default_math_threads=1
else
  default_math_threads="${SLURM_CPUS_PER_TASK:-4}"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$default_math_threads}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"

if [[ "${ENABLE_MODULES:-0}" == "1" ]] && command -v module >/dev/null 2>&1; then
  module purge || true
  [[ -n "${MODULE_CUDA:-}" ]] && module load "$MODULE_CUDA"
  [[ -n "${MODULE_GCC:-}" ]] && module load "$MODULE_GCC"
fi

if [[ "${ENABLE_CONDA:-0}" == "1" ]] && command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV:-ai-env}"
  PYTHON_BIN="${ML_PYTHON_BIN:-python}"
elif [[ -n "$ML_PYTHON_BIN" ]]; then
  PYTHON_BIN="$ML_PYTHON_BIN"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
else
  echo "uv-managed interpreter not found at $REPO_ROOT/.venv/bin/python; falling back to python on PATH." >&2
  echo "Run \`uv sync\` in the repo checkout before submitting if you want jobs to use the pinned uv environment." >&2
  PYTHON_BIN="python"
fi

if [[ "$PYTHON_BIN" == "$REPO_ROOT/.venv/bin/python" ]]; then
  venv_site_packages="$(dirname "$PYTHON_BIN")/../lib/python3.10/site-packages"
  nvidia_root="$venv_site_packages/nvidia"
  if [[ -d "$nvidia_root" ]]; then
    venv_cuda_libs="$(
      find "$nvidia_root" -type d -path '*/lib' -print 2>/dev/null | sort | paste -sd: -
    )"
    if [[ -n "$venv_cuda_libs" ]]; then
      export LD_LIBRARY_PATH="$venv_cuda_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
  fi
fi

run_cmd=("$PYTHON_BIN" src/main.py "$ML_STAGE" --preset "$ML_PRESET")

if [[ "$ML_USE_SRUN" == "1" ]] && [[ -n "${SLURM_JOB_ID:-}" ]] && command -v srun >/dev/null 2>&1; then
  srun --kill-on-bad-exit=1 --export=ALL "${run_cmd[@]}"
else
  "${run_cmd[@]}"
fi
