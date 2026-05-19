#!/usr/bin/env bash

#SBATCH --job-name=prepare-ecg-digitiser-data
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

if ! "$PYTHON_BIN" - "$REPO_ROOT" "$PRESET_PATH" <<'PY'; then
from __future__ import annotations

import sys
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
preset_path = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(repo_root))

from src.pipeline.config import load_preset, merge_stage_config
from src.pipeline.prepare_ecg_digitiser_data import (
    build_missing_scispacy_message,
    check_scispacy_model_available,
    generator_args_require_scispacy,
)

preset = load_preset(preset_path)
preset["_path"] = str(preset_path)
pipeline_cfg = merge_stage_config(preset, "prepare_ecg_digitiser_data")
generator_python = str(pipeline_cfg.get("generator_python", "python"))
generator_cfg = pipeline_cfg.get("generator", {})
generator_args = [str(arg) for arg in generator_cfg.get("args", [])]

if not generator_args_require_scispacy(generator_args):
    raise SystemExit(0)

ok, detail = check_scispacy_model_available(generator_python)
if ok:
    raise SystemExit(0)

print(
    build_missing_scispacy_message(
        generator_python=generator_python,
        generator_args=generator_args,
        detail=detail,
    ),
    file=sys.stderr,
)
raise SystemExit(1)
PY
  exit 1
fi

"$PYTHON_BIN" src/pipeline.py prepare_ecg_digitiser_data --preset "$PRESET_PATH"
