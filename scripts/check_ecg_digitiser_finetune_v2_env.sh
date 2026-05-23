#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${FINETUNE_PRESET_PATH:=}"
: "${PYTHON_BIN:=python}"
: "${ENABLE_MODULES:=0}"
: "${ENABLE_CONDA:=0}"
: "${CONDA_ENV:=ai-env}"

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

cd "$REPO_ROOT"
if [[ -z "$FINETUNE_PRESET_PATH" ]]; then
  if [[ -n "${PRESET_PATH:-}" ]]; then
    FINETUNE_PRESET_PATH="$PRESET_PATH"
    echo "[check_ecg_digitiser_finetune_v2_env.sh] Using legacy PRESET_PATH for finetune preset override: $PRESET_PATH" >&2
  else
    FINETUNE_PRESET_PATH="conf/presets/ecg-digitiser-finetune-v2.toml"
  fi
elif [[ -n "${PRESET_PATH:-}" ]] && [[ "$PRESET_PATH" != "$FINETUNE_PRESET_PATH" ]]; then
  echo "[check_ecg_digitiser_finetune_v2_env.sh] Ignoring inherited PRESET_PATH in favor of FINETUNE_PRESET_PATH: $PRESET_PATH" >&2
fi
PRESET_PATH="$FINETUNE_PRESET_PATH"
if [[ "$PRESET_PATH" != *.toml ]]; then
  echo "[check_ecg_digitiser_finetune_v2_env.sh] PRESET_PATH must point to a .toml preset, got: $PRESET_PATH" >&2
  exit 2
fi
if [[ ! -f "$PRESET_PATH" ]]; then
  echo "[check_ecg_digitiser_finetune_v2_env.sh] Preset file not found: $PRESET_PATH" >&2
  exit 2
fi
echo "[check_ecg_digitiser_finetune_v2_env.sh] Using preset: $PRESET_PATH"
"$PYTHON_BIN" src/check_ecg_digitiser_finetune_v2_env.py --preset "$PRESET_PATH"
