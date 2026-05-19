#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${PRESET_PATH:=conf/presets/ecg-digitiser-download.toml}"
: "${PYTHON_BIN:=python}"
: "${MANIFEST_PATH:=outputs/ecg-digitiser-data/source_manifest.json}"
: "${ENABLE_MODULES:=0}"
: "${ENABLE_CONDA:=0}"

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

"$PYTHON_BIN" src/download_ecg_digitiser_data_kaggle.py --preset "$PRESET_PATH"

if [[ ! -f "$MANIFEST_PATH" ]]; then
  echo "Expected manifest was not created: $MANIFEST_PATH" >&2
  exit 1
fi

echo "Created manifest: $MANIFEST_PATH"
