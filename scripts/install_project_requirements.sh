#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${PYTHON_BIN:=python3}"
: "${ENABLE_MODULES:=0}"
: "${ENABLE_CONDA:=0}"
: "${CONDA_ENV:=ai-env}"
: "${UPGRADE_PIP:=1}"
: "${INSTALL_ROOT_REQUIREMENTS:=1}"
: "${INSTALL_DIGITISER_REQUIREMENTS:=0}"
: "${INSTALL_SCISPACY_MODEL:=0}"

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

cd "$REPO_ROOT"

requirement_args=()
if [[ "$INSTALL_ROOT_REQUIREMENTS" == "1" ]]; then
  requirement_args+=("-r" "requirements.txt")
fi
if [[ "$INSTALL_DIGITISER_REQUIREMENTS" == "1" ]]; then
  requirement_args+=("-r" "external/ECG-Digitiser/requirements.txt")
fi

if [[ ${#requirement_args[@]} -eq 0 ]]; then
  echo "Nothing to install. Enable INSTALL_ROOT_REQUIREMENTS and/or INSTALL_DIGITISER_REQUIREMENTS." >&2
  exit 2
fi

echo "Using Python: $("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
echo "Installing requirement sets: ${requirement_args[*]}"

if [[ "$UPGRADE_PIP" == "1" ]]; then
  "$PYTHON_BIN" -m pip install --upgrade pip
fi

"$PYTHON_BIN" -m pip install "${requirement_args[@]}"

if [[ "$INSTALL_SCISPACY_MODEL" == "1" ]]; then
  "$PYTHON_BIN" -m pip install \
    https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz
fi

echo
echo "Installed Python dependencies for this project."
echo "Recommended verification:"
echo "  $PYTHON_BIN -m pytest tests/test_configs.py -q"
if [[ "$INSTALL_SCISPACY_MODEL" == "1" ]]; then
  echo "  $PYTHON_BIN -c \"import spacy; spacy.load('en_core_sci_sm'); print('OK')\""
  echo
  echo "Use the same Python interpreter for prepare preflight:"
  echo "  PYTHON_BIN=$PYTHON_BIN bash scripts/check_ecg_digitiser_prepare_env.sh"
fi
