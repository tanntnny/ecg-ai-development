#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${USE_LEGACY_PIP:=0}"
: "${UV_SYNC_ARGS:=}"
: "${PYTHON_BIN:=python3}"
: "${ENABLE_MODULES:=0}"
: "${ENABLE_CONDA:=0}"
: "${CONDA_ENV:=ai-env}"
: "${UPGRADE_PIP:=1}"
: "${INSTALL_ROOT_REQUIREMENTS:=1}"
: "${INSTALL_DIGITISER_REQUIREMENTS:=0}"
: "${INSTALL_NNUNET_LOCAL:=0}"
: "${INSTALL_SCISPACY_MODEL:=0}"

source "$REPO_ROOT/scripts/slurm/common.sh"
source "$REPO_ROOT/scripts/slurm/hf.sh"

cd "$REPO_ROOT"

if [[ "$USE_LEGACY_PIP" != "1" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed or not on PATH. Install uv first, or rerun with USE_LEGACY_PIP=1." >&2
    exit 1
  fi

  sync_cmd=(uv sync)
  if [[ -n "$UV_SYNC_ARGS" ]]; then
    # shellcheck disable=SC2206
    extra_args=($UV_SYNC_ARGS)
    sync_cmd+=("${extra_args[@]}")
  fi

  echo "Using uv: $(uv --version)"
  echo "Running: ${sync_cmd[*]}"
  "${sync_cmd[@]}"

  echo
  echo "Installed Python dependencies with uv."
  echo "Recommended verification:"
  echo "  uv run python src/main.py --help"
  echo "  uv run pytest -q"
  exit 0
fi

requirement_args=()
if [[ "$INSTALL_ROOT_REQUIREMENTS" == "1" ]]; then
  requirement_args+=("-r" "requirements.txt")
fi
if [[ "$INSTALL_DIGITISER_REQUIREMENTS" == "1" ]]; then
  requirement_args+=("-r" "external/ECG-Digitiser/requirements.txt")
fi

nnunet_dir="external/ECG-Digitiser/nnUNet"
if [[ "$INSTALL_NNUNET_LOCAL" == "1" ]] && [[ ! -d "$nnunet_dir" ]]; then
  echo "Bundled nnUNet checkout not found: $nnunet_dir" >&2
  echo "Initialize the tracked submodule first:" >&2
  echo "  git submodule update --init --recursive" >&2
  exit 1
fi

if [[ ${#requirement_args[@]} -eq 0 ]] && [[ "$INSTALL_NNUNET_LOCAL" != "1" ]]; then
  echo "Nothing to install. Enable INSTALL_ROOT_REQUIREMENTS, INSTALL_DIGITISER_REQUIREMENTS, and/or INSTALL_NNUNET_LOCAL." >&2
  exit 2
fi

echo "Using Python: $("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
if [[ ${#requirement_args[@]} -gt 0 ]]; then
  echo "Installing requirement sets: ${requirement_args[*]}"
fi
if [[ "$INSTALL_NNUNET_LOCAL" == "1" ]]; then
  echo "Installing bundled nnUNet package: $nnunet_dir"
fi

if [[ "$UPGRADE_PIP" == "1" ]]; then
  "$PYTHON_BIN" -m pip install --upgrade pip
fi

if [[ ${#requirement_args[@]} -gt 0 ]]; then
  "$PYTHON_BIN" -m pip install "${requirement_args[@]}"
fi

if [[ "$INSTALL_NNUNET_LOCAL" == "1" ]]; then
  "$PYTHON_BIN" -m pip install -e "$nnunet_dir"
fi

if [[ "$INSTALL_SCISPACY_MODEL" == "1" ]]; then
  "$PYTHON_BIN" -m pip install \
    https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz
fi

echo
echo "Installed Python dependencies for this project."
echo "Recommended verification:"
echo "  $PYTHON_BIN -m pytest tests/test_configs.py -q"
if [[ "$INSTALL_NNUNET_LOCAL" == "1" ]]; then
  echo "  PYTHON_BIN=$PYTHON_BIN bash scripts/check_ecg_digitiser_train_env.sh"
fi
if [[ "$INSTALL_SCISPACY_MODEL" == "1" ]]; then
  echo "  $PYTHON_BIN -c \"import spacy; spacy.load('en_core_sci_sm'); print('OK')\""
  echo
  echo "Use the same Python interpreter for prepare preflight:"
  echo "  PYTHON_BIN=$PYTHON_BIN bash scripts/check_ecg_digitiser_prepare_env.sh"
fi
