#!/usr/bin/env bash
# Activate goodd conda env and run DVMP experiments
set -euo pipefail

ENV_NAME="${CONDA_ENV:-goodd}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# Required for torch_sparse in goodd env
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "$PROJECT_DIR"
exec python main.py "$@"
