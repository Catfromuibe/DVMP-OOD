#!/usr/bin/env bash
# Run OOD detection on a single GOOD-D benchmark pair
# Usage: bash scripts/run_pair.sh BZR+COX2

set -euo pipefail
PAIR="${1:-BZR+COX2}"
python main.py --pair "$PAIR" --config configs/ldm_v4.yaml
