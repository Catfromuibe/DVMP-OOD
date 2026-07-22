#!/usr/bin/env bash
# Run all 15 anomaly detection datasets with dedicated configs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

ANOMALY_RUNS=(
  "PROTEINS_full:configs/ldm_v4_anomaly_proteins_full.yaml"
  "ENZYMES:configs/ldm_v4_anomaly_enzymes.yaml"
  "AIDS:configs/ldm_v4_anomaly_aids.yaml"
  "DHFR:configs/ldm_v4_anomaly_dhfr.yaml"
  "BZR:configs/ldm_v4_anomaly_bzr.yaml"
  "COX2:configs/ldm_v4_anomaly_cox2.yaml"
  "DD:configs/ldm_v4_anomaly_dd.yaml"
  "NCI1:configs/ldm_v4_anomaly_nci1.yaml"
  "IMDB-BINARY:configs/ldm_v4_anomaly_imdb_binary.yaml"
  "REDDIT-BINARY:configs/ldm_v4_anomaly_reddit_binary.yaml"
  "COLLAB:configs/ldm_v4_anomaly_collab.yaml"
  "HSE:configs/ldm_v4_anomaly_hse.yaml"
  "MMP:configs/ldm_v4_anomaly_mmp.yaml"
  "p53:configs/ldm_v4_anomaly_p53.yaml"
  "PPAR-gamma:configs/ldm_v4_anomaly_ppar_gamma.yaml"
)

for entry in "${ANOMALY_RUNS[@]}"; do
  DATASET="${entry%%:*}"
  CONFIG="${entry#*:}"
  echo "========== Running anomaly: $DATASET ($CONFIG) =========="
  python main.py --mode anomaly --anomaly-dataset "$DATASET" --config "$CONFIG"
done
