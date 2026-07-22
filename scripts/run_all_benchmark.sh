#!/usr/bin/env bash
# Run all 10 GOOD-D benchmark pairs with dedicated configs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

OOD_RUNS=(
  "BZR+COX2:configs/ldm_v4_bzr_cox2.yaml"
  "PTC-MR+MUTAG:configs/ldm_v4_ptcmr_mutag.yaml"
  "AIDS+DHFR:configs/ldm_v4_aids_dhfr.yaml"
  "ENZYMES+PROTEINS:configs/ldm_v4_enzymes_proteins_tuned.yaml"
  "IMDB-B+IMDB-M:configs/ldm_v4_imdb_b_m_tuned.yaml"
  "Tox21+SIDER:configs/ldm_v4_tox21_sider_tuned.yaml"
  "FreeSolv+ToxCast:configs/ldm_v4_freesolv_toxcast.yaml"
  "BBBP+BACE:configs/ldm_v4_bbbp_bace_tuned.yaml"
  "ClinTox+LIPO:configs/ldm_v4_clintox_lipo.yaml"
  "Esol+MUV:configs/ldm_v4_esol_muv_tuned.yaml"
)

for entry in "${OOD_RUNS[@]}"; do
  PAIR="${entry%%:*}"
  CONFIG="${entry#*:}"
  echo "========== Running OOD pair: $PAIR ($CONFIG) =========="
  python main.py --pair "$PAIR" --config "$CONFIG"
done
