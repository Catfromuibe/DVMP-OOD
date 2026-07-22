#!/usr/bin/env bash
# Start ClinTox+LIPO hyperparameter screen + final retrain in background.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/outputs_clintox_lipo_tune"
LOG="${OUT}/tune.log"

mkdir -p "${OUT}"

if [[ -f "${ROOT}/conda_env" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT}/conda_env"
fi

export LD_LIBRARY_PATH="${CONDA_PREFIX:-}/lib:${LD_LIBRARY_PATH:-}"

echo "Starting ClinTox+LIPO tune -> ${LOG}"
nohup python "${ROOT}/scripts/tune_clintox_lipo.py" \
  --output-dir "${OUT}" \
  "$@" \
  > "${LOG}" 2>&1 &

PID=$!
echo "${PID}" > "${OUT}/tune.pid"

cat <<EOF

已后台启动 (PID=${PID})

【看进度 — 推荐】
  python scripts/watch_tune_progress.py --dir outputs_clintox_lipo_tune

【看原始日志】
  tail -f outputs_clintox_lipo_tune/tune.log

【看进度 JSON】
  cat outputs_clintox_lipo_tune/progress.json

【跑完后的最终配置】
  configs/ldm_v4_clintox_lipo_tuned.yaml
  outputs_clintox_lipo/ClinTox+LIPO/summary.json

EOF
