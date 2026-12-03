#!/usr/bin/env bash
# Wait for K=150 (and K=30 if needed), then write comparison markdown.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="${ROOT}/tmp/ddm3.jnnx_build:${LD_LIBRARY_PATH:-}"

LOG_DIR="${ROOT}/logs"
K150_LOG="${LOG_DIR}/simple_hierarchical_calibration_k150.log"
K30_LOG="${LOG_DIR}/simple_hierarchical_calibration_k30.log"
MONITOR_LOG="${LOG_DIR}/hier_calib_bounds_rerun_monitor.log"
OUT_MD="${LOG_DIR}/hier_calib_bounds_rerun_comparison.md"
SNAPSHOT="${LOG_DIR}/hier_calib_pre_bounds_snapshot.json"

log() { echo "[monitor $(date -Is)] $*" | tee -a "$MONITOR_LOG"; }

wait_for_success() {
  local logfile=$1
  local label=$2
  log "Waiting for ${label}"
  while true; do
    if [[ -f "$logfile" ]] && tail -8 "$logfile" | grep -q '^\[simple-hier-calib\] max_rhat='; then
      if tail -30 "$logfile" | grep -q '^Traceback'; then
        log "ERROR: ${label} failed; see ${logfile}"
        exit 1
      fi
      log "${label} complete"
      return 0
    fi
    if pgrep -f 'scripts/vpw08/simple_hierarchical_calibration.py' >/dev/null; then
      n=$(pgrep -fc 'scripts/vpw08/simple_hierarchical_calibration.py' || echo 0)
      log "${label}: running (${n} processes)"
    fi
    sleep 180
  done
}

K150_JSON="${ROOT}/results/vpw08/ddm3_simple_hierarchical_calibration_k150.json"
K30_JSON="${ROOT}/results/vpw08/ddm3_simple_hierarchical_calibration_k30.json"

wait_for_success "$K150_LOG" "K=150"

while pgrep -f 'scripts/vpw08/simple_hierarchical_calibration.py' >/dev/null; do
  sleep 30
done

if ! [[ -f "$K30_LOG" ]] || ! tail -8 "$K30_LOG" | grep -q '^\[simple-hier-calib\] max_rhat='; then
  log "Starting K=30"
  : >"$K30_LOG"
  export ASL_SIMPLE_HIER_N_CELLS=30
  export ASL_SIMPLE_HIER_CALIB_JSON="$K30_JSON"
  nohup "${ROOT}/.venv/bin/python" scripts/vpw08/simple_hierarchical_calibration.py \
    >>"$K30_LOG" 2>&1 &
fi

wait_for_success "$K30_LOG" "K=30"

"${ROOT}/.venv/bin/python" "${ROOT}/scripts/vpw08/hier_calib_compare_table.py" \
  --snapshot "$SNAPSHOT" \
  --k150 "$K150_JSON" \
  --k30 "$K30_JSON" \
  --out "$OUT_MD" | tee "${LOG_DIR}/hier_calib_bounds_rerun_comparison.txt"

log "Wrote $OUT_MD"
