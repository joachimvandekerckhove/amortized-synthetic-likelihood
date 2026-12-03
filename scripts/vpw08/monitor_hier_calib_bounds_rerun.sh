#!/usr/bin/env bash
set -euo pipefail
REPO=/home/ubuntu/companion-repo
cd "$REPO"
LOG150="$REPO/logs/simple_hierarchical_calibration_k150.log"
LOG30="$REPO/logs/simple_hierarchical_calibration_k30.log"
JSON150="$REPO/results/vpw08/ddm3_simple_hierarchical_calibration_k150.json"
JSON30="$REPO/results/vpw08/ddm3_simple_hierarchical_calibration_k30.json"
PREV150="$REPO/logs/hier_calib_snapshots/previous_k150.json"
PREV30="$REPO/logs/hier_calib_snapshots/previous_k30.json"
OUT="$REPO/logs/hier_calib_bounds_rerun_comparison.md"
MARKER150="[simple-hier-calib] Wrote ${JSON150}"

poll_interval=180
log() { echo "[monitor $(date -Iseconds)] $*" >> "$REPO/logs/hier_calib_bounds_rerun_monitor.log"; }

wait_for_k150() {
  log "Waiting for K=150 completion"
  while true; do
    if grep -qF "$MARKER150" "$LOG150" 2>/dev/null; then
      if [[ -f "$JSON150" ]]; then
        log "K=150 log shows Wrote and JSON exists"
        return 0
      fi
    fi
    if ! pgrep -f "scripts/vpw08/simple_hierarchical_calibration.py" >/dev/null 2>&1; then
      if grep -qF "$MARKER150" "$LOG150" 2>/dev/null; then
        return 0
      fi
      log "K=150 process gone without success marker"
      {
        echo "# Hierarchical calibration bounds rerun — FAILED (K=150)"
        echo ""
        echo "K=150 did not complete successfully. Last log lines:"
        echo '```'
        tail -50 "$LOG150" 2>/dev/null || true
        echo '```'
      } > "$OUT"
      exit 1
    fi
    sleep "$poll_interval"
  done
}

launch_k30() {
  log "Launching K=30"
  export LD_LIBRARY_PATH="$REPO/tmp/ddm3.jnnx_build:${LD_LIBRARY_PATH:-}"
  export ASL_SIMPLE_HIER_N_CELLS=30
  export ASL_SIMPLE_HIER_CALIB_JSON="$JSON30"
  nohup .venv/bin/python scripts/vpw08/simple_hierarchical_calibration.py > "$LOG30" 2>&1 &
  log "K=30 PID=$!"
}

wait_for_k30() {
  local marker="[simple-hier-calib] Wrote ${JSON30}"
  log "Waiting for K=30 completion"
  while true; do
    if grep -qF "$marker" "$LOG30" 2>/dev/null && [[ -f "$JSON30" ]]; then
      log "K=30 complete"
      return 0
    fi
    if ! pgrep -f "simple_hierarchical_calibration.py" >/dev/null 2>&1; then
      if grep -qF "$marker" "$LOG30" 2>/dev/null; then
        return 0
      fi
      log "K=30 process gone without success"
      echo "# Hierarchical calibration bounds rerun — FAILED (K=30)" > "$OUT"
      tail -50 "$LOG30" >> "$OUT" || true
      exit 1
    fi
    sleep "$poll_interval"
  done
}

wait_for_k150
launch_k30
wait_for_k30

.venv/bin/python "$REPO/scripts/vpw08/write_hier_calib_bounds_comparison.py" \
  --prev150 "$PREV150" --prev30 "$PREV30" \
  --new150 "$JSON150" --new30 "$JSON30" \
  --out "$OUT"

log "Wrote comparison to $OUT"
