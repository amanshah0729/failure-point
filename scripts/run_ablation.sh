#!/usr/bin/env bash
# Camera ablation: is a policy robust to a viewpoint, or ignoring it?
set -u
cd "$(dirname "$0")/.."
PY=.venv-main/bin/python
LOG=${ABL_LOG_DIR:-/tmp/faultline_ablation}; mkdir -p "$LOG"
run() {
  local name=$1 ckpt=$2; shift 2
  [ -f "runs/ablate_${name}/libero_spatial_t0/probe.json" ] && { echo "[$(date +%H:%M)] $name done, skip"; return; }
  echo "[$(date +%H:%M)] starting $name"
  PYTHONPATH=src $PY -m faultline.sweep.battery \
    --out "runs/ablate_${name}" --grid libero_spatial:0 \
    --axes drop_main,drop_wrist --mags 1.0 --seeds 20 \
    --checkpoint "$ckpt" --budget 100000 "$@" > "$LOG/${name}.log" 2>&1
  echo "[$(date +%H:%M)] $name exit=$?"
}
while pgrep -f "faultline.sweep.battery" > /dev/null; do sleep 30; done
run groot   nvidia/gr00t17-lerobot-libero_spatial-640 --n-action-steps 16 --dtype bfloat16 --strict-load
run smolvla HuggingFaceVLA/smolvla_libero --n-action-steps 20
echo "[$(date +%H:%M)] ablation complete"
