#!/usr/bin/env bash
# Degradation ladder: extended-range camera and blur, four policies, one
# LeRobot version. Answers what a single magnitude cannot -- at what physical
# severity does each policy break -- for models that saturate at the standard
# range (GR00T at ceiling, ACT at floor).
#
# Sequential by design. A 3B policy and a rendering sim on one laptop contend
# for both RAM and cores; running two at once pushes the large model to swap,
# where it appears to hang rather than fail.
set -u
cd "$(dirname "$0")/.."
PY=.venv-main/bin/python
LOG=${LADDER_LOG_DIR:-/tmp/faultline_ladder}
mkdir -p "$LOG"

MAGS=0.25,0.5,0.75,1.0
AXES=camera_x3,blur_x3
SEEDS=20

run() {  # name checkpoint extra-args...
  local name=$1 ckpt=$2; shift 2
  if [ -f "runs/ladder_${name}/libero_spatial_t0/probe.json" ]; then
    echo "[$(date +%H:%M)] $name already complete, skipping"
    return
  fi
  echo "[$(date +%H:%M)] starting $name"
  PYTHONPATH=src $PY -m faultline.sweep.battery \
    --out "runs/ladder_${name}" --grid libero_spatial:0 \
    --axes "$AXES" --mags "$MAGS" --seeds "$SEEDS" \
    --checkpoint "$ckpt" --budget 100000 "$@" \
    > "$LOG/${name}.log" 2>&1
  echo "[$(date +%H:%M)] $name exit=$?"
}

# Wait for any battery already running before adding load.
while pgrep -f "faultline.sweep.battery" > /dev/null; do sleep 60; done

run act       ishandotsh/act_libero_spatial_test --n-action-steps 20
run diffusion ttotmoon/diffusion-libero          --n-action-steps 20
run smolvla   HuggingFaceVLA/smolvla_libero      --n-action-steps 20
run groot     nvidia/gr00t17-lerobot-libero_spatial-640 \
              --n-action-steps 16 --dtype bfloat16 --strict-load

echo "[$(date +%H:%M)] ladder complete"
