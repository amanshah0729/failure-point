#!/usr/bin/env bash
# Language ablation: is a policy language-conditioned, or has it memorised the
# one task its checkpoint was fine-tuned on?
#
# Rewording cannot answer this -- a policy that ignores the instruction is
# trivially robust to rewording -- so the instruction is removed outright.
#
# ACT is included as a null control. It has no language input at all, so its
# drop_language cell must equal its control; a difference there would mean the
# harness is perturbing something other than the instruction.
set -u
cd "$(dirname "$0")/.."
PY=.venv-main/bin/python
LOG=${LANG_LOG_DIR:-/tmp/faultline_language}; mkdir -p "$LOG"
run() {
  local name=$1 ckpt=$2; shift 2
  [ -f "runs/lang_${name}/libero_spatial_t0/probe.json" ] && { echo "[$(date +%H:%M)] $name done, skip"; return; }
  echo "[$(date +%H:%M)] starting $name"
  PYTHONPATH=src $PY -m faultline.sweep.battery \
    --out "runs/lang_${name}" --grid libero_spatial:0 \
    --axes drop_language --mags 1.0 --seeds 20 \
    --checkpoint "$ckpt" --budget 100000 "$@" > "$LOG/${name}.log" 2>&1
  echo "[$(date +%H:%M)] $name exit=$?"
}
while pgrep -f "faultline.sweep.battery" > /dev/null; do sleep 30; done
run groot   nvidia/gr00t17-lerobot-libero_spatial-640 --n-action-steps 16 --dtype bfloat16 --strict-load
run smolvla HuggingFaceVLA/smolvla_libero --n-action-steps 20
run act     ishandotsh/act_libero_spatial_test --n-action-steps 20
echo "[$(date +%H:%M)] language ablation complete"
