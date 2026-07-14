#!/usr/bin/env bash
# Faultline setup for Apple Silicon (macOS 14+).
#
# Use `hf-libero` (the maintained fork LeRobot depends on), NOT the original
# Lifelong-Robot-Learning/LIBERO GitHub repo. The original ships an empty wheel
# under modern setuptools, forces a mujoco 2.3.x downgrade that then fails to
# find macOS's OpenGL framework, and -- most damagingly -- renders scenes that
# do not match the HuggingFaceVLA/libero training distribution (olive table and
# green robot instead of dark wood and a white Franka). None of that errors;
# it just quietly produces a policy evaluated out of distribution.
#
# The one wrinkle is that hf-libero's dependency `robomimic` pulls `egl-probe`,
# which cannot build on macOS (no EGL). We install robomimic without deps.
#
# Usage:  bash scripts/setup_macos.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# FAULTLINE_VENV lets CI (and the verification of this script itself) build into
# a scratch environment instead of clobbering a working .venv.
VENV="${FAULTLINE_VENV:-$ROOT/.venv}"
PY="$VENV/bin/python"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-1800}"

command -v uv >/dev/null || { echo "error: uv not found (https://docs.astral.sh/uv/)"; exit 1; }

echo "==> [1/7] virtualenv (python 3.11)"
[ -d "$VENV" ] || uv venv --python 3.11 "$VENV"
export VIRTUAL_ENV="$VENV"

echo "==> [2/7] core stack"
uv pip install "lerobot[smolvla]" imageio imageio-ffmpeg

echo "==> [3/7] robomimic without deps"
# egl-probe (a robomimic dependency) runs cmake against EGL headers that do not
# exist on macOS. Nothing in our path needs it: rendering goes through CGL.
uv pip install "robomimic==0.2.0" --no-deps

echo "==> [4/7] hf-libero + pinned sim stack"
# robosuite 1.4.0 is what hf-libero targets (1.5.x removed single_arm_env).
# mujoco is capped below 3.9, which is where MjData.qM was renamed to M.
uv pip install hf-libero --no-deps
uv pip install \
  "robosuite==1.4.0" \
  "mujoco>=3.0,<3.9" \
  "bddl==1.0.1" \
  future easydict einops matplotlib cloudpickle hydra-core thop

echo "==> [5/7] (no patches required)"
# Deliberately empty. If you find yourself patching site-packages here, check
# first that you are on hf-libero and not the GitHub LIBERO.

echo "==> [6/7] bootstrap LIBERO config"
# First import prompts on stdin; answering N writes ~/.libero/config.yaml.
[ -f "$HOME/.libero/config.yaml" ] || echo "N" | "$PY" -c "from libero.libero import benchmark" >/dev/null 2>&1 || true

echo "==> [7/7] verify"
"$PY" - <<'PYCHECK'
import os, sys, random, numpy as np
sys.path.insert(0, "src")
ok = True

import mujoco
m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1"/>'
    '<body pos="0 0 .3"><joint type="free"/><geom type="box" size=".1 .1 .1" rgba="1 0 0 1"/></body>'
    '</worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, height=64, width=64); r.update_scene(d)
img = r.render()
print(f"  offscreen render : {'OK' if img.shape == (64,64,3) else 'FAIL'}  mujoco {mujoco.__version__}")

np.random.seed(0); random.seed(0)
from faultline.envs.libero import LiberoAdapter, TrialConfig
with LiberoAdapter(TrialConfig(resolution=128, max_steps=3)) as env:
    obs = env.reset()
    a = obs["agentview_image"]
    print(f"  LIBERO env       : OK  image {a.shape}  task: {env.instruction()[:48]}...")
    for _ in range(3):
        _, succ, trunc = env.step(np.zeros(7))

# determinism: two identical adapters must agree bit-for-bit
def first():
    with LiberoAdapter(TrialConfig(resolution=128)) as e:
        return e.reset()["agentview_image"].copy()
delta = float(np.abs(first().astype(int) - first().astype(int)).mean())
print(f"  determinism      : {'OK' if delta == 0.0 else 'FAIL'}  (mean pixel delta {delta})")
if delta != 0.0: ok = False

import torch
print(f"  torch MPS        : {'OK' if torch.backends.mps.is_available() else 'UNAVAILABLE'}  torch {torch.__version__}")
sys.exit(0 if ok else 1)
PYCHECK

echo
echo "Setup complete. Run a smoke rollout with:"
echo "  .venv/bin/python -m faultline.cli smoke"
