"""Minimal reproduction: LiberoEnv.reset(seed=...) is not reproducible.

The seed is forwarded to the underlying sim, but which of the 50 pre-generated
initial states is used comes from `init_state_id`, a counter that advances on
every reset and is never derived from the seed. So the same seed yields a
different scene depending on how many resets happened earlier in the process.
"""
import numpy as np, random
from lerobot.envs.configs import LiberoEnv as Cfg
from lerobot.envs.factory import make_env

np.random.seed(0); random.seed(0)
cfg = Cfg(task="libero_spatial", task_ids=[0], observation_height=128,
          observation_width=128, episode_length=10)
env = make_env(cfg, n_envs=1)["libero_spatial"][0]

def first_frame(seed):
    obs, _ = env.reset(seed=seed)
    px = obs["pixels"]["image"]
    return np.asarray(px)[0].copy()

a = first_frame(seed=42)
b = first_frame(seed=7)      # an unrelated call in between
c = first_frame(seed=42)     # same seed as `a`

d_ac = float(np.abs(a.astype(int) - c.astype(int)).mean())
print(f"reset(seed=42) called twice, one unrelated reset in between")
print(f"  mean pixel difference between the two seed=42 frames: {d_ac:.2f}")
print(f"  identical: {np.array_equal(a, c)}")
print()
sub = env.envs[0]
u = getattr(sub, "unwrapped", sub)
print(f"  init_state_id is now {u.init_state_id} after 3 resets "
      f"(it advances per reset, independent of seed)")
print()
print("EXPECTED: reset(seed=42) is reproducible -> identical frames, difference 0.00")
print("ACTUAL:   the two frames differ, because init_state_id advanced.")
