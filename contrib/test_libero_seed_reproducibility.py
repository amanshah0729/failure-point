"""Regression test for LiberoEnv.reset(seed=...) reproducibility.

Fails on lerobot main (dc0cee9) and passes with the accompanying patch.
"""
import numpy as np
import pytest

pytest.importorskip("libero.libero", reason="LIBERO not installed")

from lerobot.envs.configs import LiberoEnv as LiberoEnvCfg
from lerobot.envs.factory import make_env


@pytest.fixture(scope="module")
def env():
    cfg = LiberoEnvCfg(task="libero_spatial", task_ids=[0], observation_height=128,
                       observation_width=128, episode_length=10)
    e = make_env(cfg, n_envs=1)["libero_spatial"][0]
    yield e
    e.close()


def _frame(env, seed):
    obs, _ = env.reset(seed=seed)
    return np.asarray(obs["pixels"]["image"])[0].copy()


def test_same_seed_gives_same_initial_state(env):
    """reset(seed=s) must be reproducible regardless of intervening resets."""
    a = _frame(env, 42)
    _frame(env, 7)          # unrelated reset in between
    b = _frame(env, 42)
    np.testing.assert_array_equal(
        a, b, err_msg="reset(seed=42) produced different scenes; init_state_id "
                      "advanced independently of the seed"
    )


def test_different_seeds_give_different_initial_states(env):
    """The fix must not collapse every seed onto one scene."""
    a = _frame(env, 1)
    b = _frame(env, 2)
    assert not np.array_equal(a, b)


def test_unseeded_reset_still_cycles(env):
    """Callers relying on round-robin over init states are unaffected."""
    env.reset(seed=0)
    a = _frame(env, None)
    b = _frame(env, None)
    assert not np.array_equal(a, b)
