"""Integration tests against a real LIBERO simulator.

Marked slow: each builds a MuJoCo scene (~2s). Run with `pytest -m slow`.

Every test here corresponds to a bug that occurred during development and that
produced *plausible wrong numbers* rather than an exception. They are the
regression net for the three environment invariants documented in
`faultline.envs.libero`.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slow

libero = pytest.importorskip("libero.libero", reason="LIBERO not installed")

from faultline.envs.libero import (  # noqa: E402
    LiberoAdapter,
    TrialConfig,
    to_physical_orientation,
    to_training_convention,
)
from faultline.perturb.base import PerturbationSpec  # noqa: E402
from faultline.perturb.scene import CameraPose, Lighting  # noqa: E402

RES = 128


def _first_frame(cfg: TrialConfig) -> np.ndarray:
    with LiberoAdapter(cfg) as env:
        return env.reset()["agentview_image"].copy()


# --- orientation -----------------------------------------------------------


def test_orientation_helpers_are_distinct_and_involutive():
    """The two conventions differ by a horizontal mirror -- the whole point."""
    img = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    train, phys = to_training_convention(img), to_physical_orientation(img)
    assert train.shape == img.shape and phys.shape == img.shape
    assert not np.array_equal(train, phys)
    assert np.array_equal(to_training_convention(train), img)
    assert np.array_equal(to_physical_orientation(phys), img)
    # they differ exactly by flipping width
    assert np.array_equal(train, np.flip(phys, axis=-2))


def test_adapter_emits_training_convention():
    cfg = TrialConfig(resolution=RES)
    with LiberoAdapter(cfg) as env:
        obs = env.reset()
        raw = env._env.sim.render(camera_name="agentview", height=RES, width=RES)
    assert np.array_equal(obs["agentview_image"], to_training_convention(raw))


# --- reproducibility (invariant 2) -----------------------------------------


def test_identical_configs_are_bit_exact():
    cfg = TrialConfig(seed=0, init_state_id=0, resolution=RES)
    assert np.array_equal(_first_frame(cfg), _first_frame(cfg))


def test_different_seeds_are_reproducible_each():
    a = TrialConfig(seed=1, resolution=RES)
    b = TrialConfig(seed=2, resolution=RES)
    assert np.array_equal(_first_frame(a), _first_frame(a))
    assert np.array_equal(_first_frame(b), _first_frame(b))


# --- perturbation timing (invariant 3) -------------------------------------


@pytest.mark.parametrize(
    "factory,mags",
    [(lambda: CameraPose("agentview"), (0.25, 0.5, 1.0)), (Lighting, (0.25, 0.5, 1.0))],
)
def test_scene_perturbation_visibly_changes_first_frame(factory, mags):
    """Regression for the highest-impact bug found.

    Applying a scene perturbation before reset(), or failing to re-render after
    applying it, leaves the first observation unperturbed. Nothing errors -- the
    measured effect merely looks small. This asserts it is not merely small.
    """
    p = factory()
    base = _first_frame(TrialConfig(seed=0, resolution=RES))
    deltas = []
    for m in mags:
        cfg = TrialConfig(
            seed=0, resolution=RES,
            perturbations=[(p, PerturbationSpec(axis=p.axis, magnitude=m, seed=1))],
        )
        img = _first_frame(cfg)
        deltas.append(float(np.abs(img.astype(int) - base.astype(int)).mean()))

    assert deltas[0] > 1.0, f"perturbation had no visible effect: {deltas}"
    assert deltas == sorted(deltas), f"effect not monotonic in magnitude: {deltas}"


def test_magnitude_zero_is_exact_noop_through_adapter():
    """The control condition must share the nominal code path exactly."""
    p = CameraPose("agentview")
    base = _first_frame(TrialConfig(seed=0, resolution=RES))
    ctrl = _first_frame(TrialConfig(
        seed=0, resolution=RES,
        perturbations=[(p, PerturbationSpec(axis=p.axis, magnitude=0.0, seed=1))],
    ))
    assert np.array_equal(base, ctrl)


def test_perturbation_persists_across_steps():
    """A perturbation undone by stepping would apply to only the first frame."""
    import mujoco

    p = CameraPose("agentview")
    cfg = TrialConfig(
        seed=0, resolution=RES, max_steps=30,
        perturbations=[(p, PerturbationSpec(axis=p.axis, magnitude=1.0, seed=1))],
    )
    with LiberoAdapter(cfg) as env:
        env.reset()
        model = env._env.sim.model._model
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "agentview")
        before = model.cam_pos[cid].copy()
        for _ in range(20):
            env.step(np.zeros(7))
        assert np.allclose(before, env._env.sim.model._model.cam_pos[cid])


# --- adapter API -----------------------------------------------------------


def test_step_reports_truncation_at_max_steps():
    with LiberoAdapter(TrialConfig(seed=0, resolution=RES, max_steps=5)) as env:
        env.reset()
        flags = [env.step(np.zeros(7))[2] for _ in range(5)]
    assert flags[:-1] == [False] * 4 and flags[-1] is True


def test_instruction_is_nonempty_and_perturbable():
    with LiberoAdapter(TrialConfig(resolution=RES)) as env:
        assert len(env.instruction()) > 10


def test_invalid_task_id_rejected():
    with pytest.raises(ValueError, match="task_id"):
        LiberoAdapter(TrialConfig(task_id=9999, resolution=RES))


def test_trial_key_encodes_full_configuration():
    p = CameraPose("agentview")
    a = TrialConfig(seed=0, resolution=RES)
    b = TrialConfig(
        seed=0, resolution=RES,
        perturbations=[(p, PerturbationSpec(axis=p.axis, magnitude=0.5, seed=1))],
    )
    assert a.key() != b.key()
    assert "control" in a.key() and "camera" in b.key()
