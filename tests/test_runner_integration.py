"""TrialRunner reproducibility, against a real env and policy.

Marked slow: loads a checkpoint (~15s) plus a simulator.

The order-independence test guards a bug that made every sweep result
irreproducible: LeRobot's LiberoEnv advances `init_state_id` on every reset and
never resets it, so a trial's scene depended on how many resets the process had
already done. A resumed sweep therefore sampled different scenes than a
single-pass one, and no individual trial could be reproduced in isolation.
Nothing errored -- results were simply noisier and unrepeatable.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slow

pytest.importorskip("libero.libero", reason="LIBERO not installed")

from faultline.perturb.base import PerturbationSpec  # noqa: E402
from faultline.perturb.scene import CameraPose  # noqa: E402
from faultline.sweep.runner import TrialRunner  # noqa: E402

STEPS = 40


@pytest.fixture(scope="module")
def runner():
    r = TrialRunner(n_action_steps=20, max_steps=STEPS)
    yield r
    r.close()


def test_policy_resolved_from_checkpoint(runner):
    """The runner must not hardcode a policy class."""
    assert runner.policy_type == "smolvla"
    assert runner.chunk_capture_ok


def test_trial_is_order_independent(runner):
    """(axis, magnitude, seed) must fully determine a trial.

    Running an unrelated seed in between must not change the result.
    """
    a = runner.run(seed=1, label="control")
    runner.run(seed=5, label="control")          # interleaved, must not matter
    b = runner.run(seed=1, label="control")

    assert a.steps == b.steps
    assert a.success == b.success
    np.testing.assert_allclose(a.actions, b.actions, atol=0, rtol=0)
    np.testing.assert_allclose(a.eef_pos, b.eef_pos, atol=0, rtol=0)


def test_distinct_seeds_give_distinct_scenes(runner):
    """If seeds collapsed to one scene, n=30 would be n=1 repeated."""
    a = runner.run(seed=1, label="control")
    b = runner.run(seed=5, label="control")
    assert not np.allclose(a.eef_pos[0], b.eef_pos[0])


def test_trace_arrays_are_step_aligned(runner):
    t = runner.run(seed=2, label="control")
    assert len(t.actions) == t.steps
    assert len(t.eef_pos) == t.steps
    assert len(t.gripper) == t.steps
    assert t.actions.shape[1] == 7


def test_control_label_and_axis_recorded(runner):
    t = runner.run(seed=3, label="control")
    assert t.axis == "control" and t.magnitude == 0.0
    s = t.summary()
    assert set(s) >= {"success", "steps", "axis", "magnitude", "seed", "eef_path_len"}


def test_perturbation_recorded_in_trace(runner):
    p = CameraPose("agentview")
    spec = PerturbationSpec(axis=p.axis, magnitude=0.75, seed=4)
    t = runner.run(perturbations=[(p, spec)], seed=4, label="camera@0.75")
    assert t.axis == "camera" and t.magnitude == pytest.approx(0.75)


def test_perturbed_trial_differs_from_control(runner):
    """A perturbation that changed nothing would silently produce a null result."""
    p = CameraPose("agentview")
    ctrl = runner.run(seed=6, label="control")
    pert = runner.run(
        perturbations=[(p, PerturbationSpec(axis=p.axis, magnitude=1.0, seed=6))],
        seed=6, label="camera@1.0",
    )
    n = min(len(ctrl.actions), len(pert.actions))
    assert not np.allclose(ctrl.actions[:n], pert.actions[:n])
