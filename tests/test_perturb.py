"""Perturbation invariants.

These encode the properties the sweep depends on. Two of them caught real bugs
during development and would have silently corrupted every result:

  - `magnitude 0.0 is an exact no-op`: without it, the control condition is not
    actually a control.
  - `perturbations must change the rendered scene`: a perturbation applied at
    the wrong lifecycle stage is discarded by reset() and produces no error,
    only a suspiciously small effect.
"""

from __future__ import annotations

import numpy as np
import pytest

from faultline.perturb.base import Axis, BasePerturbation, PerturbationSpec
from faultline.perturb.scene import CameraPose, Lighting, Texture
from faultline.perturb.sensor import Brightness, GaussianNoise, MotionBlur

SENSOR_PERTURBATIONS = [GaussianNoise, Brightness, MotionBlur]
SCENE_PERTURBATIONS = [lambda: CameraPose("agentview"), Lighting, Texture]


@pytest.fixture
def image() -> np.ndarray:
    return (np.random.default_rng(0).random((48, 48, 3)) * 255).astype(np.uint8)


@pytest.fixture
def obs(image: np.ndarray) -> dict:
    return {"agentview_image": image, "robot0_eef_pos": np.zeros(3)}


# --- PerturbationSpec ------------------------------------------------------


def test_magnitude_must_be_normalized():
    for bad in (-0.01, 1.01, 5.0):
        with pytest.raises(ValueError, match="normalized"):
            PerturbationSpec(axis=Axis.CAMERA, magnitude=bad)


def test_control_flag_only_at_zero():
    assert PerturbationSpec(axis=Axis.CAMERA, magnitude=0.0).is_control
    assert not PerturbationSpec(axis=Axis.CAMERA, magnitude=0.001).is_control


def test_spec_key_is_stable_and_distinguishing():
    a = PerturbationSpec(axis=Axis.CAMERA, magnitude=0.5, seed=1)
    assert a.key() == PerturbationSpec(axis=Axis.CAMERA, magnitude=0.5, seed=1).key()
    assert a.key() != a.at(0.75).key()
    assert a.key() != PerturbationSpec(axis=Axis.CAMERA, magnitude=0.5, seed=2).key()
    assert a.key() != PerturbationSpec(axis=Axis.LIGHTING, magnitude=0.5, seed=1).key()


def test_at_preserves_everything_but_magnitude():
    a = PerturbationSpec(axis=Axis.SENSOR, magnitude=0.2, seed=7, params={"k": 1})
    b = a.at(0.9)
    assert (b.axis, b.seed, b.params) == (a.axis, a.seed, a.params)
    assert b.magnitude == 0.9


def test_rng_differs_across_axes_at_same_seed():
    """Two axes at one seed must not draw correlated samples.

    Otherwise a combined-axis sweep silently couples its perturbations.
    """
    class A(BasePerturbation):
        axis = Axis.CAMERA

    class B(BasePerturbation):
        axis = Axis.LIGHTING

    spec_a = PerturbationSpec(axis=Axis.CAMERA, seed=3)
    spec_b = PerturbationSpec(axis=Axis.LIGHTING, seed=3)
    assert not np.allclose(A().rng(spec_a).normal(size=8), B().rng(spec_b).normal(size=8))


def test_base_perturbation_hooks_are_identity():
    """A subclass overriding one stage must not accidentally alter others."""
    class Noop(BasePerturbation):
        axis = Axis.SENSOR

    p, spec = Noop(), PerturbationSpec(axis=Axis.SENSOR, magnitude=1.0)
    o = {"agentview_image": np.ones((4, 4, 3), np.uint8)}
    assert p.modify_observation(o, spec) is o
    assert p.modify_instruction("pick it up", spec) == "pick it up"
    st = np.arange(5.0)
    assert np.array_equal(p.modify_init_state(st, spec), st)
    args = {"a": 1}
    assert p.modify_env_args(args, spec) == args


# --- sensor perturbations --------------------------------------------------


@pytest.mark.parametrize("cls", SENSOR_PERTURBATIONS)
def test_sensor_control_is_exact_noop(cls, obs):
    p = cls()
    out = p.modify_observation(obs, PerturbationSpec(axis=p.axis, magnitude=0.0, seed=1))
    assert np.array_equal(out["agentview_image"], obs["agentview_image"])


@pytest.mark.parametrize("cls", SENSOR_PERTURBATIONS)
def test_sensor_changes_image_preserves_shape_dtype(cls, obs):
    p = cls()
    out = p.modify_observation(obs, PerturbationSpec(axis=p.axis, magnitude=1.0, seed=1))
    img, src = out["agentview_image"], obs["agentview_image"]
    assert img.shape == src.shape and img.dtype == src.dtype
    assert not np.array_equal(img, src)


@pytest.mark.parametrize("cls", SENSOR_PERTURBATIONS)
def test_sensor_leaves_non_image_entries_untouched(cls, obs):
    p = cls()
    out = p.modify_observation(obs, PerturbationSpec(axis=p.axis, magnitude=1.0, seed=1))
    assert np.array_equal(out["robot0_eef_pos"], obs["robot0_eef_pos"])


@pytest.mark.parametrize("cls", SENSOR_PERTURBATIONS)
def test_sensor_is_deterministic_across_instances(cls, obs):
    spec = PerturbationSpec(axis=cls().axis, magnitude=0.6, seed=11)
    a = cls().modify_observation(obs, spec)["agentview_image"]
    b = cls().modify_observation(obs, spec)["agentview_image"]
    assert np.array_equal(a, b)


def test_blur_matches_naive_box_filter():
    """Prefix-sum blur must equal the obvious implementation it replaces."""
    rng = np.random.default_rng(5)
    f = rng.random((24, 24, 3)).astype(np.float32)
    k, axis = 9, 0
    pad = k // 2
    padded = np.pad(f, [(pad, pad) if a == axis else (0, 0) for a in range(3)], mode="edge")
    naive = np.stack(
        [padded[i:i + k].mean(axis=0) for i in range(f.shape[0])], axis=0
    )

    obs = {"image": f}
    out = MotionBlur().modify_observation(
        obs, PerturbationSpec(axis=Axis.SENSOR, magnitude=1.0, seed=0)
    )["image"]
    # direction is seed-chosen; accept whichever axis, compare against matching naive
    if not np.allclose(out, naive, atol=1e-5):
        padded_w = np.pad(f, [(pad, pad) if a == 1 else (0, 0) for a in range(3)], mode="edge")
        naive_w = np.stack(
            [padded_w[:, i:i + k].mean(axis=1) for i in range(f.shape[1])], axis=1
        )
        assert np.allclose(out, naive_w, atol=1e-5)


def test_blur_reduces_variance():
    rng = np.random.default_rng(1)
    noisy = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    out = MotionBlur().modify_observation(
        {"image": noisy}, PerturbationSpec(axis=Axis.SENSOR, magnitude=1.0, seed=2)
    )["image"]
    assert out.std() < noisy.std()


def test_noise_magnitude_is_monotonic(obs):
    p = GaussianNoise()
    src = obs["agentview_image"].astype(int)
    deltas = [
        np.abs(
            p.modify_observation(obs, PerturbationSpec(axis=p.axis, magnitude=m, seed=4))[
                "agentview_image"
            ].astype(int) - src
        ).mean()
        for m in (0.25, 0.5, 1.0)
    ]
    assert deltas[0] < deltas[1] < deltas[2]


@pytest.mark.parametrize("cls", SENSOR_PERTURBATIONS)
def test_describe_mentions_physical_units(cls):
    text = cls().describe(PerturbationSpec(axis=cls().axis, magnitude=1.0, seed=0))
    assert text and any(ch.isdigit() for ch in text)


# --- scene perturbations (no simulator needed) -----------------------------


@pytest.mark.parametrize("factory", SCENE_PERTURBATIONS)
def test_scene_control_does_not_touch_model(factory):
    """magnitude 0 must return before any model mutation."""
    p = factory()

    class Boom:
        def __getattr__(self, name):
            raise AssertionError(f"control perturbation touched sim.{name}")

    p.modify_sim(Boom(), PerturbationSpec(axis=p.axis, magnitude=0.0, seed=0))


@pytest.mark.parametrize("factory", SCENE_PERTURBATIONS)
def test_scene_declares_axis_and_describe(factory):
    p = factory()
    assert isinstance(p.axis, Axis)
    assert p.describe(PerturbationSpec(axis=p.axis, magnitude=0.5, seed=0))


# --- language ablation -------------------------------------------------------
# These guard the failure mode the ablation exists to avoid: a perturbation that
# silently does nothing is indistinguishable from a policy that is invariant to
# it, and would be reported as robustness.


def test_language_dropout_removes_instruction():
    from faultline.perturb.base import Axis, PerturbationSpec
    from faultline.perturb.language import LanguageDropout

    p = LanguageDropout()
    text = "pick up the black bowl"
    assert p.modify_instruction(text, PerturbationSpec(axis=Axis.LANGUAGE, magnitude=1.0)) == ""
    # magnitude 0.0 must be an exact no-op, like every other axis
    assert p.modify_instruction(text, PerturbationSpec(axis=Axis.LANGUAGE, magnitude=0.0)) == text


def test_language_hook_is_wired_into_the_runner():
    """The hook existed for months without being called by `runner.run`."""
    from faultline.perturb.base import Axis, PerturbationSpec
    from faultline.perturb.language import LanguageDropout
    from faultline.perturb.sensor import GaussianNoise
    from faultline.sweep.runner import TrialRunner

    drop = PerturbationSpec(axis=Axis.LANGUAGE, magnitude=1.0)
    obs = {"task": ["pick up the black bowl"]}

    assert TrialRunner._apply_language(LanguageDropout(), drop, dict(obs))["task"] == [""]
    # a non-language perturbation must leave the instruction alone
    assert TrialRunner._apply_language(GaussianNoise(), drop, dict(obs))["task"] == obs["task"]


def test_language_hook_raises_when_no_instruction_present():
    """Silently skipping would look exactly like language invariance."""
    import pytest

    from faultline.perturb.base import Axis, PerturbationSpec
    from faultline.perturb.language import LanguageDropout
    from faultline.sweep.runner import TrialRunner

    with pytest.raises(KeyError):
        TrialRunner._apply_language(
            LanguageDropout(), PerturbationSpec(axis=Axis.LANGUAGE, magnitude=1.0), {}
        )


class TestCrossProcessDeterminism:
    """M8: seeded perturbation streams must survive leaving the interpreter.

    These need a subprocess. `BasePerturbation.rng` was seeded from
    `hash((axis, seed))`, and Python salts `str.__hash__` per interpreter, so
    the stream was constant within a process and different in the next. Every
    in-process determinism check in this suite passed throughout, because they
    all build two objects inside one interpreter and compare them -- which is
    exactly the property that was never in doubt.

    A sweep is not one process. It is resumed, it is re-run, and GR00T is
    evaluated in a second virtual environment.
    """

    @staticmethod
    def _elsewhere(expr: str) -> str:
        import subprocess
        import sys

        out = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, 'src')\n"
             "import numpy as np\n"
             "from faultline.perturb.base import Axis, PerturbationSpec\n"
             "from faultline.perturb.scene import CameraPose, Lighting, Texture\n"
             "from faultline.perturb.sensor import Brightness\n"
             f"print({expr})"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()

    def test_builtin_hash_is_salted(self):
        """Documents the mechanism. If this fails, CPython changed."""
        import subprocess
        import sys

        got = subprocess.run([sys.executable, "-c", 'print(hash(("camera", 0)))'],
                             capture_output=True, text=True, check=True).stdout.strip()
        assert got != str(hash(("camera", 0)))

    def test_camera_direction_is_stable_across_processes(self):
        spec = PerturbationSpec(axis=Axis.CAMERA, magnitude=0.5, seed=0)
        here = np.round(CameraPose().rng(spec).normal(size=3), 10).tolist()
        there = self._elsewhere(
            "[round(x, 10) for x in CameraPose().rng("
            "PerturbationSpec(axis=Axis.CAMERA, magnitude=0.5, seed=0)"
            ").normal(size=3).tolist()]")
        assert str(here) == there

    def test_brightness_sign_is_stable_across_processes(self):
        """The sign decides whether the image is brightened or darkened, so a
        drifting draw means two policies were compared under opposite
        perturbations at the same nominal magnitude."""
        spec = PerturbationSpec(axis=Axis.SENSOR, magnitude=0.5, seed=0)
        here = Brightness().rng(spec).random() > 0.5
        there = self._elsewhere(
            "Brightness().rng(PerturbationSpec("
            "axis=Axis.SENSOR, magnitude=0.5, seed=0)).random() > 0.5")
        assert str(here) == there

    @pytest.mark.parametrize("cls", [CameraPose, Lighting, Texture])
    def test_axes_still_draw_independent_streams(self, cls):
        """The property the original hash-based seed was reaching for."""
        p = cls()
        a = p.rng(PerturbationSpec(axis=p.axis, magnitude=0.5, seed=0)).normal(size=4)
        b = p.rng(PerturbationSpec(axis=p.axis, magnitude=0.5, seed=1)).normal(size=4)
        assert not np.allclose(a, b)

    def test_same_spec_repeats_within_a_process(self):
        spec = PerturbationSpec(axis=Axis.CAMERA, magnitude=0.5, seed=3)
        assert np.allclose(CameraPose().rng(spec).normal(size=4),
                           CameraPose().rng(spec).normal(size=4))
