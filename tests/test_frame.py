"""Rigid-alignment analysis.

The frame test reports a negative result, which makes its correctness more
important rather than less: a broken Kabsch fit would produce low explained
fractions for every axis and manufacture exactly the null that was observed.
These tests pin it against cases with known answers.
"""

from __future__ import annotations

import numpy as np
import pytest

from faultline.analysis.frame import (
    FrameFit,
    compare_trajectories,
    kabsch_rigid,
    summarize,
)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _helix(n: int = 60) -> np.ndarray:
    t = np.linspace(0, 3 * np.pi, n)
    return np.stack([np.cos(t), np.sin(t), t / 6], axis=1)


# --- Kabsch ----------------------------------------------------------------


def test_recovers_a_known_rotation_and_translation():
    P = _helix()
    R_true = _rotation(np.array([0.3, -0.5, 1.0]), 0.7)
    t_true = np.array([0.4, -1.2, 0.05])
    Q = (R_true @ P.T).T + t_true

    R, t = kabsch_rigid(P, Q)
    np.testing.assert_allclose(R, R_true, atol=1e-8)
    np.testing.assert_allclose(t, t_true, atol=1e-8)


def test_returns_a_proper_rotation_not_a_reflection():
    """A mirrored trajectory is not a plausible frame error and must not fit."""
    P = _helix()
    Q = P.copy()
    Q[:, 0] *= -1  # reflection
    R, _ = kabsch_rigid(P, Q)
    assert np.linalg.det(R) > 0


def test_identity_for_identical_inputs():
    P = _helix()
    R, t = kabsch_rigid(P, P)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(t, np.zeros(3), atol=1e-8)


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        kabsch_rigid(np.zeros((10, 3)), np.zeros((9, 3)))
    with pytest.raises(ValueError):
        kabsch_rigid(np.zeros((10, 2)), np.zeros((10, 2)))


# --- compare_trajectories --------------------------------------------------


def test_pure_frame_error_is_almost_fully_explained():
    """The positive control: a rotated copy must score near 1.0.

    If this failed, the observed null across all axes would be an artifact.
    """
    C = _helix()
    R = _rotation(np.array([0.0, 0.0, 1.0]), 0.6)
    P = (R @ C.T).T + np.array([0.2, 0.1, 0.0])
    fit = compare_trajectories(C, P, "camera", 0)
    assert fit is not None
    assert fit.explained > 0.97


def test_unrelated_motion_is_poorly_explained():
    """The negative control: independent noise must not align."""
    rng = np.random.default_rng(0)
    C = _helix()
    P = rng.normal(scale=1.0, size=C.shape)
    fit = compare_trajectories(C, P, "noise", 0)
    assert fit is not None
    assert fit.explained < 0.9


def test_scale_change_is_not_absorbed():
    """Scale is deliberately not fitted.

    A collapsed, barely-moving trajectory must not align onto a large one and
    score as 'same plan' -- that is the exact failure mode the test must
    distinguish.
    """
    C = _helix()
    P = C * 0.1
    fit = compare_trajectories(C, P, "camera", 0)
    assert fit is not None
    assert fit.explained < 0.8


def test_handles_differing_lengths_via_resampling():
    """Same path, different sampling density -> resampling makes them coincide.

    The pair is then degenerate by construction: raw residual is ~0.1% of the
    path extent, so `explained` would be a ratio of two near-zero numbers.
    The guard must catch it rather than contributing noise to an average.
    """
    C = _helix(80)
    P = _helix(37)
    fit = compare_trajectories(C, P, "camera", 0)
    assert fit is not None and fit.n_points == 60
    assert fit.residual_raw < 0.01 * fit.scale
    assert fit.is_degenerate
    assert fit.explained != fit.explained  # NaN


def test_degeneracy_guard_excludes_near_identical_pairs():
    """A pair that differs only by float noise must not report a fraction."""
    C = _helix()
    fit = compare_trajectories(C, C + 1e-9, "camera", 0)
    assert fit is not None and fit.is_degenerate and fit.explained != fit.explained


def test_genuinely_rotated_pair_is_not_degenerate():
    """The guard must not swallow the signal it is meant to protect."""
    C = _helix()
    R = _rotation(np.array([0.0, 0.0, 1.0]), 0.6)
    fit = compare_trajectories(C, (R @ C.T).T, "camera", 0)
    assert fit is not None and not fit.is_degenerate and fit.explained > 0.97


def test_returns_none_on_degenerate_input():
    assert compare_trajectories(np.zeros((3, 3)), np.zeros((3, 3)), "a", 0) is None
    assert compare_trajectories(np.zeros((20, 2)), np.zeros((20, 2)), "a", 0) is None


def test_explained_is_nan_when_trajectories_coincide():
    f = FrameFit(axis="a", seed=0, residual_raw=0.0, residual_aligned=0.0, n_points=60, scale=1.0)
    assert f.explained != f.explained  # NaN


# --- summarize -------------------------------------------------------------


def test_summarize_orders_by_explained_and_drops_nans():
    fits = [
        FrameFit("camera", 0, 1.0, 0.1, 60, 1.0),   # 0.9
        FrameFit("camera", 1, 1.0, 0.3, 60, 1.0),   # 0.7
        FrameFit("noise", 0, 1.0, 0.8, 60, 1.0),    # 0.2
        FrameFit("noise", 1, 0.0, 0.0, 60, 1.0),    # degenerate, must be dropped
    ]
    s = summarize(fits)
    assert list(s) == ["camera", "noise"]
    assert s["camera"]["n"] == 2
    assert s["noise"]["n"] == 1
    assert s["camera"]["explained_mean"] == pytest.approx(0.8)
