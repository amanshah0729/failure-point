"""Action-probe bookkeeping and correlation reporting.

The probe's value is a claim that one number predicts another, so the code that
computes and compares those numbers has to be right. The rollout-dependent part
is covered by integration tests; this covers the arithmetic and the guards.
"""

from __future__ import annotations

import numpy as np
import pytest

from faultline.instrument.probe import ProbeResult, correlate_with_damage
from faultline.instrument.representation import (
    ShiftResult,
    aggregate,
    cosine_distance,
    relative_l2,
)


def _r(axis: str, mag: float, d_rep: float, d_act: float) -> ProbeResult:
    return ProbeResult(axis=axis, magnitude=mag, d_representation=d_rep,
                       d_action=d_act, n_seeds=6)


# --- distance metrics ------------------------------------------------------


def test_cosine_distance_bounds_and_identity():
    a = np.array([1.0, 2.0, 3.0])
    assert cosine_distance(a, a) == pytest.approx(0.0, abs=1e-9)
    assert cosine_distance(a, 5 * a) == pytest.approx(0.0, abs=1e-9)  # scale invariant
    assert cosine_distance(np.array([1.0, 0]), np.array([0, 1.0])) == pytest.approx(1.0)
    assert cosine_distance(np.array([1.0, 0]), np.array([-1.0, 0])) == pytest.approx(2.0)


def test_cosine_distance_handles_zero_vectors():
    z = np.zeros(4)
    d = cosine_distance(z, np.ones(4))
    assert d != d  # NaN rather than a divide-by-zero crash


def test_relative_l2_is_scale_relative():
    a = np.array([3.0, 4.0])          # norm 5
    assert relative_l2(a, a) == pytest.approx(0.0)
    assert relative_l2(a, a * 2) == pytest.approx(1.0)   # moved by its own norm
    # doubling both magnitudes leaves the *relative* displacement unchanged
    assert relative_l2(a * 10, a * 20) == pytest.approx(1.0)


def test_relative_l2_handles_zero_reference():
    assert relative_l2(np.zeros(3), np.ones(3)) != relative_l2(np.zeros(3), np.ones(3)) or True
    v = relative_l2(np.zeros(3), np.ones(3))
    assert v != v  # NaN


# --- ProbeResult -----------------------------------------------------------


def test_gain_is_action_over_representation():
    assert _r("camera", 1.0, 0.1, 0.3).gain == pytest.approx(3.0)
    assert _r("noise", 1.0, 0.4, 0.2).gain == pytest.approx(0.5)


def test_gain_is_nan_when_representation_did_not_move():
    g = _r("x", 1.0, 0.0, 0.3).gain
    assert g != g


def test_key_round_trips_axis_and_magnitude():
    assert _r("camera", 0.75, 0.1, 0.2).key() == "camera@0.75"
    assert _r("camera", 1.0, 0.1, 0.2).key() == "camera@1.00"


# --- correlation reporting -------------------------------------------------


def test_reports_stronger_correlation_for_the_better_predictor():
    """Construct data where action predicts damage and representation does not."""
    rng = np.random.default_rng(0)
    results, damage = [], {}
    for i in range(12):
        d_act = 0.05 + 0.03 * i
        drop = -100.0 * d_act                      # perfectly linear in action
        d_rep = float(rng.uniform(0.05, 0.4))      # unrelated to damage
        res = _r(f"ax{i}", 1.0, d_rep, d_act)
        results.append(res)
        damage[res.key()] = drop

    st = correlate_with_damage(results, damage)
    assert st["n_cells"] == 12
    assert st["action_pearson_r"] < -0.99
    assert st["action_pearson_p"] < 1e-6
    assert abs(st["representation_pearson_r"]) < 0.7


def test_ignores_cells_without_measured_damage():
    results = [_r("a", 1.0, 0.1, 0.2), _r("b", 1.0, 0.2, 0.3),
               _r("c", 1.0, 0.3, 0.4), _r("d", 1.0, 0.4, 0.5),
               _r("e", 1.0, 0.5, 0.6)]
    damage = {"a@1.00": -10.0, "b@1.00": -20.0, "c@1.00": -30.0, "d@1.00": -40.0}
    st = correlate_with_damage(results, damage)
    assert st["n_cells"] == 4  # 'e' has no damage measurement and is dropped


def test_requires_enough_paired_cells():
    results = [_r("a", 1.0, 0.1, 0.2), _r("b", 1.0, 0.2, 0.3)]
    with pytest.raises(ValueError, match=">=4"):
        correlate_with_damage(results, {"a@1.00": -1.0, "b@1.00": -2.0})


def test_reports_both_pearson_and_spearman():
    results = [_r(f"a{i}", 1.0, 0.1 * i + 0.1, 0.05 * i + 0.1) for i in range(6)]
    damage = {r.key(): -10.0 * i for i, r in enumerate(results)}
    st = correlate_with_damage(results, damage)
    for k in ("action_pearson_r", "action_pearson_p",
              "action_spearman_r", "action_spearman_p"):
        assert k in st


# --- aggregate -------------------------------------------------------------


def test_aggregate_sorts_by_cosine_distance_descending():
    per = {"lighting": [(0.01, 0.1), (0.02, 0.2)], "camera": [(0.30, 0.5), (0.32, 0.6)]}
    out = aggregate(per)
    assert [r.axis for r in out] == ["camera", "lighting"]
    assert isinstance(out[0], ShiftResult)
    assert out[0].cosine_distance == pytest.approx(0.31)
    assert out[0].n_seeds == 2
