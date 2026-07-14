"""Analysis-layer correctness.

The onset detector and the statistics are where a subtle error would be least
visible: both produce plausible-looking numbers regardless of whether they are
right. These tests pin the behaviour against cases with known answers.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from faultline.analysis.onset import (
    ControlEnvelope,
    OnsetComparison,
    detect_onset,
)
from faultline.analysis.profile import load_profile, wilson_interval


# --- control envelope ------------------------------------------------------


def _flat_control(n: int = 20, rng_seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    return [1.0 + 0.1 * rng.standard_normal(int(rng.integers(80, 100))) for _ in range(n)]


def test_envelope_requires_traces():
    with pytest.raises(ValueError):
        ControlEnvelope.from_traces([])


def test_envelope_marks_undersupported_timesteps_invalid():
    """Late timesteps reached by few rollouts must not be trusted."""
    series = [np.ones(10), np.ones(50)]
    env = ControlEnvelope.from_traces(series, min_support=2)
    assert env.valid[:10].all()
    assert not env.valid[20:].any()


def test_envelope_std_is_floored():
    """A degenerate zero-variance step would make every deviation infinite."""
    env = ControlEnvelope.from_traces([np.ones(20), np.ones(20), np.ones(20)])
    assert (env.std > 0).all()
    assert np.isfinite(env.z(np.ones(20))).any()


# --- onset detection -------------------------------------------------------


def test_detects_sustained_ramp():
    env = ControlEnvelope.from_traces(_flat_control())
    rng = np.random.default_rng(99)
    series = 1.0 + 0.1 * rng.standard_normal(90)
    series[40:] += np.linspace(0, 2.0, 50)
    onset = detect_onset(series, env, threshold=2.5, persistence=5, direction="up")
    assert onset is not None and 40 <= onset <= 55


def test_clean_control_does_not_fire():
    env = ControlEnvelope.from_traces(_flat_control())
    rng = np.random.default_rng(7)
    assert detect_onset(1.0 + 0.1 * rng.standard_normal(90), env, direction="up") is None


def test_isolated_spike_is_suppressed_by_persistence():
    """A single frame at 10x must not register as failure onset.

    Uses a noiseless baseline so the only excursion in the series is the spike;
    with sampled noise, an unrelated point can cross the threshold first at
    persistence=1 and obscure what is being tested.
    """
    env = ControlEnvelope.from_traces(_flat_control())
    series = np.ones(90)
    series[50] = 10.0
    assert detect_onset(series, env, persistence=5, direction="up") is None
    # persistence=1 fires on the same spike -- confirming the guard is what suppressed it
    assert detect_onset(series, env, persistence=1, direction="up") == 50


def test_direction_guard():
    env = ControlEnvelope.from_traces(_flat_control())
    rng = np.random.default_rng(11)
    series = 1.0 + 0.1 * rng.standard_normal(90)
    series[40:] -= 3.0
    assert detect_onset(series, env, direction="up") is None
    down = detect_onset(series, env, direction="down")
    assert down is not None and 38 <= down <= 46


def test_invalid_arguments_rejected():
    env = ControlEnvelope.from_traces(_flat_control())
    with pytest.raises(ValueError):
        detect_onset(np.ones(10), env, persistence=0)
    with pytest.raises(ValueError):
        detect_onset(np.ones(10), env, direction="sideways")


def test_series_shorter_than_persistence_returns_none():
    env = ControlEnvelope.from_traces(_flat_control())
    assert detect_onset(np.ones(3), env, persistence=5) is None


# --- onset comparison ------------------------------------------------------


def test_onset_gap_sign_is_meaningful():
    lead = OnsetComparison("s", internal_onset=30, behavioral_onset=45, episode_length=90)
    assert lead.onset_gap == 15 and lead.is_predictive
    assert "leads" in lead.summary()

    lag = OnsetComparison("s", internal_onset=60, behavioral_onset=45, episode_length=90)
    assert lag.onset_gap == -15 and not lag.is_predictive
    assert "lags" in lag.summary()

    same = OnsetComparison("s", internal_onset=45, behavioral_onset=45, episode_length=90)
    assert same.onset_gap == 0 and not same.is_predictive
    assert "coincides" in same.summary()


def test_onset_gap_is_none_when_either_side_missing():
    for a, b in [(None, 10), (10, None), (None, None)]:
        c = OnsetComparison("s", internal_onset=a, behavioral_onset=b, episode_length=50)
        assert c.onset_gap is None and not c.is_predictive
        assert "no comparison" in c.summary()


# --- statistics ------------------------------------------------------------


def test_wilson_interval_bounds_and_containment():
    for s, n in [(0, 10), (1, 10), (5, 10), (10, 10), (20, 30)]:
        lo, hi = wilson_interval(s, n)
        assert 0.0 <= lo <= hi <= 1.0
        assert lo <= s / n <= hi


def test_wilson_never_exceeds_unit_interval_at_extremes():
    """The normal approximation fails here; Wilson must not."""
    assert wilson_interval(0, 5)[0] == 0.0
    assert wilson_interval(5, 5)[1] == 1.0


def test_wilson_narrows_with_sample_size():
    wide = wilson_interval(5, 10)
    narrow = wilson_interval(50, 100)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_wilson_handles_zero_n():
    assert wilson_interval(0, 0) == (0.0, 1.0)


# --- profile loading -------------------------------------------------------


def _write_manifest(tmp_path, rows):
    p = tmp_path / "trials.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def _row(axis, mag, seed, success, steps=100):
    return {
        "key": f"{axis}@{mag:.2f}#{seed}", "axis_name": axis, "magnitude": mag,
        "seed": seed, "success": success, "steps": steps,
    }


def test_load_profile_requires_control(tmp_path):
    m = _write_manifest(tmp_path, [_row("camera", 1.0, i, False) for i in range(3)])
    with pytest.raises(ValueError, match="control"):
        load_profile(m)


def test_load_profile_buckets_and_ranks(tmp_path):
    rows = [_row("control", 0.0, i, i < 8) for i in range(10)]          # 80%
    rows += [_row("camera", 1.0, i, i < 1) for i in range(10)]           # 10%
    rows += [_row("lighting", 1.0, i, i < 8) for i in range(10)]         # 80%
    p = load_profile(_write_manifest(tmp_path, rows))

    assert p.control.rate == pytest.approx(0.8)
    assert p.ranked()[0][0] == "camera"
    assert p.fragility("camera") == pytest.approx(0.7)
    assert p.fragility("lighting") == pytest.approx(0.0)


def test_significant_drop_is_conservative(tmp_path):
    rows = [_row("control", 0.0, i, i < 8) for i in range(10)]
    rows += [_row("camera", 1.0, i, False) for i in range(10)]           # 0%
    rows += [_row("noise", 1.0, i, i < 6) for i in range(10)]            # 60%
    p = load_profile(_write_manifest(tmp_path, rows))
    by = {c.axis: c for c in p.cells}
    assert p.significant_drop(by["camera"])
    assert not p.significant_drop(by["noise"])


def test_holm_correction_is_monotone_and_weaker_than_raw(tmp_path):
    rows = [_row("control", 0.0, i, i < 20) for i in range(30)]
    for axis, k in [("camera", 3), ("noise", 12), ("blur", 14), ("texture", 18)]:
        rows += [_row(axis, 1.0, i, i < k) for i in range(30)]
    p = load_profile(_write_manifest(tmp_path, rows))
    pv = p.pvalues()

    for v in pv.values():
        assert v["p_holm"] >= v["p_raw"] - 1e-12      # correction never strengthens
        assert 0.0 <= v["p_holm"] <= 1.0
    # sorting by raw p must not reorder holm p (monotonicity of the step-down)
    ordered = sorted(pv.values(), key=lambda v: v["p_raw"])
    holm = [v["p_holm"] for v in ordered]
    assert holm == sorted(holm)
    # the strongest effect should still survive
    assert pv[("camera", 1.0)]["significant"]
