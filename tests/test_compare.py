"""Cross-model comparison logic.

The comparison is what turns "SmolVLA is fragile to camera shift" into "VLAs
are fragile to camera shift", so its failure modes matter: silently comparing
mismatched axis sets, or reporting agreement that is an artifact of ordering
rather than of the data.
"""

from __future__ import annotations

import json

import pytest

from faultline.analysis.compare import (
    load_model,
    probe_transfers,
    rank_agreement,
)


def _write(tmp_path, name, damage_by_axis, control_rate=0.7, n=30, probe=None):
    """Build a manifest + probe file whose cells match `damage_by_axis`."""
    rows = [
        {"key": f"control@0.00#{i}", "axis_name": "control", "magnitude": 0.0,
         "seed": i, "success": i < round(control_rate * n), "steps": 100}
        for i in range(n)
    ]
    for axis, drop in damage_by_axis.items():
        rate = max(0.0, min(1.0, control_rate + drop / 100.0))
        k = round(rate * n)
        rows += [
            {"key": f"{axis}@1.00#{i}", "axis_name": axis, "magnitude": 1.0,
             "seed": i, "success": i < k, "steps": 100}
            for i in range(n)
        ]
    trials = tmp_path / f"{name}_trials.jsonl"
    trials.write_text("\n".join(json.dumps(r) for r in rows))

    probe = probe or {a: 0.1 for a in damage_by_axis}
    pf = tmp_path / f"{name}_probe.json"
    pf.write_text(json.dumps([
        {"key": f"{a}@1.00", "axis": a, "magnitude": 1.0,
         "d_rep": 0.1, "d_act": v, "gain": v / 0.1}
        for a, v in probe.items()
    ]))
    return load_model(name, trials, pf)


AXES4 = {"camera": -50.0, "blur": -40.0, "texture": -10.0, "lighting": 0.0}


def test_damage_is_relative_to_each_models_own_control(tmp_path):
    """Two models with different baselines must still be comparable.

    Baselines are chosen high enough that every drop is representable; with a
    0.4 baseline a -50 point drop floors at zero and the comparison would be
    testing the clamp rather than the relative-damage logic.
    """
    a = _write(tmp_path, "a", AXES4, control_rate=0.9)
    b = _write(tmp_path, "b", AXES4, control_rate=0.7)
    da, db = a.damage(), b.damage()
    for k in AXES4:
        assert da[k] == pytest.approx(db[k], abs=6.0)


def test_identical_orderings_give_perfect_rank_agreement(tmp_path):
    a = _write(tmp_path, "a", AXES4)
    b = _write(tmp_path, "b", {k: v * 0.5 for k, v in AXES4.items()})  # same order, half size
    r = rank_agreement(a, b)
    assert r["spearman_rho"] == pytest.approx(1.0)
    assert r["worst3_identical"]


def test_reversed_orderings_give_negative_agreement(tmp_path):
    a = _write(tmp_path, "a", AXES4)
    rev = dict(zip(AXES4, list(AXES4.values())[::-1]))
    b = _write(tmp_path, "b", rev)
    r = rank_agreement(a, b)
    assert r["spearman_rho"] < 0
    assert not r["worst3_identical"]


def test_worst3_is_set_comparison_not_order_sensitive(tmp_path):
    """Swapping the top two must not count as disagreement."""
    a = _write(tmp_path, "a", {"camera": -50.0, "blur": -45.0, "noise": -30.0,
                               "texture": -5.0, "lighting": 0.0})
    b = _write(tmp_path, "b", {"camera": -45.0, "blur": -50.0, "noise": -30.0,
                               "texture": -5.0, "lighting": 0.0})
    r = rank_agreement(a, b)
    assert r["worst3_identical"]


def test_requires_enough_shared_axes(tmp_path):
    a = _write(tmp_path, "a", {"camera": -50.0, "blur": -40.0})
    b = _write(tmp_path, "b", {"camera": -50.0, "blur": -40.0})
    with pytest.raises(ValueError, match=">=4"):
        rank_agreement(a, b)


def test_only_shared_axes_are_compared(tmp_path):
    """A model missing an axis must not silently contribute a zero."""
    a = _write(tmp_path, "a", {**AXES4, "noise": -35.0})
    b = _write(tmp_path, "b", AXES4)
    r = rank_agreement(a, b)
    assert "noise" not in r["axes"]
    assert len(r["axes"]) == 4


def test_probe_transfers_detects_a_predictive_probe(tmp_path):
    """Probe values ordered like the damage should correlate strongly."""
    m = _write(tmp_path, "m", AXES4,
               probe={"camera": 0.40, "blur": 0.32, "texture": 0.12, "lighting": 0.06})
    t = probe_transfers(m)
    assert t["pearson_r"] < -0.9
    assert t["n_axes"] == 4


def test_probe_transfers_detects_a_useless_probe(tmp_path):
    """A probe unrelated to damage must not report a strong correlation."""
    m = _write(tmp_path, "m", AXES4,
               probe={"camera": 0.10, "blur": 0.40, "texture": 0.05, "lighting": 0.38})
    t = probe_transfers(m)
    assert abs(t["pearson_r"]) < 0.8


def test_probe_action_filters_by_magnitude(tmp_path):
    a = _write(tmp_path, "a", AXES4)
    a.probe["camera@0.50"] = {"key": "camera@0.50", "d_rep": 0.1, "d_act": 9.9, "gain": 99}
    assert a.probe_action(1.0)["camera"] != 9.9
