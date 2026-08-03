"""Cross-model comparison.

Every result in this repo was measured on a single policy, which makes the
obvious question whether any of it is a property of VLAs or a property of
SmolVLA. This compares two policies measured through an identical pipeline --
same environment, same perturbations, same seeds, same observation processing --
so a difference between them is attributable to the model.

Two things are compared:

  1. The fragility *ranking* over perturbation axes. If both policies rank
     geometric axes above photometric ones, the split is a property of the
     class. If the rankings disagree, it is model-specific.

  2. Whether the action probe predicts damage for both. The probe is only
     useful as a general evaluation shortcut if it works on a policy it was
     not developed against.

Rank agreement is reported with Spearman's rho over axes, which asks the right
question (do they order the axes the same way) without demanding that two
policies with different baseline success rates produce the same absolute drops.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faultline.analysis.profile import Profile, load_profile


@dataclass(frozen=True)
class ModelResult:
    """One policy's measurements, keyed identically to any other policy's."""

    name: str
    profile: Profile
    probe: dict[str, dict]  # "axis@mag" -> {"d_rep", "d_act", "gain"}

    def damage(self, magnitude: float = 1.0) -> dict[str, float]:
        """axis -> success drop in points at the given magnitude."""
        out = {}
        for c in self.profile.cells:
            if abs(c.magnitude - magnitude) < 1e-9:
                out[c.axis] = (c.rate - self.profile.control.rate) * 100
        return out

    def probe_action(self, magnitude: float = 1.0) -> dict[str, float]:
        return {
            k.split("@")[0]: v["d_act"]
            for k, v in self.probe.items()
            if abs(float(k.split("@")[1]) - magnitude) < 1e-9
        }


def load_model(name: str, trials: Path, probe: Path) -> ModelResult:
    return ModelResult(
        name=name,
        profile=load_profile(trials),
        probe={d["key"]: d for d in json.loads(Path(probe).read_text())},
    )


def rank_agreement(a: ModelResult, b: ModelResult, magnitude: float = 1.0) -> dict:
    """Do two policies order the perturbation axes the same way?"""
    from scipy.stats import spearmanr

    da, db = a.damage(magnitude), b.damage(magnitude)
    shared = sorted(set(da) & set(db))
    if len(shared) < 4:
        raise ValueError(f"need >=4 shared axes, got {len(shared)}: {shared}")

    xa = np.array([da[k] for k in shared])
    xb = np.array([db[k] for k in shared])
    rho, p = spearmanr(xa, xb)

    order_a = [k for k in sorted(shared, key=lambda k: da[k])]
    order_b = [k for k in sorted(shared, key=lambda k: db[k])]
    return {
        "axes": shared,
        "spearman_rho": float(rho),
        "spearman_p": float(p),
        f"{a.name}_worst3": order_a[:3],
        f"{b.name}_worst3": order_b[:3],
        "worst3_identical": set(order_a[:3]) == set(order_b[:3]),
        f"{a.name}_damage": {k: round(da[k], 1) for k in shared},
        f"{b.name}_damage": {k: round(db[k], 1) for k in shared},
    }


def probe_transfers(model: ModelResult, magnitude: float = 1.0) -> dict:
    """Does the action probe predict this model's damage?"""
    from scipy.stats import pearsonr, spearmanr

    dmg, act = model.damage(magnitude), model.probe_action(magnitude)
    shared = sorted(set(dmg) & set(act))
    if len(shared) < 4:
        raise ValueError(f"need >=4 shared axes, got {len(shared)}")
    x = np.array([act[k] for k in shared])
    y = np.array([dmg[k] for k in shared])
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return {
        "model": model.name, "n_axes": len(shared),
        "pearson_r": float(pr), "pearson_p": float(pp),
        "spearman_rho": float(sr), "spearman_p": float(sp),
    }


def format_comparison(a: ModelResult, b: ModelResult, magnitude: float = 1.0) -> str:
    ra = rank_agreement(a, b, magnitude)
    da, db = a.damage(magnitude), b.damage(magnitude)
    axes = sorted(ra["axes"], key=lambda k: da[k])

    lines = [
        f"Control: {a.name} {a.profile.control.rate:.0%} "
        f"({a.profile.control.successes}/{a.profile.control.n})   |   "
        f"{b.name} {b.profile.control.rate:.0%} "
        f"({b.profile.control.successes}/{b.profile.control.n})",
        "",
        f"{'axis':12s}{a.name:>14s}{b.name:>14s}",
        "-" * 40,
    ]
    for k in axes:
        lines.append(f"{k:12s}{da[k]:>13.0f}{db[k]:>14.0f}")
    lines += [
        "",
        f"rank agreement (Spearman): rho={ra['spearman_rho']:+.2f} p={ra['spearman_p']:.3f}",
        f"worst-3 identical: {ra['worst3_identical']}",
        f"  {a.name}: {ra[f'{a.name}_worst3']}",
        f"  {b.name}: {ra[f'{b.name}_worst3']}",
    ]
    for m in (a, b):
        try:
            t = probe_transfers(m, magnitude)
            lines.append(
                f"action probe on {m.name}: r={t['pearson_r']:+.2f} "
                f"(p={t['pearson_p']:.3f}, n={t['n_axes']} axes)"
            )
        except (ValueError, KeyError) as e:
            lines.append(f"action probe on {m.name}: unavailable ({e})")
    return "\n".join(lines)


# --- N-model comparison ----------------------------------------------------


def pairwise_discrimination(models: dict, magnitude: float = 1.0) -> dict:
    """For every pair of models, how well does each axis separate them?

    With two models a single comparison can only say "these differ". With
    three, the *pattern* of which pairs differ on which axes is informative:
    if two policies that share a property (e.g. no pretrained visual backbone)
    resemble each other and both differ from a third that has it, that isolates
    the property far better than any single pairwise test.

    `models` maps name -> ModelResult. Returns per-pair, per-axis effect sizes
    and Fisher p-values, plus the nominal comparison for reference.
    """
    from itertools import combinations

    from scipy.stats import fisher_exact
    from statsmodels.stats.proportion import proportion_effectsize

    names = sorted(models)
    out: dict = {"models": names, "pairs": {}}

    for a, b in combinations(names, 2):
        ma, mb = models[a], models[b]
        entry: dict = {}

        # nominal: the benchmark score comparison
        ca, cb = ma.profile.control, mb.profile.control
        entry["nominal"] = {
            a: ca.rate, b: cb.rate,
            "effect_size": abs(proportion_effectsize(ca.rate, cb.rate)),
            "p": float(fisher_exact([[ca.successes, ca.n - ca.successes],
                                     [cb.successes, cb.n - cb.successes]])[1]),
        }

        da, db = ma.damage(magnitude), mb.damage(magnitude)
        ra = {c.axis: c for c in ma.profile.cells if abs(c.magnitude - magnitude) < 1e-9}
        rb = {c.axis: c for c in mb.profile.cells if abs(c.magnitude - magnitude) < 1e-9}
        for ax in sorted(set(ra) & set(rb)):
            ca_, cb_ = ra[ax], rb[ax]
            entry[ax] = {
                a: ca_.rate, b: cb_.rate,
                "effect_size": abs(proportion_effectsize(ca_.rate, cb_.rate)),
                "p": float(fisher_exact([[ca_.successes, ca_.n - ca_.successes],
                                         [cb_.successes, cb_.n - cb_.successes]])[1]),
                "damage_gap_pts": round(da[ax] - db[ax], 1),
            }
        out["pairs"][f"{a}|{b}"] = entry
    return out


def profile_similarity(models: dict, magnitude: float = 1.0) -> dict:
    """Correlation between models' per-axis damage profiles.

    Answers "do these two policies break in the same way", separately from
    "does one score higher". Two policies can have very different success rates
    while degrading along the same axes, or vice versa.
    """
    from itertools import combinations

    from scipy.stats import pearsonr, spearmanr

    names = sorted(models)
    dmg = {n: models[n].damage(magnitude) for n in names}
    shared = sorted(set.intersection(*[set(d) for d in dmg.values()]))
    out: dict = {"axes": shared, "pairs": {}}
    for a, b in combinations(names, 2):
        x = [dmg[a][k] for k in shared]
        y = [dmg[b][k] for k in shared]
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        out["pairs"][f"{a}|{b}"] = {
            "pearson_r": float(pr), "pearson_p": float(pp),
            "spearman_rho": float(sr), "spearman_p": float(sp),
            "mean_abs_gap_pts": float(np.mean([abs(dmg[a][k] - dmg[b][k]) for k in shared])),
        }
    return out
