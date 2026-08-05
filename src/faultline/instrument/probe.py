"""Single-frame action probe.

Rollout-based robustness measurement is expensive: ~30 episodes per cell to get
a usable success rate. This measures, from a single forward pass, how far a
perturbation moves the policy's *predicted action* — and that quantity predicts
the rollout result (r = -0.80 across 24 cells on SmolVLA, leave-one-axis-out
MAE 8.7 points vs a 14.0-point baseline).

Why action space rather than representation space. An earlier version compared
vision-encoder embeddings and found no relationship with behavioural damage
(r = -0.40, p = 0.43). The flaw is that embedding distance is isotropic while
the action head is not: some directions carry task-critical information and
others carry almost none, so a large displacement along an irrelevant direction
is harmless while a small one along a critical direction is fatal. Measuring in
action space weights each direction by how much it actually changes behaviour.

The flow-matching noise is pinned per comparison, so the measured action delta
reflects the observation change rather than the sampler.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from faultline.instrument.representation import capture_vision_features, relative_l2
from faultline.perturb.base import PerturbationSpec


@dataclass
class ProbeResult:
    axis: str
    magnitude: float
    d_representation: float
    d_action: float
    n_seeds: int

    @property
    def gain(self) -> float:
        """Action change per unit representation change.

        High gain means the perturbation displaces the embedding along
        directions the action head is sensitive to; low gain means the head
        largely absorbs it.
        """
        return self.d_action / self.d_representation if self.d_representation > 1e-9 else float("nan")

    def key(self) -> str:
        return f"{self.axis}@{self.magnitude:.2f}"


class ActionProbe:
    """Runs the probe against a TrialRunner's env and policy.

    Deliberately reuses the runner rather than building its own environment, so
    the observation pipeline is bit-identical to the one used for rollouts. A
    probe measured through a different pipeline would not be comparable to the
    behavioural numbers it is meant to predict.
    """

    def __init__(self, runner: Any) -> None:
        self.r = runner

    def _batch(self, perturbations: list[tuple[Any, PerturbationSpec]], seed: int) -> dict:
        from lerobot.envs.utils import preprocess_observation

        from faultline.sweep.runner import attach_task

        np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
        sub = self.r.vec_env.envs[0]
        pinned = getattr(sub, "unwrapped", sub)
        if hasattr(pinned, "init_state_id"):
            pinned.init_state_id = seed
        obs, _ = self.r.vec_env.reset(seed=seed)

        if perturbations:
            sim = self.r._sim()
            for p, spec in perturbations:
                p.modify_sim(sim, spec)
            fresh = self.r._reobserve(sub)
            if fresh is not None:
                obs = self.r._batch_like(fresh)

        o = preprocess_observation(obs)
        o = attach_task(self.r.vec_env, o)
        o = self.r.env_pre(o)
        for p, spec in perturbations:
            o = self.r._apply_sensor(p, spec, o)
        return self.r.pre(o)

    def _measure(self, batch: dict, seed: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Vision features and the predicted action chunk for one observation.

        Feature capture degrades to None on architectures whose visual encoder
        is not in the candidate list -- the action measurement is the one the
        headline result depends on, and it must not be lost because the
        representation probe could not find a module.
        """
        try:
            feat = capture_vision_features(self.r.policy, batch)
        except (KeyError, RuntimeError):
            feat = None
        # Pin the sampler so the action delta reflects the observation, not noise.
        torch.manual_seed(seed)
        self.r.policy.reset()
        with torch.inference_mode():
            self.r.policy.select_action(batch)
        chunk = self.r._last_chunk
        return feat, (None if chunk is None else chunk.copy())

    def run(
        self,
        axes: dict[str, Any],
        magnitudes: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
        seeds: tuple[int, ...] = tuple(range(6)),
        verbose: bool = True,
    ) -> list[ProbeResult]:
        acc: dict[tuple[str, float], list[tuple[float, float]]] = {}
        for seed in seeds:
            f0, a0 = self._measure(self._batch([], seed), seed)
            if a0 is None:
                raise RuntimeError(
                    "no action chunk captured; this policy's chunk method is not "
                    "recognised by TrialRunner._install_chunk_capture"
                )
            a0n = max(float(np.linalg.norm(a0)), 1e-9)
            for name, p in axes.items():
                for m in magnitudes:
                    spec = PerturbationSpec(axis=p.axis, magnitude=m, seed=seed)
                    f1, a1 = self._measure(self._batch([(p, spec)], seed), seed)
                    if a1 is None or a1.shape != a0.shape:
                        continue
                    d_rep = (relative_l2(f0, f1)
                             if (f0 is not None and f1 is not None) else float("nan"))
                    acc.setdefault((name, m), []).append(
                        (d_rep, float(np.linalg.norm(a1 - a0) / a0n))
                    )
            if verbose:
                print(f"  probe seed {seed} done", flush=True)

        return sorted(
            (
                ProbeResult(
                    axis=axis, magnitude=mag,
                    d_representation=float(np.mean([x[0] for x in v])),
                    d_action=float(np.mean([x[1] for x in v])),
                    n_seeds=len(v),
                )
                for (axis, mag), v in acc.items()
            ),
            key=lambda r: -r.d_action,
        )


def correlate_with_damage(
    results: list[ProbeResult], damage: dict[str, float]
) -> dict[str, float]:
    """How well each probe quantity predicts measured rollout damage.

    `damage` maps "axis@magnitude" -> success drop in points (negative = worse).
    """
    from scipy.stats import pearsonr, spearmanr

    paired = [(r, damage[r.key()]) for r in results if r.key() in damage]
    if len(paired) < 4:
        raise ValueError(f"need >=4 paired cells, got {len(paired)}")
    y = np.array([d for _, d in paired])
    out: dict[str, float] = {"n_cells": float(len(paired))}
    for label, x in (
        ("representation", np.array([r.d_representation for r, _ in paired])),
        ("action", np.array([r.d_action for r, _ in paired])),
    ):
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        out[f"{label}_pearson_r"] = float(pr)
        out[f"{label}_pearson_p"] = float(pp)
        out[f"{label}_spearman_r"] = float(sr)
        out[f"{label}_spearman_p"] = float(sp)
    return out
