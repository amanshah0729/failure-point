"""Representation-shift analysis.

The behavioural result is that geometric perturbations destroy this policy and
photometric ones do not. The proposed explanation is that the pretrained VLM
vision backbone is already invariant to illumination and colour -- it saw those
variations across internet images -- while nothing taught it that a scene
viewed from a different angle is the same scene.

That explanation makes a falsifiable prediction about the *representation*,
independent of any rollout:

    photometric perturbation  ->  small shift in visual features
    geometric perturbation    ->  large shift in visual features

If instead lighting produces a large representation shift while leaving success
untouched, the explanation is wrong and something downstream is absorbing the
change -- which would be a more interesting result, not a failed experiment.

This measures one forward pass per condition, so the whole analysis costs
seconds rather than the hours a behavioural sweep costs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Where the visual encoder lives differs per architecture, so the probe searches
# a candidate list rather than assuming one. SmolVLA exposes a SigLIP tower
# inside its VLM; ACT uses a plain ResNet backbone. Order matters: the most
# specific path first, so a policy that has several matching modules resolves to
# the one that actually encodes the image.
VISION_TOWER_CANDIDATES = (
    "model.vlm_with_expert.vlm.model.vision_model",  # SmolVLA
    "model.backbone",                                # ACT
    "model.vision_encoder",
    "model.image_encoder",
    "model.obs_encoder",                             # diffusion policy
)

# Retained for callers that pass an explicit name.
VISION_TOWER = VISION_TOWER_CANDIDATES[0]


def find_vision_tower(policy) -> str | None:
    """First candidate module that exists on this policy, else None."""
    named = dict(policy.named_modules())
    for name in VISION_TOWER_CANDIDATES:
        if name in named:
            return name
    return None


@dataclass(frozen=True)
class ShiftResult:
    axis: str
    cosine_distance: float
    relative_l2: float
    n_seeds: int

    def summary(self) -> str:
        return (f"{self.axis:11s} cos_dist={self.cosine_distance:.4f}  "
                f"rel_L2={self.relative_l2:.4f}  (n={self.n_seeds})")


def capture_vision_features(policy, batch: dict, module_name: str | None = None) -> np.ndarray:
    """Pooled visual features for one observation.

    Registers a temporary forward hook rather than relying on
    `output_hidden_states`, because the fused VLM+expert wrapper does not
    reliably surface intermediate outputs through its public call signature.
    """
    if module_name is None:
        module_name = find_vision_tower(policy)
        if module_name is None:
            raise KeyError(
                "no known vision module on this policy; add its path to "
                "VISION_TOWER_CANDIDATES"
            )
    named = dict(policy.named_modules())
    if module_name not in named:
        raise KeyError(
            f"{module_name!r} not found. Available vision modules: "
            + ", ".join(n for n in named if "vision_model" in n)[:400]
        )

    captured: list[np.ndarray] = []

    def hook(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        t = getattr(t, "last_hidden_state", t)
        if not isinstance(t, torch.Tensor):
            return
        with torch.no_grad():
            v = t.detach().float()
            if v.ndim == 3:          # (batch, tokens, dim) -> mean over tokens
                v = v.mean(dim=1)
            captured.append(v.reshape(-1).cpu().numpy())

    h = named[module_name].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            policy.reset()
            policy.select_action(batch)
    finally:
        h.remove()

    if not captured:
        raise RuntimeError(f"hook on {module_name!r} captured nothing")
    # Two images are encoded per step; concatenating keeps both views.
    return np.concatenate(captured)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(1.0 - np.dot(a, b) / (na * nb))


def relative_l2(a: np.ndarray, b: np.ndarray) -> float:
    """||b - a|| / ||a||: how far the representation moved, as a fraction of its size."""
    na = np.linalg.norm(a)
    return float(np.linalg.norm(b - a) / na) if na > 1e-12 else float("nan")


def aggregate(per_seed: dict[str, list[tuple[float, float]]]) -> list[ShiftResult]:
    """Mean shift per axis, sorted most-shifted first."""
    out = [
        ShiftResult(
            axis=axis,
            cosine_distance=float(np.mean([c for c, _ in vals])),
            relative_l2=float(np.mean([r for _, r in vals])),
            n_seeds=len(vals),
        )
        for axis, vals in per_seed.items()
    ]
    return sorted(out, key=lambda r: r.cosine_distance, reverse=True)
