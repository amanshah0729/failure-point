"""Is a failure a wrong plan, or the right plan in the wrong frame?

The representation probe suggested camera shift leaves scene content intact and
breaks something downstream. This tests the specific downstream story: that the
policy executes an approximately correct motion in a mis-estimated spatial
frame.

The test is geometric and uses only end-effector trajectories, so it needs no
model internals and no extra rollouts.

    For each perturbed trial, take the control trial at the same seed. Fit the
    best rigid transform (rotation + translation, via Kabsch) taking the
    perturbed trajectory onto the control one. Compare the residual before and
    after alignment.

    A large drop means the perturbed motion IS the control motion, rotated and
    shifted -- the signature of a frame error.
    A small drop means the motion is genuinely different -- the signature of a
    corrupted plan.

Scale is deliberately not fitted. Allowing a scale factor would let a collapsed,
barely-moving trajectory align onto a large one and score as "same plan",
which is exactly the failure mode this needs to distinguish.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def kabsch_rigid(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t minimising ||R @ P.T + t - Q.T||.

    Args:
        P, Q: (N, 3) point sets in correspondence.

    Returns:
        (R, t) with R a proper rotation (determinant +1; reflections are
        excluded because a mirrored trajectory is not a plausible frame error).
    """
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"expected matching (N,3) arrays, got {P.shape} and {Q.shape}")
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


@dataclass(frozen=True)
class FrameFit:
    axis: str
    seed: int
    residual_raw: float
    residual_aligned: float
    n_points: int
    scale: float = 0.0  # spatial extent of the control path, for the degeneracy guard

    # Below this fraction of the path's own extent, the two trajectories are
    # already the same and `explained` becomes a ratio of two near-zero
    # numbers -- i.e. noise. Such pairs are excluded rather than averaged in.
    MIN_RELATIVE_RESIDUAL = 0.02

    @property
    def is_degenerate(self) -> bool:
        """True when the pair is too similar for the ratio to mean anything."""
        if self.scale <= 0:
            return self.residual_raw < 1e-9
        return self.residual_raw < self.MIN_RELATIVE_RESIDUAL * self.scale

    @property
    def explained(self) -> float:
        """Fraction of trajectory deviation removed by a rigid transform.

        1.0 = the perturbed motion is exactly the control motion in a different
        frame. 0.0 = alignment does not help at all. NaN when the pair is
        degenerate (see `is_degenerate`).
        """
        if self.is_degenerate:
            return float("nan")
        return float(1.0 - self.residual_aligned / self.residual_raw)


def compare_trajectories(control: np.ndarray, perturbed: np.ndarray, axis: str, seed: int) -> FrameFit | None:
    """Rigid-alignment fit between two end-effector paths.

    Trajectories differ in length (successes end early), so both are resampled
    onto a common normalised timeline. That compares the *shape of the path*
    rather than position-at-time, which is the right question here: a frame
    error produces the same shape traced in a rotated frame, possibly at a
    different speed.
    """
    if control.ndim != 2 or perturbed.ndim != 2 or control.shape[1] != 3:
        return None
    n = min(len(control), len(perturbed))
    if n < 8:
        return None

    m = 60  # fixed resampling budget keeps the residual comparable across pairs
    def resample(a: np.ndarray) -> np.ndarray:
        idx = np.linspace(0, len(a) - 1, m)
        return np.stack([np.interp(idx, np.arange(len(a)), a[:, k]) for k in range(3)], axis=1)

    C, P = resample(control), resample(perturbed)
    raw = float(np.linalg.norm(P - C, axis=1).mean())
    R, t = kabsch_rigid(P, C)
    aligned = (R @ P.T).T + t
    res = float(np.linalg.norm(aligned - C, axis=1).mean())
    # Spatial extent of the control path: the yardstick the residual is
    # degenerate relative to.
    scale = float(np.linalg.norm(C - C.mean(axis=0), axis=1).mean())
    return FrameFit(axis=axis, seed=seed, residual_raw=raw,
                    residual_aligned=res, n_points=m, scale=scale)


def summarize(fits: list[FrameFit]) -> dict[str, dict[str, float]]:
    """Mean explained fraction per axis, with spread."""
    out: dict[str, list[float]] = {}
    for f in fits:
        e = f.explained
        if e == e:  # not NaN
            out.setdefault(f.axis, []).append(e)
    return {
        a: {
            "explained_mean": float(np.mean(v)),
            "explained_std": float(np.std(v)),
            "n": len(v),
        }
        for a, v in sorted(out.items(), key=lambda kv: -float(np.mean(kv[1])))
    }
