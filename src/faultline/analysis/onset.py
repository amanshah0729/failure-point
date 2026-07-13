"""Failure-onset detection.

The central empirical question of this project:

    When a perturbation causes a policy to fail, at which timestep did the
    rollout actually commit to failing — and does any internal signal move
    *before* that point?

If internal signals move first, they are candidate runtime failure predictors,
which is the practically useful outcome. If they move at the same time, they
are still diagnostic but not predictive. If they move after, the mechanistic
story is wrong and we should say so.

All three outcomes are publishable; the code must not be built in a way that
can only express the first. So `onset_gap` below is signed, and the report
renders negative gaps without special-casing them.

Method
------
We avoid hand-tuned thresholds by defining anomaly *relative to the control
distribution* — the same task, same policy, magnitude-0 perturbation, many
seeds. A step is anomalous when it exceeds the control envelope; onset is the
first sustained excursion, found by a CUSUM-style rule that requires the
excursion to persist for `persistence` steps. That guards against the
single-frame spikes that make naive thresholding unusable on noisy signals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ControlEnvelope:
    """Per-timestep mean and spread of a signal across unperturbed rollouts.

    Control rollouts vary in length, so statistics are computed over the ragged
    set with an explicit count per timestep. Timesteps supported by fewer than
    `min_support` rollouts are marked invalid rather than silently trusted —
    late timesteps are reached by only the longest episodes and would otherwise
    produce confident nonsense.
    """

    mean: np.ndarray
    std: np.ndarray
    support: np.ndarray
    min_support: int = 3

    @property
    def valid(self) -> np.ndarray:
        return self.support >= self.min_support

    @classmethod
    def from_traces(
        cls, series: list[np.ndarray], min_support: int = 3
    ) -> ControlEnvelope:
        if not series:
            raise ValueError("need at least one control trace")
        length = max(len(s) for s in series)
        stacked = np.full((len(series), length), np.nan, dtype=float)
        for i, s in enumerate(series):
            stacked[i, : len(s)] = s

        support = (~np.isnan(stacked)).sum(axis=0)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(stacked, axis=0)
            std = np.nanstd(stacked, axis=0)
        # A degenerate zero-std timestep would make every deviation infinite.
        # Floor it at a small fraction of the signal's own global scale.
        scale = float(np.nanstd(stacked))
        std = np.maximum(std, max(scale * 1e-3, 1e-9))
        return cls(mean=mean, std=std, support=support, min_support=min_support)

    def z(self, series: np.ndarray) -> np.ndarray:
        """Signed z-score of a trace against the envelope, NaN where unsupported."""
        n = min(len(series), len(self.mean))
        out = np.full(len(series), np.nan)
        z = (series[:n] - self.mean[:n]) / self.std[:n]
        z[~self.valid[:n]] = np.nan
        out[:n] = z
        return out


def detect_onset(
    series: np.ndarray,
    envelope: ControlEnvelope,
    threshold: float = 2.5,
    persistence: int = 5,
    direction: str = "both",
) -> int | None:
    """First timestep of a sustained excursion outside the control envelope.

    Args:
        series: the per-step signal from one perturbed rollout.
        envelope: control statistics for the same signal.
        threshold: z-score magnitude counting as anomalous.
        persistence: consecutive anomalous steps required, which suppresses
            isolated spikes.
        direction: 'up', 'down', or 'both'. Disagreement is expected to rise
            and visual attention to fall, so the caller states the expected
            sign rather than letting a drop in one masquerade as a signal.

    Returns:
        Index of the first step of the qualifying run, or None if the signal
        never sustains an excursion.
    """
    if persistence < 1:
        raise ValueError("persistence must be >= 1")
    if direction not in {"up", "down", "both"}:
        raise ValueError(f"direction must be up/down/both, got {direction!r}")

    z = envelope.z(series)
    if direction == "up":
        flag = z > threshold
    elif direction == "down":
        flag = z < -threshold
    else:
        flag = np.abs(z) > threshold
    flag = np.nan_to_num(flag, nan=0.0).astype(bool)

    if len(flag) < persistence:
        return None
    # A run of `persistence` Trues => convolution equals persistence.
    runs = np.convolve(flag.astype(int), np.ones(persistence, dtype=int), mode="valid")
    hits = np.flatnonzero(runs == persistence)
    return int(hits[0]) if hits.size else None


def behavioral_onset(
    trajectory: np.ndarray,
    envelope: ControlEnvelope,
    threshold: float = 2.5,
    persistence: int = 5,
) -> int | None:
    """When the executed trajectory leaves the control corridor.

    This is our proxy for 'the rollout visibly went wrong'. Uses per-step
    displacement from the control mean in end-effector space, so it is
    independent of the internal signals it will be compared against — the
    comparison would be circular otherwise.
    """
    if trajectory.ndim == 1:
        series = trajectory
    else:
        n = min(len(trajectory), len(envelope.mean))
        series = np.linalg.norm(trajectory[:n], axis=-1)
    return detect_onset(series, envelope, threshold, persistence, direction="up")


@dataclass(frozen=True)
class OnsetComparison:
    """Result of comparing an internal signal's onset to behavioral onset."""

    signal_name: str
    internal_onset: int | None
    behavioral_onset: int | None
    episode_length: int

    @property
    def onset_gap(self) -> int | None:
        """Steps by which the internal signal leads. Positive = leads (predictive).

        Negative values are meaningful and must be reported, not clamped: they
        say the internal signal is a lagging indicator for this pairing.
        """
        if self.internal_onset is None or self.behavioral_onset is None:
            return None
        return self.behavioral_onset - self.internal_onset

    @property
    def is_predictive(self) -> bool:
        gap = self.onset_gap
        return gap is not None and gap > 0

    def summary(self) -> str:
        gap = self.onset_gap
        if gap is None:
            which = []
            if self.internal_onset is None:
                which.append("internal signal never fired")
            if self.behavioral_onset is None:
                which.append("trajectory never left control corridor")
            return f"{self.signal_name}: no comparison ({'; '.join(which)})"
        lead = "leads" if gap > 0 else ("lags" if gap < 0 else "coincides with")
        return (
            f"{self.signal_name}: {lead} behavioral failure by {abs(gap)} steps "
            f"(internal @{self.internal_onset}, behavioral @{self.behavioral_onset}, "
            f"episode {self.episode_length})"
        )
