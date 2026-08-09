"""Sensor-level perturbations: photometric corruption of rendered images.

These act on the observation after rendering, so they are simulator-agnostic
and cost nothing in physics time. They model camera and pipeline degradation
rather than scene change: the world is identical, only the policy's view of it
is degraded. That separation matters for attributing failures — a drop here
implicates the visual encoder, not the policy's spatial reasoning.

Magnitude mapping is documented per-class in `describe()` and chosen so that
magnitude 1.0 is severe-but-plausible, not absurd. Sweeping to a magnitude that
breaks every policy tells you nothing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from faultline.perturb.base import Axis, BasePerturbation, PerturbationSpec

# Keys that hold rendered images in a LIBERO/LeRobot observation dict.
_IMAGE_HINTS = ("image", "rgb", "pixels")


def _is_image(key: str, value: Any) -> bool:
    if not isinstance(value, np.ndarray):
        return False
    if value.ndim != 3 or value.shape[-1] not in (1, 3):
        return False
    return any(h in key.lower() for h in _IMAGE_HINTS)


def _apply_to_images(obs: dict[str, Any], fn) -> dict[str, Any]:
    """Map `fn` over every image-like entry, leaving state vectors untouched."""
    out = dict(obs)
    for k, v in obs.items():
        if _is_image(k, v):
            out[k] = fn(v)
    return out


def _as_float(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return float image in [0,1] plus whether the source was uint8."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0, True
    return img.astype(np.float32), False


def _restore(img: np.ndarray, was_uint8: bool) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0)
    return (img * 255.0).round().astype(np.uint8) if was_uint8 else img


class GaussianNoise(BasePerturbation):
    """Additive sensor noise. magnitude 1.0 -> sigma 0.15 of full range."""

    axis = Axis.SENSOR
    MAX_SIGMA = 0.15

    def __init__(self, max_sigma: float | None = None) -> None:
        """`max_sigma` overrides what magnitude 1.0 means physically.

        A policy at ceiling across the standard range is not measured by
        it. Extending the range keeps magnitude normalized to [0, 1] and
        keeps cells comparable in physical units across models.
        """
        if max_sigma is not None:
            self.MAX_SIGMA = max_sigma

    def describe(self, spec: PerturbationSpec) -> str:
        return f"sigma={spec.magnitude * self.MAX_SIGMA:.3f}"

    def modify_observation(self, obs: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        if spec.is_control:
            return obs
        sigma = spec.magnitude * self.MAX_SIGMA
        rng = self.rng(spec)

        def fn(img: np.ndarray) -> np.ndarray:
            f, u8 = _as_float(img)
            return _restore(f + rng.normal(0.0, sigma, f.shape).astype(np.float32), u8)

        return _apply_to_images(obs, fn)


class Brightness(BasePerturbation):
    """Global exposure shift. magnitude 1.0 -> +/-0.4 of full range.

    Sign is drawn from the spec's RNG so a sweep covers both over- and
    under-exposure rather than silently testing only one.
    """

    axis = Axis.SENSOR
    MAX_SHIFT = 0.4

    def __init__(self, max_shift: float | None = None) -> None:
        """`max_shift` overrides what magnitude 1.0 means physically.

        A policy at ceiling across the standard range is not measured by
        it. Extending the range keeps magnitude normalized to [0, 1] and
        keeps cells comparable in physical units across models.
        """
        if max_shift is not None:
            self.MAX_SHIFT = max_shift

    def describe(self, spec: PerturbationSpec) -> str:
        return f"exposure={spec.magnitude * self.MAX_SHIFT:+.2f}"

    def modify_observation(self, obs: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        if spec.is_control:
            return obs
        sign = 1.0 if self.rng(spec).random() > 0.5 else -1.0
        shift = sign * spec.magnitude * self.MAX_SHIFT

        def fn(img: np.ndarray) -> np.ndarray:
            f, u8 = _as_float(img)
            return _restore(f + shift, u8)

        return _apply_to_images(obs, fn)


class MotionBlur(BasePerturbation):
    """Directional blur via a separable box kernel. magnitude 1.0 -> 9px.

    Implemented with cumulative sums so it stays dependency-free (no OpenCV)
    and runs in O(pixels) regardless of kernel width, which matters because
    this runs on every frame of every rollout in a sweep.
    """

    axis = Axis.SENSOR
    MAX_KERNEL = 9

    def __init__(self, max_kernel: float | None = None) -> None:
        """`max_kernel` overrides what magnitude 1.0 means physically.

        A policy at ceiling across the standard range is not measured by
        it. Extending the range keeps magnitude normalized to [0, 1] and
        keeps cells comparable in physical units across models.
        """
        if max_kernel is not None:
            self.MAX_KERNEL = max_kernel

    def describe(self, spec: PerturbationSpec) -> str:
        return f"blur={self._k(spec)}px"

    def _k(self, spec: PerturbationSpec) -> int:
        k = int(round(spec.magnitude * self.MAX_KERNEL))
        return k if k % 2 == 1 else k + 1  # keep odd so the kernel is centered

    def modify_observation(self, obs: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        if spec.is_control or self._k(spec) <= 1:
            return obs
        k = self._k(spec)
        horizontal = self.rng(spec).random() > 0.5

        def fn(img: np.ndarray) -> np.ndarray:
            f, u8 = _as_float(img)
            axis = 1 if horizontal else 0
            pad = k // 2
            # Edge-pad so the kernel is defined at the borders, then take a
            # sliding window sum via a prefix-sum difference:
            #   out[i] = (c[i + k] - c[i]) / k
            # A leading zero row makes the i == 0 case fall out of the same
            # expression instead of needing a special case.
            padded = np.pad(f, [(pad, pad) if a == axis else (0, 0) for a in range(3)], mode="edge")
            zeros_shape = list(padded.shape)
            zeros_shape[axis] = 1
            c = np.concatenate(
                [np.zeros(zeros_shape, dtype=padded.dtype), np.cumsum(padded, axis=axis)],
                axis=axis,
            )
            n = f.shape[axis]
            hi = [slice(None)] * 3
            lo = [slice(None)] * 3
            hi[axis] = slice(k, k + n)
            lo[axis] = slice(0, n)
            return _restore((c[tuple(hi)] - c[tuple(lo)]) / k, u8)

        return _apply_to_images(obs, fn)


class CameraDropout(BasePerturbation):
    """Blank one camera stream, leaving the others intact.

    Distinguishes two explanations that a pose-perturbation sweep cannot tell
    apart. A policy that is unmoved by shifting a camera is either genuinely
    robust to that viewpoint, or is not using that camera much in the first
    place. Removing the stream entirely separates them: a policy that barely
    notices a camera going black was not relying on it.

    `target` matches against the observation key, so "wrist" hits
    `observation.images.wrist_image` and leaves `observation.images.image`
    alone. Magnitude is the fraction of the image replaced by mid-grey
    (magnitude 1.0 blanks it completely); grey rather than black because zero
    is a legal pixel value that a normalization step maps to a large negative
    activation, which is its own kind of perturbation.
    """

    axis = Axis.SENSOR

    def __init__(self, *targets: str) -> None:
        """Targets match the FINAL dotted segment of the key, exactly.

        Substring matching is wrong here: "images.image" is a prefix of
        "images.image2", so blanking the third-person camera would silently
        blank the wrist camera too on any checkpoint using the image/image2
        convention -- and a dropout that removes both cameras measures
        something entirely different from what it claims to.

        Several targets are accepted because checkpoints disagree on names:
        the wrist camera is `wrist_image` for GR00T and `image2` for
        SmolVLA/ACT/diffusion.
        """
        self.targets = {t.lower() for t in targets}

    def describe(self, spec: PerturbationSpec) -> str:
        return f"blank {'/'.join(sorted(self.targets))} {spec.magnitude:.0%}"

    def modify_observation(self, obs: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        if spec.is_control:
            return obs
        hit = False
        out = dict(obs)
        for k, v in obs.items():
            if not _is_image(k, v) or k.lower().rsplit(".", 1)[-1] not in self.targets:
                continue
            hit = True
            f, u8 = _as_float(v)
            out[k] = _restore(f * (1.0 - spec.magnitude) + 0.5 * spec.magnitude, u8)
        if not hit:
            raise KeyError(
                f"no image key matched targets {sorted(self.targets)}; "
                f"available: {sorted(k for k, v in obs.items() if _is_image(k, v))}. "
                "A silently-unmatched dropout would look like perfect robustness."
            )
        return out
