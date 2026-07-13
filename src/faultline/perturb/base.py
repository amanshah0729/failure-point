"""Perturbation primitives.

A perturbation is a *reproducible*, *parameterized* deviation from a task's
nominal configuration. The design goal is that any observed failure can be
replayed exactly from `(task_id, policy_id, PerturbationSpec, seed)` alone.

Perturbations attach to the environment lifecycle through narrow hooks rather
than subclassing the environment, so the same perturbation definitions apply to
any simulator whose adapter implements the corresponding stages. LIBERO is the
first backend; the hook set below was chosen to be expressible in RoboCasa and
IsaacLab-Arena as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


class Axis(str, Enum):
    """Independent dimensions along which we stress a policy.

    These mirror the axes used by LIBERO-Plus (arXiv 2510.13626) so that
    numbers produced here are comparable to published robustness results,
    rather than being specific to this harness.
    """

    CAMERA = "camera"          # third-person camera pose / FOV
    LIGHTING = "lighting"      # intensity, direction, color, shadow
    TEXTURE = "texture"        # table and background materials
    DISTRACTOR = "distractor"  # confounding objects added to the scene
    LAYOUT = "layout"          # target object placement
    INIT_STATE = "init_state"  # robot starting configuration
    LANGUAGE = "language"      # instruction rewording
    SENSOR = "sensor"          # photometric noise, blur, jitter


@dataclass(frozen=True)
class PerturbationSpec:
    """A fully-determined perturbation: axis + strength + seed.

    `magnitude` is normalized to [0, 1] so that degradation curves are
    comparable across axes. Each perturbation maps that normalized value onto
    its own physical units (degrees, lux, pixel sigma, ...) and reports the
    mapping via `describe()` so the report can label axes honestly.

    A magnitude of exactly 0.0 must be a no-op, which gives every sweep a
    built-in control condition sharing the nominal code path.
    """

    axis: Axis
    magnitude: float = 0.0
    seed: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.magnitude <= 1.0:
            raise ValueError(
                f"magnitude must be normalized to [0, 1], got {self.magnitude}. "
                "Physical units are the perturbation's own business."
            )

    @property
    def is_control(self) -> bool:
        return self.magnitude == 0.0

    def at(self, magnitude: float) -> PerturbationSpec:
        """Same perturbation, different strength. Used to build sweep ladders."""
        return replace(self, magnitude=magnitude)

    def key(self) -> str:
        """Stable identifier used for cache paths and report grouping."""
        return f"{self.axis.value}@{self.magnitude:.3f}#{self.seed}"


@runtime_checkable
class Perturbation(Protocol):
    """Lifecycle hooks a perturbation may implement.

    Every hook is optional and defaults to identity, so a perturbation only
    declares the stage it actually touches. Hooks are applied in the order
    listed below, which follows environment construction order.
    """

    axis: Axis

    def describe(self, spec: PerturbationSpec) -> str:
        """Human-readable physical units, e.g. '15.0 deg yaw'. For plot labels."""
        ...

    # --- stage 1: scene definition, before the env exists -------------------
    def modify_scene_file(self, path: Path, spec: PerturbationSpec) -> Path:
        """Rewrite the task definition (BDDL for LIBERO). Distractors, layout."""
        ...

    # --- stage 2: environment construction arguments -----------------------
    def modify_env_args(self, args: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        """Camera placement, resolution, FOV."""
        ...

    # --- stage 3: the live physics model, after construction ---------------
    def modify_sim(self, sim: Any, spec: PerturbationSpec) -> None:
        """Mutate MuJoCo model fields in place. Lighting, textures, materials."""
        ...

    # --- stage 4: per-episode reset ----------------------------------------
    def modify_init_state(self, state: np.ndarray, spec: PerturbationSpec) -> np.ndarray:
        """Robot starting pose."""
        ...

    def modify_instruction(self, instruction: str, spec: PerturbationSpec) -> str:
        """Language rewording. Must preserve task semantics."""
        ...

    # --- stage 5: per-step observation -------------------------------------
    def modify_observation(self, obs: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        """Sensor-level corruption applied to rendered images."""
        ...


class BasePerturbation:
    """Identity implementation of every hook. Subclass and override one stage.

    Subclasses must set `axis` and implement `describe`.
    """

    axis: Axis

    def describe(self, spec: PerturbationSpec) -> str:
        return f"{self.axis.value} {spec.magnitude:.2f}"

    def rng(self, spec: PerturbationSpec) -> np.random.Generator:
        """Deterministic per-spec randomness.

        Derived from both the seed and the axis so that two axes at the same
        seed do not draw correlated samples, which would otherwise make
        combined-axis results misleading.
        """
        return np.random.default_rng(abs(hash((self.axis.value, spec.seed))) % (2**32))

    def modify_scene_file(self, path: Path, spec: PerturbationSpec) -> Path:
        return path

    def modify_env_args(self, args: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        return args

    def modify_sim(self, sim: Any, spec: PerturbationSpec) -> None:
        return None

    def modify_init_state(self, state: np.ndarray, spec: PerturbationSpec) -> np.ndarray:
        return state

    def modify_instruction(self, instruction: str, spec: PerturbationSpec) -> str:
        return instruction

    def modify_observation(self, obs: dict[str, Any], spec: PerturbationSpec) -> dict[str, Any]:
        return obs
