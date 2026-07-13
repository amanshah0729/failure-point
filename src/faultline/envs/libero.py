"""LIBERO environment adapter.

This module encodes several non-obvious facts about LIBERO that were
established empirically during setup. Each is a place where the obvious
implementation silently produces wrong numbers rather than an error, so they
are documented here rather than left as folklore.

1. Image orientation. MuJoCo renders bottom-up, so raw `agentview_image` is
   upside down. Two corrections are plausible and BOTH look right to the eye:
   a vertical flip, and a 180-degree rotation. They differ by a horizontal
   mirror, so they place objects on opposite sides of the scene.

   A vertical flip reproduces the simulator's true geometry (pixel-exact
   against `mujoco.Renderer`, diff 0.00). But the policy does not care about
   physical truth -- it cares about matching its training distribution, and
   the HuggingFaceVLA/libero dataset is itself stored mirrored. Compared
   against real training frames for the same task, the 180-degree rotation
   wins decisively (diff 11.99 vs 30.73).

   So LeRobot's `torch.flip(img, dims=[2, 3])` is CORRECT for these
   checkpoints, and we match it. The lesson worth keeping: the reference for
   an observation convention is the training data, not the simulator.

2. Reproducibility. Calling `reset()` then `set_init_state()` is NOT sufficient
   for determinism. robosuite's object placement sampler draws from the global
   numpy/random state at construction and reset, leaving ~1.8 mean pixel
   variation between nominally identical rollouts. Seeding the global RNGs
   before env construction yields bit-exact repeats (diff 0.00).

3. Perturbation timing. `reset()` restores the compiled MuJoCo model from XML,
   discarding any edits to `sim.model`. Scene perturbations must therefore be
   applied AFTER reset and after `set_init_state`, and re-applied on every
   reset. Applying them before reset is a silent no-op -- the resulting
   "perturbed" rollouts are simply control rollouts with a different random
   object layout, which looks like a small effect rather than no effect.

4. Success detection. `info["is_success"]` is populated every step from
   `check_success()`. Reading success only from `final_info` (as a naive
   gymnasium loop would) misses successes on non-terminating episodes.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from faultline.perturb.base import Perturbation, PerturbationSpec

ORIENTATION_NOTE = (
    "LIBERO images are matched to the HuggingFaceVLA/libero training convention "
    "(180-degree rotation), not to the simulator's physical geometry (vertical "
    "flip). Verified against real training frames: 11.99 vs 30.73 mean abs diff."
)


def to_training_convention(img: np.ndarray) -> np.ndarray:
    """Rotate a raw LIBERO camera image 180 degrees to match training data.

    This is what the policy expects. Accepts (H, W, C) or (..., H, W, C).
    """
    return np.flip(np.flip(img, axis=-3), axis=-2)


def to_physical_orientation(img: np.ndarray) -> np.ndarray:
    """Vertical flip only: the simulator's true geometry.

    Provided for visualization and debugging, where showing a mirrored world
    to a human is actively confusing. Never feed this to a policy trained on
    HuggingFaceVLA/libero.
    """
    return np.flip(img, axis=-3)


@dataclass
class TrialConfig:
    """Everything needed to reproduce a single rollout exactly."""

    suite: str = "libero_spatial"
    task_id: int = 0
    seed: int = 0
    init_state_id: int = 0
    max_steps: int = 400
    resolution: int = 256
    perturbations: list[tuple[Perturbation, PerturbationSpec]] = field(default_factory=list)

    def key(self) -> str:
        pk = "+".join(spec.key() for _, spec in self.perturbations) or "control"
        return f"{self.suite}/t{self.task_id}/s{self.seed}/i{self.init_state_id}/{pk}"


class LiberoAdapter:
    """Thin, explicit wrapper over LIBERO's OffScreenRenderEnv.

    Deliberately does not use LeRobot's `LiberoEnv` gym wrapper: we need control
    over perturbation timing relative to reset, and over image orientation,
    neither of which that wrapper exposes.
    """

    def __init__(self, cfg: TrialConfig) -> None:
        self.cfg = cfg
        self._seed_globals(cfg.seed)

        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        import torch

        suite = benchmark.get_benchmark_dict()[cfg.suite]()
        if not 0 <= cfg.task_id < len(suite.tasks):
            raise ValueError(f"task_id {cfg.task_id} out of range for {cfg.suite}")
        self.task = suite.tasks[cfg.task_id]
        self.language = self.task.language

        bddl = os.path.join(
            get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file
        )
        # Stage 1 hooks may rewrite the scene definition (distractors, layout).
        from pathlib import Path

        path = Path(bddl)
        for pert, spec in cfg.perturbations:
            path = pert.modify_scene_file(path, spec)

        env_args: dict[str, Any] = {
            "bddl_file_name": str(path),
            "camera_heights": cfg.resolution,
            "camera_widths": cfg.resolution,
        }
        # Stage 2 hooks adjust construction arguments.
        for pert, spec in cfg.perturbations:
            env_args = pert.modify_env_args(env_args, spec)

        self._env = OffScreenRenderEnv(**env_args)
        self._init_states = torch.load(
            os.path.join(
                get_libero_path("init_states"),
                self.task.problem_folder,
                self.task.init_states_file,
            ),
            weights_only=False,
        )
        self._steps = 0
        self._succeeded = False

    @staticmethod
    def _seed_globals(seed: int) -> None:
        """Required for reproducibility -- see module docstring, note 2."""
        np.random.seed(seed)
        random.seed(seed)

    def reset(self) -> dict[str, Any]:
        self._seed_globals(self.cfg.seed)
        raw = self._env.reset()
        idx = self.cfg.init_state_id % len(self._init_states)
        state = self._init_states[idx]
        for pert, spec in self.cfg.perturbations:
            state = pert.modify_init_state(np.asarray(state), spec)
        raw = self._env.set_init_state(state)

        # Stage 3 must run AFTER reset -- see module docstring, note 3.
        if self.cfg.perturbations:
            for pert, spec in self.cfg.perturbations:
                pert.modify_sim(self._env.sim, spec)
            # The observation above was rendered before these edits existed, so
            # it must be regenerated or the perturbation is invisible on step 0
            # (and, for anything that only reads reset(), invisible entirely).
            # Re-setting the flattened state does not rebuild the model, so the
            # camera/light/material edits survive this call.
            raw = self._env.set_init_state(state)

        self._steps = 0
        self._succeeded = False
        return self._format(raw)

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], bool, bool]:
        raw, reward, done, info = self._env.step(np.asarray(action).reshape(-1))
        self._steps += 1
        # Note 4: check_success is authoritative and available every step.
        success = bool(self._env.check_success()) or float(np.max(reward)) > 0
        self._succeeded = self._succeeded or success
        truncated = self._steps >= self.cfg.max_steps
        return self._format(raw), self._succeeded, truncated

    def instruction(self) -> str:
        text = self.language
        for pert, spec in self.cfg.perturbations:
            text = pert.modify_instruction(text, spec)
        return text

    def _format(self, raw: dict[str, Any]) -> dict[str, Any]:
        obs = {
            k: (to_training_convention(v) if k.endswith("_image") else v)
            for k, v in raw.items()
        }
        # Stage 5: sensor corruption applies to the corrected images.
        for pert, spec in self.cfg.perturbations:
            obs = pert.modify_observation(obs, spec)
        return obs

    def eef_pos(self) -> np.ndarray:
        return np.asarray(self._env.env.robots[0]._hand_pos, dtype=float)

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def __enter__(self) -> LiberoAdapter:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
