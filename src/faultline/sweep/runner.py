"""Trial runner: execute one perturbed rollout and record a trace.

Design note on why this wraps LeRobot's env rather than replacing it. The
observation pipeline for a VLA is fiddly -- key renaming, image orientation,
state assembly, tokenization, normalization -- and getting any of it subtly
wrong produces a policy that acts plausibly but fails, with no error. LeRobot's
`make_env` + processor pipeline is known-good (verified at 16/20 on
libero_spatial task 0), so we reuse it wholesale and inject perturbations by
reaching into the underlying MuJoCo sim.

Instrumentation is deliberately split by cost:

  Free (every step): executed action, gripper command, end-effector position.
    These give behavioral failure onset at full temporal resolution.

  Cheap (every replan): the predicted action chunk. Consecutive chunks overlap,
    so their disagreement measures whether the policy is changing its mind --
    an uncertainty proxy that costs nothing because the chunk is computed
    anyway.

  Expensive (opt-in): K extra stochastic samples per replan for true chunk
    disagreement. Off by default; a sweep enables it on a subset.

`n_action_steps` is treated as a first-class experimental variable, not a
constant. It swings success on this task from 40% to 100%, which makes it both
a confound to control and an axis worth sweeping in its own right.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from faultline.perturb.base import BasePerturbation


def _hub_id_from_cache_path(path: str) -> str | None:
    """Recover "org/model" from a HuggingFace cache directory path.

    Checkpoints trained elsewhere can carry an absolute path to their base
    model. The hub's cache layout encodes the repo id in the directory name
    ("models--nvidia--GR00T-N1.7-3B"), so the id is recoverable rather than
    something the caller has to know.
    """
    m = re.search(r"models--([^/]+)", path)
    if not m:
        return None
    parts = m.group(1).split("--")
    return "/".join(parts) if len(parts) >= 2 else None


def attach_task(vec_env, obs: dict) -> dict:
    """Attach the language instruction to an observation batch.

    LeRobot 0.4.4 exposes `envs.utils.add_envs_task`; 0.6.x removed it and reads
    the instruction off the sub-environments instead. Supporting both keeps a
    single runner valid across versions, which matters because results measured
    on different versions are NOT interchangeable -- the same policy, seeds and
    task gives 16/20 on 0.4.4 and 13/20 on 0.6.2, with 3 of 20 seeds flipping.
    """
    try:
        from lerobot.envs.utils import add_envs_task  # 0.4.x
        return add_envs_task(vec_env, obs)
    except ImportError:
        pass
    for attr in ("task_description", "task"):
        try:
            obs["task"] = list(vec_env.call(attr))
            return obs
        except Exception:
            continue
    obs["task"] = [""] * getattr(vec_env, "num_envs", 1)
    return obs


@dataclass
class Trace:
    """Everything recorded from a single rollout."""

    trial_key: str
    axis: str
    magnitude: float
    seed: int
    success: bool
    steps: int
    wall_time: float
    # per-step (length == steps)
    actions: np.ndarray
    eef_pos: np.ndarray
    gripper: np.ndarray
    # per-replan
    replan_steps: list[int] = field(default_factory=list)
    chunk_shift: list[float] = field(default_factory=list)
    chunk_disagreement: list[dict[str, float]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "trial_key": self.trial_key,
            "axis": self.axis,
            "magnitude": self.magnitude,
            "seed": self.seed,
            "success": self.success,
            "steps": self.steps,
            "wall_time": round(self.wall_time, 2),
            "eef_path_len": float(
                np.linalg.norm(np.diff(self.eef_pos, axis=0), axis=1).sum()
            ) if len(self.eef_pos) > 1 else 0.0,
            "action_l2_mean": float(np.linalg.norm(self.actions, axis=-1).mean())
            if len(self.actions) else 0.0,
            "gripper_frac_closed": float((self.gripper > 0).mean()) if len(self.gripper) else 0.0,
            "chunk_shift_mean": float(np.mean(self.chunk_shift)) if self.chunk_shift else float("nan"),
            "chunk_shift_max": float(np.max(self.chunk_shift)) if self.chunk_shift else float("nan"),
        }


class TrialRunner:
    """Holds an env and policy across many trials.

    Constructing either is slow (env ~2s, policy ~14s), so a sweep builds one
    runner and calls `run` repeatedly. The env is rebuilt only when the task
    changes.
    """

    def __init__(
        self,
        checkpoint: str = "HuggingFaceVLA/smolvla_libero",
        suite: str = "libero_spatial",
        task_id: int = 0,
        device: str = "mps",
        resolution: int = 256,
        max_steps: int = 400,
        n_action_steps: int = 20,
        dtype: "torch.dtype | None" = None,
        load_kwargs: dict | None = None,
    ) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv as LiberoEnvCfg
        from lerobot.envs.factory import make_env, make_env_pre_post_processors
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.suite, self.task_id = suite, task_id
        self.max_steps, self.device = max_steps, device
        self.n_action_steps = n_action_steps
        self.checkpoint = checkpoint

        # Resolve the policy class from the checkpoint's own config rather than
        # hardcoding one, so the harness works with any LeRobot policy that
        # exposes select_action (smolvla, pi0, pi05, act, diffusion, ...).
        # Resolved before the env is built because the checkpoint also decides
        # what the env must name its cameras (see below).
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        self.policy_type = cfg.type
        policy_cls = get_policy_class(cfg.type)

        env_kwargs: dict[str, Any] = dict(
            task=suite, task_ids=[task_id],
            observation_height=resolution, observation_width=resolution,
            episode_length=max_steps,
        )
        # Checkpoints disagree on what to call the wrist camera: SmolVLA/ACT/
        # diffusion want `observation.images.image2`, GR00T wants
        # `observation.images.wrist_image`. Feeding a policy an observation dict
        # whose keys it does not recognise is not an error anywhere in the
        # pipeline -- the key is simply dropped and the policy runs blind on one
        # camera -- so the mapping is derived from the checkpoint's declared
        # inputs rather than guessed.
        expected = set(getattr(cfg, "input_features", {}) or {})
        if "observation.images.wrist_image" in expected:
            env_kwargs["camera_name_mapping"] = {
                "agentview_image": "image",
                "robot0_eye_in_hand_image": "wrist_image",
            }
        try:
            self.env_cfg = LiberoEnvCfg(**env_kwargs)
        except TypeError:  # older LeRobot has no camera_name_mapping field
            env_kwargs.pop("camera_name_mapping", None)
            self.env_cfg = LiberoEnvCfg(**env_kwargs)
        missing = expected - set(self.env_cfg.features_map.values())
        if missing and any(k.startswith("observation.images.") for k in missing):
            raise ValueError(
                f"{checkpoint} expects camera keys the LIBERO env does not "
                f"produce: {sorted(missing)}. Env supplies "
                f"{sorted(self.env_cfg.features_map.values())}."
            )
        envs = make_env(self.env_cfg, n_envs=1)
        self.vec_env = envs[list(envs)[0]][task_id]

        # `from_pretrained` constructs the module at the default dtype and then
        # loads weights into it, so a 2.7B-parameter checkpoint peaks near 11GB
        # in float32 -- more than this machine has free, which sends it to swap
        # and effectively hangs. Setting the default dtype first means the
        # module is *built* in the target precision and never materialises at
        # float32. Only applied when asked, since float32 is right for the
        # small policies and safest by default.
        # NVIDIA's published GR00T checkpoints carry the absolute path of the
        # base model *on the training machine* ("/cache/huggingface/models--...")
        # in `base_model_path`. Loading passes that straight to transformers,
        # which rejects it as a malformed repo id. Rewrite it to the hub id of
        # the backbone the path names, so the checkpoint is loadable anywhere.
        kw = dict(load_kwargs or {})
        base_path = str(getattr(cfg, "base_model_path", "") or "")
        if base_path.startswith("/") and not Path(base_path).exists():
            repo = _hub_id_from_cache_path(base_path)
            if repo is None:
                raise ValueError(
                    f"{checkpoint} points base_model_path at {base_path}, which "
                    "does not exist here and is not a recognisable hub cache "
                    "path. Pass load_kwargs={'config': cfg} with it corrected."
                )
            cfg.base_model_path = repo
            kw.setdefault("config", cfg)

        prev_dtype = torch.get_default_dtype()
        try:
            if dtype is not None:
                torch.set_default_dtype(dtype)
            self.policy = policy_cls.from_pretrained(checkpoint, **kw)
        finally:
            torch.set_default_dtype(prev_dtype)
        if dtype is not None:
            self.policy = self.policy.to(dtype)
        self.policy = self.policy.to(device).eval()
        self.policy.config.n_action_steps = n_action_steps
        # Checkpoints bake the training device into their processor configs, so
        # both pipelines need redirecting -- each carries its own
        # device_processor step and a CUDA-trained checkpoint fails here even
        # after the policy itself has loaded fine.
        #
        # LeRobot's factory has a GR00T-specific branch (marked "TODO: Temporary
        # patch") that rebuilds the override dicts from scratch, silently
        # discarding whatever the caller passed. For that policy we therefore
        # construct the pipelines ourselves, merging its required overrides with
        # ours instead of letting one clobber the other.
        dev_override = {"device_processor": {"device": device}}
        if self.policy_type == "groot":
            self.pre, self.post = self._make_groot_processors(checkpoint, dev_override)
        else:
            self.pre, self.post = make_pre_post_processors(
                self.policy.config, checkpoint,
                preprocessor_overrides=dev_override,
                postprocessor_overrides=dev_override,
            )
        self.env_pre, self.env_post = make_env_pre_post_processors(
            env_cfg=self.env_cfg, policy_cfg=self.policy.config
        )
        self._install_chunk_capture()

    @staticmethod
    def _libero_dataset_stats():
        """Normalization statistics GR00T's processor needs to unnormalize actions.

        LeRobot's factory forwards a `dataset_stats` kwarg that callers rarely
        supply; without it the unnormalize step is a no-op and the policy emits
        normalized actions straight into the environment -- roughly 17x too
        small, which looks like a policy that moves but never finishes rather
        than like an error. Loading them from the training dataset is what the
        factory expects.
        """
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

            return LeRobotDatasetMetadata("HuggingFaceVLA/libero").stats
        except Exception:
            return None

    @staticmethod
    def _pipeline_steps(checkpoint: str, config_filename: str) -> dict[str, bool]:
        """Saved pipeline steps: registry name -> does it carry saved state."""
        import json

        local = Path(checkpoint) / config_filename
        if not local.exists():
            from huggingface_hub import hf_hub_download

            local = Path(hf_hub_download(checkpoint, config_filename))
        cfg = json.loads(local.read_text())
        return {s["registry_name"]: bool(s.get("state_file")) for s in cfg["steps"]}

    @staticmethod
    def _find_step(steps: dict[str, bool], role: str) -> str | None:
        matches = [k for k in steps if role in k]
        if len(matches) > 1:
            raise ValueError(f"ambiguous step for role {role!r}: {matches}")
        return matches[0] if matches else None

    def _make_groot_processors(self, checkpoint: str, dev_override: dict):
        """Rebuild GR00T's processor pipelines without losing the device override.

        Mirrors the GR00T branch of `lerobot.policies.factory.make_pre_post_processors`
        -- the same two step overrides it injects -- but keeps the caller's
        device redirect, which that branch drops.
        """
        from lerobot.processor.pipeline import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition, transition_to_batch,
            policy_action_to_transition, transition_to_policy_action,
        )
        from lerobot.utils.constants import ACTION

        action_dim = self.policy.config.output_features[ACTION].shape[0]
        pre_steps = self._pipeline_steps(checkpoint, "policy_preprocessor.json")
        post_steps = self._pipeline_steps(checkpoint, "policy_postprocessor.json")

        # Step names are version-specific -- N1.5 called these
        # `groot_pack_inputs_v3` / `groot_action_unpack_unnormalize_v1`, N1.7
        # calls them `groot_n1_7_pack_inputs_v1` /
        # `groot_action_unpack_unnormalize_v2` -- and an override naming a step
        # that does not exist is a hard KeyError, so they are matched by role.
        pack = self._find_step(pre_steps, "pack_inputs")
        unpack = self._find_step(post_steps, "unpack_unnormalize")

        # Only supply normalization statistics for a step that has none saved.
        # Do NOT pass stats=None: the factory does (it forwards an absent
        # dataset_stats kwarg), but an explicit None overwrites the statistics
        # the step would otherwise restore from the checkpoint -- leaving
        # actions un-unnormalized and several times too small, which shows up as
        # a policy that moves but never completes anything rather than as an
        # error. Equally, overriding a step that *does* carry saved state
        # replaces the checkpoint's own statistics with our guess at them.
        pre_over: dict[str, Any] = dict(dev_override)
        post_over: dict[str, Any] = dict(dev_override)
        if pack and not pre_steps[pack]:
            pre_over[pack] = {"stats": self._libero_dataset_stats(),
                              "normalize_min_max": True}
        if unpack and not post_steps[unpack]:
            post_over[unpack] = {"stats": self._libero_dataset_stats(),
                                 "normalize_min_max": True,
                                 "env_action_dim": action_dim}
        pre = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=checkpoint,
            config_filename="policy_preprocessor.json",
            overrides=pre_over,
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        post = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=checkpoint,
            config_filename="policy_postprocessor.json",
            overrides=post_over,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )
        return pre, post

    def _install_chunk_capture(self) -> None:
        """Capture the full predicted chunk at each replan, for free.

        The policy's public queue is truncated to `n_action_steps`, so
        consecutive queues never overlap and cannot be compared. The underlying
        chunk method returns the full horizon (e.g. 50 steps), of which only
        `n_action_steps` are executed. Wrapping it lets us compare the
        overlapping tail of one prediction against the head of the next --
        i.e. how much the policy revised its own plan -- without spending an
        extra forward pass.

        Method naming differs across policies, so we probe a few candidates and
        degrade gracefully: without capture the sweep still runs, it just loses
        the chunk-shift signal rather than crashing on an unfamiliar policy.
        """
        self._last_chunk: np.ndarray | None = None
        self.chunk_capture_ok = False

        for name in ("_get_action_chunk", "predict_action_chunk", "_get_action_chunks"):
            original = getattr(self.policy, name, None)
            if not callable(original):
                continue

            def wrapped(*a, _orig=original, **kw):
                actions = _orig(*a, **kw)
                try:
                    t = actions[0] if not isinstance(actions, tuple) else actions[0][0]
                    self._last_chunk = t.detach().cpu().float().numpy()
                except Exception:
                    self._last_chunk = None
                return actions

            setattr(self.policy, name, wrapped)
            self.chunk_capture_ok = True
            return

    # -- sim access ---------------------------------------------------------

    def _sim(self) -> Any:
        """The live MjSim underneath the vector env wrappers."""
        sub = self.vec_env.envs[0]
        inner = getattr(sub, "unwrapped", sub)._env
        return inner.sim

    def _reobserve(self, sub: Any) -> dict[str, Any] | None:
        """Re-render after mutating the model.

        The observation returned by reset() predates any scene perturbation, so
        without this the first step of every perturbed episode is rendered from
        the unperturbed scene. On short episodes that is a large fraction of the
        rollout.
        """
        inner = getattr(sub, "unwrapped", sub)._env
        try:
            inner.sim.forward()
            raw = inner.env._get_observations(force_update=True)
            return getattr(sub, "unwrapped", sub)._format_raw_obs(raw)
        except Exception:
            return None

    # -- rollout ------------------------------------------------------------

    def run(
        self,
        perturbations: list[tuple[Any, Any]] | None = None,
        seed: int = 0,
        disagreement_samples: int = 0,
        label: str = "control",
    ) -> Trace:
        from lerobot.envs.utils import preprocess_observation
        from lerobot.utils.constants import ACTION

        perturbations = perturbations or []
        # Global RNG seeding is required for reproducibility: robosuite's
        # placement sampler draws from global state.
        np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)

        sub = self.vec_env.envs[0]
        # LeRobot's LiberoEnv advances `init_state_id` on every reset and never
        # resets it, so the scene a trial gets depends on how many resets the
        # process happened to perform earlier -- not on the seed. That makes a
        # resumed sweep sample different scenes than a single-pass one, and
        # makes any individual trial impossible to reproduce in isolation.
        # Pin it to the seed so (axis, magnitude, seed) fully determines the trial.
        pinned = getattr(sub, "unwrapped", sub)
        if hasattr(pinned, "init_state_id"):
            pinned.init_state_id = seed
        obs, info = self.vec_env.reset(seed=seed)

        # Scene perturbations must be applied AFTER reset -- reset restores the
        # compiled model from XML and discards prior edits.
        if perturbations:
            sim = self._sim()
            for pert, spec in perturbations:
                pert.modify_sim(sim, spec)
            fresh = self._reobserve(sub)
            if fresh is not None:
                obs = self._batch_like(fresh)

        self.policy.reset()
        actions, eefs, grips = [], [], []
        replan_steps, chunk_shift, disagree = [], [], []
        prev_chunk = None
        success = False
        t0 = time.time()

        for step in range(self.max_steps):
            o = preprocess_observation(obs)
            o = attach_task(self.vec_env, o)
            # Language perturbations act on the instruction attached above and
            # before the policy's own preprocessor tokenizes it.
            for pert, spec in perturbations:
                o = self._apply_language(pert, spec, o)
            o = self.env_pre(o)
            # Sensor perturbations act on the policy's view, after the env
            # pipeline has produced tensors in training convention.
            for pert, spec in perturbations:
                o = self._apply_sensor(pert, spec, o)
            o = self.pre(o)

            is_replan = (step % self.n_action_steps) == 0
            with torch.inference_mode():
                action = self.policy.select_action(o)
                if is_replan:
                    chunk = self._peek_chunk()
                    if chunk is not None:
                        replan_steps.append(step)
                        if prev_chunk is not None:
                            ov = prev_chunk.shape[0] - self.n_action_steps
                            if ov > 0:
                                chunk_shift.append(float(np.abs(
                                    prev_chunk[self.n_action_steps:] - chunk[:ov]
                                ).mean()))
                        prev_chunk = chunk
                    if disagreement_samples >= 2:
                        disagree.append(self._sample_disagreement(o, disagreement_samples))

            a = self.env_post({ACTION: self.post(action)})[ACTION].to("cpu").numpy()
            actions.append(a.reshape(-1).copy())
            grips.append(float(a.reshape(-1)[-1]))
            eefs.append(self._eef(sub))

            obs, reward, terminated, truncated, info = self.vec_env.step(a)
            if bool(np.any(info.get("is_success", False))) or float(np.max(reward)) > 0:
                success = True
                break
            if np.any(terminated) or np.any(truncated):
                break

        axis = perturbations[0][1].axis.value if perturbations else "control"
        mag = perturbations[0][1].magnitude if perturbations else 0.0
        return Trace(
            trial_key=f"{self.suite}/t{self.task_id}/{label}/s{seed}",
            axis=axis, magnitude=mag, seed=seed,
            success=success, steps=step + 1, wall_time=time.time() - t0,
            actions=np.array(actions), eef_pos=np.array(eefs), gripper=np.array(grips),
            replan_steps=replan_steps, chunk_shift=chunk_shift,
            chunk_disagreement=disagree,
            meta={"n_action_steps": self.n_action_steps},
        )

    # -- helpers ------------------------------------------------------------

    @classmethod
    def _batch_like(cls, d: dict[str, Any]) -> dict[str, Any]:
        """Add the leading env dimension a 1-env VectorEnv would supply.

        `robot_state` nests two levels deep (eef/gripper/joints -> arrays), so
        this recurses. Batching only the top level yields object-dtype arrays
        that fail opaquely inside torch.from_numpy.
        """
        out: dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out[k] = cls._batch_like(v)
            else:
                arr = np.asarray(v)
                out[k] = arr[None] if arr.dtype != object else arr
        return out

    @staticmethod
    def _apply_sensor(pert: Any, spec: Any, o: dict[str, Any]) -> dict[str, Any]:
        """Route image tensors through a perturbation's observation hook."""
        keys = [k for k in o if k.startswith("observation.images.")]
        if not keys:
            return o
        as_np = {k: o[k].detach().cpu().numpy() for k in keys}
        # (B,C,H,W) -> (H,W,C) for the numpy hooks, then back.
        conv = {k: np.transpose(v[0], (1, 2, 0)) for k, v in as_np.items()}
        out = pert.modify_observation(conv, spec)
        for k in keys:
            arr = np.transpose(out[k], (2, 0, 1))[None]
            o[k] = torch.from_numpy(np.ascontiguousarray(arr)).to(o[k].device, o[k].dtype)
        return o

    @staticmethod
    def _apply_language(pert: Any, spec: Any, o: dict[str, Any]) -> dict[str, Any]:
        """Route the batched instruction through a perturbation's language hook.

        Only fires for perturbations that actually override `modify_instruction`;
        the base implementation is identity, so calling it on every perturbation
        would be harmless but would hide a typo in an axis name behind a no-op.
        """
        if type(pert).modify_instruction is BasePerturbation.modify_instruction:
            return o
        tasks = o.get("task")
        if not tasks:
            raise KeyError(
                "language perturbation requested but the observation carries no "
                "'task' field. A silently-skipped instruction perturbation would "
                "look like language invariance."
            )
        o["task"] = [pert.modify_instruction(str(t), spec) for t in tasks]
        return o

    def _peek_chunk(self) -> np.ndarray | None:
        """The full chunk captured by `_install_chunk_capture` at this replan."""
        return self._last_chunk

    def _sample_disagreement(self, o: dict[str, Any], k: int) -> dict[str, float]:
        from faultline.instrument.signals import chunk_disagreement
        chunks = []
        for _ in range(k):
            self.policy.reset()
            self.policy.select_action(o)
            c = self._peek_chunk()
            if c is not None:
                chunks.append(c)
        if len(chunks) < 2:
            return {}
        n = min(c.shape[0] for c in chunks)
        return chunk_disagreement(np.stack([c[:n] for c in chunks]))

    @staticmethod
    def _eef(sub: Any) -> np.ndarray:
        try:
            inner = getattr(sub, "unwrapped", sub)._env
            return np.asarray(inner.env.robots[0]._hand_pos, dtype=float).reshape(3)
        except Exception:
            return np.zeros(3)

    def close(self) -> None:
        try:
            self.vec_env.close()
        except Exception:
            pass
