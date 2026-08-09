"""Scene-level perturbations that mutate the live MuJoCo model.

Unlike sensor perturbations, these change the world itself: where the camera
sits, how the scene is lit, what the surfaces look like. They are applied once
after environment construction, before the first reset, so a single episode
sees a fixed — not drifting — scene.

Everything here writes into `sim.model`, which is MuJoCo's compiled model
struct. That means the perturbation is invisible to the policy's input pipeline
and cannot be accidentally undone by an observation wrapper, and it costs
nothing per step.

Camera pose deserves special note: VLATest found that shifts as small as 5 cm
or 5 degrees can cut success rates to roughly a third of baseline. The default
magnitude mapping here is therefore deliberately fine-grained at the low end,
because the interesting structure lives in the first few degrees and a linear
sweep to 45 degrees would step straight over it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from faultline.perturb.base import Axis, BasePerturbation, PerturbationSpec


def _resolve_model(sim: Any) -> Any:
    """Accept a robosuite `sim`, a raw MjModel, or anything exposing `.model`."""
    if hasattr(sim, "model"):
        model = sim.model
        # robosuite wraps MjModel; unwrap one more level if needed
        return getattr(model, "_model", model)
    return sim


class CameraPose(BasePerturbation):
    """Perturb third-person camera position and orientation.

    magnitude 1.0 -> 20 deg of angular offset and 10 cm of translation, applied
    in a direction drawn deterministically from the spec seed. The mapping is
    quadratic in magnitude for translation so that low magnitudes explore the
    centimetre regime where policies are known to be brittle.
    """

    axis = Axis.CAMERA
    MAX_DEG = 20.0
    MAX_SHIFT_M = 0.10

    def __init__(self, camera_name: str = "agentview",
                 max_deg: float | None = None,
                 max_shift_m: float | None = None) -> None:
        """`max_deg`/`max_shift_m` override what magnitude 1.0 means physically.

        Needed because a policy that scores at ceiling across the standard
        range is not measured by it: every cell reads the same and no
        threshold can be estimated. Extending the range rather than the
        magnitude keeps magnitude normalized to [0, 1] and keeps results
        comparable in physical units (degrees, centimetres), which is what
        should be compared across models anyway.
        """
        self.camera_name = camera_name
        if max_deg is not None:
            self.MAX_DEG = max_deg
        if max_shift_m is not None:
            self.MAX_SHIFT_M = max_shift_m

    def describe(self, spec: PerturbationSpec) -> str:
        deg = spec.magnitude * self.MAX_DEG
        shift = (spec.magnitude**2) * self.MAX_SHIFT_M
        return f"{deg:.1f}deg / {shift * 100:.1f}cm"

    def _camera_id(self, model: Any) -> int | None:
        try:
            import mujoco

            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name)
            return None if cid < 0 else cid
        except Exception:
            return None

    def modify_sim(self, sim: Any, spec: PerturbationSpec) -> None:
        if spec.is_control:
            return
        import mujoco

        model = _resolve_model(sim)
        cid = self._camera_id(model)
        if cid is None:
            raise KeyError(
                f"camera {self.camera_name!r} not found in model. "
                "Available cameras must be listed before sweeping this axis."
            )

        rng = self.rng(spec)
        # Random unit axis for rotation and a random unit direction for shift.
        axis_vec = rng.normal(size=3)
        axis_vec /= np.linalg.norm(axis_vec)
        angle = np.deg2rad(spec.magnitude * self.MAX_DEG)
        shift_dir = rng.normal(size=3)
        shift_dir /= np.linalg.norm(shift_dir)
        shift = shift_dir * (spec.magnitude**2) * self.MAX_SHIFT_M

        model.cam_pos[cid] = model.cam_pos[cid] + shift

        # Compose the existing camera quaternion with the perturbation rotation.
        dq = np.empty(4)
        mujoco.mju_axisAngle2Quat(dq, axis_vec, angle)
        out = np.empty(4)
        mujoco.mju_mulQuat(out, dq, model.cam_quat[cid])
        model.cam_quat[cid] = out


class Lighting(BasePerturbation):
    """Perturb light intensity, color temperature, and direction.

    magnitude 1.0 -> up to 60% intensity change, a visible warm/cool colour
    cast, and 25 deg of direction change. Applied to every light in the model
    so scenes with multiple lights degrade coherently rather than developing
    physically impossible mixed lighting.
    """

    axis = Axis.LIGHTING
    MAX_INTENSITY_DELTA = 0.6
    MAX_COLOR_CAST = 0.25
    MAX_DIR_DEG = 25.0

    def describe(self, spec: PerturbationSpec) -> str:
        return (
            f"intensity{spec.magnitude * self.MAX_INTENSITY_DELTA:+.0%} / "
            f"{spec.magnitude * self.MAX_DIR_DEG:.0f}deg"
        )

    def modify_sim(self, sim: Any, spec: PerturbationSpec) -> None:
        if spec.is_control:
            return
        model = _resolve_model(sim)
        n = int(getattr(model, "nlight", 0))
        if n == 0:
            return

        rng = self.rng(spec)
        sign = 1.0 if rng.random() > 0.5 else -1.0
        gain = 1.0 + sign * spec.magnitude * self.MAX_INTENSITY_DELTA
        # Warm cast raises red and lowers blue; cool does the reverse.
        cast = sign * spec.magnitude * self.MAX_COLOR_CAST
        tint = np.array([1.0 + cast, 1.0, 1.0 - cast])

        for i in range(n):
            model.light_diffuse[i] = np.clip(model.light_diffuse[i] * gain * tint, 0.0, 1.0)
            model.light_specular[i] = np.clip(model.light_specular[i] * gain, 0.0, 1.0)
            if hasattr(model, "light_ambient"):
                model.light_ambient[i] = np.clip(model.light_ambient[i] * gain, 0.0, 1.0)

            d = np.array(model.light_dir[i], dtype=float)
            norm = np.linalg.norm(d)
            if norm < 1e-9:
                continue
            d /= norm
            # Rotate the direction by a small random angle via Rodrigues.
            k = rng.normal(size=3)
            k -= k.dot(d) * d  # component orthogonal to d
            kn = np.linalg.norm(k)
            if kn < 1e-9:
                continue
            k /= kn
            th = np.deg2rad(spec.magnitude * self.MAX_DIR_DEG)
            model.light_dir[i] = d * np.cos(th) + np.cross(k, d) * np.sin(th)


class Texture(BasePerturbation):
    """Recolour scene materials without changing geometry.

    Operates on `geom_rgba` for static (non-robot, non-target) geoms. We shift
    hue rather than randomising outright so that contrast between objects and
    background is broadly preserved — the aim is to test appearance robustness,
    not to make the target invisible, which would conflate two failure modes.
    """

    axis = Axis.TEXTURE
    MAX_SHIFT = 0.35

    def __init__(self, exclude_substrings: tuple[str, ...] = ("robot", "gripper")) -> None:
        self.exclude = exclude_substrings

    def describe(self, spec: PerturbationSpec) -> str:
        return f"hue shift {spec.magnitude * self.MAX_SHIFT:.2f}"

    def modify_sim(self, sim: Any, spec: PerturbationSpec) -> None:
        if spec.is_control:
            return
        import mujoco

        model = _resolve_model(sim)
        rng = self.rng(spec)
        amount = spec.magnitude * self.MAX_SHIFT
        # A fixed random rotation applied to all RGB triples: consistent recolour.
        delta = rng.normal(size=3)
        delta /= np.linalg.norm(delta)
        delta *= amount

        for gid in range(int(model.ngeom)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if any(s in name.lower() for s in self.exclude):
                continue
            rgba = model.geom_rgba[gid]
            model.geom_rgba[gid][:3] = np.clip(rgba[:3] + delta, 0.05, 1.0)
