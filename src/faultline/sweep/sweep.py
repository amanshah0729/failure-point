"""Sweep driver: run a grid of perturbed trials, resumably.

Trials are appended to a JSONL manifest as they complete and the run is keyed
by `(axis, magnitude, seed)`, so re-invoking skips finished work. That matters
for two reasons: long runs get interrupted, and a partially-complete sweep is
still analyzable rather than being lost.

Per-trial arrays (actions, end-effector path, replan shifts) go to a compressed
npz beside the manifest. The manifest alone is enough for degradation curves;
the arrays are needed for onset analysis.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from faultline.perturb.base import Axis, PerturbationSpec
from faultline.perturb.language import LanguageDropout
from faultline.perturb.scene import CameraPose, Lighting, Texture
from faultline.perturb.sensor import CameraDropout, Brightness, GaussianNoise, MotionBlur
from faultline.sweep.runner import TrialRunner

# Axis name -> perturbation instance. Camera is bound to LIBERO's third-person
# camera; the wrist camera is deliberately left untouched so that camera-pose
# results isolate the exocentric view.
AXES = {
    "camera": CameraPose("agentview"),
    "lighting": Lighting(),
    "texture": Texture(),
    "noise": GaussianNoise(),
    "blur": MotionBlur(),
    "brightness": Brightness(),
    # Extended-range variants, for policies that sit at ceiling across the
    # standard range. A model scoring 20/20 on every cell is not measured by
    # that sweep: no threshold can be estimated and any two such models are
    # indistinguishable. These triple the physical severity that magnitude 1.0
    # denotes, so a degradation curve exists to fit.
    #
    # They share the standard variants' Axis, so a given seed draws the same
    # direction of camera shift or blur -- the same perturbation, further along.
    # They are NOT a superset of the standard ladder: camera translation is
    # quadratic in magnitude, so no extended magnitude reproduces both the angle
    # and the translation of a standard cell. Compare within a ladder, in the
    # physical units `describe()` reports, not across the two parameterizations.
    "camera_x3": CameraPose("agentview", max_deg=60.0, max_shift_m=0.30),
    "blur_x3": MotionBlur(max_kernel=27),
    "noise_x3": GaussianNoise(max_sigma=0.45),
    # Camera ablation: is a policy robust to a viewpoint, or ignoring it?
    "drop_main": CameraDropout("image"),
    "drop_wrist": CameraDropout("wrist_image", "image2"),
    # The same question for language. Rewording cannot answer it: a policy that
    # ignores the instruction is trivially robust to rewording.
    "drop_language": LanguageDropout(),
}

DEFAULT_MAGNITUDES = (0.25, 0.5, 0.75, 1.0)


@dataclass
class SweepConfig:
    out_dir: Path
    axes: tuple[str, ...] = ("camera", "lighting", "texture", "noise", "blur", "brightness")
    magnitudes: tuple[float, ...] = DEFAULT_MAGNITUDES
    seeds: tuple[int, ...] = tuple(range(10))
    n_action_steps: int = 20
    max_steps: int = 400
    suite: str = "libero_spatial"
    task_id: int = 0
    checkpoint: str = "HuggingFaceVLA/smolvla_libero"
    # Large policies must be *built* in reduced precision, not cast afterwards
    # (see TrialRunner). Left None for the small policies, where float32 is
    # both affordable and the safer default.
    dtype: "Any | None" = None
    load_kwargs: dict | None = None

    def trials(self) -> list[tuple[str, float, int]]:
        """Control first: the envelope it defines is needed to read everything else."""
        out: list[tuple[str, float, int]] = [("control", 0.0, s) for s in self.seeds]
        for axis in self.axes:
            for mag in self.magnitudes:
                for seed in self.seeds:
                    out.append((axis, mag, seed))
        return out


def _key(axis: str, mag: float, seed: int) -> str:
    return f"{axis}@{mag:.2f}#{seed}"


def load_done(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    done = set()
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            done.add(json.loads(line)["key"])
        except Exception:
            continue
    return done


def run_sweep(cfg: SweepConfig, budget_seconds: float = 540.0, verbose: bool = True) -> dict:
    """Run pending trials until the time budget is spent.

    The budget exists so this can be driven from an environment that caps
    single-invocation runtime; call repeatedly to finish the grid.
    """
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = cfg.out_dir / "trials.jsonl"
    arrays_dir = cfg.out_dir / "arrays"
    arrays_dir.mkdir(exist_ok=True)

    done = load_done(manifest)
    pending = [t for t in cfg.trials() if _key(*t) not in done]
    if not pending:
        return {"status": "complete", "done": len(done), "pending": 0}

    runner = TrialRunner(
        checkpoint=cfg.checkpoint, suite=cfg.suite, task_id=cfg.task_id,
        n_action_steps=cfg.n_action_steps, max_steps=cfg.max_steps,
        dtype=cfg.dtype, load_kwargs=cfg.load_kwargs,
    )
    t_start = time.time()
    ran = 0
    try:
        for axis, mag, seed in pending:
            if time.time() - t_start > budget_seconds:
                break
            perts = []
            if axis != "control":
                p = AXES[axis]
                perts = [(p, PerturbationSpec(axis=p.axis, magnitude=mag, seed=seed))]
            trace = runner.run(perturbations=perts, seed=seed, label=f"{axis}@{mag:.2f}")

            key = _key(axis, mag, seed)
            rec = trace.summary()
            rec.update({"key": key, "axis_name": axis, "n_action_steps": cfg.n_action_steps})
            if axis != "control":
                rec["describes"] = AXES[axis].describe(perts[0][1])
            with manifest.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            np.savez_compressed(
                arrays_dir / f"{key.replace('/', '_')}.npz",
                actions=trace.actions, eef=trace.eef_pos, gripper=trace.gripper,
                replan_steps=np.array(trace.replan_steps),
                chunk_shift=np.array(trace.chunk_shift),
            )
            ran += 1
            if verbose:
                print(f"  [{len(done)+ran}/{len(done)+len(pending)}] {key:24s} "
                      f"success={str(trace.success):5s} steps={trace.steps:3d} "
                      f"({trace.wall_time:.1f}s)", flush=True)
    finally:
        runner.close()

    remaining = len(pending) - ran
    return {
        "status": "complete" if remaining == 0 else "partial",
        "done": len(done) + ran, "pending": remaining,
        "elapsed": round(time.time() - t_start, 1),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/sweep01")
    ap.add_argument("--budget", type=float, default=540.0)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--axes", default="camera,lighting,texture,noise,blur,brightness")
    ap.add_argument("--mags", default=",".join(str(m) for m in DEFAULT_MAGNITUDES),
                    help="comma-separated magnitudes; use '1.0' to test only the "
                         "strongest setting, which has the most power per rollout")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--checkpoint", default="HuggingFaceVLA/smolvla_libero")
    args = ap.parse_args()

    cfg = SweepConfig(
        out_dir=Path(args.out),
        axes=tuple(a for a in args.axes.split(",") if a),
        magnitudes=tuple(float(m) for m in args.mags.split(",")),
        seeds=tuple(range(args.seeds)),
        suite=args.suite,
        task_id=args.task_id,
        checkpoint=args.checkpoint,
    )
    print(json.dumps(run_sweep(cfg, budget_seconds=args.budget)))
