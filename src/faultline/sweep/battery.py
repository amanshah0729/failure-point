"""Task battery: run the same measurement across many (suite, task) pairs.

The single-task results in this repo are only as strong as their coverage, and
two claims have already had to be scoped down when coverage grew -- once when a
second model was added, once when a second task suite was. This runs the
magnitude-1.0 behavioural sweep *and* the action probe for each task in a grid,
so both the fragility ranking and the probe's predictive power are measured on
the same trials rather than on separately-chosen subsets.

Magnitude 1.0 only. With a fixed rollout budget, breadth across tasks buys more
than depth along the magnitude ladder: the ladder shape is already established
on two tasks, whereas whether the ranking holds at all across suites is the
open question.

Resumable at task granularity -- each task writes its own directory, and a task
whose sweep and probe are both complete is skipped.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from faultline.sweep.sweep import AXES, SweepConfig, run_sweep

DEFAULT_GRID = (
    ("libero_spatial", 0), ("libero_spatial", 1), ("libero_spatial", 2),
    ("libero_object", 0), ("libero_object", 1), ("libero_object", 2),
    ("libero_goal", 0), ("libero_goal", 1), ("libero_goal", 2),
    ("libero_10", 0), ("libero_10", 1), ("libero_10", 2),
)


@dataclass
class BatteryConfig:
    out_dir: Path
    grid: tuple[tuple[str, int], ...] = DEFAULT_GRID
    axes: tuple[str, ...] = tuple(AXES)
    seeds: int = 20
    probe_seeds: int = 6
    checkpoint: str = "HuggingFaceVLA/smolvla_libero"
    n_action_steps: int = 20
    max_steps: int = 400
    magnitudes: tuple[float, ...] = (1.0,)
    # Multi-billion-parameter policies need explicit reduced-precision
    # construction and, for GR00T, strict weight loading.
    dtype: object | None = None
    load_kwargs: dict | None = None

    def task_dir(self, suite: str, task: int) -> Path:
        return self.out_dir / f"{suite}_t{task}"


def _probe_path(d: Path) -> Path:
    return d / "probe.json"


def task_complete(cfg: BatteryConfig, suite: str, task: int) -> bool:
    d = cfg.task_dir(suite, task)
    manifest = d / "trials.jsonl"
    if not manifest.exists() or not _probe_path(d).exists():
        return False
    n_expected = cfg.seeds * (1 + len(cfg.axes) * len(cfg.magnitudes))
    return sum(1 for _ in manifest.open()) >= n_expected


def run_probe_for_task(cfg: BatteryConfig, suite: str, task: int) -> dict:
    """Action probe on one task, written beside its behavioural trials."""
    from faultline.instrument.probe import ActionProbe
    from faultline.sweep.runner import TrialRunner

    runner = TrialRunner(
        checkpoint=cfg.checkpoint, suite=suite, task_id=task,
        n_action_steps=cfg.n_action_steps, max_steps=10,
        dtype=cfg.dtype, load_kwargs=cfg.load_kwargs,
    )
    try:
        results = ActionProbe(runner).run(
            {k: v for k, v in AXES.items() if k in cfg.axes}, magnitudes=cfg.magnitudes,
            seeds=tuple(range(cfg.probe_seeds)), verbose=False,
        )
    finally:
        runner.close()

    payload = [
        {"key": r.key(), "axis": r.axis, "magnitude": r.magnitude,
         "d_rep": r.d_representation, "d_act": r.d_action, "gain": r.gain}
        for r in results
    ]
    d = cfg.task_dir(suite, task)
    d.mkdir(parents=True, exist_ok=True)
    _probe_path(d).write_text(json.dumps(payload, indent=1))
    return {"probe_cells": len(payload)}


def run_battery(cfg: BatteryConfig, budget_seconds: float = 480.0, verbose: bool = True) -> dict:
    """Advance the grid until the time budget is spent.

    Returns a status dict; call repeatedly until `status == "complete"`.
    """
    t_start = time.time()
    done, remaining = [], []

    for suite, task in cfg.grid:
        if task_complete(cfg, suite, task):
            done.append(f"{suite}/t{task}")
            continue
        remaining.append((suite, task))

    for suite, task in remaining:
        if time.time() - t_start > budget_seconds:
            break
        d = cfg.task_dir(suite, task)
        sweep_cfg = SweepConfig(
            out_dir=d, magnitudes=cfg.magnitudes, axes=cfg.axes,
            seeds=tuple(range(cfg.seeds)), suite=suite, task_id=task,
            checkpoint=cfg.checkpoint, n_action_steps=cfg.n_action_steps,
            max_steps=cfg.max_steps, dtype=cfg.dtype, load_kwargs=cfg.load_kwargs,
        )
        left = budget_seconds - (time.time() - t_start)
        res = run_sweep(sweep_cfg, budget_seconds=max(30.0, left), verbose=False)
        if verbose:
            print(f"  {suite}/t{task}: sweep {res['status']} "
                  f"({res['done']}/{res['done'] + res['pending']})", flush=True)
        if res["status"] != "complete":
            break  # out of budget mid-task; resume next invocation

        # Probe only once the behavioural side is finished, so the two always
        # describe the same completed task.
        if not _probe_path(d).exists():
            p = run_probe_for_task(cfg, suite, task)
            if verbose:
                print(f"  {suite}/t{task}: probe done ({p['probe_cells']} cells)", flush=True)
        done.append(f"{suite}/t{task}")

    still = [f"{s}/t{t}" for s, t in cfg.grid if not task_complete(cfg, s, t)]
    return {
        "status": "complete" if not still else "partial",
        "tasks_done": len(cfg.grid) - len(still),
        "tasks_total": len(cfg.grid),
        "pending": still[:6],
        "elapsed": round(time.time() - t_start, 1),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/battery")
    ap.add_argument("--budget", type=float, default=480.0)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--checkpoint", default="HuggingFaceVLA/smolvla_libero")
    ap.add_argument("--grid", default="", help="suite:task,... (default: 3 tasks x 4 suites)")
    ap.add_argument("--axes", default="", help="comma-separated axis names (default: all)")
    ap.add_argument("--mags", default="", help="comma-separated magnitudes (default: 1.0). "
                                               "A ladder measures models that saturate at a "
                                               "single magnitude, where a point estimate cannot")
    ap.add_argument("--dtype", default="", choices=["", "bfloat16", "float16", "float32"],
                    help="build the policy at this precision (required for "
                         "multi-billion-parameter checkpoints)")
    ap.add_argument("--strict-load", action="store_true",
                    help="GR00T checkpoints require strict weight loading")
    ap.add_argument("--n-action-steps", type=int, default=20,
                    help="actions executed per replan; use each checkpoint's own "
                         "well-performing setting when comparing models")
    args = ap.parse_args()

    grid = DEFAULT_GRID
    if args.grid:
        grid = tuple(
            (part.split(":")[0], int(part.split(":")[1]))
            for part in args.grid.split(",") if part
        )
    dtype = None
    if args.dtype:
        import torch

        dtype = getattr(torch, args.dtype)
    axes = tuple(a for a in args.axes.split(",") if a) or tuple(AXES)
    unknown = set(axes) - set(AXES)
    if unknown:
        raise SystemExit(f"unknown axes {sorted(unknown)}; known: {sorted(AXES)}")
    mags = tuple(float(m) for m in args.mags.split(",") if m) or (1.0,)
    cfg = BatteryConfig(
        out_dir=Path(args.out), grid=grid, axes=axes, magnitudes=mags,
        seeds=args.seeds, checkpoint=args.checkpoint,
        n_action_steps=args.n_action_steps, dtype=dtype,
        load_kwargs={"strict": True} if args.strict_load else None,
    )
    print(json.dumps(run_battery(cfg, budget_seconds=args.budget)))
