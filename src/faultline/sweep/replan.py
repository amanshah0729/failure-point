"""Replanning-frequency experiment.

`n_action_steps` controls how many actions the policy executes from each
predicted chunk before re-running inference. It is an inference-time knob with
a default baked into the checkpoint config, and evaluations rarely report it.

A pilot on one task found success swinging 40% -> 100% across settings, and
non-monotonically: re-planning *more* often was worse, with an interior
optimum. If that shape holds across tasks it is a real property of
action-chunked flow-matching policies and a concrete reproducibility hazard for
anyone quoting LIBERO numbers. If it does not, the pilot was a task-specific
artifact and should be reported as such.

Cost note: wall-clock scales roughly as 1/n_action_steps, since inference
dominates and a chunk of n actions costs one forward pass. n=5 is ~4x the cost
of n=20, which is why the ladder starts at 5 rather than 1 -- n=1 is known to
be near-total failure and would consume most of the budget proving it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from faultline.sweep.runner import TrialRunner

DEFAULT_LADDER = (5, 10, 20, 30, 50)


@dataclass
class ReplanConfig:
    out_dir: Path
    suite: str = "libero_spatial"
    task_ids: tuple[int, ...] = (0, 1, 2)
    ladder: tuple[int, ...] = DEFAULT_LADDER
    seeds: tuple[int, ...] = tuple(range(20))
    max_steps: int = 400
    checkpoint: str = "HuggingFaceVLA/smolvla_libero"

    def trials(self) -> list[tuple[int, int, int]]:
        """Grouped by task, then by ladder value.

        Grouping by task keeps env+policy construction to once per task rather
        than once per cell; grouping by ladder value within that avoids
        thrashing `n_action_steps` between every trial.
        """
        return [
            (task, n, seed)
            for task in self.task_ids
            for n in self.ladder
            for seed in self.seeds
        ]


def _key(task: int, n: int, seed: int) -> str:
    return f"t{task}/n{n}#{seed}"


def load_done(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    out = set()
    for line in manifest.read_text().splitlines():
        if line.strip():
            try:
                out.add(json.loads(line)["key"])
            except Exception:
                pass
    return out


def run_replan(cfg: ReplanConfig, budget_seconds: float = 500.0, verbose: bool = True) -> dict:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = cfg.out_dir / "replan.jsonl"
    done = load_done(manifest)
    pending = [t for t in cfg.trials() if _key(*t) not in done]
    if not pending:
        return {"status": "complete", "done": len(done), "pending": 0}

    t_start = time.time()
    ran = 0
    runner: TrialRunner | None = None
    current_task: int | None = None

    try:
        for task, n, seed in pending:
            if time.time() - t_start > budget_seconds:
                break
            if task != current_task:
                if runner is not None:
                    runner.close()
                runner = TrialRunner(
                    checkpoint=cfg.checkpoint, suite=cfg.suite, task_id=task,
                    n_action_steps=n, max_steps=cfg.max_steps,
                )
                current_task = task
            # n_action_steps is read at policy.reset(), which run() calls, so
            # setting it here takes effect for this trial.
            runner.n_action_steps = n
            runner.policy.config.n_action_steps = n

            trace = runner.run(seed=seed, label=f"n{n}")
            rec = trace.summary()
            rec.update({"key": _key(task, n, seed), "task_id": task, "n_action_steps": n})
            with manifest.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            ran += 1
            if verbose:
                print(f"  [{len(done)+ran}/{len(done)+len(pending)}] {_key(task,n,seed):16s} "
                      f"success={str(trace.success):5s} steps={trace.steps:3d} "
                      f"({trace.wall_time:.1f}s)", flush=True)
    finally:
        if runner is not None:
            runner.close()

    remaining = len(pending) - ran
    return {
        "status": "complete" if remaining == 0 else "partial",
        "done": len(done) + ran, "pending": remaining,
        "elapsed": round(time.time() - t_start, 1),
    }


def summarize(manifest: Path) -> dict[int, dict[int, tuple[int, int]]]:
    """-> {task_id: {n_action_steps: (successes, n)}}"""
    rows = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    out: dict[int, dict[int, list]] = {}
    for r in rows:
        out.setdefault(r["task_id"], {}).setdefault(r["n_action_steps"], []).append(bool(r["success"]))
    return {t: {n: (sum(v), len(v)) for n, v in sorted(d.items())} for t, d in sorted(out.items())}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/replan01")
    ap.add_argument("--budget", type=float, default=500.0)
    ap.add_argument("--tasks", default="0,1,2")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--ladder", default=",".join(str(n) for n in DEFAULT_LADDER),
                    help="comma-separated n_action_steps values")
    args = ap.parse_args()

    cfg = ReplanConfig(
        out_dir=Path(args.out),
        task_ids=tuple(int(x) for x in args.tasks.split(",")),
        ladder=tuple(int(x) for x in args.ladder.split(",")),
        seeds=tuple(range(args.seeds)),
    )
    print(json.dumps(run_replan(cfg, budget_seconds=args.budget)))
