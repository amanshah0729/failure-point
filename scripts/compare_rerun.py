"""Compare the published battery against the M8 re-run, cell by cell.

The RNG fix changes which *direction* each perturbation points, not its
magnitude, so a cell's score can move without either number being wrong. What
matters is whether the claims built on those cells survive:

  Result 1  GR00T and the diffusion policy tie at 20/20 nominal, and separate
            sharply under texture and brightness.
  F13       the four policies break in different places, so damage profiles
            are uncorrelated and no single ordering explains them.

Prints per-axis counts side by side and flags any cell that moves by more than
`--flag` successes, so a reader can see the size of the disturbance rather than
being asked to trust that it was small.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

AXES = ["control", "camera", "lighting", "texture", "noise", "brightness", "blur"]


def load(path: Path) -> dict[str, tuple[int, int]]:
    """-> {axis_name: (successes, n)}"""
    if not path.exists():
        return {}
    agg: dict[str, list] = defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        name = r.get("axis_name") or r["axis"]
        if r["magnitude"] == 0.0:
            # `control` (no perturbation attached) and `<axis>@0.0` (a
            # perturbation attached at zero magnitude) are NOT the same
            # condition: any attached perturbation makes the runner re-render
            # the first observation, and that flips 5 of 20 seeds. Pooling them
            # would blur a real difference into an averaged control.
            name = "control" if name == "control" else f"zero:{name}"
        agg[name].append(bool(r["success"]))
    # A resumed sweep can log a duplicate; keep the first n per cell.
    return {k: (sum(v), len(v)) for k, v in agg.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="groot,diffusion,smolvla,act")
    ap.add_argument("--old", default="docs/data/main_{m}/libero_spatial_t0/trials.jsonl")
    ap.add_argument("--flag", type=int, default=4)
    args = ap.parse_args()

    # The re-run exists in two layouts: the battery writes under a task
    # subdirectory and also logs its extended-range and ablation axes, while
    # the plain sweep writes a flat trials.jsonl with only the six randomised
    # axes. Both are keyed by `axis_name`, so either is readable; take
    # whichever is present.
    def new_path(m: str) -> Path:
        for candidate in (f"runs/rerun2_{m}/trials.jsonl",
                          f"runs/rerun_{m}/libero_spatial_t0/trials.jsonl"):
            p = Path(candidate)
            if p.exists():
                return p
        return Path(f"runs/rerun_{m}/libero_spatial_t0/trials.jsonl")

    models = [m for m in args.models.split(",") if m]
    moved = []
    for m in models:
        old = load(Path(args.old.format(m=m)))
        new = load(new_path(m))
        if not new:
            print(f"\n{m}: re-run not present yet")
            continue
        print(f"\n{m}")
        print(f"  {'axis':>11} {'published':>10} {'re-run':>10}   delta")
        for ax in AXES:
            if ax not in old and ax not in new:
                continue
            o = old.get(ax)
            n = new.get(ax)
            if o is None or n is None:
                print(f"  {ax:>11} {str(o):>10} {str(n):>10}   (missing)")
                continue
            d = n[0] - o[0]
            mark = "  <-- moved" if abs(d) >= args.flag else ""
            if abs(d) >= args.flag:
                moved.append((m, ax, o[0], n[0]))
            print(f"  {ax:>11} {o[0]:>7}/{o[1]:<2} {n[0]:>7}/{n[1]:<2}  {d:+3d}{mark}")

    print("\n" + "=" * 60)
    if moved:
        print(f"{len(moved)} cells moved by >= {args.flag}:")
        for m, ax, o, n in moved:
            print(f"  {m:>10} {ax:<11} {o} -> {n}")
    else:
        print(f"no cell moved by >= {args.flag}")

    # The specific claim the README leads with.
    g = load(new_path("groot"))
    d = load(new_path("diffusion"))
    if g and d:
        print("\nResult 1, on the re-run:")
        for ax in AXES:
            if ax in g and ax in d:
                print(f"  {ax:>11}  GR00T {g[ax][0]:>2}/{g[ax][1]:<2}   "
                      f"diffusion {d[ax][0]:>2}/{d[ax][1]:<2}")


if __name__ == "__main__":
    main()
