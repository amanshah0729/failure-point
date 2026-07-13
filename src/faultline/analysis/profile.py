"""Robustness profiles: turn a sweep manifest into comparable per-axis curves.

Success rates from ~10 rollouts per cell carry large uncertainty, and the
temptation to read structure into noise is the main way robustness studies go
wrong. Everything here reports a Wilson interval alongside the point estimate,
and `significant_drop` states plainly whether a cell is distinguishable from
control rather than leaving that to the reader's eye.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval.

    Preferred over the normal approximation because cells here are small and
    often near 0 or 1, where the normal interval produces impossible bounds
    (below 0 or above 1) and badly wrong coverage.
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class Cell:
    axis: str
    magnitude: float
    successes: int
    n: int
    mean_steps: float
    label: str = ""

    @property
    def rate(self) -> float:
        return self.successes / self.n if self.n else float("nan")

    @property
    def ci(self) -> tuple[float, float]:
        return wilson_interval(self.successes, self.n)


@dataclass
class Profile:
    """All cells for one sweep, plus the control condition they are read against."""

    control: Cell
    cells: list[Cell]

    def axes(self) -> list[str]:
        seen: list[str] = []
        for c in self.cells:
            if c.axis not in seen:
                seen.append(c.axis)
        return seen

    def curve(self, axis: str) -> list[Cell]:
        return sorted([c for c in self.cells if c.axis == axis], key=lambda c: c.magnitude)

    def significant_drop(self, cell: Cell) -> bool:
        """True when the cell's Wilson interval is disjoint from control's.

        Deliberately conservative. With n=10 per cell only large effects clear
        this bar, which is the honest situation rather than a limitation to
        work around.
        """
        lo, hi = cell.ci
        clo, chi = self.control.ci
        return hi < clo

    def fragility(self, axis: str) -> float:
        """Mean success drop relative to control across the magnitude ladder.

        A single scalar for ranking axes. Positive means the axis hurts.
        Averaging over the ladder rather than taking the worst cell avoids
        letting one noisy endpoint decide the ranking.
        """
        cs = self.curve(axis)
        if not cs:
            return float("nan")
        return float(np.mean([self.control.rate - c.rate for c in cs]))

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(((a, self.fragility(a)) for a in self.axes()),
                      key=lambda t: t[1], reverse=True)


def load_profile(manifest: Path) -> Profile:
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no trials in {manifest}")

    buckets: dict[tuple[str, float], list[dict]] = {}
    for r in rows:
        buckets.setdefault((r["axis_name"], float(r["magnitude"])), []).append(r)

    def make(axis: str, mag: float, rs: list[dict]) -> Cell:
        return Cell(
            axis=axis, magnitude=mag,
            successes=sum(bool(r["success"]) for r in rs), n=len(rs),
            mean_steps=float(np.mean([r["steps"] for r in rs])),
            label=next((r.get("describes", "") for r in rs if r.get("describes")), ""),
        )

    control_rows = buckets.pop(("control", 0.0), [])
    if not control_rows:
        raise ValueError("sweep has no control condition; nothing to compare against")
    control = make("control", 0.0, control_rows)
    cells = [make(a, m, rs) for (a, m), rs in sorted(buckets.items())]
    return Profile(control=control, cells=cells)


def format_table(p: Profile) -> str:
    mags = sorted({c.magnitude for c in p.cells})
    head = f"{'axis':12s}" + "".join(f"{m:>16.2f}" for m in mags) + f"{'fragility':>12s}"
    lines = [
        f"control: {p.control.successes}/{p.control.n} = {p.control.rate:.0%} "
        f"[{p.control.ci[0]:.0%}, {p.control.ci[1]:.0%}]   "
        f"(mean steps {p.control.mean_steps:.0f})",
        "",
        head,
        "-" * len(head),
    ]
    for axis, frag in p.ranked():
        row = f"{axis:12s}"
        by_mag = {c.magnitude: c for c in p.curve(axis)}
        for m in mags:
            c = by_mag.get(m)
            if c is None:
                row += f"{'-':>16s}"
            else:
                star = "*" if p.significant_drop(c) else " "
                row += f"{c.rate:>13.0%}{star:>3s}"
        lines.append(row + f"{frag:>+12.0%}")
    lines.append("")
    lines.append("* = Wilson 95% interval disjoint from control (conservative)")
    return "\n".join(lines)
