"""Figure generation for a robustness sweep.

Form choice: small multiples rather than six overlaid series. With six axes on
one plot, color has to carry identity and the lines cross constantly; faceted
panels put identity in the panel title, which frees color to encode the thing
that actually matters (whether a point is distinguishable from control).

Palette is two categorical slots plus neutral ink, validated for both light and
dark surfaces (CVD ΔE 21.6 light / 19.2 dark, all contrast >= 3:1). Significance
is double-encoded -- color AND a filled marker AND an asterisk -- so it never
rests on hue alone.

These render to PNG for the README. A README figure is static by nature, so the
hover layer the interaction guidance calls for does not apply; the numbers are
also emitted as a Markdown table so the data is readable without the image.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from faultline.analysis.profile import Profile

# Validated categorical slots (light mode) + neutral ink.
BLUE = "#2a78d6"
RED = "#e34948"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8a85"
GRID = "#e3e3df"
SURFACE = "#fcfcfb"


def _style(ax: plt.Axes) -> None:
    """Recessive axes: the data should be the darkest thing in the panel."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=1.0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def degradation_grid(p: Profile, out: Path, title: str = "") -> Path:
    axes_names = [a for a, _ in p.ranked()]
    ncol = 3
    nrow = int(np.ceil(len(axes_names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(11.5, 3.2 * nrow), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    axs = np.atleast_1d(axs).ravel()

    c_lo, c_hi = p.control.ci
    for ax, name in zip(axs, axes_names):
        _style(ax)
        cells = p.curve(name)
        x = [0.0] + [c.magnitude for c in cells]
        y = [p.control.rate] + [c.rate for c in cells]
        lo = [c_lo] + [c.ci[0] for c in cells]
        hi = [c_hi] + [c.ci[1] for c in cells]

        # Control reference: a horizontal band, so "did it leave the baseline?"
        # is answered by geometry rather than by comparing two numbers.
        ax.axhspan(c_lo, c_hi, color=MUTED, alpha=0.13, lw=0)
        ax.axhline(p.control.rate, color=MUTED, lw=1.4, ls=(0, (4, 3)), zorder=2)

        ax.fill_between(x, lo, hi, color=BLUE, alpha=0.15, lw=0, zorder=3)
        ax.plot(x, y, color=BLUE, lw=2.0, zorder=4, solid_capstyle="round")

        for c in cells:
            sig = p.significant_drop(c)
            ax.plot([c.magnitude], [c.rate], marker="o", ms=8 if sig else 7,
                    mfc=RED if sig else SURFACE, mec=RED if sig else BLUE,
                    mew=2.0, zorder=5)
            if sig:
                ax.annotate("*", (c.magnitude, c.rate), textcoords="offset points",
                            xytext=(0, 9), ha="center", color=RED,
                            fontsize=15, fontweight="bold", zorder=6)

        frag = p.fragility(name)
        ax.set_title(f"{name}   ({frag:+.0%})", fontsize=11, color=INK,
                     fontweight="600", loc="left", pad=8)
        ax.set_xlim(-0.06, 1.06)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

    for ax in axs[len(axes_names):]:
        ax.set_visible(False)
    for ax in axs[: len(axes_names)]:
        ax.set_xlabel("perturbation magnitude", fontsize=9, color=INK_2)
    axs[0].set_ylabel("task success rate", fontsize=9, color=INK_2)

    head = title or "Robustness profile — SmolVLA on LIBERO-spatial task 0"
    fig.suptitle(head, fontsize=13.5, color=INK, fontweight="700", x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.945,
             f"Dashed line + band = control ({p.control.successes}/{p.control.n}, "
             f"Wilson 95% CI).  Red * = cell interval disjoint from control.  "
             f"Panel label shows mean drop vs control.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def fragility_ranking(p: Profile, out: Path) -> Path:
    ranked = p.ranked()
    names = [n for n, _ in ranked][::-1]
    vals = [v for _, v in ranked][::-1]

    fig, ax = plt.subplots(figsize=(7.6, 0.52 * len(names) + 1.9))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(False, axis="y"); ax.grid(True, axis="x", color=GRID, linewidth=0.8)

    # A single measure with a meaningful zero: bars, diverging around 0 by sign.
    colors = [RED if v > 0.25 else BLUE for v in vals]
    ax.barh(names, vals, color=colors, height=0.58, zorder=3)
    ax.axvline(0, color=INK_2, lw=1.2, zorder=4)

    for n, v in zip(names, vals):
        off = 0.008 if v >= 0 else -0.008
        ax.annotate(f"{v:+.0%}", (v, n), xytext=(4 if v >= 0 else -4, 0),
                    textcoords="offset points", va="center",
                    ha="left" if v >= 0 else "right", fontsize=9.5, color=INK)

    ax.set_xlabel("mean success drop vs control  (higher = more fragile)",
                  fontsize=9, color=INK_2)
    ax.set_title("Which perturbation axis breaks the policy?", fontsize=12.5,
                 color=INK, fontweight="700", loc="left", pad=10)
    lim = max(0.05, max(abs(min(vals)), abs(max(vals))) * 1.25)
    ax.set_xlim(min(-0.08, -lim * 0.5), lim)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def markdown_table(p: Profile) -> str:
    """Same numbers as the figure, readable without the image.

    Carries the Holm-adjusted p-value for each axis's strongest cell, so the
    table cannot be read as if every visible dip were a finding.
    """
    mags = sorted({c.magnitude for c in p.cells})
    try:
        pv = p.pvalues()
    except Exception:  # scipy unavailable
        pv = {}

    lines = [
        f"Control: **{p.control.successes}/{p.control.n} = {p.control.rate:.0%}** "
        f"(Wilson 95% CI {p.control.ci[0]:.0%}–{p.control.ci[1]:.0%}), n={p.control.n} per cell",
        "",
        "| axis | " + " | ".join(f"{m:.2f}" for m in mags) + " | fragility | best p (Holm) |",
        "|---|" + "---|" * (len(mags) + 2),
    ]
    for axis, frag in p.ranked():
        by = {c.magnitude: c for c in p.curve(axis)}
        cells = []
        for m in mags:
            c = by.get(m)
            if c is None:
                cells.append("–")
            else:
                sig = bool(pv.get((c.axis, c.magnitude), {}).get("significant"))
                cells.append(f"**{c.rate:.0%}**" if sig else f"{c.rate:.0%}")
        ps = [pv.get((axis, m), {}).get("p_holm", 1.0) for m in mags if (axis, m) in pv]
        best = min(ps) if ps else float("nan")
        pstr = "n/a" if best != best else (f"**{best:.4f}**" if best < 0.05 else f"{best:.2f}")
        lines.append(f"| `{axis}` | " + " | ".join(cells) + f" | **{frag:+.0%}** | {pstr} |")
    lines += [
        "",
        "One-sided Fisher exact test vs control, Holm-corrected across all "
        f"{len(pv) if pv else 0} cells. **Bold** = significant at alpha=0.05.",
    ]
    return "\n".join(lines)


def replan_ladder(summary: dict, out: Path, seeds_per_cell: int = 20) -> Path:
    """Success vs replanning horizon, per task plus pooled.

    Two panels rather than one: per-task curves show whether the effect is
    consistent, and the pooled curve shows the effect size once task-level
    noise is averaged out. Showing only the pooled curve would hide
    disagreement between tasks; showing only per-task curves invites reading
    noise as structure at n=20 per cell.
    """
    from faultline.analysis.profile import wilson_interval

    ladder = sorted({n for d in summary.values() for n in d})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    fig.patch.set_facecolor(SURFACE)

    _style(ax1)
    for i, (task, d) in enumerate(sorted(summary.items())):
        xs = [n for n in ladder if n in d]
        ys = [d[n][0] / d[n][1] for n in xs]
        ax1.plot(xs, ys, marker="o", ms=6, lw=1.8, color=BLUE,
                 alpha=1.0 - 0.22 * i, label=f"task {task}", zorder=4)
        ax1.annotate(f"task {task}", (xs[-1], ys[-1]), xytext=(6, 0),
                     textcoords="offset points", fontsize=9, color=INK_2, va="center")
    ax1.set_xscale("log")
    ax1.set_xticks(ladder); ax1.set_xticklabels([str(n) for n in ladder])
    ax1.set_ylim(0, 1.02)
    ax1.set_yticks([0, .25, .5, .75, 1.0]); ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("n_action_steps  (actions executed per replan)", fontsize=9, color=INK_2)
    ax1.set_ylabel("task success rate", fontsize=9, color=INK_2)
    ax1.set_title("Per task", fontsize=11, color=INK, fontweight="700", loc="left", pad=8)

    _style(ax2)
    xs, ys, los, his = [], [], [], []
    for n in ladder:
        a = sum(d[n][0] for d in summary.values() if n in d)
        b = sum(d[n][1] for d in summary.values() if n in d)
        if b == 0:
            continue
        lo, hi = wilson_interval(a, b)
        xs.append(n); ys.append(a / b); los.append(lo); his.append(hi)
    ax2.fill_between(xs, los, his, color=BLUE, alpha=0.15, lw=0, zorder=3)
    ax2.plot(xs, ys, marker="o", ms=7, lw=2.2, color=BLUE, zorder=4)
    worst = int(np.argmin(ys))
    ax2.plot([xs[worst]], [ys[worst]], marker="o", ms=9, mfc=RED, mec=RED, zorder=5)
    ax2.annotate(f"{ys[worst]:.0%}", (xs[worst], ys[worst]), xytext=(0, -18),
                 textcoords="offset points", ha="center", fontsize=10,
                 color=RED, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xticks(xs); ax2.set_xticklabels([str(n) for n in xs])
    ax2.set_ylim(0, 1.02)
    ax2.set_yticks([0, .25, .5, .75, 1.0]); ax2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("n_action_steps", fontsize=9, color=INK_2)
    ax2.set_title("Pooled (Wilson 95% CI)", fontsize=11, color=INK,
                  fontweight="700", loc="left", pad=8)

    fig.suptitle("Replanning horizon vs success — SmolVLA on LIBERO-spatial",
                 fontsize=13, color=INK, fontweight="700", x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.935,
             f"{seeds_per_cell} rollouts per cell. Executing the full 50-step chunk before "
             f"replanning is worst on every task.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def cross_task_replication(per_task: dict, out: Path, magnitude: float = 1.0) -> Path:
    """Per-axis success drop, one bar per task, grouped by axis.

    The question this figure answers is not "how big is the effect" but "does
    the ordering replicate". Grouped bars make that legible: if the geometric
    axes are consistently deeper than the photometric ones, the groups separate
    visually without needing the reader to compare numbers across three tables.

    `per_task` maps task_id -> Profile.
    """
    axes_order, means = [], []
    for a in ("camera", "blur", "noise", "texture", "brightness", "lighting"):
        ds = []
        for prof in per_task.values():
            cs = [c for c in prof.curve(a) if abs(c.magnitude - magnitude) < 1e-9]
            if cs:
                ds.append(cs[0].rate - prof.control.rate)
        if ds:
            axes_order.append(a)
            means.append(float(np.mean(ds)))

    tasks = sorted(per_task)
    n_t = len(tasks)
    width = 0.8 / n_t
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(False, axis="x")

    x = np.arange(len(axes_order))
    for i, t in enumerate(tasks):
        prof = per_task[t]
        vals = []
        for a in axes_order:
            cs = [c for c in prof.curve(a) if abs(c.magnitude - magnitude) < 1e-9]
            vals.append(cs[0].rate - prof.control.rate if cs else np.nan)
        # Colour by group, not by task: the claim is about which axes hurt.
        colors = [RED if m < -0.3 else BLUE for m in means]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92,
               color=colors, alpha=1.0 - 0.2 * i, zorder=3,
               label=f"task {t}")

    ax.axhline(0, color=INK_2, lw=1.2, zorder=4)
    # Separator between the geometric and photometric groups.
    split = sum(1 for m in means if m < -0.3)
    if 0 < split < len(axes_order):
        ax.axvline(split - 0.5, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.annotate("degrades spatial structure", (split / 2 - 0.5, 0.13),
                    ha="center", fontsize=9.5, color=RED, fontweight="600")
        ax.annotate("changes appearance only", ((split + len(axes_order)) / 2 - 0.5, 0.13),
                    ha="center", fontsize=9.5, color=INK_2, fontweight="600")

    ax.set_xticks(x); ax.set_xticklabels(axes_order, fontsize=10)
    ax.set_ylabel("success drop vs control", fontsize=9, color=INK_2)
    ax.set_yticks([-0.75, -0.5, -0.25, 0, 0.25])
    ax.set_yticklabels(["-75", "-50", "-25", "0", "+25 pts"])
    ax.set_ylim(-0.78, 0.26)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=3)
    ax.set_title("Does the fragility ranking replicate across tasks?",
                 fontsize=13, color=INK, fontweight="700", loc="left", pad=10)
    fig.text(0.012, 0.90,
             "SmolVLA, LIBERO-spatial tasks 0-2, perturbation magnitude 1.0, n=20 per cell. "
             "The three worst axes are the same in all three tasks.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def representation_vs_behaviour(rows: list[tuple[str, float, float]], out: Path) -> Path:
    """Perceptual damage (x) against behavioural damage (y), one point per axis.

    A scatter rather than two bar charts because the claim is about the
    *relationship* between the two quantities -- specifically that it is weak,
    and that one axis sits far off any trend. Bars would show the values and
    hide the dissociation.

    `rows` is (axis, representation_shift, success_drop).
    """
    xs = np.array([r[1] for r in rows])
    ys = np.array([r[2] for r in rows]) * 100

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)

    # Reference: where points would sit if damage were proportional to
    # perceptual change, anchored on the noise axis.
    ref_i = int(np.argmax(xs))
    slope = ys[ref_i] / xs[ref_i]
    gx = np.linspace(0, xs.max() * 1.15, 50)
    ax.plot(gx, slope * gx, color=MUTED, lw=1.3, ls=(0, (4, 3)), zorder=2)
    ax.annotate("if damage tracked perception", (gx[-1], slope * gx[-1]),
                xytext=(-8, 10), textcoords="offset points", ha="right",
                fontsize=9, color=MUTED, style="italic")

    for (name, x, y) in rows:
        y = y * 100
        # Red = far above the reference line, i.e. more damage than perceptual
        # change accounts for.
        outlier = y < slope * x - 18
        ax.plot([x], [y], marker="o", ms=11,
                mfc=RED if outlier else BLUE, mec=SURFACE, mew=1.8, zorder=5)
        ax.annotate(name, (x, y), xytext=(11, -3), textcoords="offset points",
                    fontsize=10, color=RED if outlier else INK,
                    fontweight="700" if outlier else "400", zorder=6)

    ax.axhline(0, color=INK_2, lw=1.0, zorder=3)
    ax.set_xlabel("perceptual damage  —  vision-tower representation shift (cosine distance)",
                  fontsize=9.5, color=INK_2)
    ax.set_ylabel("behavioural damage  —  success drop (pts)", fontsize=9.5, color=INK_2)
    ax.set_xlim(-0.003, xs.max() * 1.18)
    ax.set_ylim(min(ys.min() * 1.2, -65), 12)
    ax.set_title("Perceptual damage does not explain behavioural damage",
                 fontsize=13, color=INK, fontweight="700", loc="left", pad=10)
    fig.text(0.012, 0.905,
             "camera shifts the visual representation less than half as much as brightness, "
             "and costs 7x the success rate.",
             fontsize=9.5, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def action_probe_scatter(cells: list[tuple[str, float, float]], out: Path) -> Path:
    """Single-frame action deviation (x) against rollout success drop (y).

    One point per (axis, magnitude) cell. The claim is that a cheap static
    probe predicts an expensive behavioural measurement, so the figure needs to
    show the fit AND the scatter around it -- a bare correlation coefficient
    would hide that the relationship is useful for ranking rather than precise.
    """
    xs = np.array([c[1] for c in cells])
    ys = np.array([c[2] for c in cells])
    axes = [c[0].split("@")[0] for c in cells]
    geometric = {"camera", "blur", "noise"}

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)

    m, b = np.polyfit(xs, ys, 1)
    gx = np.linspace(xs.min() * 0.9, xs.max() * 1.05, 50)
    ax.plot(gx, m * gx + b, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=2)

    for (name, x, y), a in zip(cells, axes):
        col = RED if a in geometric else BLUE
        ax.plot([x], [y], marker="o", ms=8, mfc=col, mec=SURFACE, mew=1.4, zorder=5)

    # Label only the extremes; a label on all 24 points is unreadable.
    for i in list(np.argsort(-xs)[:2]) + list(np.argsort(xs)[:2]):
        ax.annotate(cells[i][0], (xs[i], ys[i]), xytext=(9, -3),
                    textcoords="offset points", fontsize=9, color=INK_2)

    r = np.corrcoef(xs, ys)[0, 1]
    ax.axhline(0, color=INK_2, lw=1.0, zorder=3)
    ax.set_xlabel("single-frame action deviation  (one forward pass, no rollouts)",
                  fontsize=9.5, color=INK_2)
    ax.set_ylabel("rollout success drop (pts)  —  30 episodes per cell", fontsize=9.5, color=INK_2)
    ax.set_title(f"A cheap probe predicts expensive evaluation   (r = {r:.2f}, n = {len(cells)})",
                 fontsize=13, color=INK, fontweight="700", loc="left", pad=10)

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc=RED, mec=SURFACE, ms=8, label="geometric axis"),
        Line2D([], [], marker="o", ls="", mfc=BLUE, mec=SURFACE, ms=8, label="photometric axis"),
    ], frameon=False, fontsize=9, loc="lower left")

    fig.text(0.012, 0.905,
             "Each point is one (axis, magnitude) cell. The probe costs ~0.5s; the "
             "rollout estimate it predicts costs ~3.5 minutes.",
             fontsize=9.5, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def action_probe_replication(panels: list[tuple[str, list[tuple[str, float, float]]]], out: Path) -> Path:
    """Probe-vs-damage scatter, one panel per task.

    The single-task version answers "does this correlate"; this answers "does it
    correlate again on data it was not developed against", which is the question
    that decides whether the probe is a tool or a coincidence. Panels share
    axes so the slopes are visually comparable.
    """
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(5.6 * n, 4.9), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    axs = np.atleast_1d(axs)
    geometric = {"camera", "blur", "noise"}

    for ax, (title, cells) in zip(axs, panels):
        _style(ax)
        xs = np.array([c[1] for c in cells])
        ys = np.array([c[2] for c in cells])
        m, b = np.polyfit(xs, ys, 1)
        gx = np.linspace(xs.min() * 0.9, xs.max() * 1.05, 40)
        ax.plot(gx, m * gx + b, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=2)
        for (name, x, y) in cells:
            col = RED if name.split("@")[0] in geometric else BLUE
            ax.plot([x], [y], marker="o", ms=7.5, mfc=col, mec=SURFACE, mew=1.3, zorder=5)
        r = np.corrcoef(xs, ys)[0, 1]
        ax.axhline(0, color=INK_2, lw=1.0, zorder=3)
        ax.set_title(f"{title}    r = {r:.2f}", fontsize=11.5, color=INK,
                     fontweight="700", loc="left", pad=8)
        ax.set_xlabel("single-frame action deviation", fontsize=9, color=INK_2)
    axs[0].set_ylabel("rollout success drop (pts)", fontsize=9, color=INK_2)

    from matplotlib.lines import Line2D
    axs[0].legend(handles=[
        Line2D([], [], marker="o", ls="", mfc=RED, mec=SURFACE, ms=7.5, label="geometric"),
        Line2D([], [], marker="o", ls="", mfc=BLUE, mec=SURFACE, ms=7.5, label="photometric"),
    ], frameon=False, fontsize=9, loc="lower left")

    fig.suptitle("The probe replicates on an independent task",
                 fontsize=13.5, color=INK, fontweight="700", x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.935,
             "24 (axis, magnitude) cells per task, 30 and 20 rollouts per cell. "
             "One forward pass predicts a measurement costing ~3.5 minutes.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def cross_model(sm_damage: dict, act_damage: dict, sm_ctrl: float, act_ctrl: float,
                out: Path) -> Path:
    """Per-axis damage for two architectures side by side.

    Paired bars rather than two panels: the claim is about the *difference*
    between the models on each axis, and paired bars put the two numbers
    adjacent so the reader compares them directly instead of across a gap.
    """
    axes = [a for a in ("camera", "blur", "noise", "texture", "brightness", "lighting")
            if a in sm_damage and a in act_damage]
    x = np.arange(len(axes))
    w = 0.38

    fig, ax = plt.subplots(figsize=(10.6, 4.9))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(False, axis="x")

    sm = [sm_damage[a] for a in axes]
    ac = [act_damage[a] for a in axes]
    ax.bar(x - w / 2, sm, w * 0.92, color=BLUE, zorder=3,
           label=f"SmolVLA  450M, VLM backbone  (control {sm_ctrl:.0f}%)")
    ax.bar(x + w / 2, ac, w * 0.92, color=RED, zorder=3,
           label=f"ACT  52M, no VLM  (control {act_ctrl:.0f}%)")
    ax.axhline(0, color=INK_2, lw=1.2, zorder=4)

    # Call out the axes where the two models most disagree. Anchored just under
    # the zero line rather than under the bars, which vary in depth and would
    # otherwise collide with the legend.
    for i, a in enumerate(axes):
        gap = sm_damage[a] - act_damage[a]
        if gap > 45:
            ax.annotate(f"{gap:.0f} pt gap", (i, 4.5), ha="center",
                        fontsize=9.5, color=INK, fontweight="700", zorder=6)

    ax.set_xticks(x); ax.set_xticklabels(axes, fontsize=10.5)
    ax.set_ylabel("success drop vs each model's own control (pts)", fontsize=9, color=INK_2)
    ax.set_ylim(min(min(sm), min(ac)) - 10, 14)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    ax.set_title("Robustness is not a property of task performance",
                 fontsize=13, color=INK, fontweight="700", loc="left", pad=10)
    fig.text(0.012, 0.905,
             "ACT scores higher than SmolVLA on the unperturbed task and collapses under almost "
             "every perturbation. LIBERO-spatial task 0, magnitude 1.0.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def battery_summary(per_task: dict, probe_r: dict, out: Path, floor_tasks: tuple = ()) -> Path:
    """Left: per-axis damage across every task. Right: probe correlation per task.

    A strip plot rather than bars because the claim is about *consistency* --
    that every task agrees on which axes are dangerous. Means alone would hide
    whether that agreement exists, and error bars would imply a distributional
    assumption the 12 points do not support.
    """
    AX = ["camera", "blur", "noise", "brightness", "texture", "lighting"]
    geometric = {"camera", "blur", "noise"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0),
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor(SURFACE)

    _style(ax1)
    rng = np.random.default_rng(0)
    for i, a in enumerate(AX):
        vals = [per_task[t][a] for t in per_task if a in per_task[t]]
        col = RED if a in geometric else BLUE
        jitter = rng.uniform(-0.13, 0.13, size=len(vals))
        ax1.scatter(np.full(len(vals), i) + jitter, vals, s=42, color=col,
                    edgecolor=SURFACE, linewidth=1.1, zorder=5, alpha=0.95)
        m = float(np.mean(vals))
        ax1.plot([i - 0.30, i + 0.30], [m, m], color=INK, lw=2.4, zorder=6)
        ax1.annotate(f"{m:+.0f}", (i, 12), ha="center", fontsize=9.5,
                     color=INK, fontweight="700")
    ax1.axhline(0, color=INK_2, lw=1.1, zorder=4)
    ax1.set_xticks(range(len(AX))); ax1.set_xticklabels(AX, fontsize=10)
    ax1.set_ylabel("success drop vs each task's own control (pts)", fontsize=9, color=INK_2)
    ax1.set_ylim(-100, 22)
    ax1.set_title(f"Damage per axis, {len(per_task)} tasks x 4 suites",
                  fontsize=11.5, color=INK, fontweight="700", loc="left", pad=8)

    _style(ax2)
    names = list(probe_r)
    vals = [probe_r[n] for n in names]
    ypos = np.arange(len(names))[::-1]
    cols = [MUTED if n in floor_tasks else BLUE for n in names]
    ax2.barh(ypos, vals, height=0.62, color=cols, zorder=3)
    ax2.axvline(0, color=INK_2, lw=1.1, zorder=4)
    ax2.axvline(float(np.mean(vals)), color=RED, lw=1.8, ls=(0, (4, 3)), zorder=5)
    ax2.annotate(f"mean {np.mean(vals):+.2f}", (np.mean(vals), len(names) - 0.2),
                 ha="center", fontsize=9.5, color=RED, fontweight="700")
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([n.replace("libero_", "").replace("_t", " t") for n in names], fontsize=8.5)
    ax2.set_xlim(-1.0, 0.08)
    ax2.set_xlabel("action-probe correlation with rollout damage", fontsize=9, color=INK_2)
    ax2.set_title("Probe works on every task", fontsize=11.5, color=INK,
                  fontweight="700", loc="left", pad=8)
    ax2.grid(False, axis="y"); ax2.grid(True, axis="x", color=GRID, linewidth=0.8)

    fig.suptitle("Bulletproofing: 12 tasks, 4 suites, 1,680 rollouts",
                 fontsize=13.5, color=INK, fontweight="700", x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.935,
             "Red = axes that degrade spatial structure. One of them is the single worst axis on "
             "every task; no photometric axis ever is. Grey bar = task excluded for floor effect.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def discrimination(nominal: tuple, perturbed: list, sample_sizes: list, out: Path) -> Path:
    """Can the benchmark tell two policies apart, and at what cost?

    Left: paired success rates nominally and under each perturbation, with the
    significance of the model difference. Right: rollouts per policy needed to
    detect that difference at 80% power -- the same comparison expressed as
    evaluation cost, which is what a practitioner actually spends.

    `nominal` is (label, smolvla_rate, act_rate, p); `perturbed` is a list of
    the same; `sample_sizes` is [(label, n_rollouts), ...].
    """
    rows = [nominal] + perturbed
    labels = [r[0] for r in rows]
    sm = [r[1] for r in rows]
    ac = [r[2] for r in rows]
    ps = [r[3] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2),
                                   gridspec_kw={"width_ratios": [1.45, 1]})
    fig.patch.set_facecolor(SURFACE)

    _style(ax1)
    y = np.arange(len(rows))[::-1]
    for i, (yy, s, a, p) in enumerate(zip(y, sm, ac, ps)):
        sig = p < 0.05
        ax1.plot([a, s], [yy, yy], color=INK if sig else MUTED,
                 lw=2.6 if sig else 1.6, zorder=3, solid_capstyle="round")
        ax1.plot([s], [yy], marker="o", ms=10, mfc=BLUE, mec=SURFACE, mew=1.5, zorder=5)
        ax1.plot([a], [yy], marker="o", ms=10, mfc=RED, mec=SURFACE, mew=1.5, zorder=5)
        txt = f"p={p:.5f}" if p >= 0.00001 else "p<0.00001"
        ax1.annotate(txt, (max(s, a) + 0.03, yy), va="center", fontsize=9,
                     color=INK if sig else MUTED,
                     fontweight="700" if sig else "400")
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=10)
    ax1.set_xlim(-0.04, 1.16)
    ax1.set_xticks([0, .25, .5, .75, 1.0]); ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("task success rate", fontsize=9, color=INK_2)
    ax1.set_title("Can the evaluation tell the two policies apart?",
                  fontsize=11.5, color=INK, fontweight="700", loc="left", pad=8)
    from matplotlib.lines import Line2D
    ax1.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc=BLUE, mec=SURFACE, ms=9, label="SmolVLA (450M, VLM)"),
        Line2D([], [], marker="o", ls="", mfc=RED, mec=SURFACE, ms=9, label="ACT (52M, no VLM)"),
    ], frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, -0.10), ncol=2)

    _style(ax2)
    ax2.grid(False, axis="y"); ax2.grid(True, axis="x", color=GRID, linewidth=0.8)
    names = [s[0] for s in sample_sizes]
    vals = [s[1] for s in sample_sizes]
    yy = np.arange(len(names))[::-1]
    cols = [RED if v > 100 else BLUE for v in vals]
    ax2.barh(yy, vals, height=0.6, color=cols, zorder=3)
    for v, p in zip(vals, yy):
        ax2.annotate(f"{v:,.0f}", (v, p), xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=9.5, color=INK, fontweight="700")
    ax2.set_yticks(yy); ax2.set_yticklabels(names, fontsize=10)
    ax2.set_xscale("log")
    ax2.set_xlim(5, max(vals) * 2.4)
    ax2.set_xlabel("rollouts per policy for 80% power (log scale)", fontsize=9, color=INK_2)
    ax2.set_title("...and what it costs to find out", fontsize=11.5, color=INK,
                  fontweight="700", loc="left", pad=8)

    fig.suptitle("The benchmark score is the weakest and most expensive way to compare these policies",
                 fontsize=13, color=INK, fontweight="700", x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.935,
             "LIBERO-spatial tasks 0-2, 20 rollouts per cell, identical pipeline. "
             "Perturbing brightness separates the models with 36x fewer rollouts than the benchmark score.",
             fontsize=9, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def damage_vs_discrimination(rows: list, out: Path) -> Path:
    """Damage (x) against discriminative power (y), one point per axis.

    Benchmark designers pick perturbations that are *hard*. If the goal is
    comparing policies, the relevant property is instead how much the
    perturbation *separates* them -- and this plots the two against each other
    so the reader can see whether picking on one gets you the other.

    `rows` = [(axis, damage_pts, discrimination_effect_size, p), ...]
    """
    xs = np.array([-r[1] for r in rows])   # damage as a positive magnitude
    ys = np.array([r[2] for r in rows])

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)

    for (name, dmg, disc, p) in rows:
        sig = p < 0.05
        ax.plot([-dmg], [disc], marker="o", ms=12,
                mfc=BLUE if sig else RED, mec=SURFACE, mew=1.8, zorder=5)
        ax.annotate(name, (-dmg, disc), xytext=(12, -3), textcoords="offset points",
                    fontsize=10.5, color=INK if sig else RED,
                    fontweight="700" if not sig else "400")

    ax.axhline(0.2, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.annotate("negligible separation", (xs.min(), 0.23), fontsize=8.5,
                color=MUTED, style="italic")

    ax.set_xlabel("damage — mean success drop across both policies (pts)",
                  fontsize=9.5, color=INK_2)
    ax.set_ylabel("discrimination — effect size between the two policies",
                  fontsize=9.5, color=INK_2)
    ax.set_title("The most damaging perturbation is the worst one for comparing policies",
                 fontsize=12.5, color=INK, fontweight="700", loc="left", pad=10)
    fig.text(0.012, 0.905,
             "Blue = separates the two policies (p < 0.05). Red = does not. "
             "camera ranks 1st of 6 in damage and 6th of 6 in discrimination.",
             fontsize=9.5, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def four_model_matrix(models: list[tuple[str, str, dict]], out: Path,
                      n: int = 20) -> Path:
    """One panel per policy: success out of n on control and each axis.

    Small multiples rather than four categorical hues on one axis. With four
    models and seven axes, hue would have to carry model identity, which costs
    the encoding that actually matters here -- whether a cell is distinguishable
    from that model's own control. Panel titles carry identity for free, and
    colour is left to mark significance.

    Bars are drawn on a shared x-limit so panels are comparable by length, and
    each panel's own control is drawn as a reference line rather than a bar:
    every other number in the panel is only meaningful relative to it.

    `models` is [(name, subtitle, {axis: successes}), ...] with "control" as a
    key. Significance is Holm-corrected one-sided Fisher against that control.
    """
    from scipy.stats import fisher_exact

    order = ["camera", "blur", "noise", "texture", "brightness", "lighting"]
    fig, axs = plt.subplots(1, len(models), figsize=(3.05 * len(models), 4.4),
                            sharey=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, (name, subtitle, dmg) in zip(np.atleast_1d(axs), models):
        _style(ax)
        ax.grid(False, axis="y")
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ctrl = dmg["control"]
        rows = [a for a in order if a in dmg]

        # Holm across this model's own axes: the question is per-model, so
        # correcting across all four would over-penalise.
        raw = []
        for a in rows:
            _, p = fisher_exact([[dmg[a], n - dmg[a]], [ctrl, n - ctrl]],
                                alternative="less")
            raw.append(p)
        sig = _holm(raw)

        y = np.arange(len(rows))[::-1]
        for yi, a, s in zip(y, rows, sig):
            ax.barh(yi, dmg[a], 0.62, color=RED if s else BLUE, zorder=3)
            # Surface-coloured bbox: a bar ending just short of the control line
            # would otherwise print its label straight through it.
            ax.annotate(f"{dmg[a]}{'*' if s else ''}", (dmg[a], yi),
                        xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=9,
                        color=RED if s else INK_2,
                        fontweight="700" if s else "400", zorder=6,
                        bbox=dict(boxstyle="square,pad=0.12", fc=SURFACE, ec="none"))

        ax.axvline(ctrl, color=INK_2, lw=1.4, ls=(0, (4, 3)), zorder=4)
        ax.set_yticks(y); ax.set_yticklabels(rows, fontsize=9.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, n * 1.16)
        ax.set_xticks([0, n // 2, n])
        ax.set_title(f"{name}\n{subtitle}   control {ctrl}/{n}",
                     fontsize=10, color=INK, fontweight="700", loc="left", pad=8)

    np.atleast_1d(axs)[0].set_xlabel(f"successes / {n}", fontsize=9, color=INK_2)
    fig.suptitle("Identical at nominal, four-way split under perturbation",
                 fontsize=13, color=INK, fontweight="700", x=0.012, ha="left")
    fig.text(0.012, 0.905,
             "Dashed line = that model's own control. Red* = significantly below it "
             "(one-sided Fisher, Holm-corrected within panel). "
             "GR00T and diffusion both score 20/20 unperturbed; nothing else about them matches.",
             fontsize=8.8, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def _holm(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni, returned in the input order."""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals)
    m = len(pvals)
    for rank, i in enumerate(idx):
        if pvals[i] <= alpha / (m - rank):
            out[i] = True
        else:
            break  # Holm stops at the first non-rejection
    return out


def camera_ablation(models: list[tuple[str, dict]], out: Path, n: int = 20,
                    conds: list[str] | None = None, title: str = "",
                    subtitle: str = "") -> Path:
    """Control vs each camera blanked, per policy.

    Paired bars in one panel rather than small multiples: the argument is the
    *asymmetry within* each model -- same out-of-distribution grey frame on
    either camera, opposite outcome -- so the two ablation bars must sit
    adjacent to be read against each other.

    `models` is [(name, {cond: successes}), ...] and must contain "control".
    `conds` selects which ablations to draw and in what order; a model missing a
    condition is skipped for that bar rather than plotted as zero, since a
    missing measurement and a measured 0/20 mean opposite things here.
    """
    from scipy.stats import fisher_exact

    conds = list(conds or ["drop_main", "drop_wrist"])
    pretty = {"drop_main": "3rd-person\nblanked", "drop_wrist": "wrist\nblanked",
              "drop_language": "instruction\ndeleted"}
    labels = ["control"] + [pretty.get(c, c) for c in conds]
    conds = ["control"] + conds
    x = np.arange(len(models))
    w = 0.78 / len(conds)
    off = (len(conds) - 1) / 2.0

    fig, ax = plt.subplots(figsize=(2.9 * len(models) + 2.6, 4.6))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(False, axis="x")

    for j, cond in enumerate(conds):
        present = [cond in m[1] for m in models]
        vals = [m[1].get(cond, 0) for m in models]
        # Control is the reference, drawn in ink; ablations take the
        # significant/not colouring every other figure here uses.
        colors = []
        for name, d in models:
            if cond == "control" or cond not in d:
                colors.append(INK_2)
                continue
            _, p = fisher_exact([[d[cond], n - d[cond]],
                                 [d["control"], n - d["control"]]], alternative="less")
            colors.append(RED if p < 0.05 else BLUE)
        bars = ax.bar(x + (j - off) * w, [v if pr else 0 for v, pr in zip(vals, present)],
                      w * 0.9, color=colors, zorder=3)
        # A zero bar has no height and would read as a missing condition rather
        # than a measured 0/20, which is the strongest cell in the figure.
        for b, v, col, pr in zip(bars, vals, colors, present):
            if v == 0 and pr:
                ax.plot([b.get_x(), b.get_x() + b.get_width()], [0.08, 0.08],
                        color=col, lw=3.2, solid_capstyle="butt", zorder=4)
        for b, v, name_d, pr in zip(bars, vals, models, present):
            if not pr:
                continue
            note = ""
            if cond != "control":
                _, p = fisher_exact([[v, n - v],
                                     [name_d[1]["control"], n - name_d[1]["control"]]],
                                    alternative="less")
                note = f"\np={p:.2g}"
            ax.annotate(f"{v}/{n}{note}", (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8.6, color=INK_2)

    for j, lab in enumerate(labels):
        for i, (nm, d) in enumerate(models):
            if conds[j] != "control" and conds[j] not in d:
                continue
            ax.annotate(lab, (i + (j - off) * w, -1.4), ha="center", va="top",
                        fontsize=8.2, color=MUTED, annotation_clip=False)

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], fontsize=11.5, color=INK)
    ax.tick_params(axis="x", length=0, pad=34)
    ax.set_ylim(0, n * 1.22)
    ax.set_ylabel(f"successes / {n}", fontsize=9.5, color=INK_2)
    fig.suptitle(title or "A flat perturbation curve can mean the policy ignores that input",
                 fontsize=13, color=INK, fontweight="700", x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.925,
             subtitle or
             "GR00T tolerates a 60° camera shift because it barely uses the third-person "
             "camera — blanking it entirely costs nothing. Blanking the wrist camera ends the task.",
             fontsize=9.2, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out
