"""Does an unreported inference-time knob change which policy looks better?

`n_action_steps` -- how many actions a policy executes from each predicted
chunk before re-planning -- is an inference-time choice. It is stored in a
checkpoint config, is trivially overridable, and is almost never stated in
papers that report LIBERO success rates. Earlier measurement here found it
worth 27 points on a single policy.

The question that matters for the literature is sharper than "it affects
scores". Scores moving together is harmless: if every policy shifts by the same
amount, comparisons survive. The damaging case is an **interaction** -- if
policy A peaks at one setting and policy B at another, then the reported
ordering of A and B depends on a number nobody publishes, and any paper
comparing them is reporting a choice as if it were a result.

This measures the full policy x setting grid so the interaction can be read
directly, rather than inferring it from two separately-tuned numbers.

Design notes:
  - Every cell uses the same seeds, so paired comparisons are possible.
  - n=1 is included only when explicitly requested: for a flow-matching policy
    it re-runs inference every step and costs ~20x the others, which would
    consume the budget proving something already known.
  - Success is measured against each policy's own control at that setting;
    no cross-policy normalisation is applied, because the whole point is that
    the raw reported number is what changes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

MODELS = {
    "smolvla": "HuggingFaceVLA/smolvla_libero",
    "act": "ishandotsh/act_libero_spatial_test",
}

DEFAULT_LADDER = (5, 10, 20, 30, 50)


@dataclass
class RankingConfig:
    out_dir: Path
    models: dict[str, str] = None  # type: ignore[assignment]
    ladder: tuple[int, ...] = DEFAULT_LADDER
    seeds: int = 20
    suite: str = "libero_spatial"
    task_id: int = 0
    max_steps: int = 400

    def __post_init__(self) -> None:
        if self.models is None:
            self.models = dict(MODELS)


def _key(model: str, n: int, seed: int) -> str:
    return f"{model}/n{n}#{seed}"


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


def run_ranking(cfg: RankingConfig, budget_seconds: float = 470.0, verbose: bool = True) -> dict:
    from faultline.sweep.runner import TrialRunner

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = cfg.out_dir / "ranking.jsonl"
    done = load_done(manifest)

    pending = [
        (m, n, s)
        for m in cfg.models
        for n in cfg.ladder
        for s in range(cfg.seeds)
        if _key(m, n, s) not in done
    ]
    if not pending:
        return {"status": "complete", "done": len(done), "pending": 0}

    t0 = time.time()
    ran = 0
    runner = None
    current = None
    try:
        for model, n, seed in pending:
            if time.time() - t0 > budget_seconds:
                break
            # Rebuild only when the policy changes; switching n_action_steps is free.
            if current != model:
                if runner is not None:
                    runner.close()
                runner = TrialRunner(
                    checkpoint=cfg.models[model], suite=cfg.suite, task_id=cfg.task_id,
                    n_action_steps=n, max_steps=cfg.max_steps,
                )
                current = model
            runner.n_action_steps = n
            runner.policy.config.n_action_steps = n

            trace = runner.run(seed=seed, label=f"{model}/n{n}")
            rec = trace.summary()
            rec.update({"key": _key(model, n, seed), "model": model,
                        "n_action_steps": n, "suite": cfg.suite, "task_id": cfg.task_id})
            with manifest.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            ran += 1
            if verbose and ran % 10 == 0:
                print(f"  {len(done)+ran}/{len(done)+len(pending)} "
                      f"({model} n={n})", flush=True)
    finally:
        if runner is not None:
            runner.close()

    left = len(pending) - ran
    return {
        "status": "complete" if left == 0 else "partial",
        "done": len(done) + ran, "pending": left,
        "elapsed": round(time.time() - t0, 1),
    }


def summarize(manifest: Path) -> dict[str, dict[int, tuple[int, int]]]:
    """-> {model: {n_action_steps: (successes, n)}}"""
    rows = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    out: dict[str, dict[int, list]] = {}
    for r in rows:
        out.setdefault(r["model"], {}).setdefault(r["n_action_steps"], []).append(bool(r["success"]))
    return {m: {n: (sum(v), len(v)) for n, v in sorted(d.items())} for m, d in sorted(out.items())}


def ranking_flips(summary: dict) -> dict:
    """Where does the better-looking model change with the setting?

    Returns the per-setting winner and the margin, plus whether the ordering is
    constant across the ladder.
    """
    models = sorted(summary)
    if len(models) != 2:
        raise ValueError(f"needs exactly 2 models, got {models}")
    a, b = models
    ladder = sorted(set(summary[a]) & set(summary[b]))

    rows = []
    for n in ladder:
        ra = summary[a][n][0] / summary[a][n][1]
        rb = summary[b][n][0] / summary[b][n][1]
        rows.append({"n_action_steps": n, a: ra, b: rb,
                     "winner": a if ra > rb else (b if rb > ra else "tie"),
                     "margin_pts": round(100 * (ra - rb), 1)})
    winners = {r["winner"] for r in rows if r["winner"] != "tie"}
    return {
        "models": [a, b], "rows": rows,
        "ranking_stable": len(winners) <= 1,
        "winners_seen": sorted(winners),
        "max_margin_pts": max(abs(r["margin_pts"]) for r in rows),
        "min_margin_pts": min(abs(r["margin_pts"]) for r in rows),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/ranking")
    ap.add_argument("--budget", type=float, default=470.0)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--suite", default="libero_spatial")
    args = ap.parse_args()

    cfg = RankingConfig(out_dir=Path(args.out), seeds=args.seeds,
                        suite=args.suite, task_id=args.task_id)
    print(json.dumps(run_ranking(cfg, budget_seconds=args.budget)))
