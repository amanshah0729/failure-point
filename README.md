# Faultline

**A diagnostic harness for finding where robot manipulation policies break — and what the model is doing when they do.**

Standard VLA evaluation reports one number per policy: success rate. That is enough to rank models and useless for understanding them. Faultline runs controlled, reproducible perturbation sweeps against a policy and records not just *whether* a rollout failed but *when it committed to failing* and *what the model's internal signals were doing at that moment*.

Built on [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://libero-project.github.io/). Runs entirely on a laptop — no CUDA required.

---

## Headline result

SmolVLA (450M, LIBERO-finetuned) on `libero_spatial` task 0. **750 rollouts, n=30 per cell.**

![Robustness profile](docs/figures/robustness_profile.png)

Control: **23/30 = 77%** (Wilson 95% CI 59%–88%)

| axis | 0.25 | 0.50 | 0.75 | 1.00 | fragility | best p (Holm) |
|---|---|---|---|---|---|---|
| `camera` | 53% | 53% | **33%** | **23%** | **+36%** | **0.0009** |
| `blur` | 63% | 50% | 53% | **37%** | **+26%** | **0.0394** |
| `noise` | 83% | 70% | 50% | **33%** | **+18%** | **0.0184** |
| `texture` | 87% | 63% | 60% | 50% | **+12%** | 0.60 |
| `brightness` | 77% | 73% | 53% | 63% | **+10%** | 0.88 |
| `lighting` | 73% | 80% | 70% | 83% | **+0%** | 1.00 |

One-sided Fisher exact test vs control, Holm-corrected across all 24 cells. **Bold** = significant at alpha=0.05.

### The pattern: geometry breaks it, appearance does not

The three axes that reach significance all degrade **spatial information**:

- `camera` — moves the viewpoint, so every learned spatial relation shifts
- `blur` — destroys high-frequency detail, smearing object boundaries
- `noise` — corrupts local structure

The three that show **no** significant effect all change **appearance while preserving geometry**:

- `lighting` — 60% intensity change, 25° direction change, colour cast → **+0% fragility, literally flat** (73/80/70/83%)
- `brightness` — ±40% exposure → no effect
- `texture` — recolouring surfaces → no effect

So this policy is essentially **invariant to photometric variation and fragile to geometric degradation**. That is a more useful statement than "camera is worst," and it has a concrete implication: for this class of policy, domain randomisation over lighting and colour is close to wasted effort, while viewpoint augmentation is where the robustness budget belongs.

It also matches the architecture. SmolVLA's vision encoder is a pretrained VLM backbone trained on internet images under wildly varying illumination — photometric invariance comes for free. Nothing in that pretraining teaches it that a 15° camera shift preserves the scene.

### What this result is not

`texture` and `brightness` show visible dips that do **not** survive correction. `camera@0.25` and `@0.50` sit at raw p=0.052, tantalisingly close and **not** significant — a good example of why the correction matters, since eyeballing the curve suggests a clean monotonic collapse from the very first magnitude.

Single task, single policy, simulation only. This measures sim robustness, not real-world robustness. Whether the geometry-vs-appearance split generalises across tasks is the next experiment, not an established result.

---

## Why this exists

Three things found *while building the harness*, each of which silently corrupts evaluation results without raising an error:

**1. `set_init_state()` does not make LIBERO reproducible.** The standard protocol — `reset()` then `set_init_state()` — leaves ~1.8 mean pixel variation between nominally identical rollouts, because robosuite's placement sampler draws from global RNG state. Seeding `numpy`/`random` before env construction gives bit-exact repeats. Without it, "reproducible" evaluations quietly aren't.

**2. Scene perturbations applied before `reset()` are silent no-ops.** `reset()` restores the compiled MuJoCo model from XML, discarding edits to `sim.model`. A perturbation applied at the wrong point doesn't error — it yields a "perturbed" rollout that is really a control rollout with different random object placement. The measured effect looks *small* rather than *absent*, which is the dangerous failure mode.

**3. Installing the wrong LIBERO package changes what the policy sees.** The original GitHub LIBERO renders an olive table and a green robot; the training data has dark wood and a white Franka. The policy is then evaluated far out of distribution and nothing reports a problem. `lerobot[libero]` depends on the maintained `hf-libero` fork, which pulls correct assets.

A fourth, on the policy side: **executing the full predicted action chunk costs ~27 points of success.**

![Replanning horizon](docs/figures/replan_ladder.png)

`n_action_steps` controls how many actions the policy executes from each 50-step predicted chunk before re-running inference. 320 rollouts across 3 tasks, 20 per cell:

| n_action_steps | 1 | 5 | 10 | 20 | 30 | 50 |
|---|---|---|---|---|---|---|
| pooled success | 70% | 70% | 68% | 70% | 62% | **43%** |

Performance is **flat from n=1 through n=20**, declines at 30, and collapses at 50 — where the policy commits to its entire 2.5-second plan before looking again. The effect is consistent: n=50 is the worst setting on all three tasks (50%, 55%, 25%), and the best-vs-worst spread within each task is significant (Fisher p = 0.048, 0.041, 0.005).

Mechanistically this is the expected direction: a chunk predicted at time *t* is conditioned on the scene at time *t*, and by step 50 the world has moved on. What is not obvious is that the penalty is negligible up to n=20 and then severe — you get the 20x compute saving of chunked execution almost for free, right up until you don't.

The practical consequence: `n_action_steps` is an inference-time default, rarely reported, that moves a LIBERO number by 27 points. Two labs quoting results at different settings are not comparable and have no way to notice.

Each of these produces wrong numbers instead of an error. Closing that gap is what the project is for.

---

## Install

Apple Silicon (macOS 14+). Requires [`uv`](https://docs.astral.sh/uv/).

```bash
bash scripts/setup_macos.sh
```

Installs LeRobot + SmolVLA, `hf-libero`, and the pinned sim stack (`robosuite==1.4.0`, `mujoco>=3.0,<3.9` — mujoco 3.9 renamed `MjData.qM`), bootstraps LIBERO's config non-interactively, then verifies by rendering a frame, building a LIBERO env, and asserting bit-exact determinism.

No patches to `site-packages` are needed. If you find yourself writing one, you are probably on the GitHub LIBERO rather than `hf-libero`.

## Use

```bash
# run a sweep (resumable; re-invoke to continue)
PYTHONPATH=src python -m faultline.sweep.sweep --out runs/sweep01 --seeds 10

# regenerate figures + table
PYTHONPATH=src python -c "
from pathlib import Path
from faultline.analysis.profile import load_profile
from faultline.viz.figures import degradation_grid, fragility_ranking
p = load_profile(Path('runs/sweep01/trials.jsonl'))
degradation_grid(p, Path('docs/figures/robustness_profile.png'))
fragility_ranking(p, Path('docs/figures/fragility_ranking.png'))"
```

Trials append to `trials.jsonl` keyed by `(axis, magnitude, seed)`, so an interrupted sweep resumes and a partial sweep stays analyzable.

### Tests

```bash
pytest                 # 61 tests
pytest -m "not slow"   # 49 unit tests, no simulator (<1s)
pytest -m slow         # 12 integration tests against a real LIBERO scene
```

The integration tests are regressions for the three environment invariants below — each corresponds to a bug that produced *plausible wrong numbers* rather than an exception. `scripts/setup_macos.sh` is verified by building into a scratch venv (`FAULTLINE_VENV=/tmp/x bash scripts/setup_macos.sh`) and asserting offscreen render, env construction, and bit-exact determinism.

## Architecture

```
src/faultline/
  perturb/          lifecycle-hook perturbations (6 optional stages)
    base.py           Axis, PerturbationSpec, BasePerturbation
    scene.py          camera pose, lighting, texture   (mutate sim.model)
    sensor.py         noise, brightness, motion blur   (mutate observations)
  envs/libero.py    adapter + documented invariants
  sweep/
    runner.py         one instrumented rollout -> Trace
    sweep.py          resumable grid driver
  instrument/
    signals.py        Tier 1 behavioral / Tier 2 mechanistic
  analysis/
    profile.py        Wilson intervals, fragility ranking
    onset.py          control-envelope CUSUM failure-onset detection
  viz/figures.py    small-multiple figures
```

**Perturbations attach through six optional lifecycle hooks** rather than by subclassing the environment, so the same definitions apply to any simulator whose adapter implements the corresponding stages:

| stage | hook | used by |
|---|---|---|
| scene definition | `modify_scene_file` | distractors, layout |
| env construction | `modify_env_args` | resolution, FOV |
| live physics model | `modify_sim` | camera, lighting, texture |
| episode reset | `modify_init_state` / `modify_instruction` | robot pose, language |
| per step | `modify_observation` | sensor corruption |

Magnitude is normalized to `[0, 1]` so curves compare across axes, and **magnitude 0.0 is a guaranteed exact no-op** — every sweep gets a control condition sharing the nominal code path rather than a separate branch.

LIBERO is the first backend. The hook set was chosen to be expressible in RoboCasa and IsaacLab-Arena as well; `IsaaclabArenaEnv` requires CUDA and is out of reach on this hardware, but the adapter boundary is where it plugs in.

### Instrumentation tiers

- **Tier 1 (behavioral)** — executed actions, end-effector path, gripper state, and *chunk shift*: how much the policy revises its own predicted plan between replans. Works on any policy exposing `select_action`; costs nothing extra.
- **Tier 2 (mechanistic)** — attention mass over visual tokens, hidden-state capture for SAE analysis. Strictly more informative, strictly more architecture-specific.

**Nothing in the analysis layer may depend on Tier 2.** That boundary is what lets the project produce a result even where the mechanistic work doesn't pan out.

### On chunk shift — a negative result, reported

Chunk shift separates outcomes sharply over a whole episode (successes 0.45–0.75, failures 0.82–0.84). That is largely an artifact: failures run 400 steps and successes ~76, so the two means cover different phases. Restricted to a comparable early window, separation falls to Cohen's d ≈ 0.57 with overlapping ranges.

Running proper onset detection against a control envelope over the swept traces:

| condition | onset fired |
|---|---|
| camera failures (n=82) | 18% |
| noise failures (n=18) | 6% |
| texture failures (n=18) | 6% |
| **control successes (n=20)** | **0%** |

**High precision, low recall.** When chunk shift fires it is trustworthy — zero false positives on control — but it misses ~80% of failures. As a standalone runtime failure detector, it does not work.

The likely cause is resolution, not the signal. At `n_action_steps=20` a successful episode contains only ~4 replans, so the control envelope has **5 valid timesteps** to threshold against. Onset detection over 5 points is not a fair test of the hypothesis.

Fixing this needs per-step internal signals — running the policy in shadow mode alongside the executing one, at roughly 10× inference cost. That is the next experiment, and it is the point at which Tier 2 (attention, hidden states) becomes worth capturing. Recorded here rather than dropped: the interesting claim — that uncertainty rises before visible failure — is **not yet supported by this evidence**, and `onset_gap` is signed precisely so a lagging signal cannot be quietly presented as a leading one.

## Reproducibility

Every trial is fully determined by `(suite, task_id, axis, magnitude, seed)`. Given identical inputs the harness produces bit-exact identical rollouts — verified, not assumed. Perturbations derive randomness from both the seed and the axis name, so two axes at the same seed don't draw correlated samples.

## Status & roadmap

Working: perturbation engine, resumable sweeps, Wilson intervals + Holm-corrected Fisher tests, figures, LIBERO adapter, Tier 1 instrumentation. 750 rollouts logged in `docs/data/sweep01_trials.jsonl`.

Next:
- Onset analysis over the swept traces — does any internal signal lead behavioral failure?
- A second policy (π0 or ACT) for cross-model comparison
- Language-rewording and distractor axes (hooks exist; perturbations not yet written)
- Tier 2 attention capture

## Limitations

Single task, single policy, simulation only. n=30 per cell; camera is the only axis reaching significance after multiple-comparison correction, and moderate effects on `noise`/`blur` would need roughly n=100 per cell to resolve. Results characterize tabletop manipulation and should not be read as applying to humanoids or whole-body control.
