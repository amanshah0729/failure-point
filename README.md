# Faultline

**A diagnostic harness for finding where robot manipulation policies break — and what the model is doing when they do.**

Standard VLA evaluation reports one number per policy: success rate. That is enough to rank models and useless for understanding them. Faultline runs controlled, reproducible perturbation sweeps against a policy and records not just *whether* a rollout failed but *when it committed to failing* and *what the model's internal signals were doing at that moment*.

Built on [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://libero-project.github.io/). Runs entirely on a laptop — no CUDA required.

---

## Headline result

**This policy is invariant to how the scene *looks* and fragile to how the scene is *structured* — and that split replicates across every task tested.**

![Cross-task replication](docs/figures/cross_task.png)

Success drop vs control at maximum perturbation, SmolVLA on LIBERO-spatial tasks 0–2, n=20 per cell (420 rollouts):

| axis | what it changes | task 0 | task 1 | task 2 | mean |
|---|---|---|---|---|---|
| `camera` | viewpoint geometry | −53 | −50 | −65 | **−56** |
| `blur` | high-frequency detail | −40 | −55 | −60 | **−52** |
| `noise` | local structure | −43 | −60 | −25 | **−43** |
| `texture` | surface colour | −27 | −10 | −15 | −17 |
| `brightness` | exposure | −13 | −25 | +15 | −8 |
| `lighting` | illumination, direction, colour | +7 | +15 | −20 | **+1** |

**In all three tasks the three worst axes are exactly `{camera, blur, noise}`** — the three that destroy spatial information. Under a null hypothesis of random ordering, two independent replications of the same top-3 set has probability ~1/400.

The effect sizes are not subtle. A 20°/10cm camera shift costs 56 points of success. A 60% change in illumination intensity plus a 25° change in light direction costs **nothing** — lighting averages +1, i.e. slightly *better* than control.

### Why this is the useful framing

"Camera is the most fragile axis" is a ranking. **"Photometric invariance is free, geometric invariance is not"** is a claim with a consequence: for this class of policy, domain randomisation over lighting, exposure, and colour is close to wasted effort, while viewpoint augmentation is where the robustness budget belongs.

It also has a mechanistic explanation that predicts the result rather than describing it. SmolVLA's vision encoder is a pretrained VLM backbone trained on internet images spanning every imaginable lighting condition — photometric invariance is inherited for free. Nothing in that pretraining teaches it that a scene viewed 15° to the left is the same scene, because the action head learned spatial grounding from a few thousand demonstrations at one fixed camera pose.

### Two different failure modes hide inside "fragile"

A cheap mechanistic probe splits the three harmful axes into two kinds. For a fixed scene, capture the vision tower's output under control and under each perturbation, and measure how far the visual representation moved:

![Perception vs behaviour](docs/figures/perception_vs_behaviour.png)

| axis | representation shift | success drop | damage per unit shift |
|---|---|---|---|
| `noise` | 0.0629 | −43 | 680 |
| `blur` | 0.0320 | −52 | 1,616 |
| `brightness` | 0.0237 | −8 | 328 |
| `texture` | 0.0181 | −17 | 953 |
| **`camera`** | **0.0107** | **−56** | **5,251** |
| `lighting` | 0.0043 | +1 | — |

**Camera shifts the visual representation less than half as much as brightness, and costs 7× the success rate.** Per unit of perceptual change it is 3× more destructive than blur and 8× more than noise. Across the six axes, perceptual damage and behavioural damage are essentially uncorrelated (Pearson r = −0.40, p = 0.43 — underpowered at six points, so the within-comparison above is the real evidence).

That dissociation is the finding: **the amount of behavioural damage a perturbation causes is not predicted by how much it disturbs the visual representation.** `noise` moves the representation 6× further than `camera` and does less damage.

#### A mechanism I proposed, tested, and had to abandon

The natural story is that camera failure is a *frame error* — the policy perceives the scene correctly and executes an approximately right motion in a mis-estimated spatial frame. That story is directly testable without any model internals: if true, a camera-perturbed trajectory should be an approximately **rigid transform** (rotation + translation) of the control trajectory at the same seed.

It is not. Fitting the best rigid transform via Kabsch over 180 trajectory pairs:

| axis | deviation explained by a rigid transform |
|---|---|
| `noise` | 42.3% ± 15.2 |
| **`camera`** | **29.4% ± 14.1** |
| `blur` | 26.7% ± 15.5 |
| `brightness` | 24.4% ± 17.0 |
| `texture` | 23.5% ± 13.7 |
| `lighting` | 21.4% ± 14.2 |

Camera is *not* better explained by a rigid transform than the perceptual axes — if anything it is worse than `noise` (Mann-Whitney p = 0.93, i.e. no support in the predicted direction). **Camera-perturbed motion is not a rotated version of correct motion.** The policy is not confidently doing the right thing in the wrong frame; it is doing something else.

So the mechanism behind the geometry/appearance split is **open**. What is established is the dissociation itself, which is the part that needed measuring; the explanation I found intuitive turned out to be wrong, and the obvious next probes are token-level rather than pooled representation comparison, and attention mass over the target object.

A caveat on the test itself: the explained fractions sit in a narrow 21–42% band across all axes, so the measure may simply lack sensitivity rather than the hypothesis being false. Either way it provides no support.

**Caveat, and it is a real one.** The representation is mean-pooled over visual tokens, which deliberately discards *where* things are and keeps *what* is present. Camera shift preserves content and changes layout, so a layout-insensitive measure showing a small shift is partly true by construction. The honest reading is narrower than "the encoder is invariant to viewpoint": it is that **the scene content the encoder extracts is nearly unchanged, so the damage must enter downstream of content extraction**. Confirming that properly needs token-level or attention-level analysis, which is the next experiment.

### Full magnitude ladder, task 0

![Robustness profile](docs/figures/robustness_profile.png)

Control: **23/30 = 77%** (Wilson 95% CI 59%–88%), 750 rollouts, n=30 per cell.

| axis | 0.25 | 0.50 | 0.75 | 1.00 | fragility | best p (Holm) |
|---|---|---|---|---|---|---|
| `camera` | 53% | 53% | **33%** | **23%** | **+36%** | **0.0009** |
| `blur` | 63% | 50% | 53% | **37%** | **+26%** | **0.0394** |
| `noise` | 83% | 70% | 50% | **33%** | **+18%** | **0.0184** |
| `texture` | 87% | 63% | 60% | 50% | **+12%** | 0.60 |
| `brightness` | 77% | 73% | 53% | 63% | **+10%** | 0.88 |
| `lighting` | 73% | 80% | 70% | 83% | **+0%** | 1.00 |

One-sided Fisher exact test vs control, Holm-corrected across all 24 cells. **Bold** = significant at alpha=0.05.

### What this result is not

`texture` and `brightness` show visible dips that do **not** survive correction, and `brightness` is *positive* on task 2 — the appearance-group members are individually noisy at n=20. The robust claim is about the **grouping**, not about any single photometric axis being exactly harmless.

Within the harmful group the ordering shuffles (noise is worst on task 1, camera on tasks 0 and 2), so "camera is the single most fragile axis" is weaker than the grouping claim.

Three tasks, one suite, one policy, simulation only. Whether this holds for a different architecture is untested — π0 was attempted and abandoned (see below).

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

Working: perturbation engine, resumable sweeps, Wilson intervals + Holm-corrected Fisher tests, figures, LIBERO adapter, Tier 1 instrumentation, 68 tests.

**~1,600 rollouts logged** in `docs/data/` — `sweep02_trials.jsonl` (magnitude ladder, task 0), `replan01.jsonl` (replanning horizon, 3 tasks), plus per-task cross-replication runs.

**π0 / π0.5: attempted and abandoned.** Both are genuinely open (Apache 2.0 via `openpi`) and `lerobot/pi05_libero_finetuned_v044` downloads fine, but all three variants (π0, π0.5, π0-FAST) require a patched `transformers` shipped as a directory to copy over `site-packages`; the `[pi]` extra documented upstream does not exist in LeRobot 0.4.4. Getting it running means either moving off the version everything here is verified against, or hand-patching `site-packages` — the same class of fragility this setup deliberately eliminated. Deferred rather than forced.

Next:
- A second architecture for cross-model comparison — the geometry-vs-appearance split is currently a claim about one policy. ACT or a diffusion policy avoids the π0 packaging problem.
- Per-step shadow inference to give onset detection adequate temporal resolution
- Language-rewording and distractor axes (hooks exist; perturbations not yet written)
- Tier 2 attention capture — with a concrete hypothesis to test: if geometric fragility is a grounding failure, visual attention should collapse off the target under camera shift but not under lighting change

## Limitations

Single task, single policy, simulation only. n=30 per cell; camera is the only axis reaching significance after multiple-comparison correction, and moderate effects on `noise`/`blur` would need roughly n=100 per cell to resolve. Results characterize tabletop manipulation and should not be read as applying to humanoids or whole-body control.
