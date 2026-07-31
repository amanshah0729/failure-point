# Faultline

**A diagnostic harness for finding where robot manipulation policies break — and what the model is doing when they do.**

Standard VLA evaluation reports one number per policy: success rate. That is enough to rank models and useless for understanding them. Faultline runs controlled, reproducible perturbation sweeps against a policy and records not just *whether* a rollout failed but *when it committed to failing* and *what the model's internal signals were doing at that moment*.

Built on [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://libero-project.github.io/). Runs entirely on a laptop — no CUDA required.

**[Findings log](docs/FINDINGS.md)** — every claim with its status, including the two that were corrected and the one that was falsified.

---

## Headline result

**Robustness is not a property of task performance — and the action probe generalises across architectures.**

![Cross-model](docs/figures/cross_model.png)

Two policies with the same interface, measured through an identical pipeline. ACT scores **higher on the unperturbed task** and collapses under almost every perturbation:

| axis | SmolVLA (450M, VLM backbone) | ACT (52M, no VLM) | gap |
|---|---|---|---|
| control | 77% | **90%** | — |
| `camera` | −53 | −80 | 27 |
| `blur` | −40 | −90 | 50 |
| `noise` | −43 | −90 | 47 |
| **`texture`** | **−27** | **−80** | **53** |
| **`brightness`** | **−13** | **−90** | **77** |
| `lighting` | +7 | −5 | 12 |

A benchmark number would rank ACT above SmolVLA. Under a 40% exposure change ACT loses **90 points** and SmolVLA loses **13**. Success rate cannot see that.

### Three things this settles

**1. The action probe transfers across architectures — r = −0.89 (p = 0.018) on ACT.**
It was developed on a 450M VLA with a VLM backbone and language conditioning; it works, with a *stronger* correlation, on a 52M encoder-decoder transformer with a ResNet and no language at all. Correlations now measured: SmolVLA task 0 −0.78, task 2 −0.61, task 1 −0.88, ACT −0.89. That is the difference between a coincidence and a tool.

**2. The geometry-vs-appearance split is SmolVLA-specific.** ACT is destroyed by everything except lighting (−80 to −90 across five axes). The clean split reported below replicates across *tasks* but not across *models*, so it is a property of that policy, not of manipulation policies generally.

**3. Photometric robustness tracks the pretrained backbone (F7 supported).** The two largest gaps are exactly the appearance axes: `brightness` 77 points and `texture` 53. SmolVLA's vision encoder was pretrained on internet images under every imaginable illumination; ACT's ResNet learned from a few thousand LIBERO demonstrations at fixed lighting. The prediction was that a policy without an internet-pretrained backbone would lack photometric invariance, and that is what the measurement shows.

Caveats: one task, n=20 per cell for ACT, and the two models differ in size, backbone pretraining **and** language conditioning at once, so those explanations are not separated here. `lighting` is mild for both, which the story does not explain — it is also the perturbation that moves the image least.

### Does it hold outside one task suite?

Every SmolVLA result above came from `libero_spatial` — the suite built to vary spatial arrangement, and therefore plausibly the one most biased toward camera sensitivity. Repeating at magnitude 1.0 on two more suites (140 rollouts each):

| axis | spatial | object | goal | mean |
|---|---|---|---|---|
| **camera** | −53 | −95 | −45 | **−64** |
| **noise** | −43 | −70 | −50 | **−54** |
| blur | −40 | −80 | −15 | −45 |
| brightness | −13 | −55 | −26 | −32 |
| texture | −27 | −15 | −20 | −21 |
| **lighting** | +7 | −15 | +0 | **−3** |

**Camera and noise are top-2 in all three suites; lighting is mildest in all three.** So camera fragility is not an artifact of suite choice.

But the exact worst-3 set is **not** stable — on `libero_goal` it becomes `{noise, camera, brightness}`, with `blur` falling from −80 to −15. Rank agreement is significant only for spatial-vs-object (ρ = +0.84, p = 0.036). `blur`, `brightness` and `texture` are suite-dependent; camera fragility and lighting invariance are not.

### The SmolVLA picture in detail

### A cheap probe predicts expensive evaluation

Measuring robustness properly is expensive: ~30 rollouts per cell to get a usable success rate, about 3.5 minutes each. A single forward pass costs ~0.5s. Can the cheap thing predict the expensive one?

![Action probe](docs/figures/action_probe.png)

For a fixed scene, perturb it and measure how far the policy's **predicted action** moves — one forward pass, no rollouts. Against measured rollout damage, at full magnitude-ladder resolution on two independent tasks:

| task | cells | representation probe | **action probe** |
|---|---|---|---|
| 0 | 24 | r = −0.49 (p = 0.014) | **r = −0.78 (p < 0.0001)** |
| 2 | 24 | r = −0.21 (p = 0.32, ns) | **r = −0.61 (p = 0.0015)** |

The action probe wins on both, and on task 2 the representation probe carries no signal at all.

**Numerical extrapolation to an unseen axis does not replicate, though.** Leave-one-axis-out (fit on five axes, predict the sixth) gives MAE 8.5 vs a 14.0 baseline on task 0 — a 40% improvement — but 18.3 vs 18.7 on task 2, which is no better than guessing the mean. So the honest claim is that the probe is a **monotone screen** (larger action deviation reliably means worse, on both tasks) rather than a calibrated predictor. Use it to rank axes and decide where to spend rollouts — a ~400× cheaper screen — not to report a predicted success rate.

### Why the representation probe was the wrong measurement

The first version of this analysis compared **visual embeddings** and found something odd: `camera` moved the representation less than half as far as `brightness` while doing 7× the damage, and across axes the correlation with damage was absent (r = −0.40, p = 0.43).

The flaw is that embedding distance is **isotropic** — it weights every direction equally. The action head does not. Some directions in that space carry task-critical information (where the bowl sits relative to the gripper), others carry almost none (how bright the scene is). A large displacement along an irrelevant direction is harmless; a small one along a critical direction is fatal.

Measuring the **gain** — action change per unit embedding change — makes this explicit:

| axis | Δrepr | Δaction | gain |
|---|---|---|---|
| **`camera`** | 0.145 | 0.325 | **2.25** |
| `blur` | 0.261 | 0.321 | 1.23 |
| `lighting` | 0.092 | 0.109 | 1.18 |
| `brightness` | 0.194 | 0.182 | 0.94 |
| `texture` | 0.195 | 0.164 | 0.84 |
| **`noise`** | 0.364 | 0.245 | **0.67** |

`camera` displaces the embedding along the directions the action head is *most* sensitive to. `noise` displaces it furthest of all, but largely along directions the action head **absorbs** (gain 0.67). Being closer in embedding space does not mean being wrong in ways that matter — and the action-space measurement is what captures "wrong in ways that matter."

**It correlates within every task, but its scale is task-specific.**

| task | n cells | action-probe correlation |
|---|---|---|
| 0 | 24 | r = −0.78 (p < 0.0001) |
| 1 | 6 | r = −0.88 (p = 0.021) |
| 2 | 6 | r = −0.73 (p = 0.10) |
| pooled | 36 | r = −0.65 (p = 0.00002) |

Fitting the regression on task 0 and predicting the others: task 2 comes out well (MAE 12.2 pts vs 22.7 baseline), task 1 only marginally (24.6 vs 26.9). So the probe reliably **ranks axes within a task**; its absolute calibration does not transfer between tasks. Use it to decide where to spend rollouts, not to report a number.

**Caveats.** The 24 cells are nested (four magnitudes within each of six axes), so they are not independent and the effective sample is smaller than 24; leave-one-axis-out is the honest test, and it gives a real but modest improvement over the mean. `noise` is the worst-predicted axis (MAE 16.4), where the probe overestimates damage. Everything above is one policy — the cross-model test is in progress. The probe ranks and screens; it does not replace measurement.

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
# run a sweep (resumable; re-invoke to continue). --checkpoint swaps the policy.
PYTHONPATH=src python -m faultline.sweep.sweep --out runs/mysweep --seeds 30

# regenerate figures + table
PYTHONPATH=src python -c "
from pathlib import Path
from faultline.analysis.profile import load_profile
from faultline.viz.figures import degradation_grid, fragility_ranking
p = load_profile(Path('runs/mysweep/trials.jsonl'))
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

**Cross-model status: infrastructure complete, result not obtained.** GR00T N1.5 now loads and runs on Apple Silicon after clearing five separate blockers (see [findings](docs/FINDINGS.md) F8, plus `scripts/patch_groot_attention.py`), but its control baseline is **0/6** and it under-actuates by ~6× (per-element mean |action| 0.05 vs SmolVLA's 0.30). Weight loading, postprocessor configuration, normalization statistics, and chunk length have each been ruled out by direct measurement; the cause is not yet identified. **No cross-model comparison is reported**, because a second policy scoring 0/6 would measure the bug rather than the model. Every result in this repo is therefore still one policy.

**π0 / π0.5: attempted and abandoned.** Both are genuinely open (Apache 2.0 via `openpi`) and `lerobot/pi05_libero_finetuned_v044` downloads fine, but all three variants (π0, π0.5, π0-FAST) require a patched `transformers` shipped as a directory to copy over `site-packages`; the `[pi]` extra documented upstream does not exist in LeRobot 0.4.4. Getting it running means either moving off the version everything here is verified against, or hand-patching `site-packages` — the same class of fragility this setup deliberately eliminated. Deferred rather than forced.

Next:
- A second architecture for cross-model comparison — the geometry-vs-appearance split is currently a claim about one policy. ACT or a diffusion policy avoids the π0 packaging problem.
- Per-step shadow inference to give onset detection adequate temporal resolution
- Language-rewording and distractor axes (hooks exist; perturbations not yet written)
- Tier 2 attention capture. The obvious mechanism for geometric fragility — a frame error — has been tested and falsified (see [findings](docs/FINDINGS.md) F6), so attention-over-target is now the probe with the most to say about what is actually breaking.

## Limitations

Single task, single policy, simulation only. n=30 per cell; camera is the only axis reaching significance after multiple-comparison correction, and moderate effects on `noise`/`blur` would need roughly n=100 per cell to resolve. Results characterize tabletop manipulation and should not be read as applying to humanoids or whole-body control.
