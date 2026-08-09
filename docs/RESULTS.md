# Detailed results

Long-form supporting results, moved out of the README to keep it readable.
The headline results live in [../README.md](../README.md); every claim's status
is tracked in [FINDINGS.md](FINDINGS.md).

> Note on versions: everything on this page is **SmolVLA and ACT on LeRobot 0.4.4**.
> The four-model comparison in the README is on 0.6.2. Scores are not poolable
> across the two versions (see M7); per-axis ordering is.

### The same effect on a closer pair

![Discrimination](figures/discrimination.png)

SmolVLA (450M, VLM backbone, language-conditioned) vs ACT (52M, ResNet, no language, LIBERO demos only). LIBERO-spatial tasks 0–2, 20 rollouts per cell, identical pipeline and seeds.

| comparison | SmolVLA | ACT | Fisher p |
|---|---|---|---|
| **nominal — the benchmark score** | 70% | 60% | **0.339 (n.s.)** |
| under `brightness` | 57% | 5% | **<0.00001** |
| under `texture` | 42% | 5% | **<0.00001** |
| under `noise` | 32% | 0% | **<0.00001** |
| under `lighting` | 65% | 38% | **0.0059** |
| under `blur` | 20% | 5% | **0.0246** |
| under `camera` | 7% | 3% | 0.679 |

### It is also the *cheaper* test

Rollouts per policy for 80% power at α = 0.05:

| comparison | rollouts/policy |
|---|---|
| nominal benchmark score | **356** |
| under `lighting` | 53 |
| under `texture` | 18 |
| under `brightness` | **10** |

**The benchmark score is simultaneously the least informative and the most expensive way to compare these two policies.**

### Two things worth noticing

**What the VLM backbone buys is not task success — it's photometric invariance.** ACT matches SmolVLA on the benchmark. It loses by 52 points to a 40% exposure change. The standard evaluation is blind to that difference by construction.

**The most-damaging axis is the *worst* one for comparing models.**

![Damage vs discrimination](figures/damage_vs_discrimination.png)

| axis | damage | discrimination | |
|---|---|---|---|
| **`camera`** | **−60 (rank 1/6)** | **0.16 (rank 6/6)** | p = 0.679 |
| `brightness` | −34 (rank 5/6) | **1.25 (rank 1/6)** | p < 0.00001 |

`camera` — the perturbation the field studies most — destroys both policies and therefore carries almost no comparative information. Across six axes, damage and discrimination are uncorrelated (r = +0.23, p = 0.66).

**Stress-testing a policy and comparing two policies are different goals that call for different perturbation sets.** A benchmark assembled from the perturbations that hurt most is close to the worst way to assemble one for ranking. See [F12](FINDINGS.md) — including the honest caveat that this may partly reduce to "avoid axes that saturate both policies".

**Practical consequence:** a paper asking whether pretraining helped should report success under photometric perturbation, not nominal success. Sharper instrument, an order of magnitude less compute.

*Caveats: two policies, one suite, 3 tasks, 20 rollouts/cell. The models differ in size, pretraining and language conditioning at once — this shows the benchmark misses a real difference, not which architectural choice caused it.*

---


## Supporting results

### 1. A single forward pass predicts robustness — on every task tested

| | |
|---|---|
| Correlation with rollout damage | negative on **12/12 tasks** |
| Mean / median r | **−0.76 / −0.82** |
| \|r\| > 0.5 | 10 of 12 |
| Wilcoxon signed-rank vs 0 | **p = 0.00024** |
| Robust to dropping the one floor-effect task | 11 tasks, mean −0.76, p = 0.00049 |

Also holds on a **second architecture** (ACT, r = −0.89) — see below.

The probe costs **~0.5 s**. The rollout estimate it predicts costs **~3.5 min**. That is a ~400× cheaper screen for deciding which perturbations deserve a real evaluation.

### 2. The dangerous axes are the same everywhere

| axis | mean drop | worst on N tasks |
|---|---|---|
| `camera` | **−58** | 4 |
| `blur` | **−52** | 4 |
| `noise` | **−48** | 4 |
| `brightness` | −28 | 0 |
| `texture` | −17 | 0 |
| `lighting` | **−1** | 0 |

**The single worst axis is `camera`, `blur`, or `noise` on all 12 tasks. No photometric axis is ever worst on any task.** Lighting averages −1 — a 60% intensity change, 25° direction change and colour cast cost this policy nothing.

Earlier I scoped this claim down after `libero_goal` disturbed the exact worst-*three* set. With 12 tasks the robust statement is about which axis is **worst**, and it holds without exception.

### What this does *not* do: predict individual failures

The probe above is **axis-level** — it ranks which perturbation *types* are dangerous. A more valuable question is **episode-level**: will *this particular rollout* fail? That is what a runtime safety monitor needs.

Measured on 1,440 perturbed trials, using action deviation over the first 20 steps (before failure can manifest):

| test | AUC |
|---|---|
| pooled | 0.721 |
| within-axis | 0.577 |
| **within task × axis** (strictest) | **0.611** (p = 0.0005) |

**Real but not usable.** The pooled figure mostly encodes which perturbation was applied. Conditioned on that, AUC ≈ 0.61 — against ~0.85+ needed to halt a robot on. It works for `camera` (0.799) and is *below chance* for `noise` (0.461) and `blur` (0.458).

Recorded as [F9](FINDINGS.md) because the episode-level question matters more than the axis-level one, and the honest answer is that this harness cannot yet answer it.

### The SmolVLA picture in detail

### A cheap probe predicts expensive evaluation

Measuring robustness properly is expensive: ~30 rollouts per cell to get a usable success rate, about 3.5 minutes each. A single forward pass costs ~0.5s. Can the cheap thing predict the expensive one?

![Action probe](figures/action_probe.png)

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

![Robustness profile](figures/robustness_profile.png)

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

![Replanning horizon](figures/replan_ladder.png)

`n_action_steps` controls how many actions the policy executes from each 50-step predicted chunk before re-running inference. 320 rollouts across 3 tasks, 20 per cell:

| n_action_steps | 1 | 5 | 10 | 20 | 30 | 50 |
|---|---|---|---|---|---|---|
| pooled success | 70% | 70% | 68% | 70% | 62% | **43%** |

Performance is **flat from n=1 through n=20**, declines at 30, and collapses at 50 — where the policy commits to its entire 2.5-second plan before looking again. The effect is consistent: n=50 is the worst setting on all three tasks (50%, 55%, 25%), and the best-vs-worst spread within each task is significant (Fisher p = 0.048, 0.041, 0.005).

Mechanistically this is the expected direction: a chunk predicted at time *t* is conditioned on the scene at time *t*, and by step 50 the world has moved on. What is not obvious is that the penalty is negligible up to n=20 and then severe — you get the 20x compute saving of chunked execution almost for free, right up until you don't.

The practical consequence: `n_action_steps` is an inference-time default, rarely reported, that moves a LIBERO number by 27 points. Two labs quoting results at different settings are not comparable and have no way to notice.

Each of these produces wrong numbers instead of an error. Closing that gap is what the project is for.

---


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

