# Findings log

Every claim this project has made, with its current status. Claims that were
retracted stay here rather than being deleted — knowing which stories were tried
and failed is part of the result, and it stops them being re-proposed.

Status key: **CONFIRMED** (replicated or adequately powered) · **SUPPORTED**
(measured once, plausible, under-powered) · **CORRECTED** (asserted, then found
wrong) · **FALSIFIED** (predicted, tested, refuted) · **OPEN**.

---

## Behavioural

### F1. Which axes break the policy — **CONFIRMED (12 tasks, 4 suites)**

Measured on a 3-task x 4-suite battery, 140 rollouts per task, 1,680 total, all
with identical seeds and settings. Drops are relative to each task's own
control (which ranges 5%-95%, so absolute rates are not comparable across
tasks; the ordering is).

| axis | mean drop | worst on N of 12 tasks |
|---|---|---|
| `camera` | **−58** | 4 |
| `blur` | **−52** | 4 |
| `noise` | **−48** | 4 |
| `brightness` | −28 | 0 |
| `texture` | −17 | 0 |
| `lighting` | **−1** | 0 |

**The single worst axis is `camera`, `blur` or `noise` on every one of the 12
tasks, and no photometric axis is ever worst on any task.** Holds after
excluding `libero_10/t0`, whose 5% control makes its drops unreliable (11/11).

`lighting` averages −1: a 60% intensity change, 25 degrees of direction change
and a colour cast cost this policy nothing measurable.

**History of this claim, because it was narrowed twice before being confirmed
in a different form.** The original version — "the worst *three* axes are
exactly {camera, blur, noise}" — was based on 3 tasks in one suite. It failed
on `libero_goal`, where `blur` fell to −15 and `brightness` entered the top
three. The 12-task battery shows that the *set* of three is genuinely unstable
while the *identity of the worst axis* is not. The surviving claim is the one
that was measured against more data, not the one that sounded strongest.

**Scope.** SmolVLA only. ACT shows no such structure — it loses 80–90 points on
five of six axes (see F7). This is a property of one policy, not of manipulation
policies.

*Prior art*: the camera direction reproduces
[VLATest](https://arxiv.org/abs/2409.12894) and LIBERO-Plus, so it is
calibration for the harness rather than a new result.

### F2. Executing the full action chunk costs ~27 points — **CONFIRMED**

`n_action_steps` pooled across 3 tasks (20 rollouts/cell): n=1 70%, n=5 70%,
n=10 68%, n=20 70%, n=30 62%, n=50 **43%**. Flat up to n=20, collapsing at
full-chunk execution. n=50 is worst on all three tasks; within-task
best-vs-worst is significant on each (Fisher p = 0.048, 0.041, 0.005).

*Why it matters*: an inference-time default, rarely reported, that moves a
LIBERO number by 27 points. Two labs quoting results at different settings are
not comparable and have no way to notice.

### F3. `n_action_steps` swings success 40%→100% non-monotonically — **CORRECTED**

Claimed after a pilot; wrong on both counts. The pilot ran before the LIBERO
asset fix, where n=1 appeared to score ~0%; re-measured on the corrected stack
n=1 scores 70%. The apparent interior optimum at n=20 was small-sample noise.
Superseded by F2.

---

## Mechanistic

### F4. Behavioural damage is not predicted by representation shift — **SUPPORTED**

Vision-tower embedding displacement vs measured rollout damage: r = −0.49
across 24 cells. `camera` moves the embedding *less than half* as far as
`brightness` while costing 7× the success.

### F5. The action probe predicts rollout damage — **CONFIRMED (12 tasks, 2 architectures)**

A single forward pass measures how far a perturbation moves the policy's
predicted action. That quantity predicts what a 20-rollout experiment would say.

Across the 3-task x 4-suite battery:

| | |
|---|---|
| correlation negative | **12 of 12 tasks** |
| mean / median r | **−0.76 / −0.82** |
| \|r\| > 0.5 | 10 of 12 |
| Wilcoxon signed-rank vs 0 | **p = 0.00024** |
| excluding the floor-effect task | 11 tasks, mean −0.76, p = 0.00049 |

Per-task r: −0.66, −0.89, −0.87, −0.88, −0.50, −0.49, −0.82, −0.85, −0.90,
−0.76, −0.82, −0.66.

**Second architecture**: ACT gives r = −0.89 (p = 0.018). The probe was
developed against a 450M VLA with a VLM backbone and language conditioning; it
transfers, with a stronger correlation, to a 52M encoder-decoder transformer
with a ResNet encoder and no language input at all.

**Cost**: ~0.5s versus ~3.5 minutes for the rollout estimate it predicts — a
~400x cheaper screen for deciding where to spend evaluation budget.

**What it is not.** It ranks; it does not calibrate. Leave-one-axis-out
extrapolation to an unseen perturbation type worked on one task (MAE 8.5 vs
14.0 baseline) and not on another (18.3 vs 18.7 — no better than guessing the
mean). Use it to order axes and allocate rollouts, not to report a predicted
success rate.

*Origin*: the representation-space version of this probe fails (F4). Embedding
distance is isotropic while the action head is not, so displacement magnitude in
embedding space is the wrong quantity; action space weights each direction by
how much it actually changes behaviour.

### F6. Camera failure is a frame error (right plan, wrong frame) — **FALSIFIED**

Prediction: a camera-perturbed trajectory should be an approximately rigid
transform of the control trajectory at the same seed. Kabsch alignment over 180
pairs: noise 42.3%, **camera 29.4%**, blur 26.7%, brightness 24.4%,
texture 23.5%, lighting 21.4% of deviation explained. Camera is not better
explained than the perceptual axes; Mann-Whitney vs noise+blur gives p = 0.93,
no support in the predicted direction.

*Caveat on the test*: explained fractions span a narrow 21–42% band across all
axes, so the measure may lack sensitivity rather than the hypothesis being
false. Either way it provides no support. Positive and negative controls are in
`tests/test_frame.py` so a broken fit cannot manufacture this null.

### F7. Photometric invariance is inherited from VLM pretraining — **SUPPORTED**

The decisive test was a policy without an internet-pretrained visual backbone.
ACT (52M, ResNet trained from LIBERO demonstrations only) versus SmolVLA (450M,
SigLIP tower pretrained on internet images), same task, same pipeline:

| axis | SmolVLA | ACT | gap |
|---|---|---|---|
| **brightness** | −13 | −90 | **77** |
| **texture** | −27 | −80 | **53** |
| blur | −40 | −90 | 50 |
| noise | −43 | −90 | 47 |
| camera | −53 | −80 | 27 |
| lighting | +7 | −5 | 12 |

**The two largest gaps are exactly the appearance axes**, as predicted. ACT is
more fragile everywhere, but the excess is far greater on photometric
perturbations than on geometric ones.

*Caveats.* The models differ in size (450M vs 52M) as well as in backbone
pretraining, so those two explanations are not separated by this experiment. One
task, n=20 per cell for ACT. And `lighting` is mild for both models, which the
account does not explain — though it is also the perturbation that moves the
rendered image least.

*The prediction, as written before the test was run* (preserved because a
hypothesis is only worth much if it was stated in advance):

> SmolVLA's vision backbone saw internet images under every illumination, so
> lighting invariance is free, while nothing taught it that a rotated view is
> the same scene. The decisive test is a policy **without** an
> internet-pretrained visual backbone. If a from-scratch policy lacks
> photometric invariance, F7 holds.

It does. The specific quantity the prediction implied — a larger SmolVLA/ACT gap
on appearance axes than on geometric ones — is what the measurement shows.

### F8. Does any of this generalise beyond SmolVLA? — **PARTIALLY ANSWERED**

A second architecture was obtained: **ACT** (`ishandotsh/act_libero_spatial_test`,
52M), which loads cleanly in LeRobot 0.4.4 with no patches, scores 18/20 on the
unperturbed task, and produces actions at the same scale as SmolVLA (0.296 vs
0.30). Answers so far: the action probe (F5) **does** generalise; the
geometry/appearance split (F1) **does not**; photometric robustness tracks
backbone pretraining (F7).

Still open: only two architectures, one task for the comparison, and the ACT
checkpoint is labelled "test" so its provenance is unverified.

The failed candidates are recorded below because the failure modes are the
substance of "just run a second model".


Every result above is one policy. Three second-model candidates were attempted:

**π0 / π0.5 / π0-FAST — abandoned.** All three require a patched `transformers`
shipped as a directory to copy over `site-packages`, and the `[pi]` extra
documented upstream does not exist in LeRobot 0.4.4.

**XVLA — unusable.** Every checkpoint's config carries `num_actions`,
`vision_config`, `text_config`; none are valid fields for this version's
`XVLAConfig`.

**GR00T N1.5 — five separate blockers, each found by following the traceback
after clearing the last.** Recorded because the sequence illustrates how much
of "running a second model" is version archaeology rather than science:

1. *FlashAttention hardcoded.* The Eagle2.5-VL backbone pins `flash_attention_2`,
   a CUDA-only kernel. LeRobot's `_handle_flash_attention_compatibility()`
   prints "Will use fallback attention mechanism" but does not switch anything —
   there is no fallback. Upstream bug.
2. *The setting is duplicated in five places* — hub remote code (×2), LeRobot's
   vendored copy (×2), and LeRobot's own home cache, which it copies the vendor
   files into and then loads from, including a stored value in `config.json`.
   Patching the vendor directory alone is silently insufficient because the
   home-cache copy wins. Handled by `scripts/patch_groot_attention.py`.
3. *float32 construction OOMs.* See M6 — needs explicit bf16.
4. *A tied-weight key aborts loading.* `GrootPolicy.from_pretrained` overrides
   the base `strict=False` with `strict=True`, so one redundant
   `embed_tokens.weight` key fails the whole load.
5. *The processor factory drops caller overrides.* LeRobot's GR00T branch
   (marked "TODO: Temporary patch") rebuilds the override dicts from scratch,
   discarding the device redirect a non-CUDA machine requires — and it fails
   only *after* the 2.7B policy has finished loading.

**Outcome: GR00T now loads and runs on Apple Silicon at 10.4 steps/s — but it
is NOT validated and was NOT used for any comparison.** Control baseline is
**0/6**. It under-actuates: per-element mean |action| ≈ 0.05 against SmolVLA's
≈ 0.30 and a training-set action std of 0.34–0.44, with the end-effector
travelling 0.3–0.5m per episode against SmolVLA's ~2.5m. Roughly a 6x deficit.

*(An earlier note here said 17x. That compared GR00T's per-element mean |a|
against SmolVLA's L2 norm over 7 dimensions — different quantities. The
like-for-like figure is ~6x.)*

Ruled out by direct measurement:
- **Weight loading.** The one key that `strict=True` rejected
  (`embed_tokens.weight`) is genuinely redundant — the loaded parameter matches
  the checkpoint tensor exactly (151680x2048, `allclose` True). Nothing was
  silently dropped.
- **The postprocessor.** Its unnormalize step is correctly configured after
  construction (`stats` populated with 9 keys, `env_action_dim=7`,
  `normalize_min_max=True`, device `mps`), and it barely changes magnitude:
  raw chunk 0.103 -> executed 0.076. The smallness originates in the model.
- **Normalization statistics.** Tried three ways — `stats=None`, omitted so the
  checkpoint's saved state supplies them, and real statistics loaded from the
  training dataset. No effect on action scale.
- **Chunk-length mismatch.** The raw chunk is 16 steps although the config
  declares 50; running with `n_action_steps` of 20, 16 and 8 all give 0/4.

Remaining hypotheses, untested: the checkpoint is an early training run (its
siblings are named `-5k` and `-50k`, suggesting step counts, while this one is
unlabelled), or the input conditioning GR00T expects differs from what the
LIBERO env pipeline supplies (e.g. an embodiment tag) in a way that does not
error but degrades the policy.

**A second checkpoint was tried and fails identically.** `aractingi/libero-groot-50k`
(independent training run) gives 0/6 control with the same under-actuation
signature, |a| = 0.061 against |a| = 0.055 for the first. Its end-effector
travels further (1.71m vs 0.47m) but it still completes nothing.

Two independently-trained checkpoints failing the same way points at the
pipeline rather than the checkpoint, so the preprocessor was inspected directly
after construction. It is correct: `embodiment_tag='new_embodiment'`,
`normalize_min_max=True`, action stats present with min/max ±0.938,
`action_horizon=16` matching the observed chunk length. The postprocessor was
verified earlier. Weight loading was verified earlier.

What tips the balance back to the checkpoints: both carry *training* config
fields (`max_steps: 10000`, `save_steps: 1000`), and the repo named "50k" has
`max_steps: 10000` — these are mid-training artifacts uploaded to the Hub, not
released models. NVIDIA's GR00T N1.5 being a real, working model says nothing
about whether a given community fine-tune of it converged.

**GR00T is dropped.** Not a hardware limitation — it loads and rolls out at
10.4 steps/s on this machine. The blocker is that no working LIBERO fine-tune
of it was found.

**No cross-model result is reported from GR00T.** A second policy scoring 0/6 cannot
support a claim about generalisation; the comparison would measure the bug, not
the model. F8 therefore stays OPEN. What exists now is the infrastructure —
`TrialRunner` is policy-agnostic, sweeps take `--checkpoint`, and
`analysis/compare.py` plus `scripts/patch_groot_attention.py` are in place — so
the experiment is one fixed action-scaling bug away rather than one week away.

### F9. Can we predict *this episode* will fail, before it fails? — **WEAKLY; not usable**

A different question from F5. F5 asks "how damaging is this perturbation *type*
on average" (axis-level, useful for allocating evaluation budget). This asks
"will *this specific rollout* fail" (episode-level, which is what a runtime
safety monitor would need).

Predictor: mean action deviation over the **first 20 steps** against the control
rollout at the same seed — early enough that failure cannot yet have manifested.
1,440 perturbed trials across 12 tasks, each with a matched control.

| test | AUC |
|---|---|
| pooled across all trials | 0.721 |
| **within-axis** | **0.577** |
| **within task x axis** (strictest) | **0.611** (median 0.609, Wilcoxon vs 0.5 p = 0.0005) |

The pooled 0.721 is inflated: most of it encodes *which perturbation was
applied* rather than which episode fails. Conditioning on that, the signal is
statistically real (p = 0.0005) and practically weak.

It is also very uneven across axes:

| axis | within-axis AUC |
|---|---|
| **camera** | **0.799** |
| brightness | 0.685 |
| lighting | 0.553 |
| texture | 0.507 |
| noise | 0.461 |
| blur | 0.458 |

**For geometric perturbation it works; for perceptual corruption it is at or
below chance.** A plausible reading is that a shifted camera produces an
immediately mis-aimed reach that is visible in the first chunk, whereas noise
and blur degrade the policy gradually and stochastically, so the first 20 steps
carry no information about which rollouts will recover.

**Verdict.** AUC 0.61 is far from deployable — a runtime monitor would want
~0.85+ before halting a robot. Reported because the episode-level question is
more valuable than the axis-level one, and because the honest measurement is
that we cannot currently answer it.

*Related negatives*: the naive form of this idea — score an observation by its
distance from the training distribution — is F4, and it fails outright
(r = -0.40, p = 0.43). Chunk-shift-based onset detection is a third attempt
with 0% false positives but only 18% recall.

**What would be needed**: per-step internal signals (attention over the target
object, hidden-state trajectories) rather than action deviation alone, and a
predictor trained on failure labels rather than a single hand-chosen statistic.

### F10. Does an unreported knob flip the ranking between two policies? — **NO (null)**

`n_action_steps` is an inference-time choice, rarely reported, worth 27 points
on a single policy (F2). If two policies peaked at different settings, the
published ordering of those policies would depend on a number nobody states.

Measured the full grid: 2 policies x 5 settings x 20 seeds = 200 rollouts,
LIBERO-spatial task 0, identical seeds in every cell.

| n_action_steps | ACT | SmolVLA | margin (ACT − SmolVLA) |
|---|---|---|---|
| 5 | 85% | 60% | +25 |
| 10 | 90% | 75% | +15 |
| 20 | 90% | 80% | +10 |
| 30 | 70% | 80% | **−10** |
| 50 | 70% | 50% | +20 |

The ordering *appears* to flip at n=30, and the margin spans 35 points. Neither
survives testing:

- the n=30 cell on its own: Fisher exact **p = 0.716**
- model x setting interaction (likelihood-ratio vs the additive model):
  **chi2 = 3.80, df = 4, p = 0.434**

**So the apparent flip is sampling noise at n=20 per cell.** The setting moves
both policies in broadly the same direction, and the ranking is not
demonstrably unstable.

This is the honest outcome and it is reassuring for the literature: the knob
matters a lot for the absolute number (F2) but there is no evidence here that
it reorders models. A real interaction, if one exists, is smaller than this
design can detect — resolving it would need roughly 50+ seeds per cell.


### F11. The benchmark score cannot distinguish these two policies; perturbation can — **CONFIRMED**

SmolVLA (450M, VLM backbone pretrained on internet images, language-conditioned)
and ACT (52M, ResNet, no language, LIBERO demonstrations only) are about as
architecturally different as two policies on this benchmark get. LIBERO-spatial
tasks 0-2, 20 rollouts per cell, identical pipeline, identical seeds.

**On the benchmark score they are statistically indistinguishable:**

| | SmolVLA | ACT | Fisher p |
|---|---|---|---|
| nominal success (pooled, n=60 each) | 70% | 60% | **0.339** |

**Under perturbation they separate decisively:**

| perturbation | SmolVLA | ACT | gap | Fisher p |
|---|---|---|---|---|
| `brightness` | 57% | 5% | −52 | **<0.00001** |
| `texture` | 42% | 5% | −37 | **<0.00001** |
| `noise` | 32% | 0% | −32 | **<0.00001** |
| `lighting` | 65% | 38% | −27 | **0.0059** |
| `blur` | 20% | 5% | −15 | **0.0246** |
| `camera` | 7% | 3% | −3 | 0.679 |

**And perturbation is the cheaper test.** Rollouts per policy for 80% power at
alpha=0.05:

| comparison | rollouts/policy |
|---|---|
| nominal benchmark score | **356** |
| under `lighting` | 53 |
| under `texture` | 18 |
| under `brightness` | **10** |

Separating these policies on the benchmark score takes **~36x more rollouts**
than separating them with a brightness change.

**Reading.** The nominal score is both the least informative and the most
expensive comparison available here. What the VLM backbone buys is not task
success — ACT matches it — but photometric invariance, and the standard
evaluation is blind to that by construction.

Note which axes do *not* discriminate: `camera` destroys both policies (7% vs
3%), so the field's most-studied perturbation is uninformative for *comparing*
models even though it is the most damaging one. Discrimination and damage are
different properties, and the axes that maximise one are not the axes that
maximise the other.

**Practical consequence.** A paper asking whether pretraining helped should
report success under photometric perturbation, not (or not only) nominal
success. It is a sharper instrument and costs an order of magnitude less
compute.

*Caveats.* Two policies, one suite, 3 tasks, 20 rollouts per cell. The models
differ in size, pretraining and language conditioning simultaneously, so this
shows *that* the benchmark misses a real difference, not *which* architectural
choice produced it. The power figures assume independent binomial trials and
are indicative rather than exact.


### F12. Damage and discrimination are different properties — **the sharpest specific result here**

Robustness benchmarks choose perturbations that are *hard*. If the purpose is
comparing policies, the property that matters is not how much a perturbation
hurts but how much it **separates** them. These are not the same thing.

Per axis, over SmolVLA and ACT on LIBERO-spatial tasks 0-2:

| axis | damage (mean drop, both policies) | discrimination (effect size) | p |
|---|---|---|---|
| **`camera`** | **−60 (rank 1 of 6)** | **0.16 (rank 6 of 6)** | 0.679 |
| `blur` | −52 | 0.48 | 0.025 |
| `noise` | −49 | 1.20 | <0.00001 |
| `texture` | −42 | 0.95 | <0.00001 |
| **`brightness`** | −34 | **1.25 (rank 1 of 6)** | <0.00001 |
| `lighting` | −13 (rank 6) | 0.54 | 0.006 |

**The most damaging axis is the single worst axis for telling the policies
apart.** `camera` destroys both policies (7% vs 3%), so it carries almost no
comparative information — while `brightness`, only fifth in damage, separates
them best.

Across the six axes, damage and discrimination are uncorrelated:
Pearson r = +0.23 (p = 0.66), Spearman rho = +0.60 (p = 0.21).

**Why this matters.** `camera` is the perturbation the field studies most, and
it is the *least* informative for model comparison. A benchmark assembled by
picking the perturbations that hurt most is close to the worst way to assemble
one for ranking policies. The two goals — *stress-testing a policy* and
*comparing two policies* — call for different perturbation sets, and that
distinction does not appear to be made explicitly in the robustness benchmarks
surveyed here.

**Prior art** (checked 2026-08-10). Three 2026 papers attack the same cost
problem from the estimator side rather than the condition side:

- **Beyond Binary Success** (arXiv 2603.13616) replaces binary success with
  graded metrics under a safe anytime-valid sequential test, reporting up to 70%
  fewer episodes than batch methods and 50% fewer than prior sequential
  procedures. Their observation that competing policies separate faster on
  fine-grained task progress than on binary success is F11's point via a
  different lever.
- **PhAIL** (arXiv 2605.29710) makes the argument on real hardware — VLA
  evaluation is "binary success rate at a fixed timeout with N <= 25 rollouts per
  condition, almost always without confidence intervals or paired statistical
  comparison" — and proposes a time-to-success CDF as the primitive.
- **LIBERO-X** (arXiv 2602.06556, RSS 2026) adds a hierarchical perturbation
  benchmark over spatial, object and instruction shift.

None of the three varies the *condition* to buy power. All change what is
measured or how it is tested; F12 keeps binary success and the Fisher exact test
and changes only which perturbation the rollouts are spent under. That is the
distinction the claim rests on, and it also narrows it: not "binary success is
the wrong primitive", which is now well covered by others, but "the axis you
evaluate under is a free parameter worth ~35x in sample efficiency, and the
field picks it by damage rather than by discrimination."

**Caveats, and they are real.** Six axes and two policies: the correlation
estimate is badly underpowered and should not be read as establishing
independence. The direct observation is stronger than the correlation — camera
ranks 1st in damage and 6th in discrimination, which does not depend on
estimating a correlation from six points. A floor effect is also part of the
story: camera drives both policies near zero, and any axis that saturates both
will discriminate poorly almost by construction. That is a mechanism for the
result, not an artifact of it, but it does mean the finding may reduce to
"avoid axes that saturate", which is a weaker and more obvious claim.


### F13. A 3B foundation model is robust where a 450M VLA is not — and the axes that prove it do it no damage — **CONFIRMED**

Three policies, `libero_spatial` task 0, LeRobot `main`, the same 20 seeds and
the same pinned initial states, magnitude 1.0:

| axis | GR00T-N1.7 (3B) | SmolVLA (450M) | ACT (52M) |
|---|---|---|---|
| control | **20/20** | 13/20 | 18/20 |
| camera | 15/20 | 4/20 | 3/20 |
| blur | **20/20** | 6/20 | 0/20 |
| noise | **20/20** | 6/20 | 0/20 |
| texture | **20/20** | 9/20 | 0/20 |
| brightness | **20/20** | 15/20 | 1/20 |
| lighting | **20/20** | 14/20 | 17/20 |

Per model, which axes significantly hurt it (one-sided Fisher vs its own
control, Holm-corrected across all cells):

- **GR00T: none.** Camera is the only axis that moves it at all (−25 points,
  raw p≈0.05) and it does not survive correction at n=20. **Do not read this as
  camera robustness** — see F14, which shows GR00T barely uses the camera this
  axis perturbs.
- **SmolVLA: camera only.**
- **ACT: blur, noise, texture, brightness, camera** — five of six.

Total damage summed over axes: GR00T −25 points, SmolVLA −120, ACT −425. The
robustness ordering tracks scale and pretraining, which is the expected
direction; the value here is that it is *measured* on one version through one
pipeline rather than assumed.

**The part that is not obvious.** Blur and noise separate GR00T from SmolVLA
with Cohen h = 1.98 while doing *zero* damage to GR00T (20/20 either way):

| axis | Cohen h (GR00T vs SmolVLA) | damage to GR00T |
|---|---|---|
| blur | 1.98 | 0 |
| noise | 1.98 | 0 |
| texture | 1.67 | 0 |
| *nominal benchmark* | *1.27* | *0* |
| camera | 1.17 | −25 |
| lighting | 1.16 | 0 |
| brightness | 1.05 | 0 |

Three axes discriminate these two policies **better than the benchmark score
does**, and all three are harmless to the stronger model. This is F12's claim
(damage and discrimination are different properties) in its cleanest form, and
it is not the floor effect that weakened F12: nothing here is saturating at
zero. The measurement that best tells two policies apart is one that breaks
neither.

Unlike F11, the benchmark *does* separate this pair (20/20 vs 13/20,
p=0.008) — F11's "the score cannot distinguish them" was specific to two
policies with similar nominal scores. The general claim survives in the weaker
and more useful form: perturbation axes carry more discriminative signal per
rollout than the nominal score, whether or not the score separates them at all.

**They do not break the same way.** Pairwise correlation of per-axis damage
profiles: GR00T|SmolVLA r=+0.54 (p=0.272), SmolVLA|ACT r=+0.50 (p=0.317),
GR00T|ACT r=+0.04 (p=0.945). Camera is worst for GR00T and SmolVLA but only
fourth for ACT, whose photometric collapse is total. With six axes these
correlations are underpowered and none is significant; the honest reading is
that there is no evidence of a shared fragility profile, not evidence of none.

**Limitations, which are real.** GR00T sits at a 20/20 ceiling, so this design
cannot measure it: no drop smaller than about 20 points is detectable at n=20,
and improvements are unmeasurable by construction. The correct next step is
higher magnitudes and harder suites for GR00T specifically, not more seeds at
magnitude 1.0. One task, one suite. And per M7, none of these numbers are
comparable to the 0.4.4 results elsewhere in this document.

### F14. A perturbation sweep cannot tell "robust to an input" from "not using that input" — **CONFIRMED, and it corrects F13**

GR00T does not degrade under camera perturbation at any magnitude reachable
here. The extended ladder (`camera_x3`, same seeds, 20 rollouts per cell) runs
out to 60° and 30cm:

| camera_x3 | 15°/1.9cm | 30°/7.5cm | 45°/16.9cm | 60°/30cm |
|---|---|---|---|---|
| **GR00T** | 15/20 | 13/20 | 16/20 | **19/20** |
| SmolVLA | 2/20 | 2/20 | 1/20 | 4/20 |
| diffusion | 4/20 | 2/20 | 0/20 | 0/20 |
| ACT | 5/20 | 1/20 | 1/20 | 0/20 |

The GR00T row is not a degradation curve. It is non-monotonic and ends *higher*
than it starts — noise around a policy that is not responding to the
manipulation at all. Every other policy falls to near zero by 45°.

The tempting reading is that a 3B pretrained model is robust to viewpoint. The
ablation says otherwise. Replacing a camera stream entirely with flat grey:

| | control | 3rd-person blanked | wrist blanked |
|---|---|---|---|
| **GR00T N1.7** | 20/20 | **18/20** (p=0.24, n.s.) | 2/20 (p=1.7e-09) |
| **SmolVLA** | 13/20 | 0/20 (p=6.4e-06) | 1/20 (p=6.8e-05) |

One-sided Fisher exact against each model's own control, 20 rollouts per cell.

**GR00T solves the task 18 times out of 20 with the third-person camera deleted.**
It was never robust to that viewpoint; it barely uses it. Perturbing
`agentview` was measuring a channel the policy largely ignores, which is why no
magnitude produced a curve.

The SmolVLA row is the control condition and does two jobs. First, it shows the
ablation actually reaches the policy: SmolVLA uses a different camera-key
convention (`image`/`image2` rather than `image`/`wrist_image`), and a dropout
that silently matched no keys would have looked exactly like perfect
robustness. 0/20 rules that out. Second, it bounds what the experiment can
conclude — see the caveat below.

The general claim is the point: **perturbing an input can only lower bound its
importance.** A flat response means either genuine invariance or non-use, and
the sweep cannot separate them — the two are observationally identical. Only
removing the input distinguishes them. Any robustness evaluation built purely
on perturbation inherits this blind spot and will report a policy as robust to
a channel it is simply blind to.

Practical consequence for this repo: a flat row is a prompt to ablate, not a
result. F13's camera column for GR00T is retained above as measured, but it
does not support a robustness claim, and the README no longer makes one.

*Caveat*: blanking to mid-grey is itself out of distribution, so a failure
confounds "needs this input" with "cannot handle a grey frame". **The asymmetry
is what carries the argument**, and it is available only for GR00T: same grey
frame on either camera, 18/20 versus 2/20, so OOD-brittleness cannot explain
the gap. SmolVLA fails on both, so for SmolVLA the two explanations remain
entangled and no claim is made about which camera it relies on. The experiment
is informative exactly when it is asymmetric.

*Also*: this is one task (`libero_spatial` t0). GR00T's wrist-camera reliance
may be a property of the architecture or of this task; distinguishing those
needs the same ablation across a suite.

**Prior art** (checked 2026-08-06, after the experiment). LIBERO-Plus
(arXiv 2510.13626) §3 already runs this experiment. Their `3rd-black`
condition masks the third-person view while preserving the wrist camera and
retains 43-67% success; their `all-black` condition collapses. They draw the
same conclusion -- the wrist camera carries geometric cues the third-person
view does not -- and they explicitly separate invariance from non-use. The
underlying methodological point is older still: perturbation-based importance
is known in interpretability to confound information removal with
out-of-distribution artifacts (arXiv 2303.01538).

This is a replication rather than a discovery. What it adds is
the model set: LIBERO-Plus evaluates OpenVLA variants, pi0/pi0-fast, Nora,
WorldVLA, UniVLA and RIPT-VLA. GR00T N1.7 postdates that paper and is not in
it, nor are SmolVLA, ACT or a diffusion policy. The claim is downgraded to
"independently replicated on four unstudied policies".

### F15. Single-task LIBERO evaluation cannot measure language grounding — **CONFIRMED**

Applying F14's logic to language. GR00T and SmolVLA are both described as
language-conditioned. Rewording cannot test that claim — a policy that ignores
the instruction is trivially robust to rewording — so the instruction is
removed outright.

| | control | instruction deleted | p |
|---|---|---|---|
| **GR00T N1.7** | 20/20 | **20/20** | 1.0 |
| **SmolVLA** | 13/20 | 0/20 | 6.4e-06 |
| **ACT** (null control) | 18/20 | 17/20 | 0.50 |

One-sided Fisher against each model's own control, 20 rollouts per cell,
`libero_spatial` t0, LeRobot 0.6.2.

**GR00T scores a perfect 20/20 with the language instruction deleted.** Not
degraded — unchanged. Whatever it is doing on this task, the text is not an
input it needs.

ACT is the null control and is what makes the GR00T row interpretable. ACT has
no language input at all, so its cell must equal its control; 17/20 vs 18/20
confirms the harness is perturbing the instruction and nothing else. Without
that row, GR00T's null is indistinguishable from a hook that silently did
nothing — which is exactly the failure mode M2 and F14 are about.

**The two directions are not equally strong.** GR00T's null is robust: a null
result has no out-of-distribution confound, because "an empty string is
unusual" cannot *cause* an unchanged perfect score. SmolVLA's collapse is much
weaker evidence than it appears — SmolVLA also drops to 0/20 when its camera is
blanked (F14), so it fails on essentially any out-of-distribution input, and
0/20 here does not separate "uses language" from "cannot handle an empty
string". **No claim is made that SmolVLA is language-grounded.**

The claim is about the evaluation, not about GR00T's capability: **on a
single-task LIBERO evaluation the instruction carries no information the policy
needs**, so the benchmark cannot distinguish a policy that reads it from one
that ignores it. The checkpoint is fine-tuned on one suite and evaluated on one
task of it; within that setting the text is redundant by construction. This is
the same failure as F13 and F14 — the standard evaluation assigning identical
numbers to meaningfully different behaviour — with an entire input modality as
the difference.

*Not tested*: whether GR00T actively ignores a *contradictory* instruction.
Blanking shows the instruction is unnecessary; swapping in another task's
instruction would show it is overridden. That is the sharper experiment and it
has not been run.

*Caveat*: one task, n=20, and the result is expected to weaken on a multi-task
evaluation where the instruction is the only thing disambiguating targets. That
is the point -- the redundancy is a property of how the benchmark is run, not of
the model.

**Prior art** (checked 2026-08-06, after the experiment). LIBERO-Plus
(arXiv 2510.13626) §4.1 runs a "blank instruction experiment" replacing language
input with an empty value and reports that OpenVLA-OFT holds performance on the
object suite without it, concluding the models act as vision-action rather than
vision-language-action systems. LIBERO-PRO (arXiv 2510.03827) corrupts
instructions with nonsense tokens and finds trajectories "nearly unchanged",
concluding that "apparent instruction-following capability does not stem from
genuine language grounding".

F15 is therefore a replication. Three things distinguish it, none of them the
finding itself:

1. **Model set.** LIBERO-Plus covers OpenVLA variants, pi0/pi0-fast, Nora,
   WorldVLA, UniVLA, RIPT-VLA; LIBERO-PRO covers OpenVLA, pi0, pi0.5. GR00T N1.7
   is in neither and postdates both. SmolVLA, ACT and the diffusion policy are
   also absent.
2. **Deletion rather than corruption.** Nonsense tokens confound "ignores
   language" with "tolerates garbage text"; an empty instruction does not.
3. **A no-language null control.** ACT has no language input, so its 17/20 vs
   18/20 establishes the harness perturbs the instruction and nothing else.
   Without that row an unchanged score is indistinguishable from a hook that
   silently did nothing -- which is what `modify_instruction` had been doing in
   this repo for weeks before it was wired into the runner.

---

## Methodological

These produce wrong numbers rather than errors, which is why they are recorded.

### M1. `set_init_state()` alone does not make LIBERO reproducible — **CONFIRMED**
robosuite's placement sampler draws from global RNG state, leaving ~1.8 mean
pixel variation between nominally identical rollouts. Global `numpy`/`random`
seeding before env construction gives bit-exact repeats.

### M2. Scene perturbations applied before `reset()` are silent no-ops — **CONFIRMED**
`reset()` restores the compiled MuJoCo model from XML. A perturbation at the
wrong lifecycle point yields a "perturbed" rollout that is a control rollout
with different random object placement. The measured effect looks *small*
rather than *absent*. Hit twice during development; now regression-tested.

### M3. `init_state_id` makes trials order-dependent — **CONFIRMED**
LeRobot's `LiberoEnv` advances it on every reset and never resets it, so a
trial's scene depended on how many resets the process had already done. A
resumed sweep sampled different scenes than a single-pass one, and no
individual trial could be reproduced in isolation. Fixed by pinning it to the
seed; regression-tested for order-independence.

### M4. The GitHub LIBERO renders out-of-distribution scenes — **CONFIRMED**
It produces an olive table and a green robot; the training data has dark wood
and a white Franka. The policy is then evaluated far out of distribution and
nothing reports a problem. `lerobot[libero]` depends on `hf-libero`, which
pulls correct assets. Measured against real training frames: 11.99 vs 30.73
mean abs difference.

### M5. LeRobot's 180° image rotation is a bug — **CORRECTED**
Asserted after finding it disagreed with `mujoco.Renderer` ground truth
(0.00 vs 31.45). Wrong reference: the policy is trained on the
HuggingFaceVLA/libero dataset, which is itself stored mirrored. Against real
training frames the 180° rotation wins decisively. **The reference for an
observation convention is the training data, not the simulator.**

### M6. A 2.7B policy needs explicit bf16 construction on 24GB — **CONFIRMED**
`from_pretrained` builds the module at the default dtype and *then* loads
weights into it, so a 2.7B-parameter checkpoint peaks near 11GB in float32.
On a 24GB machine with ~9GB reclaimable that goes to swap and the process
appears to hang rather than fail — the first attempt sat for 10+ minutes with
swap pinned at 15.4/16.4GB and no output.

Setting `torch.set_default_dtype(torch.bfloat16)` *before* `from_pretrained`
means the module is built in the target precision and never materialises at
float32, halving peak memory. `TrialRunner(dtype=...)` exposes this; float32
remains the default because it is right for the small policies and safest.

Related: GR00T checkpoints pull a second, separate backbone
(`nvidia/GR00T-N1.5-3B`, 5.4GB) at load time in addition to the fine-tuned
weights (7.6GB), so budget ~13GB of disk, not 7.6GB.

*Aside worth recording*: `vm_stat` reports pages, and Apple Silicon uses 16KB
pages, not the 4KB most examples assume. Computing free memory with 4096 gives
a figure 4x too small and makes a healthy machine look exhausted.

### M7. Robustness *shape* survives a LeRobot version bump; the *numbers* do not — **CONFIRMED**
The same checkpoint (SmolVLA), the same task (`libero_spatial` t0), the same
seeds, the same pinned `init_state_id`, run under LeRobot 0.4.4 and under
0.6.2 (`main`):

| axis | 0.4.4 | main (0.6.2) |
|---|---|---|
| control | 16/20 | 13/20 |
| camera | 2/20 | 4/20 |
| blur | 7/20 | 6/20 |
| noise | 6/20 | 6/20 |
| texture | 7/20 | 9/20 |
| brightness | 14/20 | 15/20 |
| lighting | 13/20 | 14/20 |

Per-seed agreement on the nominal cell is 85% — 3 of 20 seeds flip outcome
despite an identical starting scene, so the two pipelines are **not**
bit-identical and results from the two versions cannot be pooled. The control
difference alone (16/20 vs 13/20) is not significant (Fisher p=0.480), which is
exactly the problem: a 15-point swing in a headline benchmark number is
invisible to the usual test at n=20.

But the *profile* replicates almost exactly — per-axis damage correlates
r=+0.97 (p=0.002), rho=+0.96, with `camera` the worst axis and `brightness`
the mildest under both versions. Mean per-axis disagreement is 19 points
(max 25), inflated because damage is measured relative to each version's own
shifted control.

This is the practical argument for the whole approach in this repo. A single
scalar benchmark score is not stable enough across a minor dependency bump to
be compared between papers; the ordering of what breaks a policy is. **Report
the profile, pin the version, and never compare a score to one computed under
a different LeRobot.**

### M8. Perturbation directions were re-randomised on every run — **CONFIRMED, and it qualifies the cross-model results**

`BasePerturbation.rng` seeded from `abs(hash((self.axis.value, spec.seed)))`.
Python salts `str.__hash__` per interpreter (PEP 456, default since 3.3), so
the stream was constant within a process and different in the next.

Demonstrated on the same spec `(brightness, magnitude=0.5, seed=0)` in three
fresh interpreters, before the fix:

```
run 1:  brightness sign=-1   camera axis=[-0.984  0.057 -0.169]
run 2:  brightness sign=+1   camera axis=[ 0.273  0.527  0.805]
run 3:  brightness sign=+1   camera axis=[-0.119  0.391  0.913]
```

Six axes drew from it: camera pose (rotation axis and shift direction),
lighting (sign and direction), texture (hue direction), Gaussian noise (the
field), motion blur (axis), and brightness -- where the draw decides whether
the image is **brightened or darkened**.

*What it does and does not invalidate.* Magnitude is deterministic, so every
degradation-versus-magnitude curve is measured at the physical strength it
claims. Ablations (`drop_main`, `drop_wrist`, language blanking) draw no
randomness and are untouched, so F14 and F15 stand unchanged. Within a single
uninterrupted sweep every cell shares one direction, so a sweep is internally
consistent.

What it does undermine is the claim of bit-exact reproducibility, and — more
sharply — the phrase "identical pipeline, seeds and initial states" in Result
1. Each policy is a separate CLI invocation and GR00T runs in a second virtual
environment, so **the four models were compared under perturbations pointing in
different directions**. A resumed sweep changed direction mid-sweep, which is
M3 in a different costume.

**Re-run, and every claim held.** All four policies were re-measured on the six
randomised axes with the fix in place, same seeds, same LeRobot version:

| model | camera | lighting | texture | noise | brightness | blur |
|---|---|---|---|---|---|---|
| GR00T | 15 -> 13 | 20 -> 19 | 20 -> 20 | 20 -> 20 | 20 -> 20 | 20 -> 20 |
| diffusion | 1 -> 2 | 8 -> 6 | 0 -> 3 | 5 -> 6 | 0 -> 0 | 16 -> 19 |
| SmolVLA | 4 -> 4 | 14 -> 14 | 9 -> 11 | 6 -> 5 | 15 -> 12 | 6 -> 6 |
| ACT | 3 -> 2 | 17 -> 17 | 0 -> 3 | 0 -> 0 | 1 -> 0 | 0 -> 0 |

**No cell moved by more than 3 out of 20**, and every control cell reproduced
its published count exactly (20/20, 20/20, 13/20, 18/20), which is the check
that the only thing the fix changed was perturbation direction.

Result 1 stands: the nominal tie is still 20/20 against 20/20, `brightness`
still separates GR00T from the diffusion policy at p = 1.5e-11, and `texture`
weakened from 0/20 to 3/20 while remaining at p = 2.6e-8. The README now quotes
the post-fix numbers, since those are the ones produced by correct code.

Fixed with a blake2b digest of `(axis, seed)`. Regression tests live in
`tests/test_perturb.py::TestCrossProcessDeterminism` and **must** spawn a
subprocess: every in-process determinism check in this suite passed throughout
the bug's lifetime, because they construct two objects in one interpreter and
compare them, which was never the property in doubt.

*Found in the sibling `ReflexArc` repo*, where the identical pattern made two
runs of one impulse cell return 7/12 and 9/12 success.

---

## Prior-art check (run late — a process failure worth recording)

This check should have happened on day one. It did not, and two days went into
validating a method that the literature already covers. Recorded here so the
repo does not overclaim and so the mistake is visible.

**The action probe (F5) is not novel.**

- [FIPER](https://arxiv.org/abs/2510.09459) (Oct 2025) predicts generative-policy
  failure at runtime from two signals: out-of-distribution detection in the
  policy's embedding space (random network distillation) and an **action-chunk
  entropy score**, aggregated over short windows and calibrated with conformal
  prediction. Same signal family as F5, applied to the harder per-episode
  problem that F9 only reaches AUC 0.61 on.
- [Critical Interval MSE](https://arxiv.org/abs/2606.29898) (Jun 2026) is an
  offline proxy for policy quality reaching **Spearman −0.87**, better than this
  probe's −0.76 (different target — checkpoint quality rather than perturbation
  damage — but the same "predict rollout outcome cheaply" goal).
- Perturbation selection has already been cast as a multi-armed bandit with UCB
  to find the most harmful perturbations automatically, which is this probe's
  use case.
- World-model policy evaluation (Ctrl-World, WPE, dWorldEval) attacks the same
  expense problem from another direction.

**What survives as a contribution**: careful replication, a set of honest
negative results, five silent-corruption bugs in the LIBERO/LeRobot stack, and a
tested harness. Not a new method.

### The same mistake, a second time (2026-08-06)

Recorded because once is an oversight and twice is a pattern.

F14 (camera ablation) and F15 (language ablation) were both written up as
discoveries, complete with a README table asserting they were "not found in the
above". Neither claim had been checked against the literature. Both are prior
art:

- **LIBERO-Plus** (arXiv 2510.13626) §4.1 runs a blank-instruction experiment
  replacing language with an empty value and concludes VLAs behave as
  vision-action models. §3 runs a `3rd-black` ablation masking the third-person
  camera while keeping the wrist view, retaining 43-67% success.
- **LIBERO-PRO** (arXiv 2510.03827) corrupts instructions with nonsense tokens
  and finds trajectories nearly unchanged.
- The underlying methodological point -- that perturbation-based importance
  confounds information removal with out-of-distribution artifacts -- is
  established in interpretability (arXiv 2303.01538).

LIBERO-Plus was already cited in this repo, for the camera-fragility
replication in F1 -- the paper containing both results was in the bibliography
the whole time.

**Why it happened.** The check runs after a result is interesting enough to
write up. By then it has already been framed as a discovery, and re-framing
feels like a loss. Searching *before* running the experiment is the correct
order: a hit then saves the work rather than devaluing it.

**What changed.** Nothing about the measurements -- the ablations were run
correctly and the numbers stand. The novelty claims changed: the README leads
Result 2 with the prior art, and states the contribution as an independent
replication on four policies neither paper covers, by deletion rather than
token corruption, with a no-language null control.

**The one open tension**: FIPER uses embedding-space OOD as one of its two
signals. Measured directly here (F4), embedding displacement carries no signal
for predicting perturbation damage (r = −0.40, p = 0.43) while action-space
displacement gives −0.76. Whether embedding-OOD adds anything over action
uncertainty alone is testable and is pursued in F10.
