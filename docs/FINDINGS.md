# Findings log

Every claim this project has made, with its current status. Claims that were
retracted stay here rather than being deleted — knowing which stories were tried
and failed is part of the result, and it stops them being re-proposed.

Status key: **CONFIRMED** (replicated or adequately powered) · **SUPPORTED**
(measured once, plausible, under-powered) · **CORRECTED** (asserted, then found
wrong) · **FALSIFIED** (predicted, tested, refuted) · **OPEN**.

---

## Behavioural

### F1. What breaks the policy — **scoped down twice**

**Original claim**: the three worst axes are exactly `{camera, blur, noise}`,
replicated across LIBERO-spatial tasks 0–2. That held within one suite. Two
later checks each narrowed it.

**Check 1 — other models.** ACT has no such structure: it loses 80–90 points on
five of six axes. The geometry/appearance split is a property of SmolVLA, not of
manipulation policies (see F7).

**Check 2 — other task suites.** All the original tasks came from
`libero_spatial`, which is *specifically constructed* to vary spatial
arrangement and is therefore plausibly the suite most sensitive to camera
perturbation. Repeating at magnitude 1.0 on `libero_object` and `libero_goal`
(140 rollouts each, SmolVLA):

| axis | spatial | object | goal | mean |
|---|---|---|---|---|
| **camera** | −53 | −95 | −45 | **−64** |
| **noise** | −43 | −70 | −50 | **−54** |
| blur | −40 | −80 | −15 | −45 |
| brightness | −13 | −55 | −26 | −32 |
| texture | −27 | −15 | −20 | −21 |
| **lighting** | +7 | −15 | +0 | **−3** |

Control rates differ substantially (77% / 95% / 50%), so these are drops
relative to each suite's own baseline.

**What survives all three suites:**
- **`camera` is top-2 everywhere** and the worst axis overall (mean −64).
- **`noise` is top-2 everywhere** (mean −54).
- **`lighting` is consistently the mildest** (mean −3, and *positive* on two of
  three suites).

**What does not survive:**
- The exact worst-3 set. On `libero_goal` it is `{noise, camera, brightness}` —
  `blur` drops out, falling from −80 on `object` to −15 on `goal`.
- Rank agreement is significant only between spatial and object
  (Spearman ρ = +0.84, p = 0.036); spatial–goal (ρ = +0.71, p = 0.111) and
  object–goal (ρ = +0.49, p = 0.321) are not.

So `blur`, `brightness` and `texture` are **suite-dependent**, while camera
fragility and lighting invariance are stable properties of this policy.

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

### F5. The action probe predicts rollout damage — **CONFIRMED (2 tasks, 2 architectures)**

Now also validated on a second architecture: **ACT, r = −0.89 (p = 0.018)**. The
probe was developed against a 450M VLA with a VLM backbone and language
conditioning; it transfers, with a stronger correlation, to a 52M
encoder-decoder transformer with a ResNet encoder and no language input. All
measurements to date: SmolVLA task 0 −0.78, task 2 −0.61, task 1 −0.88,
ACT task 0 −0.89.


Single-frame predicted-action displacement vs rollout damage, at full
magnitude-ladder resolution on two independent tasks:

| task | cells | representation probe | action probe |
|---|---|---|---|
| 0 | 24 | r = −0.49 (p = 0.014) | **r = −0.78 (p < 0.0001)** |
| 2 | 24 | r = −0.21 (p = 0.32, ns) | **r = −0.61 (p = 0.0015)** |

Also correlates at magnitude 1.0 on task 1 (r = −0.88, n=6). The action probe
beats the representation probe on both tasks, and on task 2 the representation
probe carries no signal at all.

**But numerical extrapolation to an unseen axis does *not* replicate.**
Leave-one-axis-out (fit on five axes, predict the sixth):

| task | LOAO MAE | baseline (predict the mean) | improvement |
|---|---|---|---|
| 0 | 8.5 pts | 14.0 pts | 40% |
| 2 | 18.3 pts | 18.7 pts | **2%** |

On task 0 it extrapolates usefully; on task 2 it is no better than guessing the
mean. So the defensible claim is narrower than it first appeared: the probe is
a **monotone screen** — cells with larger action deviation are reliably worse,
on both tasks — but it is not a calibrated predictor of how much worse, and it
cannot be trusted to put a number on a perturbation type it has not seen.

Use it to rank axes and decide where to spend rollouts. Do not use it to report
a predicted success rate.

A probe costing ~0.5s predicts a rollout estimate costing ~3.5 min — a ~400×
cheaper screen for which perturbations deserve rollouts.

*Caveats*: the 24 cells are nested (4 magnitudes × 6 axes) so not independent;
`noise` is the worst-predicted axis (MAE 16.4); absolute calibration does not
transfer across tasks (fit on task 0 → task 1 MAE 24.6 vs 26.9 baseline). It
ranks within a task; it does not report an absolute number.

*Origin*: F4 looked paradoxical until the observation that embedding distance
is isotropic while the action head is not. Some directions carry task-critical
information and others carry almost none, so displacement magnitude in
embedding space is the wrong quantity; displacement in action space weights
each direction by how much it actually changes behaviour. Gain (Δaction /
Δrepresentation) makes it explicit: camera 2.25, noise 0.67 — noise moves the
embedding furthest but along directions the action head absorbs.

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

**No cross-model result is reported.** A second policy scoring 0/6 cannot
support a claim about generalisation; the comparison would measure the bug, not
the model. F8 therefore stays OPEN. What exists now is the infrastructure —
`TrialRunner` is policy-agnostic, sweeps take `--checkpoint`, and
`analysis/compare.py` plus `scripts/patch_groot_attention.py` are in place — so
the experiment is one fixed action-scaling bug away rather than one week away.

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
