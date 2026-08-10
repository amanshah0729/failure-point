# Faultline

**Robot manipulation policies are compared by a single number — success rate on a benchmark. This is a harness for measuring what that number hides.**

Built on [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://libero-project.github.io/). Four policies, one pipeline, ~2,000 rollouts, entirely on a laptop — no CUDA.

| | |
|---|---|
| **[Findings log](docs/FINDINGS.md)** | every claim with its status, including two corrected and one falsified |
| **[Detailed results](docs/RESULTS.md)** | the long-form supporting analysis |
| **[GR00T setup](docs/GROOT_SETUP.md)** | how to run official GR00T N1.7 through LeRobot on Apple Silicon |

---

## Why this matters

Every VLA paper reports success rate on LIBERO or a sibling benchmark, and the field allocates attention on the basis of those numbers. They are collected in simulation, on the same initial states the policy was tuned against, with nothing perturbed.

Robots do not deploy into that. The concrete question underneath it — *does this benchmark number mean anything about the policy's robustness?* — is answerable with a laptop and a few thousand rollouts.

**The answer is no, and the failure mode is worse than noise:** the benchmark does not merely rank policies imprecisely, it assigns identical scores to policies that behave completely differently the moment anything changes.

**That answer is not original to this repo, and this README says so throughout.** [LIBERO-Plus](https://arxiv.org/abs/2510.13626) and [LIBERO-PRO](https://arxiv.org/abs/2510.03827) (both Oct 2025) established it across ten policies. What is here is an independent replication on four policies neither covers — including GR00T N1.7, which postdates both — reached by a different method, plus the harness that produced it and an upstream reproducibility fix. See [what is and isn't new](#what-is-and-isnt-new-here); the short version is that almost none of the findings are new and the honest contribution is engineering and replication.

## Result 1 — the benchmark cannot distinguish policies that are not close

**NVIDIA's GR00T N1.7 (3B) and a 2023 diffusion policy (267M) both score 20/20 on LIBERO-spatial task 0. A hue shift separates them at p ≈ 10⁻¹¹.**

*That success rate hides distinctions is prior art ([RoboEval](https://arxiv.org/html/2507.00435)). The exact tie is a sharp instance of it, not a new claim.*

| axis | GR00T N1.7 (3B) | diffusion (267M) | Fisher p |
|---|---|---|---|
| **nominal — the benchmark score** | 20/20 | 20/20 | **1.0** |
| under `texture` | 20/20 | 0/20 | **1.5 × 10⁻¹¹** |
| under `brightness` | 20/20 | 0/20 | **1.5 × 10⁻¹¹** |
| under `noise` | 20/20 | 5/20 | 7.7 × 10⁻⁷ |
| under `camera` | 15/20 | 1/20 | 1.0 × 10⁻⁵ |
| under `lighting` | 20/20 | 8/20 | 4.5 × 10⁻⁵ |
| under `blur` | 20/20 | 16/20 | 0.106 |

Not "hard to separate" — an *exact tie*, then perfect-score-to-zero under a perturbation neither model trained against. Identical pipeline, seeds, initial states, and LeRobot version.

That a 3B pretrained model degrades less than a 267M one is unsurprising. The point is that **the metric the field reports cannot express it at all**, and both models are fine-tuned specialists on this suite, so this is not a generalist-vs-specialist story.

![Four-model comparison](docs/figures/four_model_matrix.png)

**A parameter-count story would predict one consistent ordering. Four policies measured identically do not give one:**

- ACT (52M, no language) **beats** SmolVLA (450M, internet-pretrained) on `lighting`, 17/20 vs 14/20
- diffusion beats SmolVLA on `blur` (16/20 vs 6/20) while losing to it on four other axes
- pairwise damage-profile correlations are ≈ 0 — these policies break in *different places*, not to different degrees

Perturbation robustness is a distinct axis of policy quality that the benchmark score does not proxy for. See [F13](docs/FINDINGS.md).

## Result 2 — replicated: these policies ignore inputs they are assumed to use

**Prior art, and I did not know it when I ran this.** [LIBERO-Plus](https://arxiv.org/abs/2510.13626) §3–4 already reports both results below — a blank-instruction test showing VLAs function as vision-action models, and a `3rd-black` ablation where masking the third-person camera retains 43–67% success. [LIBERO-PRO](https://arxiv.org/abs/2510.03827) independently finds trajectories unchanged under corrupted instructions. What follows is an **independent replication on four policies neither paper covers**, reached by a different route.

It began as a mistake. GR00T did not degrade under camera perturbation at *any* magnitude reachable: 15/20 → 13/20 → 16/20 → 19/20 out to **60° and 30cm**, while every other policy fell to near zero by 45°. I wrote that up as viewpoint robustness. The ablation showed it was nothing of the kind.

![Ablation](docs/figures/ablation.png)

| | control | 3rd-person camera | wrist camera | language instruction |
|---|---|---|---|---|
| **GR00T N1.7** | 20/20 | **18/20** (p = 0.24, n.s.) | 2/20 (p = 1.7 × 10⁻⁹) | **20/20** (p = 1.0) |
| **SmolVLA** | 13/20 | 0/20 (p = 6.4 × 10⁻⁶) | 1/20 (p = 6.8 × 10⁻⁵) | 0/20 (p = 6.4 × 10⁻⁶) |
| **ACT** — no language input | 18/20 | — | — | 17/20 (p = 0.50) |

Each cell removes that input entirely. GR00T solves the task with the third-person camera **deleted**, and **scores a perfect 20/20 with the language instruction deleted**. Not degraded. Unchanged.

**Perturbing an input can only lower bound its importance.** A flat response means either genuine invariance or non-use, and those are observationally identical under *any* perturbation — only removing the input separates them. This is well established in interpretability, where perturbation-based importance is known to confound information removal with out-of-distribution artifacts ([Brocki & Chung 2023](https://arxiv.org/abs/2303.01538)). It is worth restating because the VLA robustness benchmarks that report camera-shift curves mostly do not ablate, and "GR00T is robust to a 60° viewpoint shift" is exactly the conclusion that method produces here — and it is wrong. A flat row is a prompt to ablate, not a finding ([F14](docs/FINDINGS.md), [F15](docs/FINDINGS.md)).

The claim is about the benchmark, not GR00T's capability: **on a single-task LIBERO evaluation the instruction is redundant by construction**, so the score cannot distinguish a policy that reads it from one that ignores it. A model marketed as language-conditioned scores identically with no language at all.

**What the replication adds.** LIBERO-Plus tested OpenVLA variants, π0/π0-fast, Nora, WorldVLA, UniVLA and RIPT-VLA; LIBERO-PRO tested OpenVLA, π0 and π0.5. Neither covers GR00T N1.7, SmolVLA, ACT or a diffusion policy, and GR00T N1.7 postdates both. The method also differs: LIBERO-PRO corrupts instructions with nonsense tokens, which confounds "ignores language" with "tolerates garbage text"; deleting the instruction removes that confound. And the ACT null control — a policy with no language input at all — is what licenses reading GR00T's unchanged score as non-use rather than as a broken experiment.

**Two controls make these readable, and one limit is worth stating.** ACT has no language input, so its 17/20 vs 18/20 confirms the harness perturbs the instruction and nothing else — without it, GR00T's null is indistinguishable from a hook that silently did nothing. But SmolVLA's collapses are *weak* evidence: it drops to 0/20 on a blanked camera **and** on a blank instruction, so it fails on essentially any out-of-distribution input, and those cells cannot separate "needs this input" from "cannot handle a degenerate one." No claim is made that SmolVLA is language-grounded. GR00T's results survive that confound because a null has no such failure mode, and because the camera result is **asymmetric** — same grey frame, either camera, opposite outcome.

## Result 3 — the most damaging perturbation is the worst one for comparing policies

![Damage vs discrimination](docs/figures/damage_vs_discrimination.png)

| axis | damage | discrimination | |
|---|---|---|---|
| **`camera`** | **−60 (rank 1/6)** | **0.16 (rank 6/6)** | p = 0.679 |
| `brightness` | −34 (rank 5/6) | **1.25 (rank 1/6)** | p < 0.00001 |

`camera` — the perturbation the field studies most — destroys every policy and therefore carries almost no comparative information. Across six axes, damage and discrimination are uncorrelated (r = +0.23, p = 0.66).

It is also the *cheaper* test. Rollouts per policy for 80% power at α = 0.05: **356** using the nominal benchmark score, **10** using success under a brightness shift.

**Stress-testing a policy and comparing two policies are different goals requiring different perturbation sets.** A paper asking whether pretraining helped should report success under photometric perturbation, not nominal success: sharper instrument, ~35× less compute. See [F12](docs/FINDINGS.md), including the caveat that this may partly reduce to "avoid axes that saturate both policies."

---

## What is and isn't new here

Stated plainly, because a reader should not have to reverse-engineer it.

| | status |
|---|---|
| Camera perturbation is the most damaging axis | **replication** — [VLATest](https://arxiv.org/abs/2409.12894), [LIBERO-Plus](https://arxiv.org/abs/2510.13626) |
| Success rate hides distinctions richer evaluation exposes | **prior art** — [RoboEval](https://arxiv.org/html/2507.00435) |
| A cheap action-space proxy predicts rollout outcomes | **prior art** — [FIPER](https://arxiv.org/abs/2510.09459), [CI-MSE](https://arxiv.org/abs/2606.29898) |
| Perturbations interact non-additively | **prior art** — LIBERO-Plus, Table 7 |
| VLAs largely ignore the language instruction | **replication** — LIBERO-Plus §4.1 runs the same blank-instruction test; [LIBERO-PRO](https://arxiv.org/abs/2510.03827) corrupts instructions and finds trajectories unchanged |
| A policy can solve the task with the third-person camera masked | **replication** — LIBERO-Plus §3 runs the same `3rd-black` ablation (43–67% retained) |
| Perturbation cannot distinguish invariance from non-use | **prior art** — established in interpretability ([perturbation artifacts / OOD confound](https://arxiv.org/abs/2303.01538)); LIBERO-Plus applies the invariance-vs-non-use distinction to VLAs |
| **Damage and discrimination peak on different axes** | not found in the VLA literature — [F12](docs/FINDINGS.md); the analogous idea (choosing perturbations for discriminative power) exists in ML benchmarking generally |
| **Independent replication on four unstudied policies** | GR00T N1.7, SmolVLA, ACT and a diffusion policy; LIBERO-Plus/PRO cover OpenVLA, π0/π0.5, Nora, WorldVLA, UniVLA, RIPT-VLA |
| **Five silent-corruption bugs in the LIBERO/LeRobot stack** | found here; one fixed upstream ↓ |

**Almost nothing here is a new finding.** Nine candidate contributions were checked against the literature; eight were already covered. The two results this README leads with — that a policy ignores the language instruction, and that it survives having its third-person camera masked — were both **already published in LIBERO-Plus, a paper this README was already citing for something else.** I found them independently and wrote them up as discoveries before checking. That is the second time in this project the literature check came late, and it is recorded in the [findings log](docs/FINDINGS.md) rather than quietly fixed.

What that leaves is genuine but narrower: **an independent replication on four policies nobody had run these tests against** (including GR00T N1.7, released after both papers), arrived at through a different method — deletion rather than token corruption, with a no-language null control — plus the harness, the statistics, and the upstream bug fix.

**What this repo is: a validated measurement harness, an independent replication, a set of honest negative results, and a real upstream bug fix.** Not a new method, and not a new finding.

## Upstream contribution

[**huggingface/lerobot#4315**](https://github.com/huggingface/lerobot/pull/4315) — `LiberoEnv.reset(seed=...)` was not reproducible. The seed reached the simulator, but *which initial state loaded* came from a counter that ignored it, so `reset(seed=42)` returned a different scene depending on how many resets happened earlier. Any resumed or reordered LIBERO evaluation silently sampled different scenes.

Two `reset(seed=42)` calls with one unrelated reset between them differ by **3.77** mean pixel value; **0.00** with the fix. Ships with three regression tests, one of which fails on `main`.

Two further bugs found here (GR00T's flash-attention "fallback" that did not fall back; its processor factory discarding caller overrides) were independently fixed upstream between LeRobot 0.4.4 and `main`.

## Silent corruption is the recurring theme

Five bugs found while building this, each of which produces **wrong numbers instead of an error**:

1. **`set_init_state()` does not make LIBERO reproducible** — robosuite's placement sampler draws from global RNG, leaving ~1.8 mean pixel variation between "identical" rollouts.
2. **Scene perturbations applied before `reset()` are silent no-ops** — `reset()` recompiles the model from XML. The measured effect looks *small* rather than *absent*, which is the dangerous direction.
3. **Installing the wrong LIBERO package changes what the policy sees** — the GitHub LIBERO renders an olive table and green robot; training data has dark wood and a white Franka. The policy is evaluated far out of distribution and nothing reports it.
4. **`n_action_steps` is an unreported inference default worth 27 points** of LIBERO success (70% at n=20 → 43% at n=50). Two labs quoting results at different settings are not comparable and have no way to notice.
5. **The `reset(seed=...)` bug above.**

Getting official GR00T N1.7 running added seven more blockers, **four of which produce a running policy and a plausible wrong number rather than an error** — see [docs/GROOT_SETUP.md](docs/GROOT_SETUP.md). Every recovery in the harness is paired with an assertion that raises, because guessing wrong is indistinguishable from success.

Closing that gap is what this project is for.

---

## Current state

**Working:** perturbation engine (6 axes + extended-range + camera and language ablation), resumable sweeps, Wilson intervals + Holm-corrected Fisher tests, the 4-policy battery, LIBERO adapter, Tier 1 instrumentation, figures, 108 tests.

**Measured:** GR00T N1.7 (3B), SmolVLA (450M), diffusion (267M) and ACT (52M) on `libero_spatial` task 0 under one pipeline; a 12-task single-policy magnitude study; a 3-task replanning study; camera ablation on two policies.

**Known limits, stated up front:**

- **One task** for everything cross-model. `libero_spatial` task 0. Nothing here is a claim about a suite, let alone a benchmark.
- **n = 20 per cell.** At this n a 15-point difference is invisible — see M7, where a *real* cross-version difference gives p = 0.48. Absent effects are weak evidence; present ones are large.
- **GR00T saturates.** It scores 20/20 on five of six axes, so no threshold can be estimated for it and the extended-range ladder only partly fixes this.
- **Blanking a camera is itself out of distribution** — see the asymmetry argument in Result 2.
- **LeRobot 0.4.4 and 0.6.2 do not agree numerically.** Absolute scores are not poolable; the per-axis damage ordering replicates at r = +0.97 ([M7](docs/FINDINGS.md)).
- Simulation only, tabletop manipulation. Nothing here transfers to humanoids or whole-body control.

## Open questions

The results above mostly raise better questions than they answer. Roughly in order of what I would do next:

**1. Does GR00T ignore a *contradictory* instruction?** Blanking shows the instruction is unnecessary (Result 2); swapping in another task's instruction would show it is actively overridden. LIBERO-PRO does something close with nonsense tokens, but a *valid instruction for a different task* is the sharper test and neither paper appears to run it. The remaining cell of the modality matrix — proprioceptive state — is also untested.

**2. Does the tie survive at scale?** GR00T-vs-diffusion is one task at n=20. Running the full 40-task LIBERO suite would establish whether exact ties are common or whether task 0 is a coincidence. This is the single highest-value follow-up and it is purely a compute question.

**3. Is there a benchmark that ranks policies the way perturbation does?** If the nominal score is a poor proxy for robustness, the actionable question is what to report instead. A candidate: a small fixed perturbation battery chosen for *discrimination* rather than damage (Result 3), validated by checking whether it predicts held-out performance under perturbations not in the battery.

**4. Why is GR00T's camera curve non-monotonic?** 15 → 13 → 16 → 19 as the shift grows is not a degradation curve. Given Result 2 it is probably noise around a channel the policy ignores, but "probably noise" is a hypothesis with a cheap test: re-run at higher n and see if the shape survives.

**5. Does wrist-camera reliance generalise?** GR00T's dependence on the wrist view is a single measurement on a single task. If it holds across tasks it is a real architectural property worth reporting; if it is task-specific, it says something about LIBERO-spatial instead.

**6. Can failure be predicted *before* it happens?** The episode-level probe reaches AUC ≈ 0.61 conditioned on axis, against ~0.85 needed to halt a robot ([F9](docs/FINDINGS.md)). The likely fix is temporal resolution — per-step shadow inference at ~10× cost — not a better statistic.

**7. Does any of this survive contact with a real robot?** Everything here is MuJoCo. The perturbation axes were chosen to have physical analogues (move the camera, change the bulb, smear the lens) specifically so this question is askable, but it is untested.

---

## Install

Apple Silicon (macOS 14+). Requires [`uv`](https://docs.astral.sh/uv/).

```bash
bash scripts/setup_macos.sh
```

Installs LeRobot + SmolVLA, `hf-libero`, and the pinned sim stack (`robosuite==1.4.0`, `mujoco>=3.0,<3.9`), bootstraps LIBERO's config non-interactively, then verifies by rendering a frame, building a LIBERO env, and asserting bit-exact determinism. No `site-packages` patches are needed — if you find yourself writing one, you are probably on the GitHub LIBERO rather than `hf-libero`.

GR00T N1.7 needs a second environment on LeRobot ≥ 0.6: [docs/GROOT_SETUP.md](docs/GROOT_SETUP.md).

## Use

```bash
# resumable sweep; re-invoke to continue. --checkpoint swaps the policy.
PYTHONPATH=src python -m faultline.sweep.sweep --out runs/mysweep --seeds 30

# full battery: sweep + probe, any axis subset
PYTHONPATH=src python -m faultline.sweep.battery \
  --out runs/mybattery --grid libero_spatial:0 \
  --axes drop_main,drop_wrist --mags 1.0 --seeds 20 \
  --checkpoint HuggingFaceVLA/smolvla_libero
```

Trials append to `trials.jsonl` keyed by `(axis, magnitude, seed)`, so an interrupted sweep resumes and a partial sweep stays analyzable.

```bash
pytest                 # 108 tests
pytest -m "not slow"   # 89 unit tests, no simulator
pytest -m slow         # 19 integration tests against a real LIBERO scene
```

The integration tests are regressions for the environment invariants above — each corresponds to a bug that produced *plausible wrong numbers* rather than an exception.

## Architecture

```
src/faultline/
  perturb/          lifecycle-hook perturbations (6 optional stages)
    scene.py          camera pose, lighting, texture   (mutate sim.model)
    sensor.py         noise, brightness, blur, camera dropout (mutate observations)
  envs/libero.py    adapter + documented invariants
  sweep/
    runner.py         one instrumented rollout -> Trace (version- and policy-agnostic)
    sweep.py          resumable grid driver
    battery.py        sweep + probe across a task grid
  instrument/       Tier 1 behavioral / Tier 2 mechanistic signals
  analysis/         Wilson intervals, fragility ranking, failure-onset detection
  viz/figures.py    small-multiple figures
```

**Perturbations attach through six optional lifecycle hooks** rather than by subclassing the environment, so the same definitions apply to any simulator whose adapter implements the corresponding stages:

| stage | hook | used by |
|---|---|---|
| scene definition | `modify_scene_file` | distractors, layout |
| env construction | `modify_env_args` | resolution, FOV |
| live physics model | `modify_sim` | camera, lighting, texture |
| episode reset | `modify_init_state` / `modify_instruction` | robot pose, language |
| per step | `modify_observation` | sensor corruption, camera dropout |

Magnitude is normalized to `[0, 1]`, and **magnitude 0.0 is a guaranteed exact no-op** — every sweep gets a control condition sharing the nominal code path rather than a separate branch.

The runner derives camera-key mapping, normalization statistics and dtype from the checkpoint rather than from per-policy branches, which is what lets one harness run a 3B VLA and a 52M ResNet policy across two LeRobot versions without a flag matrix.

**Nothing in the analysis layer may depend on Tier 2 (mechanistic) signals.** That boundary is what lets the project produce a result even where the mechanistic work doesn't pan out.

## Reproducibility

Every trial is fully determined by `(suite, task_id, axis, magnitude, seed)`. Given identical inputs the harness produces bit-exact identical rollouts — verified, not assumed. Perturbations derive randomness from both the seed and the axis name, so two axes at the same seed don't draw correlated samples.

~2,000 rollouts logged in `docs/data/` and `runs/`.
