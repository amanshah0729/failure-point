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

[LIBERO-Plus](https://arxiv.org/abs/2510.13626) and [LIBERO-PRO](https://arxiv.org/abs/2510.03827) established this across ten policies in late 2025. This repo replicates it on four they don't cover — GR00T N1.7, SmolVLA, ACT and a diffusion policy — under one pipeline, by a different method, and builds the harness that makes the comparison possible. [What is and isn't new](#what-is-and-isnt-new-here) is stated explicitly.

## Result 1 — the benchmark cannot distinguish policies that are not close

**NVIDIA's GR00T N1.7 (3B) and a 2023 diffusion policy (267M) both score 20/20 on LIBERO-spatial task 0. A hue shift separates them at p ≈ 10⁻¹¹.**

*That success rate hides distinctions is prior art ([RoboEval](https://arxiv.org/html/2507.00435)). The exact tie is a sharp instance of it, not a new claim.*

| axis | GR00T N1.7 (3B) | diffusion (267M) | Fisher p |
|---|---|---|---|
| **nominal — the benchmark score** | 20/20 | 20/20 | **1.0** |
| under `brightness` | 20/20 | 0/20 | **1.5 × 10⁻¹¹** |
| under `texture` | 20/20 | 3/20 | **2.6 × 10⁻⁸** |
| under `noise` | 20/20 | 6/20 | 3.3 × 10⁻⁶ |
| under `lighting` | 19/20 | 6/20 | 3.9 × 10⁻⁵ |
| under `camera` | 13/20 | 2/20 | 7.7 × 10⁻⁴ |
| under `blur` | 20/20 | 19/20 | 1.0 |

Not "hard to separate" but an exact tie, then perfect-score-to-zero under a perturbation neither model trained against. Identical pipeline, seeds, initial states and LeRobot version.

These are the numbers after the [M8](docs/FINDINGS.md) reproducibility fix, which is the only version worth quoting: before it, perturbation *directions* were re-randomised per process, so the four models had been compared under perturbations pointing different ways. The re-run moved no cell by more than 3 in any of the four models, and every claim above survived — the tie is still exact, `brightness` still separates at 10⁻¹¹, and `texture` weakened from 0/20 to 3/20 while staying at 10⁻⁸.

That a 3B pretrained model degrades less than a 267M one is unsurprising. The point is that the metric the field reports cannot express it at all. Both models are fine-tuned specialists on this suite, so this is not a generalist-versus-specialist story.

![Four-model comparison](docs/figures/four_model_matrix.png)

A parameter-count story would predict one consistent ordering. Four policies measured identically do not give one:

- ACT (52M, no language) **beats** SmolVLA (450M, internet-pretrained) on `lighting`, 17/20 vs 14/20
- diffusion beats SmolVLA on `blur` (16/20 vs 6/20) while losing to it on four other axes
- pairwise damage-profile correlations are ≈ 0 — these policies break in *different places*, not to different degrees

Perturbation robustness is a distinct axis of policy quality that the benchmark score does not proxy for. See [F13](docs/FINDINGS.md).

## Result 2 — these policies ignore inputs they are assumed to use

*Replication. [LIBERO-Plus](https://arxiv.org/abs/2510.13626) §3–4 reports both results below on a different model set — a blank-instruction test, and a `3rd-black` ablation retaining 43–67% success; [LIBERO-PRO](https://arxiv.org/abs/2510.03827) finds trajectories unchanged under corrupted instructions. The four policies here are in neither paper, and GR00T N1.7 postdates both.*

This one started as a wrong answer. GR00T did not degrade under camera perturbation at *any* magnitude reachable: 15/20 → 13/20 → 16/20 → 19/20 out to **60° and 30cm**, while every other policy fell to near zero by 45°. I wrote that up as viewpoint robustness. The ablation showed it was nothing of the kind.

![Ablation](docs/figures/ablation.png)

| | control | 3rd-person camera | wrist camera | language instruction |
|---|---|---|---|---|
| **GR00T N1.7** | 20/20 | **18/20** (p = 0.24, n.s.) | 2/20 (p = 1.7 × 10⁻⁹) | **20/20** (p = 1.0) |
| **SmolVLA** | 13/20 | 0/20 (p = 6.4 × 10⁻⁶) | 1/20 (p = 6.8 × 10⁻⁵) | 0/20 (p = 6.4 × 10⁻⁶) |
| **ACT** — no language input | 18/20 | — | — | 17/20 (p = 0.50) |

Each cell removes that input entirely. GR00T solves the task with the third-person camera deleted, and scores a perfect 20/20 with the language instruction deleted. Not degraded, unchanged.

Perturbing an input can only lower bound its importance. A flat response means either genuine invariance or non-use, and no perturbation separates those; only removing the input does. Interpretability has known this for years, where perturbation-based importance confounds information removal with out-of-distribution artifacts ([Brocki & Chung 2023](https://arxiv.org/abs/2303.01538)). It matters here because VLA robustness benchmarks report camera-shift curves without ablating, and "GR00T is robust to a 60° viewpoint shift" is exactly what that method concludes on this data. It is wrong. A flat row is a prompt to ablate, not a finding ([F14](docs/FINDINGS.md), [F15](docs/FINDINGS.md)).

The claim is about the benchmark rather than about GR00T. On a single-task evaluation the instruction is redundant by construction, so the score cannot tell a policy that reads it from one that ignores it, and a model sold as language-conditioned scores identically with no language at all.

What the replication adds is the model set and the method. LIBERO-Plus tested OpenVLA variants, π0/π0-fast, Nora, WorldVLA, UniVLA and RIPT-VLA; LIBERO-PRO tested OpenVLA, π0 and π0.5. None of the four policies here appear in either, and GR00T N1.7 was released after both. LIBERO-PRO also corrupts instructions with nonsense tokens, which confounds ignoring language with tolerating garbage text; deleting the instruction avoids that.

ACT is the control that makes the rest readable. It has no language input, so its 17/20 against a control of 18/20 shows the harness perturbs the instruction and nothing else. Without that row, GR00T's unchanged score could as easily be a hook that silently did nothing, which is the failure this repo keeps running into.

SmolVLA's collapses are weaker evidence than they look. It drops to 0/20 on a blanked camera and on a blank instruction, so it fails on almost any degenerate input, and neither cell separates needing an input from being unable to handle a blank one. Nothing here says SmolVLA is language-grounded. GR00T's results survive the same objection because a null result has no such failure mode, and because the camera result is asymmetric: same grey frame, either camera, opposite outcome.

## Result 3 — the most damaging perturbation is the worst one for comparing policies

![Damage vs discrimination](docs/figures/damage_vs_discrimination.png)

| axis | damage | discrimination | |
|---|---|---|---|
| **`camera`** | **−60 (rank 1/6)** | **0.16 (rank 6/6)** | p = 0.679 |
| `brightness` | −34 (rank 5/6) | **1.25 (rank 1/6)** | p < 0.00001 |

`camera` is the perturbation the field studies most. It destroys every policy, which is exactly why it carries almost no comparative information. Across six axes, damage and discrimination are uncorrelated (r = +0.23, p = 0.66).

The discriminating axis is also the cheaper one. Rollouts per policy for 80% power at α = 0.05: 356 using the nominal benchmark score, 10 using success under a brightness shift.

Stress-testing a policy and comparing two policies are different goals, and they need different perturbation sets. A paper asking whether pretraining helped should report success under photometric perturbation rather than nominal success: sharper instrument, roughly 35× less compute. See [F12](docs/FINDINGS.md), including the caveat that this may partly reduce to avoiding axes that saturate both policies.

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
| Perturbation benchmarks for VLA robustness | **prior art** — LIBERO-Plus, LIBERO-PRO, [LIBERO-X](https://arxiv.org/abs/2602.06556) |
| Binary success rate is the wrong evaluation primitive | **prior art, concurrent** — [Beyond Binary Success](https://arxiv.org/abs/2603.13616) (graded metrics + sequential tests), [PhAIL](https://arxiv.org/abs/2605.29710) (time-to-success CDFs on hardware) |
| **Damage and discrimination peak on different axes** | not found in the VLA literature — [F12](docs/FINDINGS.md). The concurrent work above makes the *estimator* cheaper; this changes the *condition*, at the same estimator |
| **Independent replication on four unstudied policies** | GR00T N1.7, SmolVLA, ACT and a diffusion policy; LIBERO-Plus/PRO cover OpenVLA, π0/π0.5, Nora, WorldVLA, UniVLA, RIPT-VLA |
| **Five silent-corruption bugs in the LIBERO/LeRobot stack** | found here; one fix submitted upstream ↓ |

Nine candidate contributions were checked against the literature and eight were already covered. The results this README leads with are replications, obtained independently and matched to LIBERO-Plus afterwards. The findings log records when each check happened.

This repo is a validated measurement harness, an independent replication on four previously untested policies, a set of honest negative results, and a real upstream bug fix. It is not a new method.

## Upstream contribution

[**huggingface/lerobot#4315**](https://github.com/huggingface/lerobot/pull/4315) — `LiberoEnv.reset(seed=...)` was not reproducible. The seed reached the simulator, but *which initial state loaded* came from a counter that ignored it, so `reset(seed=42)` returned a different scene depending on how many resets happened earlier. Any resumed or reordered LIBERO evaluation silently sampled different scenes.

Two `reset(seed=42)` calls with one unrelated reset between them differ by **3.77** mean pixel value; **0.00** with the fix. Ships with three regression tests, one of which fails on `main`.

Two further bugs found here (GR00T's flash-attention "fallback" that did not fall back; its processor factory discarding caller overrides) were independently fixed upstream between LeRobot 0.4.4 and `main`.

## Silent corruption is the recurring theme

Six bugs found while building this, each of which produces wrong numbers instead of an error:

1. `set_init_state()` does not make LIBERO reproducible. robosuite's placement sampler draws from global RNG, leaving ~1.8 mean pixel variation between "identical" rollouts.
2. Scene perturbations applied before `reset()` are silent no-ops, because `reset()` recompiles the model from XML. The measured effect looks small rather than absent, which is the dangerous direction.
3. Installing the wrong LIBERO package changes what the policy sees. The GitHub LIBERO renders an olive table and green robot; training data has dark wood and a white Franka. The policy is evaluated far out of distribution and nothing reports it.
4. `n_action_steps` is an unreported inference default worth 27 points of LIBERO success (70% at n=20, 43% at n=50). Two labs quoting results at different settings are not comparable and have no way to notice.
5. The `reset(seed=...)` bug above.
6. Seeding perturbation randomness from `hash((axis, seed))`. Python salts string hashing per interpreter, so the stream was constant within a run and different in the next — camera and lighting directions, texture hue, and the *sign* of the brightness shift all changed between invocations. Every in-process determinism test passed the whole time, because they compare two objects inside one interpreter, which was never the property in doubt ([M8](docs/FINDINGS.md)).

Getting official GR00T N1.7 running added seven more blockers, four of which produce a running policy and a plausible wrong number rather than an error ([docs/GROOT_SETUP.md](docs/GROOT_SETUP.md)). Every recovery in the harness is paired with an assertion that raises, because guessing wrong is indistinguishable from success.

Closing that gap is what this project is for.

---

## Current state

**Working:** perturbation engine (6 axes + extended-range + camera and language ablation), resumable sweeps, Wilson intervals + Holm-corrected Fisher tests, the 4-policy battery, LIBERO adapter, Tier 1 instrumentation, figures, 108 tests.

**Measured:** GR00T N1.7 (3B), SmolVLA (450M), diffusion (267M) and ACT (52M) on `libero_spatial` task 0 under one pipeline; a 12-task single-policy magnitude study; a 3-task replanning study; camera and language ablation across three policies.

**Known limits:**

- Everything cross-model is one task, `libero_spatial` task 0. Nothing here is a claim about a suite, let alone a benchmark.
- n = 20 per cell. At this n a 15-point difference is invisible: see M7, where a real cross-version difference gives p = 0.48. Absent effects are weak evidence, present ones are large.
- GR00T saturates, scoring 20/20 on five of six axes, so no threshold can be estimated for it. The extended-range ladder only partly fixes this.
- Blanking an input is itself out of distribution, which is why the asymmetry argument in Result 2 is doing the work rather than the raw numbers.
- LeRobot 0.4.4 and 0.6.2 do not agree numerically. Absolute scores are not poolable, though the per-axis damage ordering replicates at r = +0.97 ([M7](docs/FINDINGS.md)).
- Simulation only, tabletop manipulation. Nothing here transfers to humanoids or whole-body control.

## Open questions

Roughly in order of what I would do next:

**1. Does GR00T ignore a contradictory instruction?** Blanking shows the instruction is unnecessary (Result 2). Swapping in another task's instruction would show it is actively overridden. LIBERO-PRO does something close with nonsense tokens, but a valid instruction for the wrong task is the sharper test and neither paper appears to run it. Proprioceptive state, the remaining cell of the modality matrix, is also untested.

**2. Does the tie survive at scale?** GR00T-vs-diffusion is one task at n=20. Running the full 40-task LIBERO suite would establish whether exact ties are common or whether task 0 is a coincidence. This is the single highest-value follow-up and it is purely a compute question.

**3. Is there a benchmark that ranks policies the way perturbation does?** If the nominal score is a poor proxy for robustness, the actionable question is what to report instead. A candidate: a small fixed perturbation battery chosen for *discrimination* rather than damage (Result 3), validated by checking whether it predicts held-out performance under perturbations not in the battery.

**4. Why is GR00T's camera curve non-monotonic?** 15 → 13 → 16 → 19 as the shift grows is not a degradation curve. Given Result 2 it is probably noise around a channel the policy ignores, but that is a hypothesis with a cheap test: re-run at higher n and see whether the shape survives.

**5. Does wrist-camera reliance generalise?** GR00T's dependence on the wrist view is a single measurement on a single task. If it holds across tasks it is a real architectural property worth reporting; if it is task-specific, it says something about LIBERO-spatial instead.

**6. Can failure be predicted before it happens?** The episode-level probe reaches AUC ≈ 0.61 conditioned on axis, against the ~0.85 needed to halt a robot ([F9](docs/FINDINGS.md)). The likely fix is temporal resolution, via per-step shadow inference at roughly 10× cost, rather than a better statistic.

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

That last property was broken until 2026-08-10: the per-axis stream came from `hash((axis, seed))`, which Python salts per interpreter, so perturbation *directions* were re-randomised on every invocation while magnitudes stayed exact. Since each policy is a separate invocation and GR00T runs in a second environment, the four models in Result 1 were compared under perturbations pointing in different directions. Fixed, with regression tests that spawn a subprocess, and all four policies re-measured on the six randomised axes: no cell moved by more than 3 out of 20, every control reproduced exactly, and every claim in Result 1 held — see [M8](docs/FINDINGS.md).

~2,000 rollouts logged in `docs/data/` and `runs/`.
