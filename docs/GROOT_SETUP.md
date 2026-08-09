# Running official GR00T N1.7 through LeRobot on Apple Silicon

This is a record of what it actually takes to evaluate
`nvidia/gr00t17-lerobot-libero_spatial-640` in LeRobot, on a Mac, outside
NVIDIA's own Isaac-GR00T stack.

Seven things block it. **None of them is the model.** Each one fails in a way
that either looks like a different problem or — worse — does not fail at all
and quietly produces wrong numbers. That second category is the reason this
file exists: two of the seven (3 and 6) will happily run to completion and
report a plausible-looking success rate that is not the checkpoint's.

Everything below is implemented in `src/faultline/sweep/runner.py`; the line
references point at the code that handles each case.

## The environment

GR00T N1.7 needs LeRobot ≥ 0.6, which is a separate virtualenv from the
0.4.4 one `scripts/setup_macos.sh` builds. Results are **not** comparable
across the two versions (see M7 in `FINDINGS.md`) — the ordering replicates,
the absolute scores do not.

```
python   3.13.3        lerobot      0.6.2        torch        2.11.0
mujoco   3.8.1         transformers 5.5.4        diffusers    0.39.0
robosuite 1.4.0        hf-libero    0.1.4        dm-tree      0.1.10
pandas   3.0.5         fsspec       2026.7.0     numpy        2.2.6
```

The venv is uv-created, so **it has no `pip`**. `python -m pip` fails and
`.venv-main/bin/pip` does not exist. Install into it with:

```bash
uv pip install --python .venv-main/bin/python <pkg>
```

## 1. The VLM backbone is gated

`GR00T-N1.7-3B` builds on `nvidia/Cosmos-Reason2-2B`, which is a **gated**
repo. Loading the LIBERO checkpoint — which is not itself gated — fails with a
bare `401` that names Cosmos, not GR00T, so it reads like a typo in the
checkpoint id.

Request access at <https://huggingface.co/nvidia/Cosmos-Reason2-2B>, then:

```bash
hf auth login --token <your read token>
```

Access is granted per-account and is usually immediate.

## 2. `base_model_path` is an absolute path from NVIDIA's training machine

The checkpoint config carries:

```
/cache/huggingface/models--nvidia--GR00T-N1.7-3B/snapshots/2fc962b.../
```

`from_pretrained` hands that straight to transformers, which rejects it:

> `OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'`

The hub cache layout encodes the repo id in the directory name, so it is
recoverable rather than something the caller has to know. `_hub_id_from_cache_path`
(runner.py:42) parses `models--nvidia--GR00T-N1.7-3B` back into
`nvidia/GR00T-N1.7-3B` and rewrites the config before loading
(runner.py:207–217). The rewrite only fires when the path is absolute *and*
does not exist locally, so a genuine local base model still works.

## 3. Camera keys do not match — and the mismatch is silent

GR00T expects `observation.images.image` and `observation.images.wrist_image`.
LIBERO emits `agentview_image` and `robot0_eye_in_hand_image`. Every other
policy here (SmolVLA, ACT, diffusion) expects `image` and `image2`.

LeRobot `main`'s `LiberoEnv` has a `camera_name_mapping` field for exactly
this. Rather than hardcode per-policy, the runner reads the checkpoint's
`input_features` and derives the mapping (runner.py:170–186), then **asserts
that every image feature the policy wants actually exists in the env's
feature map** and raises if not.

That assertion is the point. Without it a missing camera does not crash — the
policy receives a zero or absent stream and still produces actions. You get a
number. It is simply not the checkpoint's number.

## 4. Two missing transitive dependencies

`diffusers` and `dm-tree` (plus `wrapt`) are needed but not pulled in.

Do **not** fix this with `uv pip install "lerobot[groot]"`. Check first:

```bash
uv pip install --python .venv-main/bin/python --dry-run "lerobot[groot]"
```

On this machine that extra wanted to downgrade `pandas` 3.0.5 → 2.3.3 and move
`fsspec`, which would have changed the environment underneath an already-running
sweep and diverged from the pins SmolVLA's numbers were measured on. Install
the two packages directly instead.

## 5. bf16 must be set at construction, not applied afterwards

`from_pretrained` builds the module at the default dtype and then casts.
For a 3B model that means materialising float32 weights first — on a laptop
that goes to swap and looks like a hang rather than a failure.

Set `torch.set_default_dtype` *around the load* and restore it after
(runner.py:219–227). `--dtype bfloat16` on the battery CLI does this.

## 6. Processor step names differ between GR00T versions — and overriding by the wrong name is dangerous

Earlier GR00T checkpoints register `groot_pack_inputs_v3`. N1.7 registers
`groot_n1_7_pack_inputs_v1` and `groot_n1_7_unpack_unnormalize_v1`. Overriding
by the old literal name raises:

> `KeyError: Override keys ['groot_pack_inputs_v3'] do not match any step`

The obvious fix — rename the constant — is **wrong, and wrong in a way that
does not error**. N1.7 ships a `state_file` for both steps, meaning it carries
NVIDIA's own normalization statistics. Overriding those steps unconditionally
replaces them with locally-computed LIBERO stats. The policy still runs; it
under-actuates, and the failure looks like a bad checkpoint.

`_pipeline_steps` (runner.py:273) reads each processor config and records
whether the step carries saved state; `_find_step` (runner.py:286) matches by
*role* (`pack_inputs`, `unpack_unnormalize`) and raises on ambiguity. Stats
are injected **only where the checkpoint has none** (runner.py:315–323).

## 7. Load with `strict=True`

Silently-dropped weights are the failure mode this whole file is about. The
battery exposes `--strict-load` and the GR00T runs use it, so a key mismatch is
an exception rather than a slightly-worse success rate.

## The invocation that works

```bash
PYTHONPATH=src .venv-main/bin/python -m faultline.sweep.battery \
  --out runs/main_groot --grid libero_spatial:0 \
  --checkpoint nvidia/gr00t17-lerobot-libero_spatial-640 \
  --n-action-steps 16 --dtype bfloat16 --strict-load
```

`--n-action-steps 16` matches GR00T's action chunk; the other policies here use
20. This is a property of the checkpoint, not a tuned parameter.

## Why the checks are assertions rather than defaults

Five of the seven failures above are recoverable by guessing, and four of them
produce a running policy either way. A benchmark that guesses wrong reports a
number with no indication anything happened. Each recovery in `runner.py` is
therefore paired with a check that raises: derive the camera mapping, then
assert the features exist; rewrite the base model path, but only when it
cannot resolve locally; inject normalization stats, but only where the
checkpoint has none.
