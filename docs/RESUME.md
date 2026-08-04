# Resume notes

State as of the last session. Everything below is committed; nothing is in a
half-written state.

## In flight: diffusion policy as a third model

`ttotmoon/diffusion-libero` (267M, no VLM backbone, no language) is downloaded,
validated, and mid-battery. It is a **working** checkpoint — 8/8 nominal on
libero_spatial task 0, action scale 0.344 (comparable to SmolVLA 0.30, ACT
0.296) — unlike GR00T, which loads but is broken.

**Resume with:**

```bash
PYTHONPATH=src python -m faultline.sweep.battery \
  --out runs/diff_battery --seeds 20 --n-action-steps 8 \
  --checkpoint ttotmoon/diffusion-libero \
  --grid "libero_spatial:0,libero_spatial:1,libero_spatial:2"
```

Resumable at task granularity; re-invoke until `status == complete`. Budget
~1.5h per task (40s/trial, 140 trials/task), so ~4.5h for all three. One task
alone is enough for a usable signal.

`--n-action-steps 8` matters: it is this checkpoint's own setting and it
performs well there. The other two models were run at 20.

## Why this model matters

SmolVLA and ACT differ in size, pretraining **and** language conditioning at
once, so "the VLM backbone buys photometric robustness" (F7/F11) is suggestive
rather than isolated. The diffusion policy is a *second, architecturally
different* model that also lacks a pretrained backbone and language. If it is
also photometrically fragile, the claim strengthens from "SmolVLA differs from
ACT" to "pretrained-backbone policies differ from non-pretrained ones".

## Interim numbers (partial, libero_spatial task 0)

| condition | diffusion | (SmolVLA) | (ACT) |
|---|---|---|---|
| control | **20/20 = 100%** | 80% | 90% |
| camera | 6/20 = 30% | 7% | 3% |
| lighting | 1/7 = 14% *(small n)* | 65% | 38% |

Pointing the predicted way: the diffusion policy is the **best** nominal
performer of the three and collapses under lighting, where SmolVLA barely
moves. Treat as preliminary until the cells reach n=20.

## Analysis once the battery finishes

```python
from faultline.analysis.compare import load_model, pairwise_discrimination, profile_similarity
```

`pairwise_discrimination` gives per-pair, per-axis effect sizes and Fisher
p-values including the nominal comparison; `profile_similarity` correlates the
damage profiles. The question to ask: do ACT and diffusion resemble *each
other* while both differ from SmolVLA? That is the pattern that isolates
pretraining from size and language.

## Other open threads

- **PR** [huggingface/lerobot#4315](https://github.com/huggingface/lerobot/pull/4315) is open and awaiting review. Check back in ~a week; a polite bump is normal after two.
- **GR00T** loads but is not validated (0/6 control, under-actuates ~6x). Its
  two checkpoints occupy ~13GB of disk and can be deleted if you are not
  pursuing it.
- **F12** (damage != discrimination) is the most distinctive finding and would
  benefit from the third model to move past two.
