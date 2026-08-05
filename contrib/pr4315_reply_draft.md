# Draft reply to pkooij on huggingface/lerobot#4315

**Not yet posted — awaiting approval.**

Two things to raise: (1) the nit comments are not visible, (2) #4224 overlaps but
does not supersede.

---

Thanks for the review!

Two things:

**The nit comments don't seem to have come through** — I don't see any inline
comments on the Files tab or via the API, so I think the review may still be
pending/unsubmitted on your end. Happy to address them as soon as they land.

**On #4224** — I had not seen it, thanks for the pointer. Having read it, I
think the two fix genuinely different halves of the same problem and neither
subsumes the other:

- **#4224** lets `eval_policy` allocate explicit `initial_state_indices` and
  forward them through reset options, so a batch's per-slot assignment no longer
  depends on early-termination or autoreset timing. That is the eval-loop half,
  and it is the one #4152 actually asks for.
- **#4315** (this PR) makes `reset(seed=s)` itself pick the initial state, so the
  same seed yields the same scene for *any* caller. #4224 explicitly preserves
  the counter when no indices are passed (`initial_state_index = self.init_state_id`),
  so after it merges `LiberoEnv.reset(seed=42)` called twice still returns two
  different scenes.

That second case is the one that bit me: I evaluate policies through my own
harness rather than through `lerobot_eval`, and a resumed sweep silently sampled
a different set of initial states than a single-pass one — with no error, just
quietly different numbers. Gym's contract is that `reset(seed=s)` is
reproducible, and today LIBERO is the only env in the repo where it isn't.

They do touch the same lines, so they'll conflict textually. If #4224 goes in
first I'm happy to rebase onto it with the precedence made explicit:

```python
if options is not None and "initial_state_indices" in options:
    initial_state_index = int(options["initial_state_indices"][self.episode_index])
elif seed is not None:
    initial_state_index = seed
else:
    initial_state_index = self.init_state_id   # existing round-robin
```

i.e. an explicit index wins over the seed, the seed wins over the counter, and
the unseeded path is unchanged. That keeps #4224's batch determinism exactly as
written while also making the single-env seeded path reproducible. My test file
is independent of the eval loop, so it should carry over unchanged.

Let me know which order you'd prefer and I'll do the rebase.
