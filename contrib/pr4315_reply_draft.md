# Draft reply to pkooij on huggingface/lerobot#4315

**Not posted.** Rewrite in your own voice before sending.

## Facts you'd need to defend this

1. pkooij wrote "I left a nit comments", but there are no inline comments on the
   Files tab or in the API, and no submitted review. Almost certainly still
   pending/unsubmitted on their end.
2. PR #4224 (LabibBD, closes #4152) adds `options["initial_state_indices"]`,
   allocated in `eval_policy` and forwarded through reset options. When no
   indices are passed it does `initial_state_index = self.init_state_id` --
   it keeps the old counter. So after #4224, `LiberoEnv.reset(seed=42)` twice
   still returns two different scenes. That is the gap #4315 closes.
3. Both edit the same function, so they will conflict textually.

## Draft

Hey, thanks for taking a look.

I don't see the inline comments anywhere, on the Files tab or via
API. Am I looking in the wrong place or is still be pending on your end?

I hadn't seen PR #4224, but reading through it, I think we're
fixing different halves of the same issue. #4224 makes `eval_policy` allocate the indices
explicitly so early termination and autoreset don't shift them, which is what
issue #4152 is abt. Mine is a bit more specific: it makes `reset(seed=s)` pick the initial
state, so the same seed gives the same scene for anyone driving the env
directly. #4224 keeps the counter when no indices are passed
(`initial_state_index = self.init_state_id`), so
`reset(seed=42)` twice still returns two different scenes after it lands.

That's the case that I had an issue with. I run evals through my own harness rather than
`lerobot_eval`, and a resumed sweep quietly used different initial states than a
fresh one. No error, just different numbers. 

They touch the same lines so they'll prob conflict. If #4224 goes in first I can
rebase on top of it so an explicit index wins over the seed and the unseeded path
doesn't change, just lmk.
