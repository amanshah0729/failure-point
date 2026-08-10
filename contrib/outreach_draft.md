# Outreach draft

Read this before sending. It is written to the *corrected* framing — the
findings are mostly replications, and the pitch leads with engineering and
honesty rather than discovery. Do not re-add a "I found that LIBERO is broken"
opener; it would not survive thirty seconds with anyone who has read
LIBERO-Plus.

Replace the bracketed parts. Keep it short — a first email that needs scrolling
does not get read.

---

**Subject:** LIBERO robustness harness — replication on GR00T N1.7 / SmolVLA / ACT

Hi [Name],

I'm [Aman], an undergrad working on robot policy evaluation. I built a
perturbation and ablation harness for LIBERO and used it to replicate the
LIBERO-Plus / LIBERO-PRO results on four policies those papers don't cover —
GR00T N1.7, SmolVLA, ACT, and a diffusion policy — under one pipeline:

https://github.com/[user]/faultline

The part I think is worth your time is not the findings. It's that GR00T N1.7
scores 20/20 on LIBERO-spatial task 0 with the language instruction deleted
entirely, and 18/20 with the third-person camera deleted — replicating
LIBERO-Plus's conclusion on a model released after that paper, by deletion
rather than token corruption, with a no-language policy (ACT) as a null
control.

Two things I'd flag honestly:

- I initially wrote the camera result up as viewpoint robustness. It isn't —
  the ablation showed the policy barely uses that camera. The repo records the
  correction rather than the tidy version.
- I then wrote both results up as novel before checking the literature, and
  they aren't. The findings log records that too, including the fact that the
  paper that scooped me was already in my own bibliography.

Also fixed a reproducibility bug in LeRobot's LIBERO env along the way
(huggingface/lerobot#4315) — `reset(seed=...)` wasn't deterministic, so any
resumed evaluation silently sampled different initial states.

[If you're taking students / if this is close to what your group works on], I'd
value any read on whether the discrimination-vs-damage question in F12 is worth
pushing on — it's the one result I couldn't find prior art for.

Thanks for reading,
[Aman]

---

## Notes on why it's written this way

**Leading with the replication, not the finding.** Anyone in this area has read
LIBERO-Plus. Claiming its results as yours is the fastest way to lose them; the
replication on newer models is real and stands on its own.

**The two "honestly" bullets are the strongest part of the email.** A student
who corrects their own headline result and records being scooped is signalling
something rarer than a finding. Do not cut them to save space.

**The bug fix is load-bearing.** It is the one unambiguous, verifiable
contribution — a real fix to a tool the recipient probably uses.

**One ask, and a narrow one.** F12 is the only unclaimed result; asking about
it is a genuine question, not a favour.

## Before sending

- [ ] PR #4315 merged, or nudged — a merged PR is a much stronger line
- [ ] Read the README's first screen yourself; you have to stand behind it
- [ ] Rotate the HF token that was pasted in plaintext during setup
      (https://huggingface.co/settings/tokens)
- [ ] Personalise the last paragraph per recipient — a generic ask reads as a
      mass mail and gets treated as one
