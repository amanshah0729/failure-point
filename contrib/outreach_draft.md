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

I'd originally written the camera result up as viewpoint robustness — the
ablation showed the policy barely uses that camera at all. The repo keeps the
correction rather than the tidy version, along with a falsified hypothesis and
a probe that doesn't work well enough to use.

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

**Cite LIBERO-Plus, don't hide it.** Anyone in this area has read it, so
claiming its results is the fastest way to lose them — and unnecessary, since
replication on models it doesn't cover stands on its own. State it once, in
passing, with confidence.

**Keep the self-correction line.** A student who overturns their own headline
result is signalling something rarer than a finding. It is one sentence about
the science — not an apology, and not a confession about literature searching,
which belongs in the findings log and not in a first email.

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
