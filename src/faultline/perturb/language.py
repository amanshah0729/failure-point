"""Instruction-level perturbations.

These act on the natural-language task string, which reaches the policy through
a different path from images: it is attached to the observation batch after the
environment step and tokenized by the policy's own preprocessor. A policy with
no language input ignores it entirely, which is itself the measurement -- see
`LanguageDropout`.
"""

from __future__ import annotations

from faultline.perturb.base import Axis, BasePerturbation, PerturbationSpec


class LanguageDropout(BasePerturbation):
    """Replace the instruction with an empty string.

    The ablation counterpart to camera dropout, and it asks the same question:
    a policy advertised as language-conditioned might be *using* the
    instruction, or might have learned the single task its checkpoint was
    fine-tuned on and be ignoring the text entirely. Perturbing the wording
    cannot separate those -- a policy that ignores language is trivially robust
    to rewording -- so the honest test is removal.

    LIBERO makes this sharper than it would be on a diverse dataset: each
    checkpoint here is fine-tuned on one suite, and within a suite the
    instruction is the only thing distinguishing the ten tasks. A policy
    evaluated on a single task can therefore reach ceiling without reading it.

    magnitude is treated as a switch rather than a scale: the instruction is
    either present or gone. Fractional truncation would confound "how much
    text" with "which words survived", and there is no principled ordering on
    the latter.
    """

    axis = Axis.LANGUAGE

    def describe(self, spec: PerturbationSpec) -> str:
        return "instruction removed" if not spec.is_control else "instruction intact"

    def modify_instruction(self, instruction: str, spec: PerturbationSpec) -> str:
        if spec.is_control or spec.magnitude == 0.0:
            return instruction
        return ""
