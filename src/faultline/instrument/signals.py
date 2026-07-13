"""Internal signals recorded during a rollout.

Standard evaluation records one bit per episode: success or failure. That is
enough to rank policies and useless for understanding them. This module defines
the per-timestep quantities that let us ask *when* a rollout went wrong and
*what the model was doing* at that moment.

Signals are deliberately split into two tiers:

  Tier 1 (behavioral) works on any policy exposing `select_action`. It needs no
  knowledge of architecture, so it is the fallback that keeps the harness
  genuinely model-agnostic.

  Tier 2 (mechanistic) requires reaching inside the network for attention and
  hidden states. It is strictly more informative and strictly more brittle
  across architectures, so nothing in the analysis layer may *depend* on it.

Keeping that boundary sharp is what allows the project to produce a result even
if the mechanistic work does not pan out on a given model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


# --------------------------------------------------------------------------
# Tier 1: behavioral signals
# --------------------------------------------------------------------------


def chunk_disagreement(chunks: np.ndarray) -> dict[str, float]:
    """Spread across K independently sampled action chunks for one observation.

    Modern VLAs (SmolVLA, pi0, diffusion policies) are stochastic samplers: the
    action chunk depends on a sampled noise vector. Drawing K chunks from the
    *same* observation and measuring their spread yields an uncertainty
    estimate that requires no architectural access and no retraining.

    The hypothesis this is built to test: disagreement rises before a failure
    becomes visible in the trajectory. If true, it is both an explanation and a
    cheap runtime failure detector.

    Args:
        chunks: (K, horizon, action_dim) samples for a single observation.

    Returns:
        Scalar summaries. `mean_std` is the headline number; the per-step
        variants let us see whether uncertainty concentrates early or late in
        the predicted horizon, which distinguishes "unsure what to do next"
        from "unsure where this is going".
    """
    if chunks.ndim != 3:
        raise ValueError(f"expected (K, horizon, action_dim), got {chunks.shape}")
    k = chunks.shape[0]
    if k < 2:
        raise ValueError(f"disagreement needs K>=2 samples, got {k}")

    # std across samples, per (timestep, dim), then aggregated
    per_element_std = chunks.std(axis=0)
    return {
        "disagree_mean_std": float(per_element_std.mean()),
        "disagree_max_std": float(per_element_std.max()),
        "disagree_first_step": float(per_element_std[0].mean()),
        "disagree_last_step": float(per_element_std[-1].mean()),
        # Gripper is a near-binary decision; disagreement there is qualitatively
        # different from disagreement in continuous end-effector deltas, so we
        # track it separately rather than letting it average away.
        "disagree_gripper": float(per_element_std[:, -1].mean()),
    }


def temporal_consistency(prev_chunk: np.ndarray, curr_chunk: np.ndarray, stride: int = 1) -> float:
    """Agreement between overlapping regions of consecutive action chunks.

    A policy predicting `horizon` steps at time t and again at t+stride makes
    two overlapping claims about the same future. When those claims diverge,
    the policy has changed its mind — which is a strong, architecture-free
    signal that new observations contradicted its prior plan.

    Returns mean absolute deviation over the overlap. Lower is more consistent.
    """
    overlap = prev_chunk.shape[0] - stride
    if overlap <= 0:
        return float("nan")
    return float(np.abs(prev_chunk[stride:] - curr_chunk[:overlap]).mean())


def action_statistics(action: np.ndarray) -> dict[str, float]:
    """Cheap descriptors of the executed action.

    Useful mainly as a sanity channel: saturation spikes and magnitude
    collapse are the signatures of the 'hesitate, drift, deadlock' failure
    cascade reported in the adversarial-manipulation literature.
    """
    return {
        "action_l2": float(np.linalg.norm(action)),
        "action_max_abs": float(np.abs(action).max()),
        # fraction of dims pinned at the control limit
        "action_saturation": float((np.abs(action) > 0.99).mean()),
    }


# --------------------------------------------------------------------------
# Tier 2: mechanistic signals
# --------------------------------------------------------------------------


@dataclass
class ActivationCapture:
    """Collects hidden states from named modules via forward hooks.

    Stores activations on CPU in float16. A 450M model over a 500-step rollout
    at full precision would be tens of GB; on a 24GB unified-memory machine
    that is the difference between running and thrashing. We also reduce to a
    pooled vector by default, keeping full token-level states only for layers
    explicitly requested, because the downstream SAE work needs a stream of
    vectors rather than a stream of sequences.
    """

    layer_names: list[str]
    pool: bool = True
    _handles: list[Any] = field(default_factory=list, repr=False)
    _buffer: dict[str, list[np.ndarray]] = field(default_factory=dict, repr=False)

    def attach(self, model: torch.nn.Module) -> ActivationCapture:
        named = dict(model.named_modules())
        missing = [n for n in self.layer_names if n not in named]
        if missing:
            raise KeyError(
                f"layers not found: {missing}. "
                f"Call `list_module_names(model)` to see available modules."
            )
        for name in self.layer_names:
            self._buffer[name] = []
            self._handles.append(named[name].register_forward_hook(self._make_hook(name)))
        return self

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            if not isinstance(t, torch.Tensor):
                return
            with torch.no_grad():
                # (batch, tokens, dim) -> pooled (dim,) unless full states wanted
                v = t.detach()
                if self.pool and v.ndim == 3:
                    v = v.mean(dim=1)
                self._buffer[name].append(v.squeeze(0).to("cpu", torch.float16).numpy())

        return hook

    def drain(self) -> dict[str, np.ndarray]:
        """Return captured activations and reset the buffer for the next step."""
        out = {k: np.stack(v) for k, v in self._buffer.items() if v}
        for k in self._buffer:
            self._buffer[k] = []
        return out

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> ActivationCapture:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.detach()


def list_module_names(model: torch.nn.Module, contains: str | None = None) -> list[str]:
    """Discovery helper. Architectures differ; hardcoding layer paths is a trap."""
    names = [n for n, _ in model.named_modules() if n]
    if contains:
        names = [n for n in names if contains in n]
    return names


def visual_attention_mass(
    attentions: torch.Tensor,
    visual_token_slice: slice,
) -> dict[str, float]:
    """How much of the model's attention lands on image tokens vs. language.

    The grounding-failure hypothesis says a perturbed policy stops looking at
    the scene and falls back on language priors. That predicts a measurable
    drop in visual attention mass at failure onset, which this quantifies.

    Args:
        attentions: (heads, query_tokens, key_tokens) for one layer, one step.
        visual_token_slice: which key positions are image tokens.
    """
    if attentions.ndim != 3:
        raise ValueError(f"expected (heads, q, k), got {tuple(attentions.shape)}")
    with torch.no_grad():
        a = attentions.float()
        total = a.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        frac = (a[..., visual_token_slice].sum(dim=-1, keepdim=True) / total).squeeze(-1)
        # entropy over key positions, averaged over heads: diffuse attention is
        # a different failure signature than confidently-wrong attention.
        p = (a / total).clamp_min(1e-9)
        ent = -(p * p.log()).sum(dim=-1)
        return {
            "attn_visual_frac": float(frac.mean()),
            "attn_visual_frac_max_head": float(frac.mean(dim=-1).max()),
            "attn_entropy": float(ent.mean()),
        }
