#!/usr/bin/env python3
"""Make GR00T's Eagle2.5-VL backbone runnable without FlashAttention.

GR00T N1.5 ships remote code that hardcodes `flash_attention_2` for its SigLIP
vision tower and *asserts* it for the Qwen2 language model. FlashAttention is a
CUDA-only kernel with no Apple Silicon build, so the model cannot be
constructed at all on this hardware -- it raises ImportError during __init__,
before any weights are touched.

This rewrites those two spots to use PyTorch's scaled_dot_product_attention.
SDPA computes the same function; FlashAttention is an IO-aware CUDA kernel for
it, not a different operation. Numerics differ only at float-rounding level.

Why patching this is acceptable when patching site-packages was not: this is a
*downloaded model artifact* under ~/.cache/huggingface/modules, versioned by
the hub and regenerated on demand, not the internals of an installed library
that other code depends on. Substituting an attention backend for hardware that
lacks the original kernel is the intended use of that knob everywhere else in
transformers; GR00T simply hardcodes past it.

Idempotent: re-running on already-patched files is a no-op. Run after the model
has been downloaded at least once (the remote code is fetched on first load).

Usage:  python scripts/patch_groot_attention.py [--revert]
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

MODULES = os.path.expanduser("~/.cache/huggingface/modules/transformers_modules")

# Four places hardcode the CUDA kernel: the hub's downloaded remote code, and
# the copy LeRobot vendors under policies/groot/eagle2_hg_model. Both a
# modeling file (assignment + assert) and a configuration file (class default)
# in each location.
TARGET_GLOBS = [
    os.path.join(MODULES, "*groot*", "modeling_eagle2_5_vl.py"),
    os.path.join(MODULES, "*groot*", "configuration_eagle2_5_vl.py"),
    # LeRobot copies the vendored Eagle files into its own home cache and loads
    # the config from *there*, so patching the vendor directory alone is not
    # enough -- the stale copy wins. This one also stores the setting in
    # config.json, not just in code.
    os.path.expanduser("~/.cache/huggingface/lerobot/lerobot/eagle2hg-processor-groot-n1p5/*.py"),
    os.path.expanduser("~/.cache/huggingface/lerobot/lerobot/eagle2hg-processor-groot-n1p5/config.json"),
]

MARK = "# faultline: flash_attention_2 -> sdpa (no CUDA kernel on this platform)"

SUBS = [
    # 0. configuration class default. This appears as a keyword parameter in a
    #    signature, so it takes no trailing comment -- one would swallow the
    #    comma that follows and produce a SyntaxError.
    (
        r'_attn_implementation="flash_attention_2"',
        '_attn_implementation="sdpa"',
    ),
    # 1. vision tower: hardcoded assignment
    (
        r'config\.vision_config\._attn_implementation = "flash_attention_2"',
        f'config.vision_config._attn_implementation = "sdpa"  {MARK}',
    ),
    # 2. language model: assertion that would reject sdpa. Replaced with a
    #    normalising assignment so the config is consistent either way.
    (
        r'assert config\.text_config\._attn_implementation == "flash_attention_2", \(\s*'
        r'f"Qwen2 must use flash_attention_2 but got \{config\.text_config\._attn_implementation\}"\s*\)',
        f'config.text_config._attn_implementation = "sdpa"  {MARK}',
    ),
]


def find_targets() -> list[str]:
    """Hub remote code plus LeRobot's vendored copy, wherever it is installed."""
    out: list[str] = []
    for g in TARGET_GLOBS:
        out += glob.glob(g)
    try:
        import lerobot.policies.groot.eagle2_hg_model as m

        # Namespace package: __file__ is None, so resolve via __path__.
        dirs = list(getattr(m, "__path__", []) or [])
        if getattr(m, "__file__", None):
            dirs.append(os.path.dirname(m.__file__))
        for d in dirs:
            for name in ("modeling_eagle2_5_vl.py", "configuration_eagle2_5_vl.py"):
                f = os.path.join(d, name)
                if os.path.exists(f):
                    out.append(f)
    except Exception:
        pass
    return sorted(set(out))


JSON_SUB = (r'"_attn_implementation"\s*:\s*"flash_attention_2"',
            '"_attn_implementation": "sdpa"')


def patch(path: str) -> str:
    src = open(path, encoding="utf-8").read()
    if path.endswith(".json"):
        if '"flash_attention_2"' not in src:
            return "already patched"
        backup = path + ".orig"
        if not os.path.exists(backup):
            open(backup, "w", encoding="utf-8").write(src)
        out, n = re.subn(JSON_SUB[0], JSON_SUB[1], src)
        open(path, "w", encoding="utf-8").write(out)
        return f"patched json ({n} substitutions)"

    # Not every file gets the marker comment (see SUBS entry 0), so treat the
    # absence of the CUDA-only string as the real idempotency signal.
    if MARK in src or '"flash_attention_2"' not in src:
        return "already patched"

    backup = path + ".orig"
    if not os.path.exists(backup):
        open(backup, "w", encoding="utf-8").write(src)

    out, applied = src, 0
    for pattern, repl in SUBS:
        out, n = re.subn(pattern, repl, out, flags=re.S)
        applied += n
    if applied == 0:
        return "no applicable pattern in this file (ok)"

    open(path, "w", encoding="utf-8").write(out)
    return f"patched ({applied} substitutions)"


def revert(path: str) -> str:
    backup = path + ".orig"
    if not os.path.exists(backup):
        return "no backup to revert"
    open(path, "w", encoding="utf-8").write(open(backup, encoding="utf-8").read())
    return "reverted"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    targets = find_targets()
    if not targets:
        print(f"No GR00T remote code found under {MODULES}.")
        print("Load the model once so the hub fetches its code, then re-run.")
        return 1

    for path in targets:
        action = revert(path) if args.revert else patch(path)
        print(f"{action}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
