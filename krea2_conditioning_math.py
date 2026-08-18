"""The rebalance arithmetic, shared verbatim by the ComfyUI node and the Forge Neo extension.

The two front ends see the same tensor at the same point in the pipeline, but in
different shapes.  ComfyUI hands its `CONDITIONING` node a **flat** `(B, seq, N*D)` — the
tap stack packed into the feature dim.  Forge Neo hands `TextFusionTransformer.forward` a
**4-D** `(B, seq, N, D)` with the layer axis already exposed (`backend/nn/krea.py`, which
unpacks `b, l, n, d = x.shape`).  So the flattening is a ComfyUI detail, not part of the
technique, and everything below is written against the layer-axis-exposed form: the tap
axis is dim -2 and the batch is dim 0.

`nodes.py` reshapes into that form and back out; the Forge script calls straight in.
Keeping one implementation is the point — the two front ends are meant to be the same
experiment, and `tests/test_forge_script.py` asserts they agree numerically.

Copyright 2026 Hu White.  Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

# ---------------------------------------------------------------------------
# Preset per-layer weight profiles (12 taps, matching Krea 2's Qwen3-VL stack).
# Tap order matches the model's layer aggregation (shallow -> deep).
# ---------------------------------------------------------------------------
PRESET_WEIGHTS: Dict[str, List[float]] = {
    # The classic nova452 profile: gentle on shallow taps, strong boost on deep taps.
    "balanced": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 5.0, 1.1, 4.0, 1.0],
    # Maximum fine-detail adherence — pushes the deepest taps harder.
    "detail": [0.8, 0.8, 0.9, 0.9, 1.0, 1.0, 1.2, 3.0, 6.0, 1.5, 5.0, 1.2],
    # A light touch for when the base model only needs a small nudge.
    "subtle": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 1.0, 1.5, 1.0],
    # No per-layer change — pair with multiplier > 1 for a clean global conditioning boost.
    "uniform": [1.0] * 12,
}

PRESET_NAMES = ["balanced", "detail", "subtle", "uniform", "custom"]

#   Krea 2's layout: 12 Qwen3-VL hidden-state taps of 2560 features each.
KREA2_TAP_COUNT = 12
KREA2_TAP_DIM = 2560


def parse_weights(text: str) -> List[float]:
    """Parse a comma/semicolon-separated weight string into a list of floats.

    Raises ValueError on unparseable input or fewer than 2 values. Tap-count alignment
    against the actual conditioning tensor is handled gracefully downstream.
    """
    if text is None:
        raise ValueError("per_layer_weights is empty.")
    parts = [p.strip() for p in str(text).replace(";", ",").split(",") if p.strip() != ""]
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"per_layer_weights has a non-numeric entry: {exc}") from exc
    if len(vals) < 2:
        raise ValueError("per_layer_weights needs at least 2 values.")
    return vals


def rms_per_batch(t: torch.Tensor) -> torch.Tensor:
    """Root-mean-square over every dim except the batch (dim 0). Returns shape (B,).

    Per batch element, not global: on Forge Neo dim 0 carries whatever rows the sampler
    batched together, and each of those is a separate conditioning that has to keep its
    own magnitude.
    """
    return t.pow(2).mean(dim=tuple(range(1, t.dim()))).sqrt()


@torch.compiler.disable
def rebalance_layer_axis(
    x: torch.Tensor,
    per_layer_weights: Sequence[float],
    multiplier: float = 1.0,
    renormalize: bool = True,
) -> torch.Tensor:
    """Per-tap gain, optional RMS renormalisation, then a global multiplier.

    `x` is `(B, ..., N, D)`: the tap axis is dim -2 and must match `per_layer_weights`.
    Always returns a **new** tensor, of `x`'s shape and dtype — never a view of `x` and
    never `x` itself.  That matters on Forge Neo, where `TextFusionBlock.forward` adds
    into whatever buffer it is handed (`x.add_(...)`) and `TextFusionTransformer` passes
    it a `reshape` view: a hook that returned `x` or a view of it would be handing the
    fusion stack the framework's own conditioning tensor to consume.  Building a fresh
    one leaves the caller's tensor alone, which is strictly safer than the unhooked path.

    With `renormalize=True` the output RMS matches the input RMS per batch element, so
    the *ratios* between taps move and the overall magnitude does not; `multiplier` is
    then the sole magnitude control.
    """
    n_layers = len(per_layer_weights)
    if x.dim() < 2:
        raise ValueError(f"expected a tensor with a tap axis at dim -2, got shape {tuple(x.shape)}")
    if x.shape[-2] != n_layers:
        raise ValueError(
            f"tap axis is {x.shape[-2]} wide but {n_layers} weights were given "
            f"(tensor shape {tuple(x.shape)})"
        )

    orig_dtype = x.dtype
    #   .float() also makes the copy this function promises; the reductions want fp32
    #   anyway, and the tap gains reach 6x, which is not something to do in fp16 in place
    work = x.float()
    ref_rms = rms_per_batch(work) if renormalize else None

    gains = torch.tensor(list(per_layer_weights), dtype=work.dtype, device=work.device)
    work = work * gains.view(*([1] * (work.dim() - 2)), n_layers, 1)

    if ref_rms is not None:
        new_rms = rms_per_batch(work).clamp_min(1e-8)
        work = work * (ref_rms / new_rms).view(-1, *([1] * (work.dim() - 1)))

    return work.to(orig_dtype) * multiplier


def resolve_weights(preset: str, custom_text: str) -> List[float]:
    """Turn a (preset, custom text) pair into a weight list, the way both front ends do."""
    if preset == "custom":
        return parse_weights(custom_text)
    return list(PRESET_WEIGHTS.get(preset, PRESET_WEIGHTS["balanced"]))


def is_noop(per_layer_weights: Sequence[float], multiplier: float, renormalize: bool) -> bool:
    """Whether these settings would leave the conditioning untouched.

    Renormalisation cannot rescue a uniform profile — it is already magnitude-preserving —
    so uniform gains with a unit multiplier is exactly the identity regardless of the flag.
    """
    return multiplier == 1.0 and all(float(w) == 1.0 for w in per_layer_weights)
