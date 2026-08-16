"""
Conditioning rebalance for Krea 2 (and any multi-layer-tap text-conditioned model).

Krea 2 conditions on a stack of 12 Qwen3-VL hidden-state layers, packed into a single
(B, seq, 12*D) tensor. The shallow taps encode broad syntax and composition; the deeper
taps carry the fine, specific detail (identity, texture, precise attributes) that can be
under-represented after alignment training. This node reshapes that tensor to expose the
layer axis, applies a per-layer gain (so you can emphasise the taps you care about),
optionally holds the overall magnitude constant, then applies a global multiplier — all
while leaving masks / pooled outputs untouched.

Enhanced fork of nova452/ComfyUI-ConditioningKrea2Rebalance (Apache-2.0). The original
introduced per-layer weighting but then applies a single global multiplier to every tap at
once, amplifying the whole conditioning tensor — which is what degrades likeness, prompt
adherence and colour when pushed past ~1x. This fork defaults to RMS-renormalised per-layer
rebalancing: shift the tap ratios, hold the magnitude, recover the detail without trashing
the model. It also adds named presets, hardened parsing and full type hints. The original
node's behaviour is still available with renormalize=False, multiplier=4.0.

The arithmetic itself lives in `krea2_conditioning_math.py`, shared with the Forge Neo
extension in `scripts/` — see FORGE-NEO.md. This module is the ComfyUI front end: it walks
the CONDITIONING structure and reshapes the flat (B, seq, N*D) tensor into the
layer-axis-exposed form the shared code works in.

Copyright 2026 Hu White. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

try:
    from .krea2_conditioning_math import (
        PRESET_NAMES,
        PRESET_WEIGHTS,
        parse_weights,
        rebalance_layer_axis,
        resolve_weights,
        rms_per_batch,
    )
except ImportError:  # imported outside a package context (e.g. by pytest collection)
    from krea2_conditioning_math import (  # type: ignore[no-redef]
        PRESET_NAMES,
        PRESET_WEIGHTS,
        parse_weights,
        rebalance_layer_axis,
        resolve_weights,
        rms_per_batch,
    )

#   re-exported so `from nodes import ...` keeps working for anything that used to import
#   these from here; the definitions moved, the names did not
_rms = rms_per_batch

__all__ = [
    "ConditioningKrea2Rebalance",
    "PRESET_WEIGHTS",
    "PRESET_NAMES",
    "parse_weights",
    "scale_conditioning",
]


def _scale_cond_tensor(
    t: torch.Tensor,
    multiplier: float,
    per_layer_weights: Optional[Sequence[float]] = None,
    renormalize: bool = False,
) -> torch.Tensor:
    """Scale a conditioning tensor with optional per-layer weighting and RMS renormalisation.

    The tensor arrives as (B, seq, N*D) — N taps flattened into the feature dim. When
    per_layer_weights is given we reshape to (B, seq, N, D), hand it to the shared
    `rebalance_layer_axis`, and flatten back. If the feature dim isn't divisible by N (not a
    stacked-tap tensor), it falls back to a uniform scale so the node never breaks a graph.
    """
    if per_layer_weights is None or len(per_layer_weights) <= 1:
        return t * multiplier

    flat = t.shape[-1]
    n_layers = len(per_layer_weights)
    if flat % n_layers != 0:
        return t * multiplier

    staged = t.reshape(*t.shape[:-1], n_layers, flat // n_layers)
    out = rebalance_layer_axis(staged, per_layer_weights, multiplier, renormalize)
    return out.reshape(*t.shape[:-1], flat)


def scale_conditioning(
    structure,
    multiplier: float,
    per_layer_weights: Optional[Sequence[float]] = None,
    renormalize: bool = False,
):
    """Recursively scale every conditioning tensor in a ComfyUI CONDITIONING structure.

    Leaves masks, pooled outputs, and any non-tensor payloads intact.
    """
    if isinstance(structure, list):
        out = []
        for item in structure:
            if (
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[0], torch.Tensor)
                and isinstance(item[1], dict)
            ):
                cond_t, extras = item
                out.append(
                    [
                        _scale_cond_tensor(cond_t, multiplier, per_layer_weights, renormalize),
                        dict(extras),
                    ]
                )
            else:
                out.append(
                    scale_conditioning(item, multiplier, per_layer_weights, renormalize)
                )
        return out
    if isinstance(structure, torch.Tensor):
        return _scale_cond_tensor(structure, multiplier, per_layer_weights, renormalize)
    if isinstance(structure, dict):
        return {
            k: scale_conditioning(v, multiplier, per_layer_weights, renormalize)
            for k, v in structure.items()
        }
    return structure


class ConditioningKrea2Rebalance:
    """Per-layer conditioning reweighting for Krea 2 (and multi-layer-tap models)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "preset": (
                    PRESET_NAMES,
                    {
                        "default": "balanced",
                        "tooltip": "Named per-layer weight profile. Use 'custom' to supply your own via per_layer_weights.",
                    },
                ),
                "per_layer_weights": (
                    "STRING",
                    {
                        "default": ", ".join(str(w) for w in PRESET_WEIGHTS["balanced"]),
                        "multiline": False,
                        "tooltip": "Comma-separated gains, one per conditioning tap (12 for Krea 2). Used only when preset = 'custom'.",
                    },
                ),
                "multiplier": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -1000.0,
                        "max": 1000.0,
                        "step": 0.01,
                        "tooltip": "Global gain applied after per-layer weighting. Keep ~1.0 with renormalize on for quality-preserving rebalance; values >1 amplify the whole tensor and can oversaturate.",
                    },
                ),
                "renormalize": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Hold the input RMS after per-layer weighting so tap ratios change but overall magnitude does not. This is the quality-preserving mode and is on by default.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "rebalance"
    CATEGORY = "conditioning/Krea2"
    DESCRIPTION = "Rebalance Krea 2's multi-layer text conditioning per tap, then apply a global gain."

    def rebalance(
        self,
        conditioning,
        preset: str = "balanced",
        per_layer_weights: str = "",
        multiplier: float = 1.0,
        renormalize: bool = True,
    ):
        weights = resolve_weights(preset, per_layer_weights)
        return (scale_conditioning(conditioning, multiplier, weights, renormalize),)
