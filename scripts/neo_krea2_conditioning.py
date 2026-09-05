"""Krea 2 Conditioning Control — a Forge Neo (`sd-webui-forge-classic`) extension.

The Forge front end for the ComfyUI node in this same repository (`nodes.py`).  Both do
the same thing to the same tensor at the same point in the pipeline: reweight Krea 2's 12
Qwen3-VL conditioning taps, optionally hold the RMS, apply a global multiplier — all
before `txtfusion` mixes the taps together.  The arithmetic is shared verbatim, in
`krea2_conditioning_math.py`; only the plumbing differs.

Where the port sits
-------------------
ComfyUI edits the `CONDITIONING` object between the text encoder and the sampler.  Forge
has no equivalent seam, so the equivalent position is the input to Krea 2's text-fusion
stack.  `SingleStreamDiT.forward` (`backend/nn/krea.py`) does:

    context = self.txtfusion(context, mask=None, transformer_options=transformer_options)
    context = self.txtmlp(context)

so patching `txtfusion.forward` to scale its argument and delegate puts the rebalance
upstream of all three fusion stages — layerwise blocks, projector, refiner blocks — which
is exactly where the node sits.  The patch is installed for the duration of one
diffusion-model call via Forge's `model_function_wrapper` and removed in a `finally`.
Nothing is written to the checkpoint and nothing survives the call.

Three things differ from the ComfyUI node and are load-bearing:

1. **No reshape.**  ComfyUI packs the taps into the feature dim, `(B, seq, 12*2560)`.
   Forge Neo hands `txtfusion` a 4-D `(B, seq, 12, 2560)` — the layer axis is already
   exposed (`TextFusionTransformer.forward` unpacks `b, l, n, d = x.shape`).  The node's
   `flat % n_layers` reshape and its fallback become a shape guard.

2. **Out-of-place is mandatory, not stylistic.**  `TextFusionBlock.forward` adds into its
   input (`x.add_(...)`) and `TextFusionTransformer` hands it a `reshape` view, so a
   fusion pass consumes the buffer it is given.  `rebalance_layer_axis` therefore always
   returns a fresh tensor; the framework's own conditioning is left alone, which is
   strictly safer than the unhooked path.  See `knowledge_krea2_enhancer.md` §1.

3. **No cond/uncond gating.**  At CFG 1.0 — the distilled Turbo case this targets —
   Forge sets `uncond_ = None` (`backend/sampling/sampling_function.py`) and never runs an
   unconditional pass at all, so there is no negative conditioning to exclude.  That is an
   assumption, not an invariant: a `*_cfg_pp` sampler sets `disable_cfg1_optimization` and
   brings the uncond pass back even at CFG 1.0.  Rather than carry gating machinery for a
   case that mostly does not arise, the wrapper *notices* and says so once — see
   `_note_uncond_present`.

Interaction with Neo-Krea2-NAG
-----------------------------
NAG calls `dit.txtfusion(...)` a second time, on its own negative context
(`lib_krea2_nag/dit.py`).  A patch on `txtfusion.forward` catches that call too, so with
NAG enabled the negative prompt gets rebalanced as well — and NAG extrapolates *away* from
its negative, so boosting the deep taps there amplifies what NAG subtracts.  It is not
necessarily wrong, but it is not what the ComfyUI node does, so the wrapper detects the
second call and logs it once.  Patch `SingleStreamDiT.forward` instead if you need
positive-only under NAG; that contends with NAG for the same method and is out of scope
here.

Copyright 2026 Hu White.  Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path
from typing import Any, Sequence

import gradio as gr
import torch

_this_module = sys.modules.get(__name__)
if _this_module is None:
    _this_module = types.ModuleType(__name__)
    sys.modules[__name__] = _this_module
sys.modules.setdefault("neo_krea2_conditioning", _this_module)
sys.modules.setdefault("neo_krea2_conditioning.py", _this_module)

from modules import scripts
from modules.processing import logger
from modules.ui_components import InputAccordion

#   Forge puts every extension's root directory on `sys.path` permanently
#   (`modules/scripts.py`, `load_scripts`), which would make this repository's root-level
#   modules — including `nodes.py`, which exists here for ComfyUI — importable
#   process-wide under names another extension may also claim.  Load the shared math by
#   explicit path under a name nobody else will use, and depend on none of that.
_ROOT = Path(__file__).resolve().parent.parent
_MATH_MODULE = "krea2_conditioning_shared_math"


def _load_shared_math():
    cached = sys.modules.get(_MATH_MODULE)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location(_MATH_MODULE, _ROOT / "krea2_conditioning_math.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MATH_MODULE] = module
    spec.loader.exec_module(module)
    return module


core = _load_shared_math()

PRESET_WEIGHTS = core.PRESET_WEIGHTS
PRESET_NAMES = core.PRESET_NAMES
KREA2_TAP_COUNT = core.KREA2_TAP_COUNT
KREA2_TAP_DIM = core.KREA2_TAP_DIM

#   ComfyUI's number box allows +/-1000; a slider does not want that range.  4.0 is kept
#   reachable because it is the legacy nova452 default the README documents reproducing.
MULTIPLIER_MIN, MULTIPLIER_MAX, MULTIPLIER_DEFAULT = 0.25, 4.0, 1.0

#   the console is shared with the progress bar; a handful of lines per pass is enough to
#   see whether the effect is landing, and a full 30-step log is not
MAX_DEBUG_LINES = 8


def _is_krea2_dm(dm: Any) -> bool:
    """Whether this diffusion model is Krea 2's `SingleStreamDiT` with the expected taps.

    Deliberately does *not* look for `_unpack_context`: that is a ComfyUI-only method, and
    testing for it is what silently disabled two previous Krea 2 ports on Forge Neo
    (`knowledge_krea2_enhancer.md` §4).  This names only what the hook touches, matching
    `neo-krea2-negpip`'s `is_krea2_dit` and `forge-neo-krea2-enhancer`.
    """
    txtfusion = getattr(dm, "txtfusion", None)

    try:
        txtlayers = int(getattr(dm, "txtlayers", 0))
        txtdim = int(getattr(dm, "txtdim", 0))
    except Exception:
        return False

    return (
        hasattr(dm, "blocks")
        and hasattr(dm, "txtmlp")
        and hasattr(txtfusion, "layerwise_blocks")
        and hasattr(txtfusion, "projector")
        and hasattr(txtfusion, "refiner_blocks")
        and txtlayers == KREA2_TAP_COUNT
        and txtdim == KREA2_TAP_DIM
    )


def _bounded_float(value, default: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except Exception:
        v = default
    if not math.isfinite(v):
        v = default
    return max(lo, min(hi, v))


def _restore_forward(module, original) -> None:
    """Put `forward` back, instance dict included.

    Assigning a captured bound method back would leave an entry in `vars(module)` that was
    never there, shadowing the class attribute for anyone who patches later and keeping a
    reference cycle alive.  A plain function means somebody else owns `forward` and gets it
    back untouched.  (`neo-krea2-negpip`'s idiom; `knowledge_krea2_enhancer.md` §3.)
    """
    if getattr(original, "__func__", None) is getattr(type(module), "forward", None):
        vars(module).pop("forward", None)
    else:
        module.forward = original


def _rms_scalar(x: torch.Tensor) -> float:
    if torch.compiler.is_compiling():
        return 1.0
    xf = x.detach().float()
    return float(torch.sqrt(torch.mean(xf * xf)).item())


def _log_once(state: dict, key: str, message: str) -> None:
    if key in state["said"]:
        return
    state["said"].add(key)
    logger.info(message)


def _note_uncond_present(state: dict, kwargs) -> None:
    """Say so, once, if an unconditional pass is in this batch.

    At CFG 1.0 Forge skips the uncond pass entirely, so the rebalance only ever sees the
    positive conditioning and matches the ComfyUI node's usual wiring.  A `*_cfg_pp`
    sampler (or any CFG != 1.0) puts uncond rows back into the same batch, at which point
    the negative prompt is being rebalanced too.  That changes what the settings mean, and
    silence would be the wrong way to find out.
    """
    transformer_options = kwargs.get("c", {}).get("transformer_options", {})
    cond_mark = transformer_options.get("cond_mark")
    if not torch.is_tensor(cond_mark) or not bool(cond_mark.any()):
        return

    _log_once(
        state,
        "uncond",
        "Krea 2 Conditioning: an unconditional pass is in this batch (CFG != 1, or a "
        "cfg_pp sampler), so the negative prompt is being rebalanced as well as the positive",
    )


def _make_rebalanced_forward(original_forward, weights, multiplier, renormalize, state, debug):
    """`txtfusion.forward`, with its argument rebalanced on the way in.

    Mirrors `TextFusionTransformer.forward`'s signature rather than taking `*args` so that
    a Forge Neo signature change is a loud `TypeError` here instead of a silent bypass.
    """
    gains = tuple(float(w) for w in weights)

    @torch.compiler.disable(recursive=False)
    def rebalanced_forward(x, mask=None, transformer_options=None):
        transformer_options = transformer_options or {}
        state["calls"] += 1

        if state["calls"] == 2:
            _log_once(
                state,
                "second_consumer",
                "Krea 2 Conditioning: a second consumer is running text fusion in this "
                "call (Neo-Krea2-NAG does this with its negative context) — that context "
                "is being rebalanced too",
            )

        if x.dim() != 4 or x.shape[-2] != len(gains):
            _log_once(
                state,
                "shape",
                f"Krea 2 Conditioning: stood down, expected a tap axis of {len(gains)} "
                f"but the context is {tuple(x.shape)}",
            )
            return original_forward(x, mask=mask, transformer_options=transformer_options)

        rebalanced = core.rebalance_layer_axis(x, gains, multiplier, renormalize)

        if debug and state["logged"] < MAX_DEBUG_LINES and not torch.compiler.is_compiling():
            state["logged"] += 1
            before, after = _rms_scalar(x), _rms_scalar(rebalanced)
            logger.info(
                f"Krea 2 Conditioning step={state['step']} sigma={_sigma_of(state['kwargs']):.4g} "
                f"multiplier={multiplier:.3g} renormalize={renormalize} "
                f"rms_in={before:.4g} rms_out={after:.4g} ratio={after / max(before, 1e-8):.4g}"
            )

        return original_forward(rebalanced, mask=mask, transformer_options=transformer_options)

    rebalanced_forward._krea2_conditioning = True
    return rebalanced_forward


def _sigma_of(kwargs) -> float:
    """This step's sigma, for the debug line.

    Forge Neo publishes `transformer_options["sigmas"]` but has no `sample_sigmas`, so
    there is no whole-schedule tensor at this layer and no step fraction to derive
    (`knowledge_krea2_enhancer.md` §4).  This is a label, not a schedule position.
    """
    if torch.compiler.is_compiling():
        return 1.0
    transformer_options = kwargs.get("c", {}).get("transformer_options", {})
    sigmas = transformer_options.get("sigmas")
    if sigmas is None:
        sigmas = kwargs.get("timestep")

    if torch.is_tensor(sigmas) and sigmas.numel() > 0:
        return float(sigmas.detach().flatten()[0].float().item())
    if isinstance(sigmas, (int, float)):
        return float(sigmas)
    return float("nan")


def _make_unet_wrapper(
    diffusion_model,
    weights: Sequence[float],
    multiplier: float,
    renormalize: bool,
    debug: bool,
    previous_wrapper=None,
):
    #   one wrapper per sampling pass, so the counters scope themselves; Forge rebuilds
    #   `forge_objects` from the post-LoRA baseline before each `process_before_every_sampling`
    state = {"step": 0, "logged": 0, "calls": 0, "said": set(), "kwargs": {}}

    def krea2_conditioning_wrapper(model_function, kwargs):
        def call_next():
            if previous_wrapper is not None:
                return previous_wrapper(model_function, kwargs)
            return model_function(kwargs["input"], kwargs["timestep"], **kwargs["c"])

        if not _is_krea2_dm(diffusion_model):
            return call_next()

        state["step"] += 1
        state["calls"] = 0
        state["kwargs"] = kwargs
        _note_uncond_present(state, kwargs)

        txtfusion = diffusion_model.txtfusion
        original_forward = txtfusion.forward
        txtfusion.forward = _make_rebalanced_forward(
            original_forward, weights, multiplier, renormalize, state, debug
        )

        try:
            return call_next()
        finally:
            #   an OOM mid-generation must not leave the model patched for the next one
            _restore_forward(txtfusion, original_forward)

    krea2_conditioning_wrapper._krea2_conditioning = True
    krea2_conditioning_wrapper._krea2_conditioning_previous = previous_wrapper
    return krea2_conditioning_wrapper


class Krea2ConditioningForForge(scripts.Script):
    #   after the enhancer (18138) so that, with both on, the tap rebalance is the inner
    #   patch and the enhancer's differential pass sees rebalanced taps
    sorting_priority = 18139

    def title(self):
        return "Krea 2 Conditioning"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with InputAccordion(False, label=self.title(), elem_id=self.elem_id("enable")) as enable:
            preset = gr.Dropdown(
                choices=PRESET_NAMES,
                value="balanced",
                label="Preset",
                info="per-layer weight profile over Krea 2's 12 Qwen3-VL taps, shallow to deep; 'custom' uses the box below",
                elem_id=self.elem_id("preset"),
            )

            per_layer_weights = gr.Textbox(
                value=", ".join(str(w) for w in PRESET_WEIGHTS["balanced"]),
                label="Custom per-layer weights",
                info="comma-separated gains, one per tap (12 for Krea 2); used only when Preset is 'custom'",
                elem_id=self.elem_id("per_layer_weights"),
            )

            multiplier = gr.Slider(
                minimum=MULTIPLIER_MIN,
                maximum=MULTIPLIER_MAX,
                value=MULTIPLIER_DEFAULT,
                step=0.05,
                label="Multiplier",
                info="global gain applied after the per-layer weighting; keep near 1.0 with renormalise on — above ~2 the whole conditioning inflates and likeness drifts",
                elem_id=self.elem_id("multiplier"),
            )

            renormalize = gr.Checkbox(
                True,
                label="Renormalise",
                info="hold the input RMS after weighting, so tap ratios change but magnitude does not; this is the quality-preserving mode. Off + multiplier 4.0 reproduces the original nova452 node",
                elem_id=self.elem_id("renormalize"),
            )

            with gr.Accordion("Advanced", open=False):
                debug = gr.Checkbox(
                    False,
                    label="Log per-step diagnostics",
                    info=f"writes at most {MAX_DEBUG_LINES} lines per sampling pass to the console",
                    elem_id=self.elem_id("debug"),
                )

        self.infotext_fields = [
            (enable, lambda d: "Krea2 Conditioning Preset" in d),
            (preset, "Krea2 Conditioning Preset"),
            (per_layer_weights, "Krea2 Conditioning Weights"),
            (multiplier, "Krea2 Conditioning Multiplier"),
            (renormalize, "Krea2 Conditioning Renormalize"),
        ]

        return [enable, preset, per_layer_weights, multiplier, renormalize, debug]

    def process_before_every_sampling(
        self,
        p,
        enable: bool,
        preset: str,
        per_layer_weights: str,
        multiplier: float,
        renormalize: bool,
        debug: bool,
        *args,
        **kwargs,
    ):
        if not enable:
            return

        try:
            weights = core.resolve_weights(preset, per_layer_weights)
        except ValueError as exc:
            logger.warning(f"Krea 2 Conditioning: {exc} — stood down for this generation")
            return

        multiplier = _bounded_float(multiplier, MULTIPLIER_DEFAULT, MULTIPLIER_MIN, MULTIPLIER_MAX)
        renormalize = bool(renormalize)

        if core.is_noop(weights, multiplier, renormalize):
            #   uniform gains at multiplier 1.0 is the identity; installing a patch to
            #   compute it would only cost a buffer per step and muddy the A/B
            return

        unet = p.sd_model.forge_objects.unet.clone()
        diffusion_model = unet.get_model_object("diffusion_model")
        if not _is_krea2_dm(diffusion_model):
            if debug:
                logger.info(
                    "Krea 2 Conditioning skipped: the loaded model is not Krea 2's "
                    f"{KREA2_TAP_COUNT} x {KREA2_TAP_DIM} text-fusion layout"
                )
            return

        previous_wrapper = unet.model_options.get("model_function_wrapper")
        if getattr(previous_wrapper, "_krea2_conditioning", False):
            #   Forge rebuilds `forge_objects` from the post-LoRA baseline before every
            #   `process_before_every_sampling`, so a wrapper of ours should never still be
            #   here; if one ever is, replace it rather than stack a second rebalance
            previous_wrapper = getattr(previous_wrapper, "_krea2_conditioning_previous", None)

        unet.set_model_unet_function_wrapper(
            _make_unet_wrapper(diffusion_model, weights, multiplier, renormalize, bool(debug), previous_wrapper)
        )

        p.sd_model.forge_objects.unet = unet
        #   all four are written unconditionally: a pasted infotext that omits one has to
        #   be able to put that control back to its default, not leave it wherever it was
        p.extra_generation_params["Krea2 Conditioning Preset"] = preset
        p.extra_generation_params["Krea2 Conditioning Weights"] = ", ".join(f"{w:g}" for w in weights)
        p.extra_generation_params["Krea2 Conditioning Multiplier"] = multiplier
        p.extra_generation_params["Krea2 Conditioning Renormalize"] = renormalize
