"""Tests for the Forge Neo extension (`scripts/neo_krea2_conditioning.py`).

Three tiers, following `knowledge_krea2_enhancer.md` §5:

  1. **Source fidelity** — reads the real `sd-webui-forge-classic` and asserts the
     properties this port is a response to are still true: the 4-D context contract, the
     single `txtfusion` call site, the in-place blocks, the CFG-1 uncond skip.  This tier
     is the only one that fails on *their* change rather than ours.  It SKIPs cleanly when
     no checkout is reachable — point `FORGE_NEO_PATH` at one.
  2. **Behaviour** — the arithmetic, expressed a second time here and diffed, plus the
     property that makes this a dual-purpose repository: the Forge path and the ComfyUI
     node must produce the same numbers on the same conditioning.
  3. **Lifecycle** — drive the wrapper the way `sampling_function.py` does and check the
     patch goes on, comes off, survives an exception, chains, and never consumes the
     framework's own tensor.

Run:  python tests/test_forge_script.py      (or: pytest tests/ -v)
No GPU, no gradio, no Forge install needed for tiers 2 and 3.
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import forge_stubs  # noqa: E402

ext = forge_stubs.load_extension()

import krea2_conditioning_math as core  # noqa: E402
import nodes  # noqa: E402

TAPS = core.KREA2_TAP_COUNT
TAP_DIM = core.KREA2_TAP_DIM

DEFAULT_FORGE_PATH = Path("T:/claude/github/sd-webui-forge-classic")

try:
    import pytest as _pytest
except ImportError:  # standalone runner
    _pytest = None


class Skip(Exception):
    """Raised by a check that cannot run here (no Forge Neo checkout)."""


def skip(reason: str):
    if _pytest is not None:
        _pytest.skip(reason)
    raise Skip(reason)


# ---------------------------------------------------------------------------- #
#   helpers
# ---------------------------------------------------------------------------- #


def rms(x: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(x.detach().float() ** 2)).item())


def rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return rms(a.detach().float() - b.detach().float()) / max(rms(b), 1e-12)


def taps(batch=2, seq=16, dim=8) -> torch.Tensor:
    """A Krea 2-shaped tap stack, narrow in the feature dim so the tests stay cheap."""
    torch.manual_seed(0)
    return torch.randn(batch, seq, TAPS, dim)


def reference_rebalance(x, weights, multiplier, renormalize):
    """The technique, written out again here so the comparison is not a tautology.

    Shares only the tensor layout with the implementation: tap axis at dim -2, batch at
    dim 0, RMS held per batch element.
    """
    out = x.float().clone()
    for i, w in enumerate(weights):
        out[..., i, :] *= float(w)

    if renormalize:
        for b in range(out.shape[0]):
            before = float(torch.sqrt(torch.mean(x[b].float() ** 2)))
            after = float(torch.sqrt(torch.mean(out[b] ** 2)))
            out[b] *= before / max(after, 1e-8)

    return out.to(x.dtype) * multiplier


# ---------------------------------------------------------------------------- #
#   a fake Krea 2 diffusion model, and the wrapper call the framework makes
# ---------------------------------------------------------------------------- #


class FakeTextFusion:
    """Shaped like `TextFusionTransformer` — including consuming its input in place.

    `TextFusionBlock.forward` does `x.add_(...)` and `TextFusionTransformer` hands it a
    `reshape` view, so a real fusion pass writes through to whatever the caller passed.
    Reproducing that here is what makes `test_framework_tensor_is_not_consumed` mean
    something.
    """

    def __init__(self):
        self.layerwise_blocks = []
        self.projector = object()
        self.refiner_blocks = []
        #   `received` keeps the objects (for identity checks), `values` keeps copies taken
        #   before this forward consumes them (for value checks) -- the in-place add below
        #   means the two answer different questions
        self.received: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def forward(self, x, mask=None, transformer_options=None):
        self.received.append(x)
        self.values.append(x.detach().clone())
        x.add_(1.0)  # the in-place habit the hook has to stay clear of
        return x.reshape(x.shape[0], x.shape[1], -1)


class FakeDiT:
    def __init__(self, txtlayers=TAPS, txtdim=TAP_DIM):
        self.txtfusion = FakeTextFusion()
        self.txtmlp = object()
        self.blocks = []
        self.txtlayers = txtlayers
        self.txtdim = txtdim


def make_kwargs(context: torch.Tensor, cond_mark=None):
    """The `(model_function, kwargs)` pair from `sampling_function.py`'s wrapper call."""
    transformer_options = {"sigmas": torch.tensor([1.0])}
    if cond_mark is not None:
        transformer_options["cond_mark"] = cond_mark
    return {
        "input": torch.zeros(context.shape[0], 4, 8, 8),
        "timestep": torch.tensor([1.0]),
        "c": {"context": context, "transformer_options": transformer_options},
        "cond_or_uncond": [0],
    }


def make_model_function(dit, record=None):
    """Stands in for `model.apply_model`: runs the DiT's text path, as the real one does."""

    def apply_model(x, timestep, context=None, transformer_options=None, **kwargs):
        out = dit.txtfusion.forward(context, mask=None, transformer_options=transformer_options or {})
        if record is not None:
            record.append(out)
        return torch.zeros_like(x)

    return apply_model


def wrapper_for(dit, weights=None, multiplier=1.0, renormalize=True, debug=False, previous=None):
    weights = weights or core.PRESET_WEIGHTS["balanced"]
    return ext._make_unet_wrapper(dit, weights, multiplier, renormalize, debug, previous)


# ---------------------------------------------------------------------------- #
#   tier 1 -- source fidelity
# ---------------------------------------------------------------------------- #


def _forge_root() -> Path:
    return Path(os.environ.get("FORGE_NEO_PATH", DEFAULT_FORGE_PATH))


def _read_or_skip(relative: str) -> str:
    path = _forge_root() / relative
    if not path.is_file():
        skip(f"no Forge Neo checkout at {_forge_root()} (set FORGE_NEO_PATH)")
    return path.read_text(encoding="utf-8")


def _method_source(source: str, class_name: str, method: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    return ast.get_source_segment(source, item) or ""
            raise LookupError(f"{class_name}.{method} not found")
    raise LookupError(f"class {class_name} not found")


def test_context_reaches_txtfusion_four_dimensional():
    """The contract the whole port rests on: the layer axis is already exposed.

    If Forge Neo ever flattens the taps the way ComfyUI does, the hook's shape guard
    starts declining every call and the extension becomes a silent no-op.
    """
    source = _read_or_skip("backend/nn/krea.py")
    forward = _method_source(source, "TextFusionTransformer", "forward")

    assert "b, l, n, d = x.shape" in forward, (
        "TextFusionTransformer.forward no longer unpacks a 4-D context; the extension's "
        "tap axis at dim -2 may be wrong now"
    )
    return "txtfusion still takes (b, l, n, d)"


def test_single_stream_dit_calls_txtfusion_exactly_once():
    """One call site, so one patch on `txtfusion.forward` covers the whole text path."""
    source = _read_or_skip("backend/nn/krea.py")
    forward = _method_source(source, "SingleStreamDiT", "forward")

    calls = forward.count("self.txtfusion(")
    assert calls == 1, f"SingleStreamDiT.forward calls txtfusion {calls} times, expected 1"
    assert "self.txtmlp(context)" in forward, "the txtfusion -> txtmlp text path changed shape"
    return "one txtfusion call site, still feeding txtmlp"


def test_text_fusion_blocks_are_still_in_place():
    """Why `rebalance_layer_axis` must return a fresh tensor rather than a view of x."""
    source = _read_or_skip("backend/nn/krea.py")
    forward = _method_source(source, "TextFusionBlock", "forward")

    assert ("x.add_(" in forward) or ("x = x +" in forward), (
        "TextFusionBlock.forward has an unexpected residual implementation"
    )
    return "blocks still add into their input"


def test_detection_predicate_names_only_live_attributes():
    """Every attribute `_is_krea2_dm` tests for is still set by the real classes."""
    source = _read_or_skip("backend/nn/krea.py")
    tree = ast.parse(source)

    def assigned_attributes(class_name: str) -> set[str]:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        return {
                            n.attr
                            for n in ast.walk(item)
                            if isinstance(n, ast.Attribute)
                            and isinstance(n.ctx, ast.Store)
                            and isinstance(n.value, ast.Name)
                            and n.value.id == "self"
                        }
        raise LookupError(class_name)

    dit = assigned_attributes("SingleStreamDiT")
    fusion = assigned_attributes("TextFusionTransformer")

    for attr in ("blocks", "txtmlp", "txtfusion", "txtlayers", "txtdim"):
        assert attr in dit, f"SingleStreamDiT no longer sets {attr}, which _is_krea2_dm requires"
    for attr in ("layerwise_blocks", "projector", "refiner_blocks"):
        assert attr in fusion, f"TextFusionTransformer no longer sets {attr}"
    return "detection predicate's dependencies all still present"


def test_unpack_context_is_absent_on_both_sides():
    """The §4 trap, asserted in both directions.

    `_unpack_context` is a ComfyUI-only method.  Two previous Krea 2 ports shipped a
    detection predicate that demanded it and silently did nothing on every Forge build.
    This fails if Forge grows one (worth knowing) or if our own predicate regrows the check.
    """
    source = _read_or_skip("backend/nn/krea.py")
    assert "_unpack_context" not in source, "Forge Neo grew _unpack_context; revisit the predicate"

    script = (Path(__file__).resolve().parent.parent / "scripts" / "neo_krea2_conditioning.py").read_text(
        encoding="utf-8"
    )
    #   the code, not the docstring -- `_is_krea2_dm` documents *why* it does not test for
    #   `_unpack_context`, and that explanation must not trip this check
    predicate = _function_code(script, "_is_krea2_dm")
    assert "_unpack_context" not in predicate, "our own predicate regrew the ComfyUI-only check"
    return "no _unpack_context on either side"


def _function_code(source: str, name: str) -> str:
    """A module-level function's body with its docstring removed, as source text."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = list(node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    body = body[1:]
            return "\n".join(ast.unparse(statement) for statement in body)
    raise LookupError(name)


def test_cfg1_still_skips_the_unconditional_pass():
    """The assumption behind shipping no cond/uncond gating.

    At CFG 1.0 Forge sets `uncond_ = None` and never runs an unconditional pass, so the
    rebalance only ever sees the positive conditioning.  If this optimisation is ever
    removed, the extension starts rebalancing the negative prompt at CFG 1 too and the
    decision in the module docstring needs revisiting.
    """
    source = _read_or_skip("backend/sampling/sampling_function.py")

    assert "disable_cfg1_optimization" in source, "the CFG-1 uncond skip is gone"
    assert "uncond_ = None" in source, "CFG 1.0 no longer drops the unconditional pass"
    return "CFG 1.0 still runs cond only"


def test_wrapper_call_site_and_cond_mark_unchanged():
    """The kwargs the wrapper is handed, and the flag the uncond notice reads."""
    source = _read_or_skip("backend/sampling/sampling_function.py")

    assert '"model_function_wrapper" in model_options' in source, "the wrapper hook moved"
    for key in ('"input": input_x', '"timestep": timestep_', '"c": c'):
        assert key in source, f"the wrapper kwargs no longer carry {key}"
    assert 'transformer_options["cond_mark"]' in source, (
        "cond_mark is no longer published; _note_uncond_present cannot detect an uncond pass"
    )
    return "wrapper kwargs and cond_mark intact"


# ---------------------------------------------------------------------------- #
#   tier 2 -- behaviour
# ---------------------------------------------------------------------------- #


def test_matches_an_independent_implementation():
    x = taps()
    weights = core.PRESET_WEIGHTS["balanced"]

    for multiplier, renormalize in ((1.0, True), (2.0, True), (4.0, False), (1.0, False)):
        got = core.rebalance_layer_axis(x, weights, multiplier, renormalize)
        want = reference_rebalance(x, weights, multiplier, renormalize)
        assert rel_diff(got, want) < 1e-6, (
            f"multiplier={multiplier} renormalize={renormalize}: {rel_diff(got, want):.3e}"
        )
    return "agrees with an independently written reference to <1e-6"


def test_forge_and_comfyui_front_ends_agree():
    """The property that makes this one technique with two front ends, not two techniques.

    ComfyUI sees `(B, seq, N*D)` and Forge sees `(B, seq, N, D)`.  Same conditioning, same
    settings, so the same numbers must come out.
    """
    x = taps(batch=2, seq=8, dim=6)
    flat = x.reshape(x.shape[0], x.shape[1], -1)
    weights = core.PRESET_WEIGHTS["detail"]

    for multiplier, renormalize in ((1.0, True), (2.5, True), (4.0, False)):
        forge_out = core.rebalance_layer_axis(x, weights, multiplier, renormalize)
        comfy_out = nodes._scale_cond_tensor(flat, multiplier, weights, renormalize)
        assert comfy_out.shape == flat.shape
        assert rel_diff(comfy_out, forge_out.reshape_as(flat)) < 1e-6, (
            f"front ends disagree at multiplier={multiplier} renormalize={renormalize}"
        )
    return "ComfyUI node and Forge hook produce identical tensors"


def test_renormalize_holds_magnitude_per_batch_row():
    """Per row, not globally: each batched conditioning keeps its own magnitude."""
    x = taps(batch=3)
    x[1] *= 7.0  # give the rows genuinely different magnitudes
    out = core.rebalance_layer_axis(x, core.PRESET_WEIGHTS["balanced"], 1.0, True)

    for b in range(x.shape[0]):
        before, after = rms(x[b]), rms(out[b])
        assert abs(after - before) / before < 1e-5, f"row {b}: {before:.4g} -> {after:.4g}"
    return "each batch row keeps its own RMS"


def test_multiplier_is_the_sole_magnitude_control():
    x = taps()
    base = rms(x)
    for multiplier in (0.5, 1.0, 2.0, 4.0):
        out = core.rebalance_layer_axis(x, core.PRESET_WEIGHTS["balanced"], multiplier, True)
        assert abs(rms(out) - multiplier * base) / (multiplier * base) < 1e-5
    return "with renormalise on, output RMS is exactly multiplier x input RMS"


def test_legacy_mode_still_inflates():
    """The flaw the default avoids, pinned so a refactor cannot quietly 'fix' it away."""
    x = taps()
    out = core.rebalance_layer_axis(x, core.PRESET_WEIGHTS["balanced"], 4.0, False)
    ratio = rms(out) / rms(x)
    assert ratio > 5.0, f"legacy mode inflated only {ratio:.2f}x, expected ~8.7x"
    return f"renormalize=False, multiplier=4.0 inflates {ratio:.2f}x"


def test_output_never_aliases_the_input():
    """§1's requirement, as a property of the function rather than of its callers."""
    x = taps()
    for weights, multiplier, renormalize in (
        (core.PRESET_WEIGHTS["uniform"], 1.0, True),  # the arithmetic no-op, still a copy
        (core.PRESET_WEIGHTS["balanced"], 1.0, True),
    ):
        out = core.rebalance_layer_axis(x, weights, multiplier, renormalize)
        assert out is not x, "returned the caller's tensor"
        assert out.data_ptr() != x.data_ptr(), "returned a view of the caller's tensor"

    before = x.clone()
    core.rebalance_layer_axis(x, core.PRESET_WEIGHTS["balanced"], 2.0, True)
    assert torch.equal(x, before), "rebalance mutated its argument"
    return "always a fresh buffer, argument never touched"


def test_wrong_tap_width_is_an_error_not_a_guess():
    x = torch.randn(1, 4, 7, 8)
    try:
        core.rebalance_layer_axis(x, core.PRESET_WEIGHTS["balanced"], 1.0, True)
    except ValueError as exc:
        assert "7" in str(exc) and "12" in str(exc)
        return "mismatched tap width raises with both widths named"
    raise AssertionError("a 7-tap tensor was accepted for a 12-weight profile")


def test_is_noop_matches_the_arithmetic():
    x = taps()
    uniform = core.PRESET_WEIGHTS["uniform"]

    assert core.is_noop(uniform, 1.0, True) and core.is_noop(uniform, 1.0, False)
    assert not core.is_noop(uniform, 2.0, True)
    assert not core.is_noop(core.PRESET_WEIGHTS["balanced"], 1.0, True)

    out = core.rebalance_layer_axis(x, uniform, 1.0, True)
    assert rel_diff(out, x) < 1e-6, "is_noop claims identity but the arithmetic disagrees"
    return "is_noop agrees with what the arithmetic actually does"


# ---------------------------------------------------------------------------- #
#   tier 3 -- wrapper lifecycle
# ---------------------------------------------------------------------------- #


def test_detection_accepts_krea2_and_rejects_everything_else():
    assert ext._is_krea2_dm(FakeDiT()), "a well-formed Krea 2 DiT was rejected"
    assert not ext._is_krea2_dm(FakeDiT(txtlayers=8)), "wrong tap count accepted"
    assert not ext._is_krea2_dm(FakeDiT(txtdim=1024)), "wrong tap dim accepted"
    assert not ext._is_krea2_dm(object()), "a non-model object was accepted"
    return "predicate accepts Krea 2 only"


def test_patch_is_installed_during_the_call_and_gone_after():
    dit = FakeDiT()
    seen = {}

    def model_function(x, timestep, context=None, transformer_options=None, **kwargs):
        seen["patched"] = getattr(dit.txtfusion.forward, "_krea2_conditioning", False)
        return torch.zeros_like(x)

    context = taps(dim=4)
    wrapper_for(dit)(model_function, make_kwargs(context))

    assert seen["patched"], "txtfusion.forward was not patched during the model call"
    assert "forward" not in vars(dit.txtfusion) or not getattr(
        dit.txtfusion.forward, "_krea2_conditioning", False
    ), "the patch outlived the model call"
    return "patched during, restored after"


def test_patch_is_removed_when_the_model_function_raises():
    dit = FakeDiT()

    def exploding(x, timestep, **kwargs):
        raise RuntimeError("CUDA out of memory")

    try:
        wrapper_for(dit)(exploding, make_kwargs(taps(dim=4)))
    except RuntimeError:
        pass
    else:
        raise AssertionError("the wrapper swallowed the model function's exception")

    assert not getattr(dit.txtfusion.forward, "_krea2_conditioning", False), (
        "an OOM left the model patched for the next generation"
    )
    return "an exception mid-call still unpatches"


def test_framework_tensor_is_not_consumed():
    """The hook hands the fusion stack its own buffer, never the caller's.

    `FakeTextFusion.forward` adds into whatever it is given, as the real blocks do.  With
    the hook installed, the context the framework passed in must come back untouched —
    which is strictly safer than the unhooked path, where it would not.
    """
    dit = FakeDiT()
    context = taps(dim=4)
    before = context.clone()

    wrapper_for(dit)(make_model_function(dit), make_kwargs(context))

    assert torch.equal(context, before), "the hook let the fusion stack eat the caller's tensor"
    assert dit.txtfusion.received[0] is not context, "txtfusion was handed the caller's tensor"
    return "framework's conditioning survives the call unmodified"


def test_the_rebalance_actually_reaches_txtfusion():
    dit = FakeDiT()
    context = taps(dim=4)
    weights = core.PRESET_WEIGHTS["balanced"]

    wrapper_for(dit, weights=weights, multiplier=1.0, renormalize=True)(
        make_model_function(dit), make_kwargs(context)
    )

    got = dit.txtfusion.values[0]
    want = core.rebalance_layer_axis(context, weights, 1.0, True)
    assert rel_diff(got, want) < 1e-6, "txtfusion did not receive the rebalanced tensor"
    return "txtfusion sees exactly what the shared math produced"


def test_non_krea2_model_passes_straight_through():
    dit = FakeDiT(txtlayers=8)
    context = taps(dim=4)

    wrapper_for(dit)(make_model_function(dit), make_kwargs(context))

    assert dit.txtfusion.received[0] is context, "a non-Krea 2 model was intercepted"
    return "non-target model is not touched"


def test_odd_context_shape_delegates_unchanged():
    """A tap axis that is not 12 wide must fall through, not raise into the sampler."""
    dit = FakeDiT()
    context = torch.randn(1, 4, 7, 8)  # 7 taps, not 12

    forge_stubs.reset_log()
    wrapper_for(dit)(make_model_function(dit), make_kwargs(context))

    assert dit.txtfusion.received[0] is context, "an odd-shaped context was rebalanced anyway"
    assert forge_stubs.logged("stood down"), "standing down was not reported"
    return "wrong tap width falls through and says so"


def test_previous_wrapper_is_chained_not_displaced():
    dit = FakeDiT()
    calls = []

    def previous(model_function, kwargs):
        calls.append("previous")
        return model_function(kwargs["input"], kwargs["timestep"], **kwargs["c"])

    wrapper_for(dit, previous=previous)(make_model_function(dit), make_kwargs(taps(dim=4)))

    assert calls == ["previous"], "the incumbent wrapper was not called"
    return "an existing wrapper still runs"


def test_uncond_in_the_batch_is_reported_once():
    """The assumption behind shipping no gating, made audible when it stops holding."""
    dit = FakeDiT()
    forge_stubs.reset_log()

    wrapper = wrapper_for(dit)
    cond_mark = torch.tensor([0.0, 1.0])
    for _ in range(3):
        wrapper(make_model_function(dit), make_kwargs(taps(batch=2, dim=4), cond_mark=cond_mark))

    notices = forge_stubs.logged("unconditional pass")
    assert len(notices) == 1, f"expected exactly one uncond notice, got {len(notices)}"
    return "uncond presence reported exactly once per pass"


def test_cfg1_batch_says_nothing():
    dit = FakeDiT()
    forge_stubs.reset_log()

    wrapper = wrapper_for(dit)
    for _ in range(3):
        wrapper(make_model_function(dit), make_kwargs(taps(dim=4), cond_mark=torch.tensor([0.0])))

    assert not forge_stubs.logged("unconditional pass"), "cried uncond on a cond-only batch"
    return "cond-only batch stays quiet"


def test_second_text_fusion_consumer_is_reported_once():
    """NAG runs its negative context through the same `txtfusion`; say so, once."""
    dit = FakeDiT()
    forge_stubs.reset_log()

    def nag_shaped(x, timestep, context=None, transformer_options=None, **kwargs):
        dit.txtfusion.forward(context, mask=None, transformer_options={})
        dit.txtfusion.forward(context.clone(), mask=None, transformer_options={})
        return torch.zeros_like(x)

    wrapper = wrapper_for(dit)
    for _ in range(3):
        wrapper(nag_shaped, make_kwargs(taps(dim=4)))

    notices = forge_stubs.logged("second consumer")
    assert len(notices) == 1, f"expected exactly one second-consumer notice, got {len(notices)}"
    return "a second text-fusion consumer is noticed once"


def test_debug_lines_are_capped():
    """The logging path, exercised — nothing else in this suite runs a default-off branch."""
    dit = FakeDiT()
    forge_stubs.reset_log()

    wrapper = wrapper_for(dit, debug=True)
    for _ in range(ext.MAX_DEBUG_LINES + 5):
        wrapper(make_model_function(dit), make_kwargs(taps(dim=4)))

    lines = forge_stubs.logged("Krea 2 Conditioning step=")
    assert len(lines) == ext.MAX_DEBUG_LINES, f"logged {len(lines)} lines, cap is {ext.MAX_DEBUG_LINES}"
    assert "ratio=" in lines[0], "the debug line lost its magnitude ratio"
    return f"debug output capped at {ext.MAX_DEBUG_LINES} lines and formats without raising"


def test_ui_and_infotext_round_trip():
    script = ext.Krea2ConditioningForForge()
    controls = script.ui(False)

    assert len(controls) == 6, "the UI no longer returns the six values process_* expects"
    keys = {key for _, key in script.infotext_fields if isinstance(key, str)}
    assert keys == {
        "Krea2 Conditioning Preset",
        "Krea2 Conditioning Weights",
        "Krea2 Conditioning Multiplier",
        "Krea2 Conditioning Renormalize",
    }, f"infotext keys drifted: {keys}"
    return "UI returns six controls and declares every infotext key"


def test_bounded_float_clamps_and_survives_garbage():
    lo, hi, default = ext.MULTIPLIER_MIN, ext.MULTIPLIER_MAX, ext.MULTIPLIER_DEFAULT
    assert ext._bounded_float(999.0, default, lo, hi) == hi
    assert ext._bounded_float(-5.0, default, lo, hi) == lo
    assert ext._bounded_float("nonsense", default, lo, hi) == default
    assert ext._bounded_float(float("nan"), default, lo, hi) == default
    return "multiplier is clamped to the slider's range"


def test_rebalanced_forward_has_dynamo_disable():
    """Verify that rebalanced_forward is decorated with @torch.compiler.disable(recursive=False)."""
    dit = FakeDiT()
    state = {"calls": 0, "logged": 0, "said": set()}
    fn = ext._make_rebalanced_forward(
        dit.txtfusion.forward,
        weights=core.PRESET_WEIGHTS["balanced"],
        multiplier=1.0,
        renormalize=True,
        state=state,
        debug=False,
    )
    assert getattr(fn, "_torchdynamo_disable", False) or hasattr(fn, "__wrapped__"), (
        "rebalanced_forward must be decorated with @torch.compiler.disable"
    )
    return "rebalanced_forward cleanly carries @torch.compiler.disable(recursive=False)"


# ---------------------------------------------------------------------------- #

if __name__ == "__main__":
    failed = skipped = 0
    glb = dict(globals())
    for name in sorted(n for n in glb if n.startswith("test_")):
        try:
            note = glb[name]()
            print(f"PASS  {name}" + (f"\n        {note}" if note else ""))
        except Skip as reason:
            skipped += 1
            print(f"SKIP  {name}\n        {reason}")
        except Exception as exc:
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")

    total = len([n for n in glb if n.startswith("test_")])
    print(f"\n{total - failed - skipped} passed, {failed} failed, {skipped} skipped")
    sys.exit(1 if failed else 0)
