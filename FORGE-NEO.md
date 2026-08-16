# 🎛️ Krea 2 Conditioning Control — Forge Neo extension

The Forge Neo (`sd-webui-forge-classic`, neo branch) front end for the ComfyUI node in this
same repository. Same technique, same arithmetic, same point in the pipeline — see the
[README](README.md) for what the technique *is* and why the RMS-renormalised default
matters. This file covers only what is specific to Forge.

## Install

```bash
cd sd-webui-forge-classic/extensions
git clone https://github.com/aoleg/neo-krea2-conditioning.git
```

Restart Forge. **Krea 2 Conditioning** appears as a collapsed accordion on both txt2img and
img2img. No dependencies — pure PyTorch, and nothing is installed beyond the clone.

The same clone works as a ComfyUI custom node if you put it in `custom_nodes/` instead;
Forge only ever loads `scripts/`, ComfyUI only ever loads `__init__.py`.

## Controls

| Control | Default | Notes |
|---|---|---|
| **Preset** | `balanced` | `balanced`, `detail`, `subtle`, `uniform`, `custom` — profiles are in the README. |
| **Custom per-layer weights** | the `balanced` profile | Comma-separated gains, one per tap (12 for Krea 2). Read only when Preset is `custom`. |
| **Multiplier** | `1.0` | Global gain after the per-layer weighting. Range is `0.25–4.0` — narrower than the ComfyUI node's `±1000`, with `4.0` kept reachable because that is the legacy nova452 setting. |
| **Renormalise** | on | Hold the input RMS per batch row, so tap ratios change and magnitude does not. |
| **Advanced → Log per-step diagnostics** | off | At most 8 lines per sampling pass: step, sigma, and the in/out RMS ratio. |

All four settings are written to the infotext, so a pasted PNG restores them.

**Reproduce the original nova452 behaviour:** Renormalise off, Multiplier `4.0`.
**Cleanest A/B against un-rebalanced conditioning:** enable/disable the accordion with
`balanced`, Renormalise on, Multiplier `1.0`.

## Where the hook sits

ComfyUI edits the `CONDITIONING` object between the text encoder and the sampler. Forge has
no equivalent seam, so the equivalent position is the input to Krea 2's text-fusion stack.
`SingleStreamDiT.forward` (`backend/nn/krea.py`) does:

```python
context = self.txtfusion(context, mask=None, transformer_options=transformer_options)
context = self.txtmlp(context)
```

The extension patches `txtfusion.forward` to rebalance its argument and delegate, which puts
the change upstream of all three fusion stages — layerwise blocks, projector, refiner blocks
— exactly where the node sits. The patch is installed for the duration of one
diffusion-model call through Forge's `model_function_wrapper` and removed in a `finally`,
including when the model function raises. Nothing is written to the checkpoint and nothing
survives the call.

Cost is one broadcast multiply and one RMS reduction per step over a
`(batch, seq, 12, 2560)` tensor — negligible against the DiT itself.

## Three things that differ from the ComfyUI node

**No reshape.** ComfyUI packs the taps into the feature dim, `(B, seq, 12·2560)`. Forge Neo
hands `txtfusion` a 4-D `(B, seq, 12, 2560)` — `TextFusionTransformer.forward` unpacks
`b, l, n, d = x.shape`, so the layer axis is already exposed. The node's `flat % n_layers`
reshape and its silent fallback become a shape guard that stands down and says so.

**Out-of-place is mandatory, not stylistic.** `TextFusionBlock.forward` adds into its input
(`x.add_(...)`) and `TextFusionTransformer` hands it a `reshape` view, so a fusion pass
consumes the buffer it is given. `rebalance_layer_axis` therefore always returns a fresh
tensor. A side effect worth noting: with the extension on, the framework's own conditioning
tensor survives the call untouched, where unhooked it does not.

**No cond/uncond gating.** In ComfyUI you wire this node to the positive conditioning only.
A `txtfusion` hook would see positive and negative in one batch — except that at CFG 1.0,
the distilled Turbo case this targets, Forge sets `uncond_ = None`
(`backend/sampling/sampling_function.py`) and never runs an unconditional pass at all. There
is no negative conditioning to exclude, so no gating ships.

That is an assumption, not an invariant. Three things put the uncond pass back:

- any `*_cfg_pp` sampler — including Forge Neo's own `euler ancestral cfg_pp`,
  `euler cfg_pp`, `dpmpp_2m cfg_pp` and `res_multistep` with cfg_pp — sets
  `disable_cfg1_optimization`
- CFG that is not exactly `1.0` (the check is `math.isclose`)
- a hires-fix or img2img pass at a different CFG

In any of those the negative prompt is being rebalanced too. The extension notices via
`transformer_options["cond_mark"]` and logs it once per pass rather than failing quietly.

## Using it with other Krea 2 extensions

**Neo-Krea2-NAG.** NAG runs its negative context through the model's own `txtfusion` a
second time (`lib_krea2_nag/dit.py`), and a patch on `txtfusion.forward` catches that call
too — so with NAG enabled the negative prompt gets rebalanced as well. That is not
automatically wrong, but it is not what the ComfyUI node does, and it is not neutral: NAG
extrapolates *away* from its negative, so boosting the deep taps there amplifies what NAG
subtracts. The extension detects the second call and logs it once. If you need positive-only
under NAG, the hook has to move to `SingleStreamDiT.forward` — which contends with NAG for
the same method and needs its own ordering work.

**forge-neo-krea2-enhancer.** Different mechanism at the same stage: the enhancer re-runs
`txtfusion` on a perturbed copy and blends the difference. `sorting_priority` puts this
extension inside the enhancer's wrapper, so the enhancer's passes see rebalanced taps. Note
that the enhancer's `ENHANCER_CHUNK_PROFILE` reshapes `(12, 2560)` into `(24, 1280)` and
applies a repeated 12-entry profile, so its numbers are **not** a per-tap profile even
though they look like the same twelve values. Don't read across between the two.

**neo-krea2-negpip.** Patches the refiner blocks' attention (fusion stage 3) persistently,
not through a wrapper. Different module, different mechanism, no collision.

## Tests

```bash
python tests/test_forge_script.py
```

No GPU, no gradio, no Forge install needed. Three tiers:

1. **Source fidelity** reads a real `sd-webui-forge-classic` checkout and asserts the
   properties this port responds to are still true — the 4-D context contract, the single
   `txtfusion` call site, the in-place blocks, the CFG-1 uncond skip, the wrapper kwargs,
   and that `_unpack_context` has appeared on neither side. Point `FORGE_NEO_PATH` at a
   checkout, or these SKIP.
2. **Behaviour** diffs the arithmetic against an independently written reference, and pins
   the property that makes this a dual-purpose repository: **the Forge path and the ComfyUI
   node produce identical tensors** on the same conditioning.
3. **Lifecycle** drives the wrapper the way `sampling_function.py` does — patched during the
   call, off the instance dict after, restored when the model function raises, an incumbent
   wrapper still chained, a non-Krea 2 model passed straight through, and the framework's
   own tensor never consumed.
