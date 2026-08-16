# 🎛️ Krea 2 Conditioning Control

A decensoring mod for Krea 2 Raw / Turbo. Krea 2 is built to censor detail by design. This mod unlocks the model's real capabilities by rebalancing its internal text conditioning so it can follow prompts more accurately, without the quality collapse the old rebalance method caused.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)
![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20node-7b3fce.svg)
![Forge Neo](https://img.shields.io/badge/Forge%20Neo-extension-2f9e44.svg)
![Krea 2](https://img.shields.io/badge/Krea%202-Raw%20%7C%20Turbo-fa8c16.svg)

One repo, two front ends. Install in ComfyUI or Forge Neo. Both use the same code and give identical results.

Forked from and crediting `nova452/ComfyUI-ConditioningKrea2Rebalance`. This version fixes its main flaw and adds presets.

## The problem it fixes

The original rebalance node boosted Krea 2's 12 conditioning layers and then multiplied the whole signal by 4x. That inflates the conditioning ~8.7x. The image gets unstable: skin artifacts, likeness drift, and oversaturation depending on your setup.

This mod rebalances the layers instead of inflating them. It boosts the detail layers relative to the shallow ones, then renormalizes the signal so the overall strength stays the same. You get the unlock without the artifacts.

## Proof

Same prompt, same seed `123`, 8-step Turbo. Only the conditioning node changes.

![Krea 2 Turbo A/B — baseline / quality mode / legacy ×4](assets/krea2_ab_trio.png)

| Variant                                               | Difference vs baseline     | What you see                                       |
| ----------------------------------------------------- | -------------------------- | -------------------------------------------------- |
| **Quality mode** `renormalize=true`, `multiplier=1.0` | 8.0 / 255 — 96.9% similar  | Clean, stays true to baseline, no artifacts        |
| **Legacy ×4** `renormalize=false`, `multiplier=4.0`   | 21.8 / 255 — 91.4% similar | Skin scarring + spot, younger face, head/body tilt |

The legacy mode changes the image much more and visibly breaks it. Quality mode keeps the magnitude constant, so the image stays clean while still unlocking detail.

## What it does in plain English

Krea 2 doesn't use one text embedding. It mixes 12 hidden layers from Qwen3-VL. The model is trained to downplay the deeper detail layers.

This mod intercepts the conditioning before the model mixes it, boosts the deep detail taps, and then normalizes the whole signal back to its original strength. The ratios change, the power doesn't.

Result: more faithful detail and less censorship, with no quality loss.

## Install

### ComfyUI

**ComfyUI Manager:** Search `Krea 2 Conditioning` → Install.

**Manual**
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/huwhitememes/comfyui-krea2-conditioning.git
# restart ComfyUI
```

### Forge Neo `sd-webui-forge-classic`

```bash
cd sd-webui-forge-classic/extensions
git clone https://github.com/aoleg/neo-krea2-conditioning.git
# restart Forge
```

An accordion labelled **Krea 2 Conditioning** appears on txt2img and img2img. See FORGE-NEO.md for details.

## Use

**ComfyUI Node: `🎛️ Krea 2 Conditioning Control`**

Put the node between your text encode and the sampler.

* `preset` — `balanced` default, or `detail`, `subtle`, `uniform`, `custom`
* `per_layer_weights` — comma separated gains for 12 taps. Only used if preset = `custom`
* `multiplier` — global gain after rebalancing. Keep at `1.0` with renormalize on
* `renormalize` — `true` by default. Holds overall strength constant. This is the quality-preserving mode

**Presets**
* `balanced` — `1, 1, 1, 1, 1, 1, 1, 2.5, 5.0, 1.1, 4.0, 1.0` — Default starting point
* `detail` — Maximum fine-detail adherence
* `subtle` — Light touch
* `uniform` — No per-layer change
* `custom` — Your own weights

**Tips**
* Start with `balanced`, `renormalize=true`, `multiplier=1.0`
* Want it louder? Raise `multiplier` but artifacts appear past ~2-3x
* To reproduce the old node: `renormalize=false`, `multiplier=4.0`
* Forge Neo multiplier is capped at 4.0 for safety

## Compatibility

* Krea 2 Raw / Turbo
* ComfyUI custom node
* Forge Neo extension
* Works with any model that uses multi-layer conditioning

## Credits

Per-layer reweighting technique by nova452. This fork adds magnitude-preserving defaults, RMS renormalisation, presets and hardened parsing.

License: Apache-2.0. Krea 2 weights are under Krea 2 Community License.
