"""Sharing-chain simulator: image x0 -> x1 -> ... -> xK, each hop one op applied to the previous copy.

Two entry points:
- `sample_chain`: random chain for training (hop count and op per hop sampled from the config).
- `apply_chain`: a fixed, named chain (e.g. ["whatsapp", "screenshot", "whatsapp"]) to mirror the real
  ForwardChain chains at evaluation time.
Every copy comes with its labels: hop count k and screenshot-so-far flag (the hop head's targets).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .ops import platform_reencode, random_crop, screenshot
from .profiles import SimulatorConfig


@dataclass
class Hop:
    image: Image.Image
    k: int                      # hop count (0 = original)
    screenshot_so_far: bool
    meta: dict


def _do(op: str, img: Image.Image, cfg: SimulatorConfig, rng: np.random.Generator) -> tuple[Image.Image, dict]:
    if "+" in op:  # e.g. "whatsapp+ios_export": one hop = send on the platform, then the receiving iPhone re-saves it
        metas = []
        for part in op.split("+"):
            img, m = _do(part, img, cfg, rng); metas.append(m)
        return img, {**metas[0], "op": op, "parts": metas}
    if op in cfg.platforms:
        return platform_reencode(img, cfg.platforms[op], rng)
    if op == "screenshot":
        dev = cfg.devices[int(rng.integers(0, len(cfg.devices)))]
        return screenshot(img, dev, rng)
    if op == "crop":
        return random_crop(img, cfg.crop_frac, rng)
    raise ValueError(f"unknown op {op!r}; platforms: {list(cfg.platforms)}")


def apply_chain(img: Image.Image, ops: list[str], cfg: SimulatorConfig, rng: np.random.Generator) -> list[Hop]:
    img = img.convert("RGB")
    hops = [Hop(img, 0, False, {"op": "original", "size": img.size})]
    shot = False
    for k, op in enumerate(ops, start=1):
        img, meta = _do(op, img, cfg, rng)
        shot = shot or "screenshot" in op.split("+")
        hops.append(Hop(img, k, shot, meta))
    return hops


def sample_ops(cfg: SimulatorConfig, rng: np.random.Generator, k: int | None = None) -> list[str]:
    """Random op sequence: k ~ U{0..max_hops} unless given; each hop is a platform re-encode (platform chosen
    uniformly), a screenshot or a crop, with cfg.op_probs. The first hop is always a platform upload:
    an image enters a sharing chain by being sent."""
    if k is None:
        k = int(rng.integers(0, cfg.max_hops + 1))
    kinds, probs = zip(*cfg.op_probs.items())
    probs = np.asarray(probs, dtype=float) / sum(probs)
    platforms = [p for p in cfg.platforms if p not in cfg.addon_profiles]
    ops = []
    for i in range(k):
        kind = "platform" if i == 0 else kinds[int(rng.choice(len(kinds), p=probs))]
        if kind == "platform":
            op = platforms[int(rng.integers(0, len(platforms)))]
            if cfg.ios_save_prob and "ios_export" in cfg.platforms and rng.random() < cfg.ios_save_prob:
                op += "+ios_export"
            ops.append(op)
        else:
            ops.append(kind)
    return ops


def sample_chain(img: Image.Image, cfg: SimulatorConfig, rng: np.random.Generator, k: int | None = None) -> list[Hop]:
    return apply_chain(img, sample_ops(cfg, rng, k), cfg, rng)
