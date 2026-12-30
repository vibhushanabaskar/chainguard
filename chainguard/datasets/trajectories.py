"""Training samples: one original -> a sharing trajectory -> V copies at different hops (D9, D12, D18, D20).

Per item:
  1. Format equalisation (D20). TrueFake reals are camera JPEGs and the generated images are PNG, so the file
     format alone would separate the classes. Every original, real or fake, is downscaled (never upscaled) so its
     longest side is ~U[min_side, max_side], which also resamples away a camera JPEG grid. Then, with probability
     p_jpeg independent of the label, it is saved as JPEG q ~ U[q_lo, q_hi]. The result is hop 0.
  2. Hop count K ~ U{0..max_hops}; V distinct hops are drawn from {0..K}; the chain is simulated only up to
     the largest drawn hop.
  3. Each copy gets a 224 x 224 crop whose offsets are multiples of 8 (the copy's JPEG grid, D18); copies smaller
     than 224 are padded with black (bottom/right, so the grid is kept).
Chain modes (same pipeline, for the baselines): 'calibrated' (measured profiles, op mix 70/20/10),
'generic' (random JPEG q 60-95 + random resize limit; NTIRE-style generic chains),
'jpegblur' (one JPEG q 30-100 and/or Gaussian blur; classic augmentation), 'none' (hop 0 only).
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from chainguard.simulator.chain import Hop, apply_chain, sample_ops
from chainguard.simulator.ops import platform_reencode, screenshot
from chainguard.simulator.profiles import DEFAULT_DEVICES, PlatformProfile, SimulatorConfig

CROP = 224


@dataclass
class TrajConfig:
    views: int = 3
    max_hops: int = 10
    mode: str = "calibrated"
    min_side: int = 768
    max_side: int = 1600
    p_jpeg: float = 0.5
    q_lo: int = 90
    q_hi: int = 100


def decode(data: bytes, target_long: int) -> Image.Image:
    """Decode; for big JPEGs use libjpeg's DCT-domain downscale (draft) to at least 2x the target, for speed."""
    im = Image.open(io.BytesIO(data))
    if im.format == "JPEG":
        w, h = im.size
        scale = max(1, max(w, h) // (2 * target_long))
        if scale >= 2:
            im.draft("RGB", (w // scale, h // scale))
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def equalise(img: Image.Image, tc: TrajConfig, rng: np.random.Generator) -> Image.Image:
    target = int(rng.integers(tc.min_side, tc.max_side + 1))
    w, h = img.size
    if max(w, h) > target:
        s = target / max(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    if rng.random() < tc.p_jpeg:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(rng.integers(tc.q_lo, tc.q_hi + 1)), subsampling=int(rng.integers(0, 3)))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def _generic_hop(img, rng, shot_ok=True):
    if shot_ok and rng.random() < 0.2:
        return screenshot(img, DEFAULT_DEVICES[int(rng.integers(0, len(DEFAULT_DEVICES)))], rng)[0], True
    prof = PlatformProfile("generic", max_side=int(rng.choice([1024, 1280, 1600, 2048])),
                           quality=int(rng.integers(60, 96)), subsampling="4:2:0")
    return platform_reencode(img, prof, rng)[0], False


def simulate(img: Image.Image, upto: int, tc: TrajConfig, sim: SimulatorConfig, rng: np.random.Generator) -> list[Hop]:
    hops = [Hop(img, 0, False, {"op": "original"})]
    if upto == 0 or tc.mode == "none":
        return hops
    if tc.mode == "calibrated":
        return apply_chain(img, sample_ops(sim, rng, k=upto), sim, rng)
    cur, shot = img, False
    for k in range(1, upto + 1):
        if tc.mode == "generic":
            cur, s = _generic_hop(cur, rng)
        elif tc.mode == "jpegblur":                       # independent single degradations, not a chain
            cur, s = img, False
            if rng.random() < 0.5:
                cur = cur.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.1, 3.0))))
            if rng.random() < 0.5:
                buf = io.BytesIO(); cur.save(buf, "JPEG", quality=int(rng.integers(30, 101)))
                cur = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        else:
            raise ValueError(tc.mode)
        shot = shot or s
        hops.append(Hop(cur, k, shot, {"op": tc.mode}))
    return hops


def grid_crop(img: Image.Image, rng: np.random.Generator, size: int = CROP) -> np.ndarray:
    w, h = img.size
    if w < size or h < size:
        canvas = Image.new("RGB", (max(w, size), max(h, size)))
        canvas.paste(img, (0, 0)); img = canvas; w, h = img.size
    x0 = 8 * int(rng.integers(0, (w - size) // 8 + 1))
    y0 = 8 * int(rng.integers(0, (h - size) // 8 + 1))
    return np.asarray(img.crop((x0, y0, x0 + size, y0 + size)), dtype=np.uint8)


def make_sample(data: bytes, label: int, tc: TrajConfig, sim: SimulatorConfig, rng: np.random.Generator) -> dict:
    img = equalise(decode(data, tc.max_side), tc, rng)
    K = 0 if tc.mode == "none" else int(rng.integers(0, tc.max_hops + 1))
    v = min(tc.views, K + 1)
    picks = np.sort(rng.choice(K + 1, size=v, replace=False))
    hops = simulate(img, int(picks[-1]), tc, sim, rng)
    crops = np.stack([grid_crop(hops[k].image, rng) for k in picks])            # [V, 224, 224, 3]
    return {"pixels": crops, "hop": picks.astype(np.int64),
            "shot": np.array([hops[k].screenshot_so_far for k in picks], dtype=np.int64),
            "label": np.full(v, label, dtype=np.int64)}
