"""The three hop operations of the chain simulator. Each takes a PIL RGB image and a numpy Generator
and returns (new image, metadata dict). Every op decodes its own output, so the next hop sees the real artefacts.
"""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw

from .profiles import SUBSAMPLING, DeviceProfile, PlatformProfile

RESAMPLE = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}


def _jpeg_roundtrip(img: Image.Image, **save_kwargs) -> tuple[Image.Image, int]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", **save_kwargs)
    n = buf.tell()
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB"), n


def platform_reencode(img: Image.Image, prof: PlatformProfile, rng: np.random.Generator) -> tuple[Image.Image, dict]:
    """Resize to the platform's max side (never upscale), then JPEG-encode with its settings, metadata stripped."""
    img = img.convert("RGB")
    w, h = img.size
    scale = 1.0
    if prof.max_side:
        scale = min(scale, prof.max_side / max(w, h))
    if prof.max_width:
        scale = min(scale, prof.max_width / w)
    if scale < 1.0:
        rnd = math.floor if prof.size_rounding == "floor" else round
        img = img.resize((max(1, rnd(w * scale + 1e-9)), max(1, rnd(h * scale + 1e-9))), RESAMPLE[prof.resample])
    kwargs = {"subsampling": SUBSAMPLING[prof.subsampling], "optimize": False}
    if prof.qtables:
        kwargs["qtables"] = prof.qtables
        q = None
    else:
        j = prof.quality_jitter
        q = int(np.clip(prof.quality + (rng.integers(-j, j + 1) if j else 0), 1, 95))
        kwargs["quality"] = q
    out, nbytes = _jpeg_roundtrip(img, **kwargs)  # no exif/icc passed -> metadata stripped
    return out, {"op": "platform", "platform": prof.name, "quality": q, "scale": round(scale, 4),
                 "size": out.size, "bytes": nbytes}


def _draw_bar(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], color, rng: np.random.Generator) -> None:
    """A phone status/navigation bar: flat colour plus a few small light glyph-like blocks (clock, icons)."""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=color)
    hgt = y1 - y0
    if hgt < 8:
        return
    glyph_h = max(4, min(hgt // 3, int(0.025 * (x1 - x0))))   # icons ~2.5% of screen width tall
    yc = y0 + (hgt - glyph_h) // 2
    xs = [x0 + int(0.05 * (x1 - x0))] + list(x1 - int((0.05 + 0.05 * i) * (x1 - x0)) for i in range(1, 4))
    for x in xs:
        wdt = int(glyph_h * rng.uniform(0.8, 2.0))
        draw.rectangle((x, yc, x + wdt, yc + glyph_h), fill=(235, 235, 235))


def screenshot(img: Image.Image, dev: DeviceProfile, rng: np.random.Generator) -> tuple[Image.Image, dict]:
    """Show the image full-screen in a viewer (fitted, letterboxed) and capture the whole screen."""
    img = img.convert("RGB")
    content_h = dev.height - dev.status_bar - dev.nav_bar
    scale = min(dev.width / img.width, content_h / img.height)
    nw, nh = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    resample = [Image.BILINEAR, Image.BICUBIC][int(rng.integers(0, 2))]
    shown = img.resize((nw, nh), resample)
    screen = Image.new("RGB", (dev.width, dev.height), dev.background)
    screen.paste(shown, ((dev.width - nw) // 2, dev.status_bar + (content_h - nh) // 2))
    draw = ImageDraw.Draw(screen)
    if dev.status_bar:  # full-screen viewers with hidden bars have none
        _draw_bar(draw, (0, 0, dev.width - 1, dev.status_bar - 1), dev.ui_color, rng)
    if dev.nav_bar:
        _draw_bar(draw, (0, dev.height - dev.nav_bar, dev.width - 1, dev.height - 1), dev.ui_color, rng)
    if dev.fmt.upper() == "JPEG":
        screen, nbytes = _jpeg_roundtrip(screen, quality=dev.jpeg_quality)
    else:
        nbytes = None  # PNG is lossless: no need to encode
    return screen, {"op": "screenshot", "device": dev.name, "scale": round(scale, 4), "size": screen.size, "bytes": nbytes}


def random_crop(img: Image.Image, frac: tuple[float, float], rng: np.random.Generator) -> tuple[Image.Image, dict]:
    """Light crop: keep a random fraction (frac range) of each side at a random position. No re-encoding."""
    w, h = img.size
    fw, fh = rng.uniform(*frac), rng.uniform(*frac)
    cw, ch = max(1, int(w * fw)), max(1, int(h * fh))
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    out = img.crop((x, y, x + cw, y + ch))
    return out, {"op": "crop", "box": (x, y, x + cw, y + ch), "size": out.size}
