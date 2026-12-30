"""ForwardChain: our real multi-hop sharing dataset.

Messaging apps rename every received file (e.g. IMG-20261210-WA0001.jpg) and may reorder them, so we never
rely on names. Each received file is matched to its original by image content:
  1. trim near-uniform borders (black bars around a screenshot / letterboxing),
  2. shrink to a small grayscale thumbnail + coarse colour layout,
  3. compare every received file with every original (cosine similarity),
  4. one-to-one assignment with the Hungarian algorithm.
Matches whose score, or margin over the second-best candidate, is low are flagged for a manual look.

Folder layout (in MyDrive/chainguard/forwardchain/):
  manifest.csv                 image_id,label,source,split,orig_file
  originals/<image_id>.<ext>   hop 0
  chains/<chain_id>/chain.yaml hop list (platform/op per hop), phones, app versions, dates
  chains/<chain_id>/hop<k>/    received files, any names
  chains/<chain_id>/matched.csv  written by scripts/match_received.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

try:  # own iPhone photos are .heic
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT and p.is_file())


def _flat(lines: np.ndarray, tol: float, frac: float) -> np.ndarray:
    """A line (row or column) is 'flat' if >= frac of its pixels are within tol of its median value.
    Unlike a std threshold, this still treats a status bar with a few small icons (clock, battery) as a bar."""
    med = np.median(lines, axis=1, keepdims=True)
    return (np.abs(lines - med) <= tol).mean(axis=1) >= frac


def _main_run(nonflat: np.ndarray, merge_gap: int) -> tuple[int, int] | None:
    """Largest block of non-flat lines; blocks separated by gaps <= merge_gap are joined first
    (so a flat band inside the picture doesn't split it)."""
    idx = np.where(nonflat)[0]
    if len(idx) == 0:
        return None
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev - 1 > merge_gap:
            runs.append((start, prev + 1)); start = i
        prev = i
    runs.append((start, prev + 1))
    return max(runs, key=lambda r: r[1] - r[0])


def trim_box(a: np.ndarray, tol: float = 4.0, frac: float = 0.85, min_keep: float = 0.2, iters: int = 3,
             merge_gap: float = 0.01) -> tuple[int, int, int, int]:
    """Bounding box (r0, r1, c0, c1) of the picture inside a frame: the largest block of non-flat rows,
    then columns, alternately (see _flat, _main_run). Removes letterboxing and phone status/nav bars,
    including bars with icons, because those form a separate, smaller block than the picture."""
    h, w = a.shape
    r0, r1, c0, c1 = 0, h, 0, w
    for _ in range(iters):
        run = _main_run(~_flat(a[r0:r1, c0:c1], tol, frac), int(merge_gap * h))
        if run and run[1] - run[0] >= min_keep * h:
            r0, r1 = r0 + run[0], r0 + run[1]
        run = _main_run(~_flat(a[r0:r1, c0:c1].T, tol, frac), int(merge_gap * w))
        if run and run[1] - run[0] >= min_keep * w:
            c0, c1 = c0 + run[0], c0 + run[1]
    return r0, r1, c0, c1


def _load(path: str | Path, max_side: int = 512) -> np.ndarray:
    with Image.open(path) as im:
        # Phones store many photos sideways with an EXIF orientation tag; apps apply the rotation when sending,
        # so compare upright pixels on both sides.
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
        return np.asarray(im, dtype=np.float32)


def _fp(rgb: np.ndarray, size: int = 32) -> np.ndarray:
    gray = rgb.mean(axis=2)
    g = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    c = np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize((4, 4), Image.BILINEAR), dtype=np.float32).ravel()
    g = (g - g.mean()) / (g.std() + 1e-6)
    c = (c - c.mean()) / (c.std() + 1e-6)
    v = np.concatenate([g, 0.5 * c])
    return v / (np.linalg.norm(v) + 1e-9)


def fingerprint(path: str | Path, size: int = 32, trim: bool = True) -> np.ndarray:
    """trim=True removes screenshot bars / letterboxing first. On photos with large plain or dark areas
    (sky, a wall, a night scene) trimming can cut into the picture itself, so originals are never trimmed and
    screenshots are additionally compared with fit_crops (see match)."""
    rgb = _load(path)
    if trim:
        r0, r1, c0, c1 = trim_box(rgb.mean(axis=2))
        rgb = rgb[r0:r1, c0:c1]
    return _fp(rgb, size)


def fit_boxes(H: int, W: int, aspect: float, scales=(1.0, 0.95, 0.9, 0.85, 0.8),
              shifts=tuple(np.linspace(-0.08, 0.08, 9))):
    """Boxes (x0, y0, x1, y1) where a picture of the given aspect ratio (w/h) would sit if a gallery shows it full
    screen on an H x W screen: fitted, centred, at a few scales (a screenshot of a screenshot is a bit smaller) and
    small shifts along the free axis (status bar, viewer offsets)."""
    for sc in scales:
        if W / H < aspect:                       # width-limited (landscape/square picture on a portrait screen)
            w = W * sc; h = w / aspect; free = "y"
        else:
            h = H * sc; w = h * aspect; free = "x"
        for d in shifts:
            x = (W - w) / 2 + (d * W if free == "x" else 0)
            y = (H - h) / 2 + (d * H if free == "y" else 0)
            x0, y0 = int(round(max(0, x))), int(round(max(0, y)))
            x1, y1 = int(round(min(W, x0 + w))), int(round(min(H, y0 + h)))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                yield x0, y0, x1, y1


def fit_crops(rgb: np.ndarray, aspect: float, **kw):
    """The fit_boxes crops of a screenshot array. Works however plain or dark the picture is, because it does not
    look for the picture's edges."""
    for x0, y0, x1, y1 in fit_boxes(rgb.shape[0], rgb.shape[1], aspect, **kw):
        yield rgb[y0:y1, x0:x1]


def match(originals: list[Path], received: list[Path], min_score: float = 0.85, min_margin: float = 0.05,
          trim_received: bool = False) -> list[dict]:
    """Assign each received file to one original (one-to-one). Returns one dict per received file.
    Originals are never trimmed (they have no bars); set trim_received=True for hops after a screenshot.
    Byte-identical originals are treated as one picture when computing the margin."""
    orig_rgb = [_load(p) for p in originals]
    A = np.stack([_fp(a) for a in orig_rgb])
    B = np.stack([fingerprint(p, trim=trim_received) for p in received])
    S = B @ A.T  # received x originals
    if trim_received:  # screenshots: also try the box where each original's shape would sit on the screen
        aspects = np.round(np.array([a.shape[1] / a.shape[0] for a in orig_rgb]), 2)
        for r, p in enumerate(received):
            rgb = _load(p, max_side=320)   # the picture is ~140 px wide here: plenty for a 32x32 fingerprint, and fast
            for asp in np.unique(aspects):
                cols = np.where(aspects == asp)[0]
                F = np.stack([_fp(c) for c in fit_crops(rgb, float(asp))])
                S[r, cols] = np.maximum(S[r, cols], (F @ A[cols].T).max(axis=0))
    same = (A @ A.T) > 0.9999  # identical originals
    r_idx, o_idx = linear_sum_assignment(-S)
    out = []
    for r, o in zip(r_idx, o_idx):
        others = S[r][~same[o]]
        second = others.max() if len(others) else -1.0
        score = float(S[r, o])
        margin = score - float(second)
        out.append({
            "received_file": received[r].name,
            "original_file": originals[o].name,
            "image_id": originals[o].stem,
            "score": round(score, 4),
            "margin": round(margin, 4),
            "needs_check": bool(score < min_score or margin < min_margin),
        })
    return out
