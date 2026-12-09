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
from PIL import Image
from scipy.optimize import linear_sum_assignment

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT and p.is_file())


def trim_box(a: np.ndarray, tol: float = 6.0, min_keep: float = 0.2, iters: int = 3) -> tuple[int, int, int, int]:
    """Bounding box (r0, r1, c0, c1) after removing flat bars at the edges (rows/cols with pixel std < tol).
    Rows and columns are trimmed alternately, because a flat bar along one axis (e.g. a white status bar)
    makes the bars along the other axis look non-flat until it is removed."""
    h, w = a.shape
    r0, r1, c0, c1 = 0, h, 0, w
    for _ in range(iters):
        sub = a[r0:r1, c0:c1]
        rows = np.where(sub.std(axis=1) > tol)[0]
        if len(rows) >= min_keep * h:
            r0, r1 = r0 + rows[0], r0 + rows[-1] + 1
        sub = a[r0:r1, c0:c1]
        cols = np.where(sub.std(axis=0) > tol)[0]
        if len(cols) >= min_keep * w:
            c0, c1 = c0 + cols[0], c0 + cols[-1] + 1
    return r0, r1, c0, c1


def fingerprint(path: str | Path, size: int = 32) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((512, 512))
        rgb = np.asarray(im, dtype=np.float32)
    r0, r1, c0, c1 = trim_box(rgb.mean(axis=2))
    rgb = rgb[r0:r1, c0:c1]
    gray = rgb.mean(axis=2)
    g = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    c = np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize((4, 4), Image.BILINEAR), dtype=np.float32).ravel()
    g = (g - g.mean()) / (g.std() + 1e-6)
    c = (c - c.mean()) / (c.std() + 1e-6)
    v = np.concatenate([g, 0.5 * c])
    return v / (np.linalg.norm(v) + 1e-9)


def match(originals: list[Path], received: list[Path], min_score: float = 0.85, min_margin: float = 0.05) -> list[dict]:
    """Assign each received file to one original. Returns one dict per received file."""
    A = np.stack([fingerprint(p) for p in originals])
    B = np.stack([fingerprint(p) for p in received])
    S = B @ A.T  # received x originals
    r_idx, o_idx = linear_sum_assignment(-S)
    out = []
    for r, o in zip(r_idx, o_idx):
        row = np.sort(S[r])[::-1]
        second = row[1] if len(row) > 1 else -1.0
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
