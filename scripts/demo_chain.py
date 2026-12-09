"""Run fixed chains on images and report how far each hop drifts from the original.

Usage:
  python scripts/demo_chain.py --images <folder or files...> --out results/demo_chain [--max 20]
Outputs:
  drift.csv    per image, chain, hop: size, PSNR vs original (resized to the hop's size), PSNR vs previous hop
  drift_summary.csv   mean per chain and hop  -> early check of the "WhatsApp plateau" risk
  example_<chain>.jpg  thumbnail strip of one image through the chain (paper figure draft)
Profiles come from configs/platforms (placeholders until measured), so numbers are indicative only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chainguard.datasets.forwardchain import trim_box  # noqa: E402
from chainguard.simulator.chain import apply_chain  # noqa: E402
from chainguard.simulator.profiles import DEFAULT_DEVICES, SimulatorConfig, load_platforms  # noqa: E402
from chainguard.utils.seed import set_seed  # noqa: E402

CHAINS = {
    "wa_resend": ["whatsapp"] * 10,
    "mixed": ["whatsapp", "instagram", "telegram", "whatsapp", "telegram", "instagram", "whatsapp", "telegram", "instagram", "whatsapp"],
    "screenshot": ["whatsapp", "screenshot", "whatsapp", "screenshot", "whatsapp", "screenshot", "whatsapp", "screenshot", "whatsapp", "screenshot"],
}


def content(im: Image.Image) -> Image.Image:
    """Drop flat bars (screenshot status/nav bars, letterboxing) so only the picture is compared."""
    r0, r1, c0, c1 = trim_box(np.asarray(im.convert("L"), float))
    return im.crop((c0, r0, c1, r1))


def psnr(ref: Image.Image, test: Image.Image) -> float:
    """PSNR of `test` against `ref`, measured at ref's resolution (test's picture area upscaled back),
    so every hop is compared on the same grid and resolution loss counts as damage."""
    test = content(test)
    if test.size != ref.size:
        test = test.resize(ref.size, Image.BICUBIC)
    x, y = np.asarray(ref, float), np.asarray(test, float)
    mse = ((x - y) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def strip(hops, h=160) -> Image.Image:
    thumbs = []
    for hp in hops:
        t = hp.image.copy(); t.thumbnail((10_000, h))
        thumbs.append(t)
    W = sum(t.width for t in thumbs) + 4 * (len(thumbs) - 1)
    canvas = Image.new("RGB", (W, h + 18), "white")
    x = 0
    d = ImageDraw.Draw(canvas)
    for hp, t in zip(hops, thumbs):
        canvas.paste(t, (x, 18)); d.text((x + 2, 2), f"k={hp.k} {hp.meta['op'][:4]}", fill="black"); x += t.width + 4
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="results/demo_chain")
    ap.add_argument("--max", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)
    files = []
    for a in args.images:
        p = Path(a)
        files += sorted(q for q in p.rglob("*") if q.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}) if p.is_dir() else [p]
    files = files[: args.max]
    cfg = SimulatorConfig(platforms=load_platforms(Path(__file__).resolve().parents[1] / "configs/platforms"), devices=DEFAULT_DEVICES)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, f in enumerate(files):
        x0 = Image.open(f).convert("RGB")
        for name, ops in CHAINS.items():
            hops = apply_chain(x0, ops, cfg, np.random.default_rng(args.seed + i))
            for prev, hp in zip(hops, hops[1:]):
                rows.append({"image": f.name, "chain": name, "hop": hp.k, "op": hp.meta["op"], "w": hp.image.width,
                             "h": hp.image.height, "psnr_vs_orig": psnr(x0, hp.image), "psnr_vs_prev": psnr(content(prev.image), hp.image)})
            if i == 0:
                strip(hops[:6]).save(out / f"example_{name}.jpg", quality=92)
    df = pd.DataFrame(rows)
    df.to_csv(out / "drift.csv", index=False)
    summ = df.replace(np.inf, np.nan).groupby(["chain", "hop"])[["psnr_vs_orig", "psnr_vs_prev"]].mean().round(2)
    summ.to_csv(out / "drift_summary.csv")
    print(summ.unstack(0).to_string())
    print("profiles:", {k: v.source for k, v in cfg.platforms.items()})


if __name__ == "__main__":
    main()
