"""Fit the two simulator steps that the hop-by-hop check (diagnose_hops.py) found off (notebook 05c).

A. WhatsApp hop 1 on the originals it does not reproduce exactly (colour-profile files and size mismatches):
   per image, which colour conversion (none / sRGB perceptual / sRGB relative colorimetric) and which resize
   filter (bilinear / bicubic / lanczos / box), at the real copy's size, gets closest to the real copy.
B. Instagram sent from the vivo (mixed chain, hop 2): the real copies lose fine detail without JPEG blocking,
   so a plain quality setting cannot match them. Grid over a smoothing step before the JPEG
   (Gaussian blur sigma, or downscale by f and back up) x IJG quality, each followed by the iPhone's export;
   reports the closest settings by median PSNR to the real copy and the high-frequency share kept.
Input of each test is the real previous copy (or the original), so only the step under test differs.

Usage: python scripts/fit_hops.py --root <forwardchain dir> --out <dir> [--split calibration] [--max N]
Writes hop1_cases.csv, ig_grid.csv and prints the summaries.
"""
from __future__ import annotations

import argparse
import dataclasses
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageCms, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
from chainguard.eval.calibration import has_profile, hf_energy, load_rgb, psnr, psnr_y  # noqa: E402
from chainguard.simulator.ops import _jpeg_roundtrip, platform_reencode, SUBSAMPLING  # noqa: E402
from chainguard.simulator.profiles import load_platforms  # noqa: E402

SKIP = {"fc_0260", "fc_0262"}
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
FILTERS = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS, "box": Image.BOX}
SIGMAS = [0.0, 0.25, 0.35, 0.5, 0.75, 1.0]
FACTORS = [0.67, 0.75, 0.85, 0.9, 0.95]
QUALITIES = list(range(40, 96, 5))


def read_original(path, intent):
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if intent is not None and icc:
        try:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(io.BytesIO(icc)), SRGB,
                                            renderingIntent=intent, outputMode="RGB")
        except (ImageCms.PyCMSError, OSError):
            pass
    return rgb


def wa_at_size(img, size, filt, prof):
    if img.size != size:
        img = img.resize(size, FILTERS[filt])
    out, _ = _jpeg_roundtrip(img, qtables=prof.qtables, subsampling=SUBSAMPLING[prof.subsampling], optimize=False)
    return out


def part_a(root, man, split, plats, max_n):
    wa = plats["whatsapp"]
    mem = man[man["in_wa_resend"] & (man["split"] == split) & ~man["image_id"].isin(SKIP)]
    if max_n:
        mem = mem.head(max_n)
    recv = {r.image_id: r.received_file for r in pd.read_csv(root / "chains/wa_resend/matched.csv").itertuples()
            if int(r.hop) == 1}
    rows = []
    for i, m in enumerate(mem.itertuples()):
        p0 = root / "originals" / m.orig_file
        f = recv.get(m.image_id)
        if not f or not (root / "chains/wa_resend/hop1" / f).exists():
            continue
        real = load_rgb(root / "chains/wa_resend/hop1" / f, to_srgb=False)
        base = read_original(p0, ImageCms.Intent.PERCEPTUAL)
        sim, _ = platform_reencode(base, wa, np.random.default_rng(0))
        prof = has_profile(p0)
        if sim.size == real.size and psnr(sim, real) > 60 and not prof:
            continue                                     # reproduced exactly: not a case
        r = {"image_id": m.image_id, "format": Image.open(p0).format, "orig_size": base.size, "real_size": real.size,
             "sim_size": sim.size, "has_profile": prof, "psnr_default": psnr(sim, real) if sim.size == real.size else np.nan}
        for cname, intent in [("none", None), ("perceptual", ImageCms.Intent.PERCEPTUAL),
                              ("relative", ImageCms.Intent.RELATIVE_COLORIMETRIC)]:
            o = read_original(p0, intent)
            for fn in FILTERS:
                s = wa_at_size(o, real.size, fn, wa)
                r[f"{cname}/{fn}"] = psnr(s, real)
                r[f"{cname}/{fn}/y"] = psnr_y(s, real)
        rows.append(r)
    return pd.DataFrame(rows)


def part_b(root, man, split, plats, max_n):
    ig, ios = plats["instagram_android"], plats["ios_export"]
    mem = man[man["in_mixed"] & (man["split"] == split) & ~man["image_id"].isin(SKIP)]
    if max_n:
        mem = mem.head(max_n)
    mt = pd.read_csv(root / "chains/mixed/matched.csv")
    recv = {(int(r.hop), r.image_id): r.received_file for r in mt.itertuples()}
    rows = []
    for i, m in enumerate(mem.itertuples()):
        f1, f2 = recv.get((1, m.image_id)), recv.get((2, m.image_id))
        if not f1 or not f2:
            continue
        h1 = load_rgb(root / "chains/mixed/hop1" / f1); h2 = load_rgb(root / "chains/mixed/hop2" / f2)
        hf_in = hf_energy(h1)
        hf_real = hf_energy(h2.resize(h1.size)) / hf_in if h2.size != h1.size else hf_energy(h2) / hf_in
        smooth = [("none", 0, h1)] + [("blur", s, h1.filter(ImageFilter.GaussianBlur(s))) for s in SIGMAS[1:]]
        for fct in FACTORS:
            w, h = h1.size
            smooth.append(("rescale", fct, h1.resize((max(1, round(w * fct)), max(1, round(h * fct))), Image.BILINEAR)
                           .resize(h1.size, Image.BILINEAR)))
        for kind, val, src in smooth:
            for q in QUALITIES:
                s, _ = platform_reencode(src, dataclasses.replace(ig, quality=q), np.random.default_rng(0))
                s, _ = platform_reencode(s, ios, np.random.default_rng(0))
                if s.size != h2.size:
                    continue
                rows.append({"image_id": m.image_id, "smooth": kind, "value": val, "quality": q,
                             "psnr": psnr(s, h2), "psnr_y": psnr_y(s, h2),
                             "hf_sim": hf_energy(s) / hf_in, "hf_real": hf_real})
        print(f"  ig {i + 1}/{len(mem)}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--max", type=int, default=None)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plats = load_platforms(Path(__file__).resolve().parents[1] / "configs/platforms")
    man = pd.read_csv(root / "manifest.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)

    A = part_a(root, man, a.split, plats, a.max)
    A.to_csv(out / "hop1_cases.csv", index=False)
    print(f"\nA. WhatsApp hop 1, originals not reproduced exactly: {len(A)}")
    if len(A):
        print(A[["image_id", "format", "orig_size", "real_size", "sim_size", "has_profile", "psnr_default"]].to_string())
        var = [c for c in A.columns if c.count("/") == 1]
        print("\nmedian PSNR to the real copy per colour handling / resize filter (at the real size):")
        print(A[var].median().sort_values(ascending=False).round(2).to_string())
        print("\nbest variant per image:")
        print(A.assign(best=A[var].idxmax(axis=1), best_psnr=A[var].max(axis=1))[["image_id", "has_profile", "best", "best_psnr"]].to_string())

    B = part_b(root, man, a.split, plats, a.max)
    B.to_csv(out / "ig_grid.csv", index=False)
    if len(B):
        g = B.groupby(["smooth", "value", "quality"]).agg(psnr=("psnr", "median"), psnr_y=("psnr_y", "median"),
                                                           hf_sim=("hf_sim", "median"), hf_real=("hf_real", "median"))
        print(f"\nB. Instagram from the vivo, {B.image_id.nunique()} images: best 15 settings by median PSNR to the real copy")
        print(g.sort_values("psnr", ascending=False).head(15).round(3).to_string())
        print("\nbest quality per smoothing step:")
        print(g.reset_index().sort_values("psnr", ascending=False).groupby(["smooth", "value"]).head(1)
              .sort_values("psnr", ascending=False).round(3).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
