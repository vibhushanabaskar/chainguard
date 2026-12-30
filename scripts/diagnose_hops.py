"""Hop-by-hop check of the calibrated simulator against the real ForwardChain copies (notebook 05, part B).

Each platform hop is tested on its own: the simulator's op for hop k is applied to the REAL copy of hop k-1
(hop 1: the original) and the result is compared with the real copy of hop k. Errors therefore do not pile up
over hops, and a gap points at one op. Screenshot and forward hops are skipped (geometry / identity, checked in
validate_simulator.py).

Two extra tests:
  colour   for hop 1, the original is read either as stored (raw values) or converted from its embedded colour
           profile (Display P3, Adobe RGB, ...) to sRGB, which is what the apps send. The closer one tells which
           the platforms do.
  quality  for Instagram sent from the vivo (its quality could not be read from the files, because the iPhone
           re-encodes what it receives), the IJG quality is swept and the best match to the real copies reported.

Usage: python scripts/diagnose_hops.py --root <forwardchain dir> --out <dir> [--split calibration] [--max N]
Writes hops.csv (per image and hop), colour.csv, ig_quality.csv and prints the medians.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
from chainguard.eval.calibration import CHAIN_OPS, has_profile, hf_energy, load_rgb, psnr, psnr_y  # noqa: E402
from chainguard.simulator.ops import platform_reencode  # noqa: E402
from chainguard.simulator.profiles import load_platforms  # noqa: E402

SKIP = {"fc_0260", "fc_0262"}                      # byte-identical duplicates of fc_0259 / fc_0261
IG_QUALITIES = list(range(40, 96, 5))


def apply(img, op, plats, rng, ig_quality=None):
    for part in op.split("+"):
        prof = plats[part]
        if part == "instagram_android" and ig_quality is not None:
            prof = dataclasses.replace(prof, quality=ig_quality)
        img, _ = platform_reencode(img, prof, rng)
    return img


def compare(sim, real, inp):
    if sim.size != real.size:
        return {"size_ok": False}
    return {"size_ok": True, "psnr_sim_real": psnr(sim, real), "psnry_sim_real": psnr_y(sim, real),
            "hf_real": hf_energy(real) / max(hf_energy(inp.resize(real.size)), 1e-9),
            "hf_sim": hf_energy(sim) / max(hf_energy(inp.resize(sim.size)), 1e-9)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--max", type=int, default=None)
    ap.add_argument("--chains", nargs="+", default=list(CHAIN_OPS))
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plats = load_platforms(Path(__file__).resolve().parents[1] / "configs/platforms")
    man = pd.read_csv(root / "manifest.csv")
    hops, colour, igq = [], [], []
    for chain in a.chains:
        ops = CHAIN_OPS[chain]
        mem = man[man[f"in_{chain}"] & (man["split"] == a.split) & ~man["image_id"].isin(SKIP)]
        if a.max:
            mem = mem.head(a.max)
        matched = pd.read_csv(root / "chains" / chain / "matched.csv")
        recv = {(int(r.hop), r.image_id): r.received_file for r in matched.itertuples()}
        print(chain, len(mem), flush=True)
        for i, m in enumerate(mem.itertuples()):
            rng = np.random.default_rng(i)
            path0 = root / "originals" / m.orig_file
            prev = {"srgb": load_rgb(path0), "raw": load_rgb(path0, to_srgb=False)}
            for k, op in enumerate(ops, start=1):
                f = recv.get((k, m.image_id))
                p = root / "chains" / chain / f"hop{k}" / f if f else None
                real = load_rgb(p) if p and p.exists() else None
                head = op.split("+")[0]
                if real is not None and not head.startswith("screenshot") and head != "forward" \
                        and not any(o.startswith("screenshot") for o in ops[:k - 1]):
                    sim = apply(prev["srgb"], op, plats, rng)
                    row = {"chain": chain, "image_id": m.image_id, "label": m.label, "hop": k, "op": op,
                           **compare(sim, real, prev["srgb"])}
                    hops.append(row)
                    if k == 1:
                        sim_raw = apply(prev["raw"], op, plats, rng)
                        colour.append({"chain": chain, "image_id": m.image_id, "has_profile": has_profile(path0),
                                       "psnr_srgb": row.get("psnr_sim_real"),
                                       "psnr_raw": psnr(sim_raw, real) if sim_raw.size == real.size else np.nan})
                    if head == "instagram_android":
                        for q in IG_QUALITIES:
                            s = apply(prev["srgb"], op, plats, rng, ig_quality=q)
                            if s.size == real.size:
                                igq.append({"image_id": m.image_id, "quality": q, "psnr_sim_real": psnr(s, real),
                                            "hf_sim": hf_energy(s) / max(hf_energy(prev["srgb"].resize(s.size)), 1e-9),
                                            "hf_real": row.get("hf_real")})
                if real is None:
                    break
                prev = {"srgb": real, "raw": real}
    h, c, q = pd.DataFrame(hops), pd.DataFrame(colour), pd.DataFrame(igq)
    h.to_csv(out / "hops.csv", index=False); c.to_csv(out / "colour.csv", index=False); q.to_csv(out / "ig_quality.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nper hop, simulator op applied to the real previous copy (median; higher PSNR = closer):")
    print(h.groupby(["chain", "hop", "op"]).agg(n=("image_id", "size"), size_ok=("size_ok", "mean"),
          psnr=("psnr_sim_real", "median"), psnr_y=("psnry_sim_real", "median"),
          hf_real=("hf_real", "median"), hf_sim=("hf_sim", "median")).round(3).to_string())
    if len(c):
        print("\nhop 1, original read raw vs converted to sRGB (median PSNR of the simulated to the real copy):")
        print(c.groupby("has_profile").agg(n=("image_id", "size"), srgb=("psnr_srgb", "median"),
              raw=("psnr_raw", "median")).round(2).to_string())
    if len(q):
        print("\nInstagram from the vivo, quality sweep (median):")
        print(q.groupby("quality").agg(psnr=("psnr_sim_real", "median"), hf_sim=("hf_sim", "median"),
              hf_real=("hf_real", "median")).round(3).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
