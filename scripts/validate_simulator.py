"""Validate the calibrated simulator against the real ForwardChain chains (notebook 05).

Usage:
  python scripts/validate_simulator.py --root <forwardchain dir> --out results/calibration
      [--chains wa_resend mixed wa_forward screenshot] [--split calibration] [--max N] [--seed 0]
Needs manifest.csv, originals/, chains/<chain>/matched.csv and chains/<chain>/hop<k>/ (notebook 04 output).
Writes:
  per_image.csv   chain, image_id, label, hop, source (real / calibrated / generic) and the metrics of
                  chainguard.eval.calibration (psnr_orig, psnr_prev, hf_ratio, psnr_real, max_side, bytes)
  summary.csv     median per chain, hop and source
  closeness.csv   per chain and metric: mean absolute gap to the real chain, calibrated vs generic
  fig_<chain>.png real vs simulated curves per hop
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:  # own iPhone photos are .heic
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
from chainguard.eval.calibration import (CHAIN_OPS, copy_metrics, load_rgb, psnr,  # noqa: E402
                                         simulate_generic_chain, simulate_real_chain)
from chainguard.simulator.profiles import MEASURED_DEVICES, SimulatorConfig, load_platforms  # noqa: E402

METRICS = ["psnr_orig", "psnr_prev", "hf_ratio", "max_side"]


def run_chain(root: Path, chain: str, man: pd.DataFrame, split: str, cfg: SimulatorConfig, seed: int,
              max_n: int | None) -> list[dict]:
    members = man[man[f"in_{chain}"] & (man["split"] == split)] if split != "all" else man[man[f"in_{chain}"]]
    if max_n:
        members = members.head(max_n)
    matched = pd.read_csv(root / "chains" / chain / "matched.csv")
    recv = {(int(r.hop), r.image_id): r.received_file for r in matched.itertuples()}
    shot_at = [any(o.startswith("screenshot") for o in CHAIN_OPS[chain][:k]) for k in range(1, len(CHAIN_OPS[chain]) + 1)]
    rows = []
    for i, m in enumerate(members.itertuples()):
        orig = load_rgb(root / "originals" / m.orig_file)
        ref = orig.copy(); ref.thumbnail((2048, 2048), resample=3)   # metrics reference (no copy is larger than 2048 px)
        rng = np.random.default_rng([seed, i])
        real = []
        for k in range(1, len(CHAIN_OPS[chain]) + 1):
            f = recv.get((k, m.image_id))
            p = root / "chains" / chain / f"hop{k}" / f if f else None
            real.append((load_rgb(p), p.stat().st_size) if p and p.exists() else (None, None))
        sources = {
            "real": real,
            "calibrated": [(c.stored, c.nbytes) for c in simulate_real_chain(orig, chain, cfg, rng)],
            "generic": [(c.stored, c.nbytes) for c in simulate_generic_chain(orig, chain, rng)],
        }
        pics, img_rows = {}, []
        for src, copies in sources.items():
            prev = None
            for k, (img, nbytes) in enumerate(copies, start=1):
                if img is None:
                    prev = None; continue
                met, pic = copy_metrics(img, ref, prev, shot_at[k - 1])
                pics[(src, k)] = pic
                img_rows.append({"chain": chain, "image_id": m.image_id, "label": m.label, "group": m.group, "hop": k,
                             "op": CHAIN_OPS[chain][k - 1], "source": src, "max_side": max(img.size),
                             "bytes": nbytes, **met})
                prev = pic
        for r in img_rows:
            if r["source"] != "real" and ("real", r["hop"]) in pics:
                r["psnr_real"] = psnr(pics[("real", r["hop"])], pics[(r["source"], r["hop"])])
        rows += img_rows
        if (i + 1) % 10 == 0:
            print(f"  {chain}: {i + 1}/{len(members)}", flush=True)
    return rows


def figure(summ: pd.DataFrame, chain: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summ[summ["chain"] == chain]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    titles = {"psnr_orig": "PSNR vs original (dB)", "psnr_prev": "PSNR vs previous hop (dB)",
              "hf_ratio": "high-frequency energy kept"}
    style = {"real": ("black", "o", "-"), "calibrated": ("tab:blue", "s", "--"), "generic": ("tab:gray", "^", ":")}
    for a, met in zip(ax, titles):
        for src, (c, mk, ls) in style.items():
            t = s[s["source"] == src].sort_values("hop")
            a.plot(t["hop"], t[met], color=c, marker=mk, linestyle=ls, label=src)
        a.set_title(titles[met], fontsize=10); a.set_xlabel("hop"); a.set_xticks(sorted(s["hop"].unique()))
        if met.startswith("psnr"):
            a.set_ylim(top=min(a.get_ylim()[1], 60))          # identical copies are scored 99 dB
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{chain}: {' > '.join(CHAIN_OPS[chain])}", fontsize=9)
    fig.tight_layout(); fig.savefig(out / f"fig_{chain}.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--chains", nargs="+", default=list(CHAIN_OPS))
    ap.add_argument("--split", default="calibration", help="calibration | test | all")
    ap.add_argument("--max", type=int, default=None, help="images per chain (dev runs)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SimulatorConfig(platforms=load_platforms(Path(__file__).resolve().parents[1] / "configs/platforms"),
                          devices=MEASURED_DEVICES)
    print("profiles:", {k: v.source for k, v in cfg.platforms.items()})
    man = pd.read_csv(root / "manifest.csv")
    # byte-identical originals (own photos added twice) are counted once (docs/data.md)
    man = man[~man["image_id"].isin(["fc_0260", "fc_0262"])]
    rows = []
    for chain in a.chains:
        print(chain, flush=True)
        rows += run_chain(root, chain, man, a.split, cfg, a.seed, a.max)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image.csv", index=False)
    summ = df.groupby(["chain", "hop", "op", "source"])[METRICS + ["psnr_real", "bytes"]].median().reset_index()
    summ["n"] = df.groupby(["chain", "hop", "op", "source"]).size().values
    summ.to_csv(out / "summary.csv", index=False)
    gaps = []
    for chain in a.chains:
        s = summ[summ["chain"] == chain].set_index(["hop", "source"])
        for met in METRICS:
            for src in ("calibrated", "generic"):
                diff = [abs(s.loc[(h, src), met] - s.loc[(h, "real"), met]) for h in sorted(set(s.index.get_level_values(0)))
                        if (h, src) in s.index and (h, "real") in s.index and pd.notna(s.loc[(h, "real"), met])
                        and pd.notna(s.loc[(h, src), met])]
                gaps.append({"chain": chain, "metric": met, "source": src, "mean_abs_gap": float(np.mean(diff)) if diff else np.nan})
        figure(summ, chain, out)
    g = pd.DataFrame(gaps).pivot_table(index=["chain", "metric"], columns="source", values="mean_abs_gap").reset_index()
    pr = df[df["source"] != "real"].groupby(["chain", "source"])["psnr_real"].median().unstack()
    g.to_csv(out / "closeness.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print("\nmedian per hop:\n", summ.pivot_table(index=["chain", "hop"], columns="source", values=["psnr_orig", "psnr_prev"]))
        print("\nmean absolute gap to the real chain (smaller = closer):\n", g)
        print("\nmedian PSNR between simulated and real copy of the same hop (higher = closer):\n", pr)
    print("wrote", out)


if __name__ == "__main__":
    main()
