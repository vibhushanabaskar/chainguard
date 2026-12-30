"""Per-hop evaluation of published pretrained detectors on ForwardChain (notebook 06).

Sources of test copies (ForwardChain TEST split only; duplicates fc_0260/fc_0262 skipped):
  real   the phone copies, hop 0 (original) to hop 5 (3 for wa_forward), all four chains;
  sim    the calibrated simulator from the same test originals to hop K (default 10), on the routes of
         wa_resend, mixed and screenshot repeated cyclically, plus 'random' chains with the training op mix.
Thresholds: 'native' = the detector's own (logit 0, P(fake) 0.5); 'clean' = fixed beforehand so that 5% of the
CALIBRATION-split real originals (hop 0) are flagged (the test images never set a threshold).

Usage:
  python scripts/eval_baselines.py --root <forwardchain dir> --weights <dir with fc_weights.pth, NPR.pth, best.pt>
      --out <dir> [--detectors univfd npr truefake_r50] [--k 10] [--max N] [--device cuda] [--n-boot 1000]
Writes scores.csv (one row per detector and copy), per_hop.csv (metrics + 95% CI), half_life.csv, fig_<det>.png.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
import torch  # noqa: E402

from chainguard.eval.calibration import CHAIN_OPS, load_rgb, simulate_real_chain  # noqa: E402
from chainguard.eval.metrics import half_life, summarize  # noqa: E402
from chainguard.models.baselines import DETECTORS  # noqa: E402
from chainguard.simulator.chain import sample_chain  # noqa: E402
from chainguard.simulator.profiles import MEASURED_DEVICES, SimulatorConfig, load_platforms  # noqa: E402

SKIP = {"fc_0260", "fc_0262"}
WEIGHT_FILES = {"univfd": "fc_weights.pth", "npr": "NPR.pth", "truefake_r50": "best.pt"}
SIM_ROUTES = ["wa_resend", "mixed", "screenshot", "random"]
SEEN_BY = {"truefake_r50": {"truefake_forlab", "truefake_sdxl"}}   # sources in that detector's training partitions


def copies_for(m, root: Path, recv: dict, cfg: SimulatorConfig, K: int, seed: int):
    """Yield (source, chain, hop, PIL image) for one test image."""
    orig = load_rgb(root / "originals" / m.orig_file)
    yield "real", "original", 0, orig
    for chain in CHAIN_OPS:
        if not getattr(m, f"in_{chain}"):
            continue
        for k in range(1, len(CHAIN_OPS[chain]) + 1):
            f = recv[chain].get((k, m.image_id))
            p = root / "chains" / chain / f"hop{k}" / f if isinstance(f, str) else None
            if p is None or not p.exists():
                break
            yield "real", chain, k, load_rgb(p)
    num = int(m.image_id[3:])
    for j, route in enumerate(SIM_ROUTES):
        rng = np.random.default_rng([seed, num, j])
        if route == "random":
            for h in sample_chain(orig, cfg, rng, k=K)[1:]:
                yield "sim", route, h.k, h.image
        else:
            for k, c in enumerate(simulate_real_chain(orig, route, cfg, rng, k=K), start=1):
                yield "sim", route, k, c.stored


@torch.no_grad()
def score(models: dict, img, device, extras: dict | None = None) -> dict:
    """Score per model; for trained ChainGuard checkpoints also fills extras[name] = {hop_pred, shot_prob}."""
    out = {}
    for name, mdl in models.items():
        x = mdl.preprocess(img)[None].to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            if hasattr(mdl, "predict"):
                logit, ex = mdl.predict(x)
                if extras is not None:
                    extras[name] = {k: float(v.float().item()) for k, v in ex.items()}
            else:
                logit = mdl(x)
            out[name] = float(logit.float().item())
    return out


def per_hop_table(sc: pd.DataFrame, thr: dict, n_boot: int) -> pd.DataFrame:
    rows = []
    hop0 = sc[(sc["chain"] == "original")]
    for (det, src, chain), g in sc[sc["chain"] != "original"].groupby(["detector", "source", "chain"]):
        g0 = hop0[(hop0["detector"] == det) & hop0["image_id"].isin(g["image_id"])].assign(hop=0, source=src, chain=chain)
        for subset in ["all", "unseen"] if det in SEEN_BY else ["all"]:
            gg = pd.concat([g0, g])
            if subset == "unseen":
                gg = gg[~gg["src_tag"].isin(SEEN_BY[det])]
            for hop, h in gg.groupby("hop"):
                for tname, t in thr[det].items():
                    rows.append({"detector": det, "source": src, "chain": chain, "subset": subset, "hop": int(hop),
                                 "threshold": tname, "thr": t,
                                 **summarize(h["label01"].values, h["score"].values, t,
                                             n_boot=n_boot if tname == "clean" else 0)})
    return pd.DataFrame(rows)


def figure(ph: pd.DataFrame, det: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = ph[(ph["detector"] == det) & (ph["subset"] == "all") & (ph["threshold"] == "clean")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for (src, chain), g in d.groupby(["source", "chain"]):
        g = g.sort_values("hop")
        style = "-o" if src == "real" else "--s"
        for a, met in zip(ax, ["auc", "tpr", "fpr"]):
            a.plot(g["hop"], g[met], style, ms=4, label=f"{src}:{chain}")
    for a, met in zip(ax, ["AUC", "TPR on fakes (clean threshold)", "FPR on real (clean threshold)"]):
        a.set_title(met); a.set_xlabel("hop"); a.grid(alpha=.3)
    ax[0].axhline(0.75, color="k", lw=.8, ls=":"); ax[0].legend(fontsize=7)
    fig.suptitle(det); fig.tight_layout(); fig.savefig(out / f"fig_{det}.png", dpi=130); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--detectors", nargs="*", default=list(DETECTORS))
    ap.add_argument("--checkpoints", nargs="*", default=[], help="name=path of train.py checkpoints (final.pt)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", default=None, help="earlier output dir: keep its rows for detectors not re-run")
    ap.add_argument("--cal-chains", action="store_true",
                    help="also score the real and simulated chains of the calibration real photos (cal_scores.csv), "
                         "used to fit hop-conditioned thresholds (scripts/hop_threshold.py)")
    a = ap.parse_args()
    root, out, wdir = Path(a.root), Path(a.out), Path(a.weights)
    out.mkdir(parents=True, exist_ok=True)

    models = {}
    for d in a.detectors:
        kw = {"fc_weights": str(wdir / WEIGHT_FILES[d])} if d == "univfd" else {"weights": str(wdir / WEIGHT_FILES[d])}
        models[d] = DETECTORS[d](**kw).eval().to(a.device)
        print("loaded", d, flush=True)
    from chainguard.models.baselines import TrainedChainGuard
    for spec in a.checkpoints:
        name, path = spec.split("=", 1)
        models[name] = TrainedChainGuard(path, name).eval().to(a.device)
        print("loaded", name, "from", path, flush=True)
    cfg = SimulatorConfig(platforms=load_platforms(Path(__file__).resolve().parents[1] / "configs/platforms"),
                          devices=MEASURED_DEVICES)

    man = pd.read_csv(root / "manifest.csv")
    man = man[~man["image_id"].isin(SKIP)]
    recv = {}
    for chain in CHAIN_OPS:
        mt = pd.read_csv(root / "chains" / chain / "matched.csv")
        recv[chain] = {(int(r.hop), r.image_id): r.received_file for r in mt.itertuples()}

    # thresholds fixed on the calibration split (real originals only)
    cal_real = man[(man["split"] == "calibration") & (man["label"] == "real")]
    cal_scores = {d: [] for d in models}
    for m in cal_real.itertuples():
        for d, v in score(models, load_rgb(root / "originals" / m.orig_file), a.device).items():
            cal_scores[d].append(v)
    thr = {d: {"native": 0.0, "clean": float(np.quantile(v, 0.95))} for d, v in cal_scores.items()}
    print("thresholds:", {d: {k: round(v, 3) for k, v in t.items()} for d, t in thr.items()}, flush=True)

    if a.cal_chains:                                     # calibration split only: never test images
        crow, t0 = [], time.time()
        for m in cal_real.itertuples():
            for src, chain, hop, img in copies_for(m, root, recv, cfg, a.k, a.seed):
                ex = {}
                for d, v in score(models, img, a.device, ex).items():
                    crow.append({"detector": d, "source": src, "chain": chain, "hop": hop, "image_id": m.image_id,
                                 "src_tag": m.source, "score": v, **ex.get(d, {})})
        pd.DataFrame(crow).to_csv(out / "cal_scores.csv", index=False)
        print(f"calibration chains: {len(crow)} scores from {len(cal_real)} real photos, {time.time() - t0:.0f}s", flush=True)

    test = man[man["split"] == "test"]
    if a.max:
        test = pd.concat([test[test["label"] == "real"].head(a.max // 2), test[test["label"] == "fake"].head(a.max - a.max // 2)])
    rows, t0 = [], time.time()
    for i, m in enumerate(test.itertuples()):
        for src, chain, hop, img in copies_for(m, root, recv, cfg, a.k, a.seed):
            ex = {}
            for d, v in score(models, img, a.device, ex).items():
                rows.append({"detector": d, "source": src, "chain": chain, "hop": hop, "image_id": m.image_id,
                             "label": m.label, "label01": int(m.label == "fake"), "group": m.group,
                             "src_tag": m.source, "score": v, **ex.get(d, {})})
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(test)} images, {time.time() - t0:.0f}s", flush=True)
    sc = pd.DataFrame(rows)
    ph = per_hop_table(sc, thr, a.n_boot)
    if a.merge:                                          # replace only the re-run detectors in an earlier result
        old = Path(a.merge)
        keep = lambda d: d[~d["detector"].isin(list(models))]
        sc = pd.concat([keep(pd.read_csv(old / "scores.csv")), sc], ignore_index=True)
        ph = pd.concat([keep(pd.read_csv(old / "per_hop.csv")), ph], ignore_index=True)
        for d in ph["detector"].unique():
            if d not in thr:
                t = ph[ph["detector"] == d].groupby("threshold")["thr"].first().to_dict()
                thr[d] = t
        models = {d: None for d in ph["detector"].unique()}
    sc.to_csv(out / "scores.csv", index=False)
    import json
    (out / "thresholds.json").write_text(json.dumps(thr, indent=1))
    ph.to_csv(out / "per_hop.csv", index=False)
    hl = (ph[ph["threshold"] == "clean"].groupby(["detector", "source", "chain", "subset"])
          .apply(lambda g: half_life(g[["hop", "auc"]]), include_groups=False).rename("half_life").reset_index())
    hl.to_csv(out / "half_life.csv", index=False)
    for d in models:
        figure(ph, d, out)

    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    v = ph[(ph["threshold"] == "clean") & (ph["subset"] == "all")]
    print("\nAUC per hop (rows: detector / source / chain):")
    print(v.pivot_table(index=["detector", "source", "chain"], columns="hop", values="auc").round(3).to_string())
    print("\nFPR on real photos per hop at the clean threshold:")
    print(v.pivot_table(index=["detector", "source", "chain"], columns="hop", values="fpr").round(3).to_string())
    print("\nTPR on fakes per hop at the clean threshold:")
    print(v.pivot_table(index=["detector", "source", "chain"], columns="hop", values="tpr").round(3).to_string())
    if "truefake_r50" in models:
        u = ph[(ph["detector"] == "truefake_r50") & (ph["threshold"] == "clean") & (ph["subset"] == "unseen")]
        print("\ntruefake_r50 without its training sources (FORLAB, SDXL), AUC:")
        print(u.pivot_table(index=["source", "chain"], columns="hop", values="auc").round(3).to_string())
    print("\nforwarding half-life (first hop with AUC < 0.75; NaN = never):")
    print(hl.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
