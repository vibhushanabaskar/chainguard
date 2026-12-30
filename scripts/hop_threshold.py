"""Hop-conditioned decision threshold (HCT) for ChainGuard checkpoints.

A single threshold fixed on clean real photos loses fakes on deep / screenshot chains: the score of every copy drifts
down with the number of hops, real and fake alike (ranking is kept, AUC stays high). ChainGuard already predicts the
sharing state of each copy (expected hop h_hat from the CORAL head, screenshot probability s_hat), so the threshold
is made a function of that predicted state:

    t(h_hat, s_hat) = 95th percentile of real-photo scores in the state cell (round(h_hat), s_hat > 0.5)

fitted only on the calibration real photos and their real + simulated chains (cal_scores.csv from
eval_baselines.py --cal-chains). Cells with fewer than MIN_N real scores borrow the nearest hop bins (same screenshot
state) until MIN_N is reached. Decision: fake if score > t(state). No labels of test images and no fakes are used.

Usage: python scripts/hop_threshold.py --res results/main/<run_id> [--fpr 0.05] [--min-n 40]
Writes per_hop_hct.csv (per hop: fixed clean threshold vs HCT) and hct_cells.json next to the inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chainguard.eval.metrics import summarize  # noqa: E402

K = 10


def state(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(hbin=np.clip(np.rint(df["hop_pred"]), 0, K).astype(int), sbin=(df["shot_prob"] > 0.5).astype(int))


def fit_cells(cal: pd.DataFrame, fpr: float, min_n: int) -> dict:
    """{(hbin, sbin): threshold} from real calibration scores."""
    cal = state(cal)
    cells = {}
    for sb in (0, 1):
        pool_s = cal[cal["sbin"] == sb]
        if len(pool_s) < min_n:                          # too few copies in this screenshot state: use all
            pool_s = cal
        for hb in range(K + 1):
            r = 0
            while True:
                sel = pool_s[(pool_s["hbin"] - hb).abs() <= r]
                if len(sel) >= min_n or r > K:
                    break
                r += 1
            cells[(hb, sb)] = {"thr": float(np.quantile(sel["score"], 1 - fpr)), "n": int(len(sel)), "radius": r}
    return cells


def apply(df: pd.DataFrame, cells: dict) -> np.ndarray:
    d = state(df)
    return np.array([cells[(h, s)]["thr"] for h, s in zip(d["hbin"], d["sbin"])])


def table(sc: pd.DataFrame, fixed: float) -> pd.DataFrame:
    rows = []
    hop0 = sc[sc["chain"] == "original"]
    for (src, chain), g in sc[sc["chain"] != "original"].groupby(["source", "chain"]):
        g0 = hop0[hop0["image_id"].isin(g["image_id"])].assign(hop=0, source=src, chain=chain)
        for hop, h in pd.concat([g0, g]).groupby("hop"):
            y = h["label01"].values
            for name, s, t in [("fixed", h["score"].values, fixed), ("hct", h["margin"].values, 0.0)]:
                r = summarize(y, s, t, n_boot=0)
                rows.append({"source": src, "chain": chain, "hop": int(hop), "rule": name, **r})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--min-n", type=int, default=40)
    a = ap.parse_args()
    res = Path(a.res)
    sc, cal = pd.read_csv(res / "scores.csv"), pd.read_csv(res / "cal_scores.csv")
    thr = json.loads((res / "thresholds.json").read_text())
    out = []
    for det in sorted(cal["detector"].unique()):
        c, s = cal[cal["detector"] == det], sc[sc["detector"] == det].copy()
        if "hop_pred" not in c or c["hop_pred"].isna().all():
            print(det, ": no hop head, skipped"); continue
        cells = fit_cells(c, a.fpr, a.min_n)
        s["margin"] = s["score"].values - apply(s, cells)
        t = table(s, thr[det]["clean"]).assign(detector=det)
        out.append(t)
        (res / "hct_cells.json").write_text(json.dumps({f"{h},{b}": v for (h, b), v in cells.items()}, indent=1))
        pd.set_option("display.width", 240)
        print(f"\n== {det}: fixed clean threshold {thr[det]['clean']:.3f} vs hop-conditioned (HCT)")
        print("thresholds per predicted hop (no screenshot / screenshot):",
              [round(cells[(h, 0)]["thr"], 2) for h in range(K + 1)], [round(cells[(h, 1)]["thr"], 2) for h in range(K + 1)])
        for met in ["tpr", "fpr", "bacc"]:
            if met not in t:
                continue
            print(f"\n{met.upper()}:")
            print(t.pivot_table(index=["source", "chain", "rule"], columns="hop", values=met).round(3).to_string())
    if out:
        pd.concat(out).to_csv(res / "per_hop_hct.csv", index=False)
        print("wrote", res / "per_hop_hct.csv")


if __name__ == "__main__":
    main()
