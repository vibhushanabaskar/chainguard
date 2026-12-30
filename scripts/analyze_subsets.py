"""Per-hop results on source subsets, from an eval_baselines.py output folder (scores.csv + thresholds.json).

Subsets (fakes vs reals, AUC/TPR/FPR at the clean threshold):
  all            every test image
  unseen_gen     fakes only from generators no trained detector saw (FLUX.1, SD3) vs all reals
  seen_gen       fakes from SD1.5/SD2/SDXL (ChainGuard's training generators) vs all reals
  nontf_real     all fakes vs reals that are not TrueFake FORLAB (RRDataset reals, own camera)
  strict         unseen_gen fakes vs nontf_real reals (nothing from any training partition)

Usage: python scripts/analyze_subsets.py --res results/main/<run> [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chainguard.eval.metrics import summarize  # noqa: E402

UNSEEN_FAKE = {"truefake_flux1", "truefake_sd3"}
SEEN_FAKE = {"truefake_sd15", "truefake_sd2", "truefake_sdxl"}
TF_REAL = {"truefake_forlab"}

SUBSETS = {
    "all": lambda r: True,
    "unseen_gen": lambda r: r.label01 == 0 or r.src_tag in UNSEEN_FAKE,
    "seen_gen": lambda r: r.label01 == 0 or r.src_tag in SEEN_FAKE,
    "nontf_real": lambda r: r.label01 == 1 or r.src_tag not in TF_REAL,
    "strict": lambda r: (r.label01 == 1 and r.src_tag in UNSEEN_FAKE) or (r.label01 == 0 and r.src_tag not in TF_REAL),
}


def table(sc: pd.DataFrame, thr: dict, n_boot: int) -> pd.DataFrame:
    rows = []
    hop0 = sc[sc["chain"] == "original"]
    for (det, src, chain), g in sc[sc["chain"] != "original"].groupby(["detector", "source", "chain"]):
        g0 = hop0[(hop0["detector"] == det) & hop0["image_id"].isin(g["image_id"])].assign(hop=0, source=src, chain=chain)
        gg = pd.concat([g0, g])
        for name, keep in SUBSETS.items():
            s = gg[gg.apply(keep, axis=1)] if name != "all" else gg
            for hop, h in s.groupby("hop"):
                if h["label01"].nunique() < 2:
                    continue
                rows.append({"detector": det, "source": src, "chain": chain, "subset": name, "hop": int(hop),
                             "n_fake": int(h["label01"].sum()), "n_real": int((1 - h["label01"]).sum()),
                             **summarize(h["label01"].values, h["score"].values, thr[det]["clean"], n_boot=n_boot)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=0)
    a = ap.parse_args()
    res = Path(a.res)
    out = Path(a.out) if a.out else res
    sc = pd.read_csv(res / "scores.csv")
    sc["src_tag"] = sc["src_tag"].where(sc["src_tag"].str.startswith(("truefake_", "rrdataset", "own_")),
                                        "truefake_" + sc["src_tag"])
    thr = json.loads((res / "thresholds.json").read_text())
    print("test sources:", sc[sc["chain"] == "original"].drop_duplicates("image_id")
          .groupby(["label", "src_tag"]).size().to_dict())
    t = table(sc, thr, a.n_boot)
    t.to_csv(out / "per_hop_subsets.csv", index=False)
    pd.set_option("display.width", 240); pd.set_option("display.max_rows", 500)
    for met in ["auc", "tpr", "fpr"]:
        for sub in ["unseen_gen", "strict"]:
            print(f"\n{met.upper()} per hop, subset {sub}:")
            print(t[t["subset"] == sub].pivot_table(index=["detector", "source", "chain"], columns="hop",
                                                    values=met).round(3).to_string())
    print("wrote", out / "per_hop_subsets.csv")


if __name__ == "__main__":
    main()
