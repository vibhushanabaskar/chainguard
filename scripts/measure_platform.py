"""Measure what each hop of a ForwardChain chain did to the images.

Usage:
  python scripts/measure_platform.py --root <forwardchain dir> --chain wa_resend [--out results/platform]
Needs chains/<chain>/matched.csv (run scripts/match_received.py first) and chains/<chain>/chain.yaml.

Outputs (in --out):
  <chain>_per_image.csv   one row per (image, hop): size, scale vs previous hop, JPEG quality, subsampling,
                          file identical to previous hop? (detects apps that forward without re-encoding)
  <chain>_per_hop.csv     summary per hop: platform/op, median max side, quality distribution, subsampling,
                          share of files unchanged from the previous hop
  <chain>_tables.json     most common quantization tables per hop (used directly by the simulator)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chainguard.simulator.measure import measure  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--out", default="results/platform")
    args = ap.parse_args()

    root = Path(args.root)
    chain_dir = root / "chains" / args.chain
    cfg = yaml.safe_load((chain_dir / "chain.yaml").read_text(encoding="utf-8"))
    hop_ops = {int(h["hop"]): h["op"] for h in cfg["hops"]}
    matched = pd.read_csv(chain_dir / "matched.csv")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # hop 0 = originals
    origs = {p.stem: p for p in (root / "originals").iterdir() if p.is_file()}
    recs, tables = [], {}
    prev = {}
    for iid, p in origs.items():
        m = measure(p); prev[iid] = m
        recs.append({"chain": args.chain, "hop": 0, "op": "original", "image_id": iid, **m.row(),
                     "scale_vs_prev": 1.0, "identical_to_prev": False})
    for hop in sorted(matched["hop"].unique()):
        cur = {}
        tab_counter = Counter()
        for _, r in matched[matched["hop"] == hop].iterrows():
            m = measure(chain_dir / f"hop{hop}" / r["received_file"])
            cur[r["image_id"]] = m
            p = prev.get(r["image_id"])
            recs.append({
                "chain": args.chain, "hop": int(hop), "op": hop_ops.get(int(hop), "?"), "image_id": r["image_id"], **m.row(),
                "scale_vs_prev": round(m.max_side / p.max_side, 4) if p else None,
                "identical_to_prev": bool(p and p.md5 == m.md5),
                "match_needs_check": bool(r["needs_check"]),
            })
            if m.luma_table:
                tab_counter[json.dumps([m.luma_table, m.chroma_table])] += 1
        tables[int(hop)] = [{"count": c, "luma": json.loads(k)[0], "chroma": json.loads(k)[1]} for k, c in tab_counter.most_common(3)]
        prev = cur

    df = pd.DataFrame(recs)
    df.to_csv(out / f"{args.chain}_per_image.csv", index=False)
    summ = df.groupby(["hop", "op"]).agg(
        n=("image_id", "count"),
        format=("format", lambda s: ",".join(f"{k}:{v}" for k, v in Counter(s).items())),
        max_side_median=("max_side", "median"),
        max_side_max=("max_side", "max"),
        quality_median=("jpeg_quality", "median"),
        quality_min=("jpeg_quality", "min"),
        quality_max=("jpeg_quality", "max"),
        table_err_median=("luma_table_err", "median"),
        subsampling=("subsampling", lambda s: ",".join(f"{k}:{v}" for k, v in Counter(s.dropna()).items())),
        scale_vs_prev_median=("scale_vs_prev", "median"),
        identical_to_prev=("identical_to_prev", "mean"),
        exif_kept=("has_exif", "mean"),
        bytes_median=("bytes", "median"),
    ).reset_index()
    summ.to_csv(out / f"{args.chain}_per_hop.csv", index=False)
    (out / f"{args.chain}_tables.json").write_text(json.dumps(tables, indent=1))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ)
    print("wrote", out)


if __name__ == "__main__":
    main()
