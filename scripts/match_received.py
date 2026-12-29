"""Match the renamed files received at every hop of a ForwardChain chain back to their originals.

Usage:
  python scripts/match_received.py --root <forwardchain dir> --chain wa_resend
Writes chains/<chain>/matched.csv with columns:
  chain, hop, received_file, image_id, score, margin, needs_check
and prints a summary per hop. Rows with needs_check=True should be eyeballed before use.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chainguard.datasets.forwardchain import list_images, match  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="forwardchain folder (contains originals/ and chains/)")
    ap.add_argument("--chain", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    originals = list_images(root / "originals")
    man = root / "manifest.csv"
    if man.exists():  # match only against the images that were sent in this chain
        with open(man, encoding="utf-8") as f:
            rows_m = list(csv.DictReader(f))
        col = f"in_{args.chain}"
        if rows_m and col in rows_m[0]:
            keep = {r["orig_file"] for r in rows_m if r[col] == "True"}
            originals = [p for p in originals if p.name in keep]
            print(f"{args.chain}: matching against {len(originals)} originals sent in this chain")
    chain_dir = root / "chains" / args.chain
    hops = sorted((d for d in chain_dir.iterdir() if d.is_dir() and re.fullmatch(r"hop\d+", d.name)),
                  key=lambda d: int(d.name[3:]))
    if not originals or not hops:
        sys.exit(f"nothing to match: {len(originals)} originals, {len(hops)} hop folders")

    ops = {}
    if (chain_dir / "chain.yaml").exists():
        import yaml
        ops = {int(h["hop"]): h["op"] for h in yaml.safe_load((chain_dir / "chain.yaml").read_text(encoding="utf-8"))["hops"]}
    rows = []
    for hop_dir in hops:
        k = int(hop_dir.name[3:])
        trim = any(ops.get(j) == "screenshot" for j in range(1, k + 1))  # bars stay in every copy after a screenshot
        received = list_images(hop_dir)
        if not received:
            print(f"{hop_dir.name}: empty"); continue
        res = match(originals, received, trim_received=trim)
        for r in res:
            rows.append({"chain": args.chain, "hop": int(hop_dir.name[3:]), **r})
        n_check = sum(r["needs_check"] for r in res)
        print(f"{hop_dir.name}: {len(received)} received, {len(res)} matched, {n_check} need a manual check"
              + (f", {len(received) - len(res)} unmatched (more received than originals?)" if len(received) > len(res) else ""))

    out = chain_dir / "matched.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["chain", "hop", "received_file", "original_file", "image_id", "score", "margin", "needs_check"])
        w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
