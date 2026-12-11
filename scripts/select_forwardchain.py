"""Pick the 300 ForwardChain originals from the sampled pools + our own photos, assign ids, the
calibration/test split and chain membership, and lay out the folders for the phones.

Usage:
  python scripts/select_forwardchain.py --pool /content/fc_pool --own <own photos dir> --out <forwardchain dir>
       [--config configs/forwardchain.yaml] [--exclude rejects.txt] [--allow-fewer-own]
Writes into --out:
  originals/fc_XXXX.<ext>      original bytes, never re-encoded (hop 0)
  manifest.csv                 one row per image: id, label, group, source, size, split, chain flags
  to_phone/<chain>/            copies of the images to forward in that chain (copy this folder to phone A)
  chains/<chain>/chain.yaml    metadata template to fill in while forwarding
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

try:  # iPhone photos are often .heic; Pillow needs this plugin to read them
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
CHAIN_HOPS = {
    "wa_resend": ["whatsapp"] * 5,
    "wa_forward": ["whatsapp"] * 3,
    "mixed": ["whatsapp", "instagram", "telegram", "whatsapp", "telegram"],
    "screenshot": ["whatsapp", "screenshot", "whatsapp", "screenshot", "whatsapp"],
}


def load_pool(pool: Path) -> pd.DataFrame:
    frames = []
    for m in pool.rglob("manifest.csv"):
        df = pd.read_csv(m); df["path"] = [str(m.parent / f) for f in df["file"]]; frames.append(df)
    if not frames:
        sys.exit(f"no manifest.csv under {pool}")
    return pd.concat(frames, ignore_index=True)


def stratified_take(df: pd.DataFrame, n: int, by: str, rng: random.Random) -> list[str]:
    """n image ids spread over the `by` groups in proportion to their size (largest remainder)."""
    sizes = df.groupby(by).size()
    raw = sizes / sizes.sum() * n
    take = raw.astype(int)
    for g in (raw - take).sort_values(ascending=False).index[: n - take.sum()]:
        take[g] += 1
    ids = []
    for g, k in take.items():
        pool = sorted(df[df[by] == g]["image_id"])
        ids += rng.sample(pool, int(k))
    return ids


def chain_yaml(chain: str, n: int) -> str:
    hops = "\n".join(f"  - {{hop: {i}, op: {op}, from: {'A' if i % 2 else 'B'}, to: {'B' if i % 2 else 'A'}, "
                     f"method: {'screenshot' if op == 'screenshot' else ('forward' if chain == 'wa_forward' and i > 1 else 'resend')}, date: }}"
                     for i, op in enumerate(CHAIN_HOPS[chain], start=1))
    return (f"chain_id: {chain}\nn_images: {n}\nphones:\n  A: {{model: , os: , whatsapp: , instagram: , telegram: }}\n"
            f"  B: {{model: , os: , whatsapp: , instagram: , telegram: }}\nsettings:\n  whatsapp_upload_quality: standard\n"
            f"  telegram_send_as: photo\nhops:\n{hops}\nnotes: \"\"\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--own")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/forwardchain.yaml"))
    ap.add_argument("--exclude", help="text file with pool file names to skip (e.g. images with text/watermarks)")
    ap.add_argument("--allow-fewer-own", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    rng = random.Random(cfg["seed"])
    pool = load_pool(Path(a.pool))
    if a.exclude:
        bad = {l.split("#")[0].strip() for l in open(a.exclude, encoding="utf-8")} - {""}
        pool = pool[~pool["file"].isin(bad)]

    rows = []
    for group, g in cfg["groups"].items():
        for tag, k in g.get("tags", {}).items():
            cand = sorted(pool[pool["tag"] == tag]["path"])
            if len(cand) < k:
                sys.exit(f"pool has only {len(cand)} images for {tag}, need {k}")
            for p in rng.sample(cand, k):
                r = pool[pool["path"] == p].iloc[0]
                rows.append({"label": g["label"], "group": group, "source": tag, "source_archive": r["archive"],
                             "source_member": r["member"], "src_path": p})
    rng.shuffle(rows)                                    # ids don't reveal label/source
    own_need = next((g["own"] for g in cfg["groups"].values() if "own" in g), 0)
    own_files = sorted(p for p in Path(a.own).iterdir() if p.suffix.lower() in IMG_EXT) if a.own else []
    if len(own_files) < own_need and not a.allow_fewer_own:
        sys.exit(f"need {own_need} own photos, found {len(own_files)} (use --allow-fewer-own to preview)")
    own_group = next((k for k, g in cfg["groups"].items() if "own" in g), None)
    for p in own_files[:own_need]:
        rows.append({"label": "real", "group": own_group, "source": "own_camera", "source_archive": "",
                     "source_member": p.name, "src_path": str(p)})

    out = Path(a.out); (out / "originals").mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows, start=1):
        r["image_id"] = f"fc_{i:04d}"
        src = Path(r["src_path"])
        dst = out / "originals" / f"{r['image_id']}{src.suffix.lower()}"
        shutil.copyfile(src, dst)                        # byte copy: hop 0 stays untouched
        r["orig_file"] = dst.name
        with Image.open(dst) as im:
            r["width"], r["height"], r["format"] = im.width, im.height, im.format
    df = pd.DataFrame(rows)

    calib = set(stratified_take(df, round(len(df) * cfg["calibration_fraction"]), "group", rng))
    df["split"] = ["calibration" if i in calib else "test" for i in df["image_id"]]
    for chain, n in cfg["chains"].items():
        if n == "all":
            members = set(df["image_id"])
        else:
            members = set()
            for lab in ("real", "fake"):
                members |= set(stratified_take(df[df["label"] == lab], n // 2, "group", rng))
        df[f"in_{chain}"] = df["image_id"].isin(members)
        dest = out / "to_phone" / chain; dest.mkdir(parents=True, exist_ok=True)
        for f in df[df[f"in_{chain}"]]["orig_file"]:
            shutil.copyfile(out / "originals" / f, dest / f)
        cdir = out / "chains" / chain; cdir.mkdir(parents=True, exist_ok=True)
        if not (cdir / "chain.yaml").exists():
            (cdir / "chain.yaml").write_text(chain_yaml(chain, len(members)), encoding="utf-8")

    df.drop(columns=["src_path"]).to_csv(out / "manifest.csv", index=False)
    print(df.groupby(["group", "split"]).size().unstack(fill_value=0))
    print("chain sizes:", {c: int(df[f"in_{c}"].sum()) for c in cfg["chains"]},
          "| real share:", {c: round(df[df[f'in_{c}']]['label'].eq('real').mean(), 2) for c in cfg["chains"]})
    print("formats:", df.groupby("label")["format"].value_counts().to_dict())


if __name__ == "__main__":
    main()
