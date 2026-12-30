"""TrueFake paired subset (D13) as a training source (D17).

Layout written by scripts/truefake_paired_subset.py (notebook 02):
  <dir>/manifest_<category>.csv   columns: category, presocial_member, shard, facebook_member, telegram_member, ...
  <dir>/presocial_<category>_NNN.tar   uncompressed tar shards with the pre-share originals
Categories: Real_FORLAB, Real_FFHQ, Fake_StableDiffusion1.5, Fake_StableDiffusion2, Fake_StableDiffusionXL,
Fake_StableDiffusion3, Fake_FLUX.1, Fake_StyleGAN, Fake_StyleGAN2, Fake_StyleGAN3.

Reading: each shard is indexed once (member -> byte offset, size) and members are read by seek, so a DataLoader
worker never scans a tar. The index is cached as <dir>/_index_<shard>.json.

Splits: deterministic by a hash of the member name (no RNG state involved), `val_fraction` to validation.
ForwardChain source images (D14) are removed from both splits.
"""
from __future__ import annotations

import csv
import hashlib
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

TRAIN_CATEGORIES = {"Real_FORLAB": 0, "Real_FFHQ": 0,
                    "Fake_StableDiffusion1.5": 1, "Fake_StableDiffusion2": 1, "Fake_StableDiffusionXL": 1}
HELDOUT_CATEGORIES = {"Fake_FLUX.1": 1, "Fake_StableDiffusion3": 1,
                      "Fake_StyleGAN": 1, "Fake_StyleGAN2": 1, "Fake_StyleGAN3": 1}


@dataclass(frozen=True)
class Item:
    category: str
    label: int          # 1 = fake
    member: str
    shard: str
    offset: int
    size: int


def split_of(member: str, val_fraction: float) -> str:
    h = int(hashlib.md5(member.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_fraction else "train"


def index_shard(path: Path) -> dict:
    cache = path.parent / f"_index_{path.stem}.json"
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return json.loads(cache.read_text())
    idx = {}
    with tarfile.open(path, "r:") as tf:
        for m in tf:
            if m.isfile():
                idx[m.name] = [m.offset_data, m.size]
    try:
        cache.write_text(json.dumps(idx))
    except OSError:
        pass
    return idx


def load_items(root: str | Path, categories: dict[str, int], split: str, val_fraction: float = 0.1,
               exclude_members: set[str] | None = None, max_per_category: int | None = None) -> list[Item]:
    """Items of the given categories and split ('train' / 'val' / 'all'), sorted for determinism."""
    root = Path(root)
    exclude_members = exclude_members or set()
    items, shard_idx = [], {}
    for cat, label in categories.items():
        man = root / f"manifest_{cat}.csv"
        if not man.exists():
            raise FileNotFoundError(f"{man} missing: is the paired subset (notebook 02) complete for {cat}?")
        with open(man, newline="", encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: r["presocial_member"])
        n = 0
        for r in rows:
            m = r["presocial_member"]
            if m in exclude_members or (split != "all" and split_of(m, val_fraction) != split):
                continue
            if r["shard"] not in shard_idx:
                shard_idx[r["shard"]] = index_shard(root / r["shard"])
            off, size = shard_idx[r["shard"]][m]
            items.append(Item(cat, label, m, r["shard"], off, size))
            n += 1
            if max_per_category and n >= max_per_category:
                break
    return items


def read_bytes(root: str | Path, item: Item) -> bytes:
    with open(Path(root) / item.shard, "rb") as f:
        f.seek(item.offset)
        return f.read(item.size)


def forwardchain_members(manifest_csv: str | Path) -> set[str]:
    """TrueFake members used as ForwardChain originals (excluded from training/validation, D14)."""
    out = set()
    with open(manifest_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r.get("source", "")).startswith("truefake") and r.get("source_member"):
                out.add(r["source_member"])
    return out
