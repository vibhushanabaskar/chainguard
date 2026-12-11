"""Sample images out of a (huge) .tar / .tar.gz archive without extracting it.

A gzip tar can only be read front to back, so random sampling over the whole archive means reading all of it
(e.g. 164 GB). Instead we reservoir-sample `n` images uniformly from the first `scan` image members and stop
reading there. Documented bias: only the start of the archive is sampled. Use --filter to restrict to a
sub-folder (e.g. only real images) and a larger --scan to spread the sample.

Usage:
  python scripts/sample_from_tars.py --archive X.tar.gz --n 50 --out /content/pool/flux --tag truefake_flux1
  python scripts/sample_from_tars.py --archive X.tar.gz --peek 40     # print the first 40 member names + folder counts
Writes the images (original bytes, never re-encoded) and <out>/manifest.csv:
  tag, archive, member, file, bytes, width, height, format
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import tarfile
from collections import Counter
from pathlib import Path

from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def iter_images(archive: str, pattern: str | None):
    rx = re.compile(pattern) if pattern else None
    with tarfile.open(archive, mode="r|*") as tf:  # streaming mode: sequential read, no index needed
        for m in tf:
            if m.isfile() and m.name.lower().endswith(IMG_EXT) and (rx is None or rx.search(m.name)):
                yield tf, m


def peek(archive: str, k: int, pattern: str | None, depth_scan: int = 2000) -> None:
    folders, shown = Counter(), 0
    for i, (_, m) in enumerate(iter_images(archive, pattern)):
        if shown < k:
            print(" ", m.name, m.size); shown += 1
        folders[str(Path(m.name).parent)] += 1
        if i + 1 >= depth_scan:
            break
    print(f"folders among the first {sum(folders.values())} images:")
    for f, c in folders.most_common(20):
        print(f"  {c:6d}  {f}")


def sample(archive: str, n: int, scan: int, out: Path, tag: str, seed: int, pattern: str | None) -> list[dict]:
    rng = random.Random(seed)
    tmp = out / "_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    reservoir: list[tuple[str, Path]] = []
    seen = 0
    for tf, m in iter_images(archive, pattern):
        seen += 1
        slot = len(reservoir) if len(reservoir) < n else rng.randrange(seen)
        if slot < n:
            p = tmp / f"{seen:09d}{Path(m.name).suffix.lower()}"
            with tf.extractfile(m) as src, open(p, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if slot < len(reservoir):
                reservoir[slot][1].unlink(missing_ok=True)
                reservoir[slot] = (m.name, p)
            else:
                reservoir.append((m.name, p))
        if seen >= scan:
            break
    rows = []
    for j, (member, p) in enumerate(sorted(reservoir)):
        dst = out / f"{tag}_{j:04d}{p.suffix}"
        p.replace(dst)
        try:
            with Image.open(dst) as im:
                w, h, fmt = im.width, im.height, im.format
        except Exception:
            w = h = fmt = None
        rows.append({"tag": tag, "archive": Path(archive).name, "member": member, "file": dst.name,
                     "bytes": dst.stat().st_size, "width": w, "height": h, "format": fmt})
    shutil.rmtree(tmp, ignore_errors=True)
    new = not (out / "manifest.csv").exists()
    with open(out / "manifest.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["tag"])
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"{tag}: sampled {len(rows)} of the first {seen} images in {Path(archive).name}")
    return rows


def subject_of(member: str) -> str:
    """Subject folder of a TrueFake pre-share member: PreSocial/Fake/<gen>/<subject>/x.png -> <subject>.
    Members without a subject folder (e.g. PreSocial/Real/FORLAB/x.jpg) return ''."""
    parts = member.split("/")
    return parts[3] if len(parts) >= 5 else ""


def sample_from_paired(manifest: Path, shard_dir: Path, n: int, out: Path, tag: str, seed: int,
                       subjects: str | None = None) -> list[dict]:
    """Sample `n` images from the TrueFake paired subset (notebook 02), spread evenly over subject folders.

    The subset covers every subject folder of the archive (unlike reading the start of a .tar.gz), so the sample
    is not limited to the first folder. `subjects` is a regex on the subject folder name (case-insensitive);
    members of other subjects are skipped. Writes original bytes + <out>/manifest.csv (same columns as
    `sample`, plus `subject`).
    """
    rng = random.Random(seed)
    rx = re.compile(subjects, re.I) if subjects else None
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = [(r["presocial_member"], r["shard"]) for r in csv.DictReader(f)]
    by_subject: dict[str, list[tuple[str, str]]] = {}
    for member, shard in rows:
        s = subject_of(member)
        if rx is None or rx.search(s):
            by_subject.setdefault(s, []).append((member, shard))
    if not by_subject:
        raise ValueError(f"{tag}: no members match subjects={subjects!r}; "
                         f"available: {sorted({subject_of(m) for m, _ in rows})}")
    keys = sorted(by_subject)
    quota = {k: n // len(keys) + (1 if i < n % len(keys) else 0) for i, k in enumerate(keys)}
    picked: list[tuple[str, str]] = []
    for k in keys:
        cand = sorted(by_subject[k])
        if len(cand) < quota[k]:
            raise ValueError(f"{tag}: subject {k!r} has {len(cand)} images, need {quota[k]}")
        picked += rng.sample(cand, quota[k])
    picked.sort()
    want: dict[str, set[str]] = {}
    for member, shard in picked:
        want.setdefault(shard, set()).add(member)
    out.mkdir(parents=True, exist_ok=True)
    data: dict[str, Path] = {}
    for shard, members in want.items():
        with tarfile.open(shard_dir / shard, mode="r:") as tf:   # uncompressed: headers are read, data skipped
            for m in tf:
                if m.name in members:
                    p = out / f"_tmp_{len(data):05d}{Path(m.name).suffix.lower()}"
                    with tf.extractfile(m) as src, open(p, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    data[m.name] = p
                    if all(x in data for x in members):
                        break
    missing = [m for m, _ in picked if m not in data]
    if missing:
        raise RuntimeError(f"{tag}: {len(missing)} members not found in their shards, e.g. {missing[0]}")
    result = []
    for j, (member, shard) in enumerate(picked):
        dst = out / f"{tag}_{j:04d}{Path(member).suffix.lower()}"
        data[member].replace(dst)
        with Image.open(dst) as im:
            w, h, fmt = im.width, im.height, im.format
        result.append({"tag": tag, "archive": shard, "member": member, "file": dst.name, "bytes": dst.stat().st_size,
                       "width": w, "height": h, "format": fmt, "subject": subject_of(member)})
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(result[0]))
        wr.writeheader()
        wr.writerows(result)
    counts = Counter(r["subject"] for r in result)
    print(f"{tag}: sampled {len(result)} from {len(rows)} paired images, per subject {dict(counts)}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--scan", type=int, default=0, help="images to consider (default 20 x n)")
    ap.add_argument("--out")
    ap.add_argument("--tag")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--filter", help="regex on member path, e.g. 'real' or '/ai_images/'")
    ap.add_argument("--peek", type=int, default=0)
    a = ap.parse_args()
    if a.peek:
        peek(a.archive, a.peek, a.filter)
        return
    sample(a.archive, a.n, a.scan or 20 * a.n, Path(a.out), a.tag, a.seed, a.filter)


if __name__ == "__main__":
    main()
