"""Build the paired TrueFake subset: every image the authors shared (Facebook / Telegram / X) plus the pre-share
original it came from.

TrueFake shared a subset of 60,000 pre-share images on three platforms (180,000 shared files, 5,000 per generator;
paper Sec. III-D). The shared archives (26 GB) are used as they are. This script finds the 60,000 originals inside the
668 GB of pre-share archives and writes only those to compact tar shards, so later steps read ~95 GB instead of 668 GB.

Matching: a pre-share member and a shared member are a pair when their file names (without extension) are equal and
their folder paths agree. Folder agreement = number of trailing folder names in common (case-insensitive), e.g.
``PreSocial/Fake/FLUX.1/animals/12.png`` and ``Facebook/Fake/FLUX.1/animals/12.jpg`` share 3 trailing folders.
For each platform the best-scoring shared candidate is taken; it must score >= ``min_score`` and beat the runner-up,
otherwise the image is left unmatched and counted. Archives are read as streams (``.tar.gz`` can't be indexed), with
``pigz``/``gzip`` decompression when available.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import shutil
import subprocess
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
PLATFORMS = ('facebook', 'telegram', 'twitter')


def split_name(name: str) -> tuple[str, tuple[str, ...]]:
    """Member name -> (lower-case stem, lower-case folder parts)."""
    parts = [p.lower() for p in PurePosixPath(name).parts if p not in ('.', '')]
    return PurePosixPath(parts[-1]).stem, tuple(parts[:-1])


def common_suffix(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def is_image(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in IMG_EXT


def open_stream(path: str):
    """Open a .tar.gz (or .tar) for sequential reading; decompress with pigz/gzip in a subprocess if possible."""
    path = str(path)
    if path.endswith('.gz'):
        tool = shutil.which('pigz') or shutil.which('gzip')
        if tool:
            proc = subprocess.Popen([tool, '-dc', path], stdout=subprocess.PIPE, bufsize=1 << 20)
            return tarfile.open(fileobj=proc.stdout, mode='r|'), proc
        return tarfile.open(path, mode='r|gz'), None
    return tarfile.open(path, mode='r|'), None


def iter_members(path: str, read_data: bool = False):
    """Yield (name, bytes or None) for every image member of an archive, in stream order."""
    tf, proc = open_stream(path)
    try:
        for m in tf:
            if not m.isfile() or not is_image(m.name):
                continue
            data = tf.extractfile(m).read() if read_data else None
            yield m.name, data
    finally:
        tf.close()
        if proc:
            proc.stdout.close()
            proc.wait()


# ---------------------------------------------------------------- shared index
def build_shared_index(shared: dict[str, str], cache: Path | None = None, log=print) -> dict:
    """{platform: archive path} -> {stem: [[platform, folders, member name], ...]}; cached as .json.gz."""
    if cache and cache.exists():
        with gzip.open(cache, 'rt') as f:
            return json.load(f)
    index: dict[str, list] = defaultdict(list)
    for plat, path in shared.items():
        t0, n = time.time(), 0
        for name, _ in iter_members(path):
            stem, dirs = split_name(name)
            index[stem].append([plat, list(dirs), name])
            n += 1
        log(f'  indexed {plat}: {n:,} images in {time.time() - t0:.0f}s')
    index = dict(index)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache, 'wt') as f:
            json.dump(index, f)
    return index


PLATFORM_DIRS = {'facebook', 'telegram', 'twitter', 'x', 'shared', 'social', 'postsocial', 'post-social'}
PRESOCIAL_DIRS = {'presocial', 'pre-social', 'pre_social'}


def _meaningful(dirs, drop) -> tuple[str, ...]:
    return tuple(d for d in dirs if d not in drop)


def match_member(name: str, index: dict, min_score: int = 1) -> tuple[dict, str]:
    """Return ({platform: (shared member name, score)}, status) for one pre-share member.

    Strict rule: every folder of the shared path below the platform folder (e.g. ``fake/flux.1/animals``) must
    match the end of the pre-share path, so the generator folder always has to agree. Status: 'ok', 'no_stem'
    (file name never shared) or 'no_match' (name shared, but only under other folders, e.g. another generator).
    """
    stem, dirs = split_name(name)
    cands = index.get(stem)
    if not cands:
        return {}, 'no_stem'
    pre = _meaningful(dirs, PRESOCIAL_DIRS)
    out = {}
    for plat in {c[0] for c in cands}:
        ok = []
        for c in cands:
            if c[0] != plat:
                continue
            rel = _meaningful(c[1], PLATFORM_DIRS)
            score = common_suffix(pre, rel)
            if score >= max(min_score, len(rel)):
                ok.append((score, c[2]))
        if len(ok) == 1:
            out[plat] = ok[0][1], ok[0][0]
    return (out, 'ok') if out else ({}, 'no_match')


# ---------------------------------------------------------------- shard writer
class ShardWriter:
    """Writes members into uncompressed tar shards of at most ``max_bytes``; finished shards go to ``dest``."""

    def __init__(self, local_dir: Path, dest_dir: Path, prefix: str, max_bytes: float = 2e9):
        self.local, self.dest, self.prefix, self.max = Path(local_dir), Path(dest_dir), prefix, max_bytes
        self.local.mkdir(parents=True, exist_ok=True)
        self.dest.mkdir(parents=True, exist_ok=True)
        self.i, self.size, self.tf, self.cur = 0, 0, None, None
        self.shards: list[str] = []

    def _open(self):
        self.cur = self.local / f'{self.prefix}_{self.i:03d}.tar'
        self.tf, self.size = tarfile.open(self.cur, 'w'), 0

    def _close(self):
        if self.tf:
            self.tf.close()
            shutil.move(str(self.cur), str(self.dest / self.cur.name))
            self.shards.append(self.cur.name)
            self.tf, self.i = None, self.i + 1

    def add(self, name: str, data: bytes) -> str:
        if self.tf is None or self.size + len(data) > self.max:
            self._close()
            self._open()
        info = tarfile.TarInfo(name)
        info.size, info.mtime = len(data), 0
        self.tf.addfile(info, io.BytesIO(data))
        self.size += len(data) + 1024
        return self.cur.name

    def close(self) -> list[str]:
        self._close()
        return self.shards


# ---------------------------------------------------------------- per-archive extraction
def extract_pairs(presocial: str, category: str, index: dict, local_dir: Path, dest_dir: Path,
                  min_score: int = 1, max_shard_bytes: float = 2e9, log=print) -> dict:
    """Stream one pre-share archive, keep members that pair with a shared image, write shards + manifest.

    Resumable per archive: a finished archive leaves ``_done_<category>.json`` in ``dest_dir`` and is skipped.
    """
    done = dest_dir / f'_done_{category}.json'
    if done.exists():
        log(f'  {category}: already done, skipped')
        return json.loads(done.read_text())
    for old in dest_dir.glob(f'presocial_{category}_*.tar'):      # partial output of an interrupted run
        old.unlink()
    writer = ShardWriter(local_dir, dest_dir, f'presocial_{category}', max_shard_bytes)
    stats, rows, t0, seen = Counter(), [], time.time(), 0
    for name, data in iter_members(presocial, read_data=True):
        seen += 1
        pairs, status = match_member(name, index, min_score)
        stats[status] += 1
        if pairs:
            shard = writer.add(name, data)
            stats['bytes'] += len(data)
            for p in pairs:
                stats[f'pair_{p}'] += 1
            rows.append([category, name, shard] + [pairs.get(p, ('', 0))[0] for p in PLATFORMS]
                        + [max(s for _, s in pairs.values())])
        if seen % 20000 == 0:
            log(f'    {category}: {seen:,} read, {stats["ok"]:,} kept, {time.time() - t0:.0f}s')
    shards = writer.close()
    with open(dest_dir / f'manifest_{category}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['category', 'presocial_member', 'shard'] + [f'{p}_member' for p in PLATFORMS] + ['dir_score'])
        w.writerows(rows)
    result = {'category': category, 'archive': str(presocial), 'read': seen, 'kept': stats['ok'],
              'no_stem': stats['no_stem'], 'no_match': stats['no_match'],
              'pairs': {p: stats[f'pair_{p}'] for p in PLATFORMS}, 'gb': round(stats['bytes'] / 1e9, 2),
              'shards': shards, 'seconds': round(time.time() - t0)}
    done.write_text(json.dumps(result, indent=1))
    log(f'  {category}: kept {result["kept"]:,} of {seen:,} ({result["gb"]} GB) pairs={result["pairs"]} '
        f'no_match={result["no_match"]} in {result["seconds"]}s')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--truefake', required=True, help='folder with the TrueFake .tar.gz files')
    ap.add_argument('--out', required=True, help='destination folder for shards + manifests')
    ap.add_argument('--local', default='/content/tf_tmp', help='local scratch folder for shards being written')
    ap.add_argument('--only', nargs='*', help='categories to run (default: all)')
    a = ap.parse_args()
    tf, out = Path(a.truefake), Path(a.out)
    shared = {p: str(tf / f'{p.capitalize()}.tar.gz') for p in PLATFORMS}
    index = build_shared_index(shared, out / '_shared_index.json.gz')
    for arch in sorted(tf.glob('PreSocial_*.tar.gz')):
        cat = arch.name[len('PreSocial_'):-len('.tar.gz')]
        if not a.only or cat in a.only:
            extract_pairs(str(arch), cat, index, Path(a.local), out)


if __name__ == '__main__':
    main()
