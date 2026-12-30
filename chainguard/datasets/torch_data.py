"""PyTorch datasets for training (random trajectories) and validation (fixed trajectories)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from chainguard.datasets.trajectories import CROP, TrajConfig, decode, equalise, make_sample, simulate
from chainguard.datasets.truefake import Item, read_bytes
from chainguard.simulator.profiles import SimulatorConfig

VAL_HOPS = (0, 1, 2, 3, 5, 7, 10)


class EpochSampler(Sampler):
    """Yields global indices epoch * N + i (shuffled per epoch), so a sample's RNG depends on (seed, epoch, item)
    and runs are reproducible and resumable without worker state."""

    def __init__(self, n: int, seed: int, start_epoch: int = 0, epochs: int = 1, skip: int = 0):
        self.n, self.seed, self.start, self.epochs, self.skip = n, seed, start_epoch, epochs, skip

    def __iter__(self):
        for e in range(self.start, self.start + self.epochs):
            perm = np.random.default_rng([self.seed, e]).permutation(self.n)
            if e == self.start and self.skip:
                perm = perm[self.skip:]                    # resume mid-epoch without loading the skipped samples
            yield from (e * self.n + int(i) for i in perm)

    def __len__(self):
        return self.n * self.epochs - self.skip


class TrajectoryDataset(Dataset):
    def __init__(self, root: str | Path, items: list[Item], tc: TrajConfig, sim: SimulatorConfig, seed: int = 0):
        self.root, self.items, self.tc, self.sim, self.seed = str(root), items, tc, sim, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, gidx: int) -> dict:
        it = self.items[gidx % len(self.items)]
        rng = np.random.default_rng([self.seed, gidx])
        s = make_sample(read_bytes(self.root, it), it.label, self.tc, self.sim, rng)
        s["traj"] = np.full(len(s["hop"]), gidx, dtype=np.int64)
        return s


class FixedValDataset(Dataset):
    """Each validation item -> one full chain to max(VAL_HOPS) with a fixed seed; centre (grid-aligned) crops."""

    def __init__(self, root, items, tc: TrajConfig, sim: SimulatorConfig, seed: int = 12345, hops=VAL_HOPS):
        self.root, self.items, self.tc, self.sim, self.seed, self.hops = str(root), items, tc, sim, seed, hops

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        rng = np.random.default_rng([self.seed, i])
        img = equalise(decode(read_bytes(self.root, it), self.tc.max_side), self.tc, rng)
        chain = simulate(img, max(self.hops), TrajConfig(mode="calibrated", max_hops=max(self.hops)), self.sim, rng)
        crops = []
        for k in self.hops:
            im = chain[k].image
            w, h = im.size
            x0, y0 = 8 * max(0, (w - CROP) // 16), 8 * max(0, (h - CROP) // 16)
            from PIL import Image
            if w < CROP or h < CROP:
                c = Image.new("RGB", (max(w, CROP), max(h, CROP))); c.paste(im, (0, 0)); im = c
            crops.append(np.asarray(im.crop((x0, y0, x0 + CROP, y0 + CROP)), dtype=np.uint8))
        return {"pixels": np.stack(crops), "hop": np.array(self.hops, dtype=np.int64),
                "shot": np.array([chain[k].screenshot_so_far for k in self.hops], dtype=np.int64),
                "label": np.full(len(self.hops), it.label, dtype=np.int64),
                "traj": np.full(len(self.hops), i, dtype=np.int64)}


def collate(batch: list[dict]) -> dict:
    out = {k: torch.from_numpy(np.concatenate([b[k] for b in batch])) for k in batch[0]}
    out["pixels"] = out["pixels"].permute(0, 3, 1, 2).contiguous()          # uint8 [N, 3, 224, 224]
    return out
