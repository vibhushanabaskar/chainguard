"""Training data pipeline: format equalisation, trajectories, grid-aligned crops, reproducible resumable sampling."""
import io
import tarfile

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from chainguard.datasets.torch_data import EpochSampler, TrajectoryDataset, collate  # noqa: E402
from chainguard.datasets.trajectories import TrajConfig, equalise, grid_crop, make_sample  # noqa: E402
from chainguard.datasets.truefake import load_items, read_bytes, split_of  # noqa: E402
from chainguard.simulator.profiles import DEFAULT_DEVICES, MEASURED_DEVICES, SimulatorConfig, load_platforms  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sim():
    return SimulatorConfig(platforms=load_platforms(ROOT / "configs/platforms"),
                           devices=list(MEASURED_DEVICES) + list(DEFAULT_DEVICES), ios_save_prob=0.25)


def png_bytes(size=(900, 700), seed=0):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 256, (size[1] // 20, size[0] // 20, 3), dtype=np.uint8)).resize(size, Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def test_equalise_never_upscales_and_limits_size():
    tc = TrajConfig(min_side=768, max_side=1600)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        small = equalise(Image.new("RGB", (512, 400)), tc, rng)
        assert small.size == (512, 400)
        big = equalise(Image.new("RGB", (4000, 3000)), tc, rng)
        assert 768 <= max(big.size) <= 1600


def test_grid_crop_offsets_are_multiples_of_8():
    a = np.arange(500 * 700 * 3, dtype=np.uint32).reshape(500, 700, 3) % 251
    im = Image.fromarray(a.astype(np.uint8))
    full = np.asarray(im)
    for seed in range(10):
        c = grid_crop(im, np.random.default_rng(seed))
        assert c.shape == (224, 224, 3)
        ys, xs = np.where((full[:, :, 0] == c[0, 0, 0]) & (full[:, :, 1] == c[0, 0, 1]))
        assert any(y % 8 == 0 and x % 8 == 0 and np.array_equal(full[y:y + 224, x:x + 224], c) for y, x in zip(ys, xs))
    assert grid_crop(Image.new("RGB", (100, 300)), np.random.default_rng(0)).shape == (224, 224, 3)


@pytest.mark.parametrize("mode", ["calibrated", "generic", "jpegblur", "none"])
def test_make_sample_modes(mode):
    s = make_sample(png_bytes(), 1, TrajConfig(mode=mode), sim(), np.random.default_rng(3))
    v = len(s["hop"])
    assert s["pixels"].shape == (v, 224, 224, 3) and (s["label"] == 1).all()
    assert list(s["hop"]) == sorted(set(s["hop"]))
    if mode == "none":
        assert v == 1 and s["hop"][0] == 0


def test_sampler_resume_matches_uninterrupted_run():
    full = list(EpochSampler(10, seed=1, start_epoch=0, epochs=3))
    resumed = list(EpochSampler(10, seed=1, start_epoch=1, epochs=2, skip=4))
    assert resumed == full[14:]


def test_dataset_reads_shards_and_is_deterministic(tmp_path):
    shard = "presocial_Fake_X_000.tar"
    with tarfile.open(tmp_path / shard, "w") as tf:
        for j in range(4):
            d = png_bytes(seed=j); ti = tarfile.TarInfo(f"PreSocial/Fake/X/a/{j}.png"); ti.size = len(d)
            tf.addfile(ti, io.BytesIO(d))
    (tmp_path / "manifest_Fake_X.csv").write_text(
        "category,presocial_member,shard\n" + "".join(f"Fake_X,PreSocial/Fake/X/a/{j}.png,{shard}\n" for j in range(4)))
    items = load_items(tmp_path, {"Fake_X": 1}, "all", exclude_members={"PreSocial/Fake/X/a/3.png"})
    assert len(items) == 3 and read_bytes(tmp_path, items[1]) == png_bytes(seed=1)
    ds = TrajectoryDataset(tmp_path, items, TrajConfig(), sim(), seed=0)
    a, b = ds[5], ds[5]
    assert np.array_equal(a["pixels"], b["pixels"])
    batch = collate([ds[0], ds[1]])
    assert batch["pixels"].dtype == torch.uint8 and batch["pixels"].shape[1:] == (3, 224, 224)
    assert split_of("x", 0.0) == "train" and split_of("x", 1.0) == "val"
