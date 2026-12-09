"""Tests for JPEG measurement and received-file matching, on synthetic 'forwarded' images."""
import random

import numpy as np
import pytest
from PIL import Image

from chainguard.datasets.forwardchain import list_images, match
from chainguard.simulator.measure import measure


def smooth_image(seed: int, size=(640, 480)) -> Image.Image:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    img = Image.fromarray(small).resize(size, Image.BICUBIC)
    noise = rng.normal(0, 8, (size[1], size[0], 3))
    return Image.fromarray(np.clip(np.asarray(img, float) + noise, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("q", [50, 75, 85, 95])
@pytest.mark.parametrize("sub,name", [(0, "4:4:4"), (2, "4:2:0")])
def test_quality_and_subsampling(tmp_path, q, sub, name):
    p = tmp_path / "a.jpg"
    smooth_image(0).save(p, quality=q, subsampling=sub)
    m = measure(p)
    assert m.jpeg_quality == q
    assert m.luma_table_err == 0.0
    assert m.subsampling == name
    assert (m.width, m.height, m.max_side) == (640, 480, 640)


def fake_forward(img: Image.Image, screenshot: bool) -> Image.Image:
    img = img.resize((img.width * 3 // 4, img.height * 3 // 4), Image.BILINEAR)
    if screenshot:  # paste on a black 'phone screen' with a white status bar
        canvas = Image.new("RGB", (img.width + 40, img.height + 300), (0, 0, 0))
        canvas.paste(img, (20, 150))
        canvas.paste(Image.new("RGB", (canvas.width, 40), (255, 255, 255)), (0, 0))
        img = canvas
    return img


@pytest.mark.parametrize("screenshot", [False, True])
def test_matching_renamed_shuffled(tmp_path, screenshot):
    orig_dir, hop_dir = tmp_path / "originals", tmp_path / "hop1"
    orig_dir.mkdir(); hop_dir.mkdir()
    n = 30
    for i in range(n):
        smooth_image(i).save(orig_dir / f"fc_{i:04d}.png")
    order = list(range(n)); random.Random(0).shuffle(order)
    truth = {}
    for k, i in enumerate(order):
        name = f"IMG-20261210-WA{k:04d}.jpg"
        fake_forward(Image.open(orig_dir / f"fc_{i:04d}.png"), screenshot).save(hop_dir / name, quality=70)
        truth[name] = f"fc_{i:04d}"
    res = match(list_images(orig_dir), list_images(hop_dir))
    assert len(res) == n
    assert all(truth[r["received_file"]] == r["image_id"] for r in res)
    assert sum(r["needs_check"] for r in res) == 0


def test_matching_simulator_screenshots(tmp_path):
    """Screenshots from the simulator (status bar with icons, letterboxing, rescale) must match their originals."""
    from chainguard.simulator.ops import screenshot
    from chainguard.simulator.profiles import DEFAULT_DEVICES
    orig_dir, hop_dir = tmp_path / "originals", tmp_path / "hop1"
    orig_dir.mkdir(); hop_dir.mkdir()
    rng = np.random.default_rng(0)
    n = 20
    for i in range(n):
        size = (900, 1200) if i % 2 else (1200, 900)   # portrait and landscape
        smooth_image(i, size).save(orig_dir / f"fc_{i:04d}.png")
    truth = {}
    for k, i in enumerate(random.Random(1).sample(range(n), n)):
        dev = DEFAULT_DEVICES[k % len(DEFAULT_DEVICES)]
        shot, _ = screenshot(Image.open(orig_dir / f"fc_{i:04d}.png"), dev, rng)
        name = f"Screenshot_{k:03d}.png"; shot.save(hop_dir / name); truth[name] = f"fc_{i:04d}"
    res = match(list_images(orig_dir), list_images(hop_dir))
    assert all(truth[r["received_file"]] == r["image_id"] for r in res)
    assert sum(r["needs_check"] for r in res) == 0, [r for r in res if r["needs_check"]]
