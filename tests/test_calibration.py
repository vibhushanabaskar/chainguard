"""Tests for the simulator validation helpers (chainguard.eval.calibration)."""
from pathlib import Path

import numpy as np
from PIL import Image

from chainguard.eval.calibration import (DEVICES, copy_metrics, hf_energy, picture_area, psnr,
                                         simulate_generic_chain, simulate_real_chain)
from chainguard.simulator.ops import platform_reencode, screenshot
from chainguard.simulator.profiles import MEASURED_DEVICES, SimulatorConfig, load_platforms

ROOT = Path(__file__).resolve().parents[1]


def img(size=(1600, 1200), seed=0):
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)).resize(size, Image.BICUBIC)
    a = np.asarray(small, float) + rng.normal(0, 10, (size[1], size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def cfg():
    return SimulatorConfig(platforms=load_platforms(ROOT / "configs/platforms"), devices=MEASURED_DEVICES)


def test_forward_resends_the_app_copy():
    hops = simulate_real_chain(img(), "wa_forward", cfg(), np.random.default_rng(0))
    a1, a2, a3 = (np.asarray(h.stored) for h in hops)
    assert np.array_equal(a1, a3)            # forward button: same file again (wa_forward finding)
    assert not np.array_equal(a1, a2)        # hop 2 was stored on the iPhone, which re-encodes
    assert hops[0].stored.size == (1280, 960)


def test_screenshot_chain_geometry():
    hops = simulate_real_chain(img(), "screenshot", cfg(), np.random.default_rng(0))
    assert hops[1].stored.size == (1080, 2408) and hops[1].screenshot_so_far
    assert hops[2].stored.size == (717, 1600)            # WhatsApp from the vivo: longest side 1600, size rounded down
    assert hops[3].stored.size == (1284, 2778)
    assert max(hops[4].stored.size) == 1280               # WhatsApp from the iPhone: longest side 1280
    assert not hops[0].screenshot_so_far


def test_generic_chain_runs():
    hops = simulate_generic_chain(img(), "mixed", np.random.default_rng(0))
    assert len(hops) == 5 and all(h.stored.mode == "RGB" for h in hops)


def test_picture_area_finds_the_picture():
    o = img((1500, 1000), seed=2)
    a, _ = platform_reencode(o, cfg().platforms["whatsapp"], np.random.default_rng(0))
    shot, _ = screenshot(a, DEVICES["vivo"], np.random.default_rng(0))
    pic = picture_area(shot, o)
    assert abs(pic.width - 1080) <= 3 and abs(pic.height - 720) <= 3
    assert psnr(a.resize(pic.size, Image.BICUBIC), pic) > 30


def test_metrics_drop_with_compression():
    o = img()
    light, _ = platform_reencode(o, cfg().platforms["whatsapp"], np.random.default_rng(0))
    from chainguard.simulator.profiles import PlatformProfile
    heavy, _ = platform_reencode(o, PlatformProfile("h", max_side=1280, quality=20), np.random.default_rng(0))
    ml, _ = copy_metrics(light, o, None, False)
    mh, _ = copy_metrics(heavy, o, None, False)
    assert ml["psnr_orig"] > mh["psnr_orig"] and ml["hf_ratio"] > mh["hf_ratio"]
    assert hf_energy(o) > 0



def test_srgb_and_untagged_files_load_unchanged(tmp_path):
    from PIL import ImageCms
    from chainguard.eval.calibration import has_profile, load_rgb
    o = img((64, 48))
    p = tmp_path / "plain.png"; o.save(p)
    q = tmp_path / "srgb.png"; o.save(q, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    for f in (p, q):
        assert not has_profile(f)
        assert np.abs(np.asarray(load_rgb(f), int) - np.asarray(o, int)).max() <= 1
