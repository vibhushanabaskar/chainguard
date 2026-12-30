import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chainguard.simulator.chain import apply_chain, sample_chain, sample_ops
from chainguard.simulator.measure import measure, to_natural
from chainguard.simulator.ops import platform_reencode, random_crop, screenshot
from chainguard.simulator.profiles import DEFAULT_DEVICES, PlatformProfile, SimulatorConfig, load_platforms

ROOT = Path(__file__).resolve().parents[1]


def img(size=(2000, 1500), seed=0):
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)).resize(size, Image.BICUBIC)
    a = np.asarray(small, float) + rng.normal(0, 10, (size[1], size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def cfg():
    return SimulatorConfig(platforms=load_platforms(ROOT / "configs/platforms"), devices=DEFAULT_DEVICES)


def test_platform_profiles_load():
    c = cfg()
    assert set(c.platforms) == {"whatsapp", "whatsapp_android", "instagram", "instagram_android", "telegram", "ios_export"}
    assert all(p.source in {"placeholder", "measured", "partly_measured"} for p in c.platforms.values())
    assert c.platforms["whatsapp"].max_side == 1280 and c.platforms["instagram"].max_width == 1080


def test_platform_resize_and_quality(tmp_path, monkeypatch):
    prof = PlatformProfile("t", max_side=1280, quality=70, subsampling="4:2:0")
    captured = {}
    import chainguard.simulator.ops as ops

    real = ops._jpeg_roundtrip

    def spy(im, **kw):
        buf = io.BytesIO(); im.save(buf, format="JPEG", **kw); captured["bytes"] = buf.getvalue()
        return real(im, **kw)

    monkeypatch.setattr(ops, "_jpeg_roundtrip", spy)
    out, meta = platform_reencode(img(), prof, np.random.default_rng(0))
    assert out.size == (1280, 960) and meta["quality"] == 70
    p = tmp_path / "enc.jpg"; p.write_bytes(captured["bytes"])
    m = measure(p)
    assert (m.jpeg_quality, m.subsampling, m.has_exif) == (70, "4:2:0", False)


def test_no_upscaling():
    prof = PlatformProfile("t", max_side=4000, quality=80)
    out, meta = platform_reencode(img((800, 600)), prof, np.random.default_rng(0))
    assert out.size == (800, 600) and meta["scale"] == 1.0


def test_measured_qtables_roundtrip(tmp_path):
    """A profile with measured tables must reproduce exactly those tables."""
    src = tmp_path / "src.jpg"
    img((640, 480)).save(src, quality=83, subsampling=2)
    m = measure(src)
    prof = PlatformProfile("t", max_side=4000, qtables=[m.luma_table, m.chroma_table], subsampling="4:2:0")
    import chainguard.simulator.ops as ops
    buf = io.BytesIO()
    img((640, 480), seed=3).save(buf, format="JPEG", qtables=prof.qtables, subsampling=2)
    p = tmp_path / "out.jpg"; p.write_bytes(buf.getvalue())
    m2 = measure(p)
    assert m2.luma_table == m.luma_table and m2.chroma_table == m.chroma_table and m2.jpeg_quality == 83
    out, meta = ops.platform_reencode(img((640, 480)), prof, np.random.default_rng(0))
    assert meta["quality"] is None


def test_screenshot_geometry():
    dev = DEFAULT_DEVICES[0]  # 1080x2400, status 80
    out, meta = screenshot(img((2000, 1500)), dev, np.random.default_rng(0))
    assert out.size == (1080, 2400)
    a = np.asarray(out)
    # landscape image fitted to width: 1080x810, centred in the content area
    top = 80 + (2400 - 80 - 810) // 2
    assert a[top - 5, 540].sum() == 0 and a[top + 400, 540].sum() > 0  # black above, image inside
    assert abs(meta["scale"] - 1080 / 2000) < 1e-3


def test_crop_bounds():
    out, meta = random_crop(img((1000, 800)), (0.8, 0.98), np.random.default_rng(1))
    w, h = out.size
    assert 800 <= w <= 980 and 640 <= h <= 784


def test_chain_labels_and_determinism():
    c = cfg()
    ops = ["whatsapp", "screenshot", "telegram", "crop", "instagram"]
    hops = apply_chain(img(), ops, c, np.random.default_rng(0))
    assert [h.k for h in hops] == [0, 1, 2, 3, 4, 5]
    assert [h.screenshot_so_far for h in hops] == [False, False, True, True, True, True]
    hops2 = apply_chain(img(), ops, c, np.random.default_rng(0))
    assert all(np.array_equal(np.asarray(a.image), np.asarray(b.image)) for a, b in zip(hops, hops2))


def test_sampled_ops_distribution():
    c = cfg()
    rng = np.random.default_rng(0)
    seqs = [sample_ops(c, rng) for _ in range(3000)]
    ks = [len(s) for s in seqs]
    assert min(ks) == 0 and max(ks) == c.max_hops
    assert all(s[0] in c.platforms for s in seqs if s)
    assert not any(op == "ios_export" for s in seqs for op in s)   # add-on only, never a hop on its own
    later = [op for s in seqs for op in s[1:]]
    frac = {k: np.mean([(op in c.platforms) if k == "platform" else op == k for op in later]) for k in c.op_probs}
    for k, p in c.op_probs.items():
        assert abs(frac[k] - p) < 0.03, (k, frac[k])


def test_sample_chain_runs():
    hops = sample_chain(img((1200, 900)), cfg(), np.random.default_rng(5), k=10)
    assert len(hops) == 11 and all(h.image.mode == "RGB" for h in hops)


def test_width_limit():
    prof = PlatformProfile("ig", max_side=None, max_width=1080, quality=80, subsampling="4:4:4")
    out, _ = platform_reencode(img((1280, 960)), prof, np.random.default_rng(0))
    assert out.size == (1080, 810)
    out, _ = platform_reencode(img((900, 1280)), prof, np.random.default_rng(0))
    assert out.size == (900, 1280)                       # narrower than the limit: unchanged


def test_ios_addon_inside_one_hop():
    c = cfg()
    hops = apply_chain(img((1600, 1200)), ["whatsapp+ios_export", "telegram"], c, np.random.default_rng(0))
    assert [h.k for h in hops] == [0, 1, 2]
    assert hops[1].meta["op"] == "whatsapp+ios_export" and [m["platform"] for m in hops[1].meta["parts"]] == ["whatsapp", "ios_export"]
    c.ios_save_prob = 1.0
    seqs = [sample_ops(c, np.random.default_rng(i), k=4) for i in range(50)]
    plat = [op for s in seqs for op in s if op not in ("screenshot", "crop")]
    assert plat and all(op.endswith("+ios_export") for op in plat)


def test_whatsapp_rounds_size_down():
    import numpy as np
    from PIL import Image
    from chainguard.simulator.ops import platform_reencode
    plats = load_platforms(ROOT / "configs/platforms")
    im = Image.new("RGB", (1452, 1459), (120, 130, 140))      # 1452 * 1280 / 1459 = 1273.9 -> 1273 (as measured)
    out, _ = platform_reencode(im, plats["whatsapp"], np.random.default_rng(0))
    assert out.size == (1273, 1280)
