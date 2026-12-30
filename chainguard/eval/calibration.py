"""Simulator validation: re-create each real ForwardChain chain with the simulator and compare hop by hop.

Three sources per (image, hop): `real` (the stored copy from the phones), `calibrated` (simulator with the measured
profiles, same route as the real chain: which phone sent, which received) and `generic` (a typical un-calibrated
chain: random JPEG quality 60-95 and resize limit, the kind of augmentation used in prior work).

Per copy we measure, on the picture area only (screenshot bars removed):
  psnr_orig   PSNR vs the original, downscaled to the copy's size (compression damage, not resolution loss);
              psnry_orig the same on luminance only
  psnr_prev   PSNR vs the previous hop of the same source, at the smaller of the two sizes
              (how much this hop still changed the picture)
  hf_ratio    high-frequency energy of the luminance relative to the original at the same size
              (fine traces that detectors rely on; 1 = all kept)
  max_side, bytes
and per calibrated/generic copy also psnr_real: PSNR against the real copy of the same hop.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageCms, ImageOps

from chainguard.datasets.forwardchain import fit_boxes
from chainguard.simulator.ops import platform_reencode, screenshot
from chainguard.simulator.profiles import DEFAULT_DEVICES, MEASURED_DEVICES, PlatformProfile, SimulatorConfig

# How each real chain was run (A = iPhone 12 Pro Max sends odd platform hops; see docs/research_log.md).
# "+ios_export": the copy was received on the iPhone, whose save/export re-encodes it (D15).
# "forward": WhatsApp's forward button passes the stored app file on unchanged (wa_forward finding).
CHAIN_OPS = {
    "wa_resend": ["whatsapp", "whatsapp_android+ios_export", "whatsapp", "whatsapp_android+ios_export", "whatsapp"],
    "mixed": ["whatsapp", "instagram_android+ios_export", "telegram", "whatsapp_android+ios_export", "telegram"],
    "wa_forward": ["whatsapp", "forward+ios_export", "forward"],
    "screenshot": ["whatsapp", "screenshot:vivo", "whatsapp_android+ios_export", "screenshot:iphone", "whatsapp"],
}
DEVICES = {"vivo": MEASURED_DEVICES[0], "iphone": MEASURED_DEVICES[1]}


_SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def load_rgb(path, to_srgb: bool = True) -> Image.Image:
    """Load as upright RGB. With to_srgb, an embedded colour profile (Display P3 on iPhone photos, Adobe RGB, ...)
    is converted to sRGB, as the messaging apps do before sending; the raw values of a wide-gamut file look
    different from what the receiver sees."""
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if to_srgb and icc:
        try:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(io.BytesIO(icc)), _SRGB, outputMode="RGB")
        except (ImageCms.PyCMSError, OSError):
            pass
    return rgb


def has_profile(path) -> bool:
    """True if the file embeds a colour profile other than sRGB."""
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
    if not icc:
        return False
    try:
        return "srgb" not in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower()
    except (ImageCms.PyCMSError, OSError):
        return True


@dataclass
class SimCopy:
    stored: Image.Image      # what ends up in the phone's storage / Drive for this hop
    nbytes: int | None
    screenshot_so_far: bool


def chain_ops(chain: str, k: int | None = None) -> list[str]:
    """The real chain's route, repeated cyclically to k hops (used to extend real routes beyond the 5 measured hops)."""
    ops = CHAIN_OPS[chain]
    return ops if k is None else [ops[i % len(ops)] for i in range(k)]


def simulate_real_chain(img: Image.Image, chain: str, cfg: SimulatorConfig, rng: np.random.Generator,
                        k: int | None = None) -> list[SimCopy]:
    """Calibrated re-creation of a real chain. The app copy (`delivered`) and the stored copy are tracked
    separately, because a forward resends the app copy while iOS re-encodes only what it stores."""
    delivered = stored = img.convert("RGB")
    shot, out = False, []
    for op in chain_ops(chain, k):
        parts = op.split("+")
        head, extra = parts[0], parts[1:]
        nbytes = None
        if head == "forward":
            pass                                            # same app file again
        elif head.startswith("screenshot"):
            delivered, meta = screenshot(stored, DEVICES[head.split(":")[1]], rng); shot = True
            nbytes = meta["bytes"]
        else:
            delivered, meta = platform_reencode(stored, cfg.platforms[head], rng); nbytes = meta["bytes"]
        stored = delivered                                  # the next hop is sent from the stored (gallery) copy,
        for e in extra:                                     # except a forward, which resends `delivered`
            stored, meta = platform_reencode(stored, cfg.platforms[e], rng); nbytes = meta["bytes"]
        out.append(SimCopy(stored, nbytes, shot))
    return out


def simulate_generic_chain(img: Image.Image, chain: str, rng: np.random.Generator) -> list[SimCopy]:
    """Un-calibrated baseline: every platform/forward hop is a JPEG with random quality 60-95 and a random resize
    limit; screenshots use generic phone screens. No iOS step, no forward rule."""
    cur, shot, out = img.convert("RGB"), False, []
    for op in CHAIN_OPS[chain]:
        head = op.split("+")[0]
        if head.startswith("screenshot"):
            cur, meta = screenshot(cur, DEFAULT_DEVICES[int(rng.integers(0, len(DEFAULT_DEVICES)))], rng); shot = True
        else:
            prof = PlatformProfile("generic", max_side=int(rng.choice([1024, 1280, 1600, 2048])),
                                   quality=int(rng.integers(60, 96)), subsampling="4:2:0")
            cur, meta = platform_reencode(cur, prof, rng)
        out.append(SimCopy(cur, meta["bytes"], shot))
    return out


def picture_area(img: Image.Image, ref: Image.Image) -> Image.Image:
    """For a screenshot (or a copy of one): the box where `ref`'s picture sits, chosen among fit_boxes by the best
    correlation with `ref` (computed on a small copy, then cut from the full-resolution image)."""
    small = img.copy(); small.thumbnail((400, 400))
    s = np.asarray(small.convert("L"), dtype=np.float32); f = img.height / small.height
    r = np.asarray(ref.convert("L").resize((48, 48), Image.BILINEAR), dtype=np.float32).ravel()
    r = (r - r.mean()) / (r.std() + 1e-6)
    best, best_box = -2.0, None
    for x0, y0, x1, y1 in fit_boxes(s.shape[0], s.shape[1], ref.width / ref.height):
        g = np.asarray(Image.fromarray(s[y0:y1, x0:x1].astype(np.uint8)).resize((48, 48), Image.BILINEAR), np.float32).ravel()
        g = (g - g.mean()) / (g.std() + 1e-6)
        c = float(g @ r) / len(r)
        if c > best:
            best, best_box = c, (x0, y0, x1, y1)
    if best_box is None:
        return img
    x0, y0, x1, y1 = best_box
    box = [int(x0 * f), int(y0 * f), min(img.width, int(x1 * f)), min(img.height, int(y1 * f))]
    return img.crop(tuple(_refine_box(img, ref, box, r=int(np.ceil(f)) + 2)))


def _refine_box(img: Image.Image, ref: Image.Image, box: list[int], r: int, rounds: int = 3, side: int = 256) -> list[int]:
    """Move each edge of the coarse box by up to r pixels (coordinate descent) to minimise the difference to `ref`,
    compared at `side` px wide. The coarse box comes from a thumbnail, so it can be a few pixels off at full size."""
    g = img.convert("L")
    rs = ref.convert("L"); rs.thumbnail((2 * side, 2 * side), Image.BILINEAR)   # shrink once, not per candidate
    def cost(b):
        x0, y0, x1, y1 = b
        if x1 - x0 < 8 or y1 - y0 < 8:
            return np.inf
        h = max(8, round(side * (y1 - y0) / (x1 - x0)))
        a = np.asarray(g.crop(b).resize((side, h), Image.BILINEAR), np.float32)
        t = np.asarray(rs.resize((side, h), Image.BILINEAR), np.float32)
        return float(((a - t) ** 2).mean())
    best = cost(box)
    lim = [img.width, img.height, img.width, img.height]
    for _ in range(rounds):
        moved = False
        for e in range(4):
            for d in range(-r, r + 1):
                if d == 0:
                    continue
                b = list(box); b[e] = int(np.clip(b[e] + d, 0, lim[e]))
                c = cost(b)
                if c < best:
                    best, box, moved = c, b, True
        if not moved:
            break
    return box


def psnr(a: Image.Image, b: Image.Image) -> float:
    if b.size != a.size:
        b = b.resize(a.size, Image.BICUBIC)
    x, y = np.asarray(a, np.float64), np.asarray(b, np.float64)
    mse = ((x - y) ** 2).mean()
    return 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def psnr_y(a: Image.Image, b: Image.Image) -> float:
    """PSNR on luminance only (ignores colour shifts, which matter little to detectors)."""
    return psnr(a.convert("L"), b.convert("L").resize(a.size, Image.BICUBIC) if b.size != a.size else b.convert("L"))


def psnr_at_smaller(a: Image.Image, b: Image.Image) -> float:
    """PSNR at the smaller of the two sizes (the larger one is downscaled), so a hop that only enlarges a picture
    (a screenshot of a small image) does not count as a change, and one that shrinks it is not penalised for the
    detail it could not keep anyway."""
    if a.width * a.height > b.width * b.height:
        a = a.resize(b.size, Image.LANCZOS)
    elif b.size != a.size:
        b = b.resize(a.size, Image.LANCZOS)
    return psnr(a, b)


def hf_energy(img: Image.Image, cutoff: float = 0.25) -> float:
    """Share of luminance spectral power above `cutoff` cycles/pixel (Nyquist = 0.5)."""
    g = np.asarray(img.convert("L"), np.float64)
    g = g - g.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    h, w = g.shape
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]; fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    return float(P[r > cutoff].sum() / (P.sum() + 1e-12))


def copy_metrics(copy: Image.Image, original: Image.Image, prev_pic: Image.Image | None, is_shot: bool) -> tuple[dict, Image.Image]:
    pic = picture_area(copy, original) if is_shot else copy
    ref = original.resize(pic.size, Image.LANCZOS)
    m = {
        "psnr_orig": psnr(ref, pic),
        "psnry_orig": psnr_y(ref, pic),
        "psnr_prev": psnr_at_smaller(pic, prev_pic) if prev_pic is not None else np.nan,
        "hf_ratio": hf_energy(pic) / (hf_energy(ref) + 1e-12),
        "pic_w": pic.width, "pic_h": pic.height,
    }
    return m, pic
