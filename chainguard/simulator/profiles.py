"""Platform and device profiles for the chain simulator.

A platform profile says what one upload/forward does to an image. Values start as PLACEHOLDERS
(`source: placeholder`) and are replaced by numbers measured from our real ForwardChain hops
(scripts/measure_platform.py -> configs/platforms/<name>.yaml with `source: measured`).
Every run logs which profiles (and their source) it used, so the paper can state exactly what was simulated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

SUBSAMPLING = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}


@dataclass
class PlatformProfile:
    name: str
    max_side: int | None               # longest side after the platform's resize (no upscaling); None = no limit
    quality: int | None = 75           # IJG quality; ignored if qtables is given
    quality_jitter: int = 0            # +- range sampled per hop (measured spread across images)
    subsampling: str = "4:2:0"
    qtables: list[list[int]] | None = None   # measured luma/chroma tables (natural order), overrides quality
    resample: str = "bilinear"
    strip_metadata: bool = True
    max_width: int | None = None       # width limit (Instagram DMs limit the width, not the longest side)
    size_rounding: str = "round"       # how the resized size is rounded: round | floor (WhatsApp floors)
    source: str = "placeholder"        # placeholder | measured | partly_measured
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PlatformProfile":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**d)


@dataclass
class DeviceProfile:
    """A phone screen used for screenshot hops."""
    name: str
    width: int
    height: int
    status_bar: int          # px
    nav_bar: int             # px (0 for gesture navigation without a bar)
    background: tuple[int, int, int] = (0, 0, 0)   # full-screen image viewer background
    ui_color: tuple[int, int, int] = (0, 0, 0)
    fmt: str = "PNG"         # most phones save screenshots as PNG; some as JPEG
    jpeg_quality: int = 95


@dataclass
class SimulatorConfig:
    platforms: dict[str, PlatformProfile]
    devices: list[DeviceProfile]
    op_probs: dict[str, float] = field(default_factory=lambda: {"platform": 0.7, "screenshot": 0.2, "crop": 0.1})
    crop_frac: tuple[float, float] = (0.8, 0.98)   # light crop keeps 80-98% of each side
    max_hops: int = 10
    # Chance that the receiver is an iPhone whose save/export re-encodes the image (profile `ios_export`),
    # applied inside the same hop as "<platform>+ios_export". 0 disables it.
    ios_save_prob: float = 0.0
    addon_profiles: tuple[str, ...] = ("ios_export",)   # profiles that are never a hop on their own


def load_platforms(folder: str | Path) -> dict[str, PlatformProfile]:
    return {p.stem: PlatformProfile.from_yaml(p) for p in sorted(Path(folder).glob("*.yaml"))}


# Measured from our ForwardChain screenshot hops (2026-12-29/30): vivo saves JPEG q100 at 1080x2408,
# iPhone 12 Pro Max saves PNG at 1284x2778. Bar heights are typical values for these phones' full-screen viewers.
MEASURED_DEVICES = [
    DeviceProfile("vivo_1080x2408", 1080, 2408, status_bar=0, nav_bar=0, fmt="JPEG", jpeg_quality=100),
    DeviceProfile("iphone12promax_1284x2778", 1284, 2778, status_bar=0, nav_bar=0, fmt="PNG"),
]

DEFAULT_DEVICES = [
    # Typical screen sizes; the viewer shows the image fitted to the screen on a black background.
    DeviceProfile("android_fhd", 1080, 2400, status_bar=80, nav_bar=0),
    DeviceProfile("android_hd", 720, 1600, status_bar=56, nav_bar=96),
    DeviceProfile("iphone_6_1", 1170, 2532, status_bar=141, nav_bar=102),
]
