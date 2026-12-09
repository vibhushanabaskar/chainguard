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
    max_side: int                      # longest side after the platform's resize (no upscaling)
    quality: int | None = 75           # IJG quality; ignored if qtables is given
    quality_jitter: int = 0            # +- range sampled per hop (measured spread across images)
    subsampling: str = "4:2:0"
    qtables: list[list[int]] | None = None   # measured luma/chroma tables (natural order), overrides quality
    resample: str = "bilinear"
    strip_metadata: bool = True
    source: str = "placeholder"        # placeholder | measured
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


def load_platforms(folder: str | Path) -> dict[str, PlatformProfile]:
    return {p.stem: PlatformProfile.from_yaml(p) for p in sorted(Path(folder).glob("*.yaml"))}


DEFAULT_DEVICES = [
    # Typical screen sizes; the viewer shows the image fitted to the screen on a black background.
    DeviceProfile("android_fhd", 1080, 2400, status_bar=80, nav_bar=0),
    DeviceProfile("android_hd", 720, 1600, status_bar=56, nav_bar=96),
    DeviceProfile("iphone_6_1", 1170, 2532, status_bar=141, nav_bar=102),
]
