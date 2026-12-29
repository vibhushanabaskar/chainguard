"""Measure what a platform did to an image: size, JPEG quality, quantization tables, chroma subsampling.

Used on our real ForwardChain hops to build the simulator's platform profiles (Method: "calibrated simulator").
The JPEG quality is estimated by fitting the observed luminance quantization table to the standard
IJG (libjpeg) table scaled to quality q, q = 1..100. Platforms that use custom tables get a high fit error,
which we report; in that case the simulator reuses the measured tables directly instead of a quality number.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin

try:  # own iPhone photos (hop 0) are .heic
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# IJG standard tables (ITU T.81 Annex K), natural (row-major) order.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
])
STD_CHROMA = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
])
# zigzag index -> natural index
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
    54, 47, 55, 62, 63,
])
SAMPLING_NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "n/a"}


def ijg_table(base: np.ndarray, q: int) -> np.ndarray:
    q = int(np.clip(q, 1, 100))
    scale = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((base * scale + 50) / 100), 1, 255)


def to_natural(table) -> np.ndarray:
    """Pillow has returned tables in zigzag order in some versions and natural order in others.
    We return the ordering that best fits the standard table shape (low frequencies top-left)."""
    t = np.asarray(table, dtype=float)
    nat_from_zz = np.empty(64)
    nat_from_zz[ZIGZAG] = t
    # In natural order the top-left 8 coefficients of row 0 increase quickly to the right; use correlation with STD.
    c_as_is = np.corrcoef(t, STD_LUMA)[0, 1]
    c_zz = np.corrcoef(nat_from_zz, STD_LUMA)[0, 1]
    return nat_from_zz if c_zz > c_as_is else t


def estimate_quality(table, base: np.ndarray = STD_LUMA) -> tuple[int, float]:
    """Best IJG quality and the mean absolute table error at that quality (0 = exact IJG table)."""
    t = to_natural(table)
    errs = [np.abs(ijg_table(base, q) - t).mean() for q in range(1, 101)]
    q = int(np.argmin(errs)) + 1
    return q, float(errs[q - 1])


@dataclass
class ImageMeasure:
    file: str
    format: str
    width: int
    height: int
    max_side: int
    bytes: int
    md5: str
    jpeg_quality: int | None = None
    luma_table_err: float | None = None
    chroma_quality: int | None = None
    subsampling: str | None = None
    progressive: bool | None = None
    has_exif: bool | None = None
    has_icc: bool | None = None
    luma_table: list | None = None
    chroma_table: list | None = None

    def row(self, with_tables: bool = False) -> dict:
        d = asdict(self)
        if not with_tables:
            d.pop("luma_table"); d.pop("chroma_table")
        return d


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def measure(path: str | Path) -> ImageMeasure:
    path = Path(path)
    with Image.open(path) as im:
        m = ImageMeasure(
            file=str(path), format=im.format or "?", width=im.width, height=im.height,
            max_side=max(im.size), bytes=path.stat().st_size, md5=file_md5(path),
            has_exif=bool(im.info.get("exif")), has_icc=bool(im.info.get("icc_profile")),
        )
        if im.format == "JPEG":
            qt = im.quantization or {}
            if 0 in qt:
                m.jpeg_quality, m.luma_table_err = estimate_quality(qt[0])
                m.luma_table = [int(x) for x in to_natural(qt[0])]
            if 1 in qt:
                m.chroma_quality, _ = estimate_quality(qt[1], STD_CHROMA)
                m.chroma_table = [int(x) for x in to_natural(qt[1])]
            m.subsampling = SAMPLING_NAMES.get(JpegImagePlugin.get_sampling(im), "other")
            m.progressive = bool(im.info.get("progressive") or im.info.get("progression"))
    return m
