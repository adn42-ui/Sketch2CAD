"""Digital drawings (tablet / drawing-app exports, screenshots) as pipeline input.

A photo of paper needs a page finder, perspective rectification and lighting removal (``preprocess``). A
digital image has none of that: no page, no perspective, no paper texture, any size, any background
colour (possibly transparent), possibly coloured and anti-aliased strokes. This module produces the same
thing ``preprocess.preprocess`` does, a ``PreprocessResult`` (page image, ink mask with 255 = ink, and the
transform from the input), so everything downstream (detection, reconstruction, DXF) is unchanged.

Steps (``digital_preprocess``):

1. ``load_any`` / ``to_bgr``: decode (incl. alpha, 16-bit, grey) and flatten transparency.
2. ``estimate_background``: the modal colour (digital backgrounds are flat).
3. ``contrast_map``: colour distance from the background, so coloured strokes and light-on-dark work.
4. binarise with a threshold relative to the strokes' own contrast, keep the ink's bounding box.
5. **normalise the scale**: ``detect`` is tuned to stroke widths of a few pixels on a drawing roughly
   1000 px across (what a rectified A4 photo gives), so the crop is resized until the measured stroke
   width is ``TARGET_STROKE_PX``, within ``DIAG_RANGE`` for the drawing size. A 4000 px canvas and an 800 px
   canvas of the same drawing therefore give (almost) the same ink mask.
6. pad with a page-like margin and return the transform input px -> page px.

Scale in mm is not known (there is no A4 page). It comes from the user's width/height as usual; without
them ``assumed_px_per_mm`` is a guess (the file's DPI if present, else 96 DPI) and the pipeline says so in
its warnings.

``classify_input`` decides photo vs digital for ``input="auto"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .preprocess import PreprocessResult

TARGET_STROKE_PX = 3.0  # stroke width (detect's own estimate, ~2 x median skeleton distance) after normalising
DIAG_RANGE = (700.0, 2400.0)  # allowed drawing diagonal (px) after normalising (photo pages give ~700-1300)
MARGIN_FRAC = 0.15  # page-like margin around the ink, as a fraction of the drawing's longer side
DEFAULT_DPI = 96.0
_THIN = 0.06  # contrast below this is never ink


class NoInk(RuntimeError):
    """The image has no strokes distinguishable from its background."""


@dataclass
class DigitalInfo:
    """What ``digital_preprocess`` decided (kept on ``PipelineResult.digital``)."""

    scale: float  # input px -> page px
    stroke_px_native: float  # measured stroke width in the input (px)
    background_bgr: tuple[int, int, int]
    had_alpha: bool
    threshold: float
    crop_xywh: tuple[int, int, int, int]  # ink bounding box in the input (x, y, w, h)
    dpi: float | None  # from the file, if it says
    assumed_px_per_mm: float  # PAGE px per mm if no size is given (a GUESS)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_any(path: str | Path) -> tuple[np.ndarray, float | None]:
    """Decode a raster image keeping alpha / bit depth. Returns ``(array, dpi or None)``.

    PNG (incl. transparent), JPEG, BMP, TIFF, WebP. PDF is not supported (no renderer is installed):
    export the page as PNG.
    """
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        raise ValueError("PDF input is not supported (no PDF renderer is installed); export the drawing as PNG.")
    data = np.fromfile(str(path), dtype=np.uint8) if path.is_file() else np.empty(0, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        raise FileNotFoundError(f"could not read an image from {path}")
    dpi = None
    try:
        from PIL import Image
        with Image.open(path) as im:
            d = im.info.get("dpi")
            if d and float(d[0]) > 1:
                dpi = float(d[0])
    except Exception:
        pass
    return img, dpi


def _to_u8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img >> 8).astype(np.uint8)
    return np.clip(img.astype(np.float32) * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)


def has_transparency(img: np.ndarray) -> bool:
    """True if the image has an alpha channel with real transparency (more than 0.1% of pixels)."""
    if img.ndim != 3 or img.shape[2] != 4:
        return False
    a = _to_u8(img[..., 3])
    return bool((a < 250).mean() > 1e-3)


def to_bgr(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Any decoded image -> flat BGR uint8. Transparent areas are composited onto white, or onto black if
    the opaque strokes are all light (white ink on a transparent canvas). Returns ``(bgr, had_alpha)``."""
    img = _to_u8(img)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), False
    if img.shape[2] == 1:
        return cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR), False
    if img.shape[2] == 3:
        return np.ascontiguousarray(img), False
    bgr, alpha = img[..., :3], img[..., 3]
    if not has_transparency(img):
        return np.ascontiguousarray(bgr), False
    solid = alpha > 128
    lum = bgr[solid].mean(axis=1) if solid.any() else np.array([0.0])
    bg = 0.0 if float(np.median(lum)) > 170 else 255.0
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    out = bgr.astype(np.float32) * a + bg * (1 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), True


# --------------------------------------------------------------------------- #
# Background and ink
# --------------------------------------------------------------------------- #


def _sample(bgr: np.ndarray, max_px: int = 1_500_000) -> np.ndarray:
    h, w = bgr.shape[:2]
    step = max(1, int(np.sqrt(h * w / max_px)))
    return bgr[::step, ::step]


def estimate_background(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Modal colour of the image and the fraction of pixels within 6 levels of it."""
    s = _sample(bgr).reshape(-1, 3)
    q = (s >> 3).astype(np.int32)
    key = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    mode = np.bincount(key).argmax()
    sel = s[key == mode]
    bg = np.median(sel, axis=0)
    frac = float((np.abs(s.astype(np.int16) - bg).max(axis=1) <= 6).mean())
    return bg.astype(np.float32), frac


def contrast_map(bgr: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Colour distance from the background in [0, 1] (1 = as far as black from white)."""
    d = bgr.astype(np.float32) - bg.astype(np.float32)
    return np.sqrt((d * d).sum(axis=2)) / 441.673


def stroke_threshold(contrast: np.ndarray) -> float:
    """Ink cut-off: half the stroke contrast (the 90th percentile of everything not background)."""
    s = _sample(contrast[..., None])[..., 0]
    nz = s[s > _THIN]
    if nz.size == 0:
        raise NoInk("no strokes found: the image is a single colour")
    core = float(np.percentile(nz, 90))
    return float(np.clip(0.5 * core, _THIN, 0.45))


def _clean(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < min_area
    small[0] = False
    mask = mask.copy()
    mask[small[labels]] = 0
    return mask


def native_stroke_width(mask: np.ndarray) -> float:
    """Stroke width (same units as ``primitives.estimate_stroke_width``: 2 x the median ridge distance)."""
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist > 0)
    vals = dist[ridge]
    return float(2 * np.median(vals)) if vals.size else 1.0


def assumed_px_per_mm(dpi: float | None, scale: float) -> float:
    """Page px per mm if the user gives no size: input pixels at the file's DPI (96 if absent)."""
    return (dpi or DEFAULT_DPI) / 25.4 * scale


def digital_preprocess(img: np.ndarray, dpi: float | None = None) -> tuple[PreprocessResult, DigitalInfo]:
    """Digital image (any decoded array, see ``load_any``) -> ``PreprocessResult`` for the detector."""
    bgr, had_alpha = to_bgr(img)
    H, W = bgr.shape[:2]
    bg, _ = estimate_background(bgr)
    contrast = contrast_map(bgr, bg)
    thr = stroke_threshold(contrast)
    native = (contrast > thr).astype(np.uint8) * 255
    native = _clean(native, max(2, int(1e-6 * H * W)))
    ys, xs = np.nonzero(native)
    if xs.size == 0:
        raise NoInk("no strokes found")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    w_nat = native_stroke_width(native[y0:y1, x0:x1])
    diag = float(np.hypot(bw, bh))
    s = TARGET_STROKE_PX / max(w_nat, 1.0)
    s = float(np.clip(s, DIAG_RANGE[0] / diag, DIAG_RANGE[1] / diag))
    notes = []

    pad = int(round(MARGIN_FRAC * max(bw, bh)))
    cx0, cy0 = x0 - pad, y0 - pad
    cw, ch = bw + 2 * pad, bh + 2 * pad
    ow, oh = max(8, int(round(cw * s))), max(8, int(round(ch * s)))
    # Crop with constant padding (the padding is background / zero contrast).
    def crop(a, fill):
        top, left = max(0, -cy0), max(0, -cx0)
        bottom, right = max(0, cy0 + ch - H), max(0, cx0 + cw - W)
        inner = a[max(cy0, 0):min(cy0 + ch, H), max(cx0, 0):min(cx0 + cw, W)]
        return cv2.copyMakeBorder(inner, top, bottom, left, right, cv2.BORDER_CONSTANT, value=fill)

    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    c_small = cv2.resize(crop(contrast, 0.0), (ow, oh), interpolation=interp)
    page = cv2.resize(crop(bgr, tuple(float(v) for v in bg)), (ow, oh), interpolation=interp)
    # Thin lines lose peak contrast when resampled: lower the cut-off in proportion to the width.
    thr_scaled = thr * min(1.0, 0.5 + 0.5 * min(1.0, w_nat * s / TARGET_STROKE_PX))
    mask = (c_small > thr_scaled).astype(np.uint8) * 255
    mask = _clean(mask, max(4, int(2e-5 * ow * oh)))
    M = np.array([[s, 0, (-cx0) * s], [0, s, (-cy0) * s], [0, 0, 1]], np.float64)
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    info = DigitalInfo(scale=s, stroke_px_native=w_nat, background_bgr=tuple(int(round(v)) for v in bg),
                       had_alpha=had_alpha, threshold=thr, crop_xywh=(x0, y0, bw, bh), dpi=dpi,
                       assumed_px_per_mm=assumed_px_per_mm(dpi, s), notes=notes)
    return PreprocessResult(corners, M, page, mask), info


# --------------------------------------------------------------------------- #
# Photo or digital?
# --------------------------------------------------------------------------- #


def classify_input(img: np.ndarray) -> tuple[str, dict]:
    """Decide ``"photo"`` or ``"digital"`` for ``input="auto"``. Returns ``(mode, evidence)``.

    Digital if the image has real transparency, or ALL of:

    * one colour dominates (>= 50% of pixels within 6 levels of the modal colour): a flat canvas, where a
      photo's page has lighting gradients, noise and a desk around it;
    * that colour also fills the image border (>= 90% of a border strip within 8 levels): a photo has the
      desk, not paper, at its edge (when the page fills the frame, photo preprocessing would fail anyway);
    * the background is flat pixel to pixel (>= 60% of horizontally adjacent pixel pairs identical): no
      sensor noise.
    """
    ev: dict = {"alpha": has_transparency(img)}
    if ev["alpha"]:
        ev["reason"] = "alpha channel with transparent pixels"
        return "digital", ev
    bgr, _ = to_bgr(img)
    bg, dom = estimate_background(bgr)
    h, w = bgr.shape[:2]
    b = max(2, int(0.015 * max(h, w)))
    strip = np.concatenate([bgr[:b].reshape(-1, 3), bgr[-b:].reshape(-1, 3), bgr[:, :b].reshape(-1, 3),
                            bgr[:, -b:].reshape(-1, 3)])
    border = float((np.abs(strip.astype(np.int16) - bg).max(axis=1) <= 8).mean())
    s = _sample(bgr)
    flat = float((s[:, 1:] == s[:, :-1]).all(axis=2).mean())
    ev.update(dominant_frac=dom, border_frac=border, flat_frac=flat)
    digital = dom >= 0.5 and border >= 0.9 and flat >= 0.6
    ev["reason"] = "flat single-colour canvas" if digital else "textured / lit background, as in a photo"
    return ("digital" if digital else "photo"), ev
