"""Render a FlatPattern as a clean raster image (the "perfect drawing").

The returned ``RenderInfo`` records how millimetres map to pixels, so labels can
be projected onto the image (and later, so distortions can carry the labels
along with them).

Pixel coordinates: origin top-left, x right, y down.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .annotations import annotated_extent
from .geometry import Arc, FlatPattern, Line, Loop, Point

_SHIFT = 4  # OpenCV fixed-point bits for sub-pixel drawing
_SCALE = 1 << _SHIFT


@dataclass
class RenderInfo:
    """How pattern coordinates (mm, y up) map to image pixels (y down)."""

    px_per_mm: float
    margin_mm: float
    pattern_min_x: float  # mm, left edge of the pattern's bounding box
    pattern_max_y: float  # mm, top edge of the pattern's bounding box
    width_px: int
    height_px: int

    def to_px(self, p: Point) -> tuple[float, float]:
        u = (p.x - self.pattern_min_x + self.margin_mm) * self.px_per_mm
        v = (self.pattern_max_y - p.y + self.margin_mm) * self.px_per_mm
        return u, v

    def to_mm(self, u: float, v: float) -> Point:
        return Point(
            u / self.px_per_mm - self.margin_mm + self.pattern_min_x,
            self.pattern_max_y + self.margin_mm - v / self.px_per_mm,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> RenderInfo:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _bbox(pattern: FlatPattern) -> tuple[float, float, float, float]:
    """Pattern extent in mm; with annotations it also covers their ink (dimensions sit outside the outline)."""
    if pattern.annotations:
        return annotated_extent(pattern)
    pts = pattern.boundary.ordered_points(arc_samples=64)
    xs, ys = [p.x for p in pts], [p.y for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def make_render_info(pattern: FlatPattern, px_per_mm: float = 4.0, margin_mm: float = 10.0) -> RenderInfo:
    """Canvas that fits the pattern plus a blank margin on every side."""
    min_x, min_y, max_x, max_y = _bbox(pattern)
    width_px = int(math.ceil((max_x - min_x + 2 * margin_mm) * px_per_mm))
    height_px = int(math.ceil((max_y - min_y + 2 * margin_mm) * px_per_mm))
    return RenderInfo(px_per_mm, margin_mm, min_x, max_y, width_px, height_px)


def _fixed(uv: tuple[float, float]) -> tuple[int, int]:
    return round(uv[0] * _SCALE), round(uv[1] * _SCALE)


def _polyline(img, info: RenderInfo, pts: list[Point], closed: bool, color: int, thickness: int) -> None:
    arr = np.array([_fixed(info.to_px(p)) for p in pts], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], closed, color, thickness, cv2.LINE_AA, shift=_SHIFT)


def _segment_points(seg, info: RenderInfo) -> list[Point]:
    if isinstance(seg, Line):
        return seg.sample(2)
    # Enough samples that the polyline error stays well under a pixel.
    radius_px = seg.radius * info.px_per_mm
    n = max(8, int(math.ceil(seg.sweep / 360 * 2 * math.pi * radius_px / 4)))
    return seg.sample(n)


def _draw_loop(img, info: RenderInfo, loop: Loop, color: int, thickness: int) -> None:
    for seg in loop.segments:
        _polyline(img, info, _segment_points(seg, info), False, color, thickness)


def _dashed_line(img, info, a: Point, b: Point, dash_mm: float, gap_mm: float, color: int, thickness: int):
    length = a.distance_to(b)
    if length == 0:
        return
    ux, uy = (b.x - a.x) / length, (b.y - a.y) / length
    t = 0.0
    while t < length:
        t_end = min(t + dash_mm, length)
        p0 = Point(a.x + ux * t, a.y + uy * t)
        p1 = Point(a.x + ux * t_end, a.y + uy * t_end)
        cv2.line(img, _fixed(info.to_px(p0)), _fixed(info.to_px(p1)), color, thickness, cv2.LINE_AA, shift=_SHIFT)
        t = t_end + gap_mm


def render(
    pattern: FlatPattern,
    px_per_mm: float = 4.0,
    margin_mm: float = 10.0,
    line_px: int = 2,
    dash_mm: float = 6.0,
    gap_mm: float = 3.0,
) -> tuple[np.ndarray, RenderInfo]:
    """Draw the pattern black-on-white. Returns (grayscale uint8 image, RenderInfo).

    Cut geometry is drawn solid; bend lines are drawn dashed, as on a real drawing.
    """
    info = make_render_info(pattern, px_per_mm, margin_mm)
    width_px, height_px = info.width_px, info.height_px

    img = np.full((height_px, width_px), 255, dtype=np.uint8)
    ink = 0

    _draw_loop(img, info, pattern.boundary, ink, line_px)
    for cutout in pattern.cutouts:
        _draw_loop(img, info, cutout, ink, line_px)
    for hole in pattern.holes:
        center = _fixed(info.to_px(hole.center))
        radius = round(hole.radius * px_per_mm * _SCALE)
        cv2.circle(img, center, radius, ink, line_px, cv2.LINE_AA, shift=_SHIFT)
    for bend in pattern.bends:
        _dashed_line(img, info, bend.start, bend.end, dash_mm, gap_mm, ink, line_px)

    return img, info
