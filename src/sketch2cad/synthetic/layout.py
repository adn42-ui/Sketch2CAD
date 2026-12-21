"""Placement bookkeeping: rectangles, clearances, and the grid."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import Loop, Point

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


def _overlaps(a: Rect, b: Rect, clearance: float) -> bool:
    return not (
        a[2] + clearance <= b[0]
        or b[2] + clearance <= a[0]
        or a[3] + clearance <= b[1]
        or b[3] + clearance <= a[1]
    )


def _snap(value: float, grid: float) -> float:
    return round(value / grid) * grid


@dataclass
class _Layout:
    """Rectangular part: features need only stay inside the width x height box."""

    width: float
    height: float
    edge_clear: float
    bend_clear: float
    bend_bands: list[Rect] = field(default_factory=list)
    placed: list[Rect] = field(default_factory=list)

    def fits(self, r: Rect) -> bool:
        x0, y0, x1, y1 = r
        e = self.edge_clear
        if x0 < e or y0 < e or x1 > self.width - e or y1 > self.height - e:
            return False
        if any(_overlaps(r, band, self.bend_clear) for band in self.bend_bands):
            return False
        return not any(_overlaps(r, other, e) for other in self.placed)


class _OutlineLayout:
    """Any outline: features must also stay ``edge_clear`` away from the boundary.

    The boundary is sampled finely (about 2 degrees per arc step) into line
    segments. A feature's bounding box, grown by the clearance, may not be
    crossed by any boundary segment, and its centre must be inside the part.
    That is conservative (never too close) but exact for straight edges.
    """

    ARC_MARGIN = 0.01  # mm, covers the chord-vs-arc error of the sampling

    def __init__(self, boundary: Loop, edge_clear: float, bend_clear: float):
        self.boundary = boundary
        self.edge_clear = edge_clear
        self.bend_clear = bend_clear
        pts = boundary.ordered_points(arc_samples=46)
        a = np.array([[p.x, p.y] for p in pts])
        self._a0, self._a1 = a, np.roll(a, -1, axis=0)
        self.bend_bands: list[Rect] = []
        self.placed: list[Rect] = []

    def _boundary_crosses_open_rect(self, r: Rect) -> bool:
        x0, y0, x1, y1 = r
        eps = 1e-9
        p, q = self._a0, self._a1
        # Separating-axis test (rectangle axes, then the segment's normal).
        bbox_hit = (
            (np.maximum(p[:, 0], q[:, 0]) > x0 + eps)
            & (np.minimum(p[:, 0], q[:, 0]) < x1 - eps)
            & (np.maximum(p[:, 1], q[:, 1]) > y0 + eps)
            & (np.minimum(p[:, 1], q[:, 1]) < y1 - eps)
        )
        if not bbox_hit.any():
            return False
        p, q = p[bbox_hit], q[bbox_hit]
        dx, dy = q[:, 0] - p[:, 0], q[:, 1] - p[:, 1]
        orients = np.stack(
            [dx * (cy - p[:, 1]) - dy * (cx - p[:, 0]) for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        )
        straddle = (orients.min(axis=0) < -eps) & (orients.max(axis=0) > eps)
        return bool(straddle.any())

    def _clear_of_others(self, r: Rect) -> bool:
        if any(_overlaps(r, band, self.bend_clear) for band in self.bend_bands):
            return False
        return not any(_overlaps(r, other, self.edge_clear) for other in self.placed)

    def fits_rect(self, r: Rect) -> bool:
        m = self.edge_clear + self.ARC_MARGIN
        grown = (r[0] - m, r[1] - m, r[2] + m, r[3] + m)
        if not self.boundary.contains(Point((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)):
            return False
        if self._boundary_crosses_open_rect(grown):
            return False
        return self._clear_of_others(r)

    def fits_circle(self, center: Point, radius: float) -> bool:
        r = (center.x - radius, center.y - radius, center.x + radius, center.y + radius)
        if not self.boundary.contains(center):
            return False
        if self.boundary.distance_to_point(center) < radius + self.edge_clear + self.ARC_MARGIN:
            return False
        return self._clear_of_others(r)
