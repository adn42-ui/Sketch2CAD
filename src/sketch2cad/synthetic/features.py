"""Cutout shapes: obround slots and rectangles with optional corner radii."""

from __future__ import annotations

from ..geometry import Arc, Line, Loop, Point


def obround_slot(center: Point, length: float, width: float, vertical: bool) -> Loop:
    """A slot with straight sides and round ends (length includes the ends)."""
    r = width / 2
    half = length / 2 - r  # distance from slot center to each end-arc center
    cx, cy = center.x, center.y
    if not vertical:
        left, right = Point(cx - half, cy), Point(cx + half, cy)
        return Loop([
            Line(Point(left.x, cy - r), Point(right.x, cy - r)),
            Arc(right, r, -90, 90),
            Line(Point(right.x, cy + r), Point(left.x, cy + r)),
            Arc(left, r, 90, 270),
        ])
    bottom, top = Point(cx, cy - half), Point(cx, cy + half)
    return Loop([
        Line(Point(cx + r, bottom.y), Point(cx + r, top.y)),
        Arc(top, r, 0, 180),
        Line(Point(cx - r, top.y), Point(cx - r, bottom.y)),
        Arc(bottom, r, 180, 360),
    ])


def rounded_rect(x0: float, y0: float, x1: float, y1: float, radius: float = 0.0) -> Loop:
    """A counter-clockwise rectangular cutout; corners are tangent arcs when ``radius`` > 0."""
    if radius <= 0:
        c = [Point(x0, y0), Point(x1, y0), Point(x1, y1), Point(x0, y1)]
        return Loop([Line(c[i], c[(i + 1) % 4]) for i in range(4)])
    r = radius
    return Loop([
        Line(Point(x0 + r, y0), Point(x1 - r, y0)),
        Arc(Point(x1 - r, y0 + r), r, 270, 0),
        Line(Point(x1, y0 + r), Point(x1, y1 - r)),
        Arc(Point(x1 - r, y1 - r), r, 0, 90),
        Line(Point(x1 - r, y1), Point(x0 + r, y1)),
        Arc(Point(x0 + r, y1 - r), r, 90, 180),
        Line(Point(x0, y1 - r), Point(x0, y0 + r)),
        Arc(Point(x0 + r, y0 + r), r, 180, 270),
    ])
