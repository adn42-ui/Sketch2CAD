"""Outline shapes for the varied generator.

Method: every outline starts as a *rectilinear polygon* (counter-clockwise
vertex list on the grid, bounding box starting at the origin). Families:

* ``rectangle``  plain W x H
* ``L``          rectangle with one corner block removed
* ``T``          a bar with a stem
* ``U``          channel blank: rectangle with an open-ended rectangular slot
* ``notches``    rectangle with 1-3 rectangular notches cut into its edges
* ``tabs``       rectangle with 1-3 rectangular protrusions

T, U and L are built in one canonical orientation and rotated by a random
multiple of 90 degrees. Afterwards ``apply_corners`` treats the *convex*
corners (interior angle 90 degrees): sharp, chamfer (a line) or fillet (an arc
tangent to both neighbours). Concave corners always stay sharp. The result is a
``Loop`` whose segments run counter-clockwise.
"""

from __future__ import annotations

import math

import numpy as np

from ..geometry import Arc, Line, Loop, Point
from .layout import _overlaps, _snap

Vertex = tuple[float, float]

#: Corner sizes (chamfer leg / fillet radius) to choose from, mm.
CORNER_SIZES = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0)


def _normalise(verts: list[Vertex]) -> list[Vertex]:
    """Translate so the bounding box starts at the origin."""
    min_x = min(v[0] for v in verts)
    min_y = min(v[1] for v in verts)
    return [(x - min_x, y - min_y) for x, y in verts]


def _rotate(verts: list[Vertex], quarter_turns: int) -> list[Vertex]:
    for _ in range(quarter_turns % 4):
        verts = [(-y, x) for x, y in verts]  # 90 degrees counter-clockwise keeps the winding
    return _normalise(verts)


def bbox_size(verts: list[Vertex]) -> tuple[float, float]:
    xs, ys = [v[0] for v in verts], [v[1] for v in verts]
    return max(xs) - min(xs), max(ys) - min(ys)


def _frac(rng: np.random.Generator, lo: float, hi: float, total: float, g: float) -> float:
    return _snap(rng.uniform(lo, hi) * total, g)


def _outline_l(rng, w: float, h: float, g: float) -> list[Vertex]:
    cw, ch = _frac(rng, 0.3, 0.6, w, g), _frac(rng, 0.3, 0.6, h, g)
    verts = [(0, 0), (w, 0), (w, h - ch), (w - cw, h - ch), (w - cw, h), (0, h)]
    return _rotate(verts, int(rng.integers(0, 4)))


def _outline_t(rng, w: float, h: float, g: float) -> list[Vertex]:
    bar = _frac(rng, 0.25, 0.45, h, g)  # bar thickness, bar on top
    stem = _frac(rng, 0.25, 0.55, w, g)
    lo, hi = _snap(0.1 * w, g), _snap(w - stem - 0.1 * w, g)
    x0 = _snap(rng.uniform(lo, max(lo, hi)), g)
    x1 = x0 + stem
    verts = [(x0, 0), (x1, 0), (x1, h - bar), (w, h - bar), (w, h), (0, h), (0, h - bar), (x0, h - bar)]
    return _rotate(verts, int(rng.integers(0, 4)))


def _outline_u(rng, w: float, h: float, g: float) -> list[Vertex]:
    a1, a2 = _frac(rng, 0.2, 0.3, w, g), _frac(rng, 0.2, 0.3, w, g)
    depth = _frac(rng, 0.35, 0.7, h, g)
    verts = [(0, 0), (w, 0), (w, h), (w - a2, h), (w - a2, h - depth), (a1, h - depth), (a1, h), (0, h)]
    return _rotate(verts, int(rng.integers(0, 4)))


def _edge_features(rng, w: float, h: float, g: float, tabs: bool) -> list[Vertex]:
    """Rectangle with rectangular notches (cut in) or tabs (stick out) on its edges."""
    # (origin, direction along edge, inward normal, edge length, size across)
    edges = [
        ((0.0, 0.0), (1, 0), (0, 1), w, h),
        ((w, 0.0), (0, 1), (-1, 0), h, w),
        ((w, h), (-1, 0), (0, -1), w, h),
        ((0.0, h), (0, -1), (1, 0), h, w),
    ]
    sign = -1 if tabs else 1  # tabs go against the inward normal
    wanted = int(rng.integers(1, 4))
    placed: list[tuple[int, float, float, float]] = []  # edge, offset, width, depth
    boxes: list[tuple[float, float, float, float]] = []
    for _ in range(60):
        if len(placed) >= wanted:
            break
        k = int(rng.integers(0, 4))
        origin, d, n, length, across = edges[k]
        if tabs:
            fw, fd = _snap(rng.uniform(10, 30), g), _snap(rng.uniform(5, 15), g)
        else:
            fw, fd = _snap(rng.uniform(6, 20), g), _snap(rng.uniform(4, max(4.0, min(15.0, 0.25 * across))), g)
        lo, hi = 10.0, length - 10.0 - fw
        if hi < lo:
            continue
        a = _snap(rng.uniform(lo, hi), g)
        p0 = (origin[0] + d[0] * a, origin[1] + d[1] * a)
        p1 = (p0[0] + d[0] * fw + sign * n[0] * fd, p0[1] + d[1] * fw + sign * n[1] * fd)
        box = (min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))
        if any(_overlaps(box, other, 6.0) for other in boxes):
            continue
        boxes.append(box)
        placed.append((k, a, fw, fd))

    verts: list[Vertex] = []
    for k, (origin, d, n, _length, _across) in enumerate(edges):
        verts.append(origin)
        for _, a, fw, fd in sorted((f for f in placed if f[0] == k), key=lambda f: f[1]):
            s = sign * fd
            base0 = (origin[0] + d[0] * a, origin[1] + d[1] * a)
            base1 = (origin[0] + d[0] * (a + fw), origin[1] + d[1] * (a + fw))
            verts += [base0, (base0[0] + n[0] * s, base0[1] + n[1] * s),
                      (base1[0] + n[0] * s, base1[1] + n[1] * s), base1]
    return _normalise(verts)


def build_outline(rng: np.random.Generator, family: str, w: float, h: float, g: float) -> list[Vertex]:
    """Counter-clockwise rectilinear vertex list for an outline family."""
    if family == "rectangle":
        return [(0, 0), (w, 0), (w, h), (0, h)]
    if family == "L":
        return _outline_l(rng, w, h, g)
    if family == "T":
        return _outline_t(rng, w, h, g)
    if family == "U":
        return _outline_u(rng, w, h, g)
    if family == "notches":
        return _edge_features(rng, w, h, g, tabs=False)
    if family == "tabs":
        return _edge_features(rng, w, h, g, tabs=True)
    raise ValueError(f"unknown outline family {family!r}")


# --------------------------------------------------------------------------- #
# Corner treatments
# --------------------------------------------------------------------------- #


def _weighted_choice(rng: np.random.Generator, table: dict[str, float]) -> str:
    names = list(table)
    p = np.array([table[n] for n in names], dtype=float)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def _angle(dx: float, dy: float) -> float:
    return float(round(math.degrees(math.atan2(dy, dx))) % 360)


def apply_corners(rng: np.random.Generator, verts: list[Vertex], styles: dict[str, float]) -> Loop:
    """Turn a rectilinear polygon into a Loop, treating convex corners.

    Half of the parts use one style and size for every convex corner, the
    others choose per corner. A corner takes at most 40% of each adjacent edge,
    so two corners never meet; where nothing fits, the corner stays sharp.
    """
    n = len(verts)
    info = []  # per vertex: (is_convex, d_in, d_out, max_size)
    for i in range(n):
        prev, cur, nxt = verts[i - 1], verts[i], verts[(i + 1) % n]
        lin = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
        lout = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
        d_in = ((cur[0] - prev[0]) / lin, (cur[1] - prev[1]) / lin)
        d_out = ((nxt[0] - cur[0]) / lout, (nxt[1] - cur[1]) / lout)
        convex = d_in[0] * d_out[1] - d_in[1] * d_out[0] > 0
        info.append((convex, d_in, d_out, 0.4 * min(lin, lout)))

    convex_ids = [i for i in range(n) if info[i][0]]
    part_level = rng.random() < 0.5
    plan: dict[int, tuple[str, float]] = {}
    if part_level and convex_ids:
        style = _weighted_choice(rng, styles)
        limit = min(info[i][3] for i in convex_ids)
        sizes = [s for s in CORNER_SIZES if s <= limit]
        if style != "sharp" and sizes:
            size = float(rng.choice(sizes))
            plan = {i: (style, size) for i in convex_ids}
    else:
        for i in convex_ids:
            style = _weighted_choice(rng, styles)
            sizes = [s for s in CORNER_SIZES if s <= info[i][3]]
            if style != "sharp" and sizes:
                plan[i] = (style, float(rng.choice(sizes)))

    entries = []  # per vertex: (entry point, exit point, corner segment or None)
    for i in range(n):
        v = Point(*verts[i])
        if i not in plan:
            entries.append((v, v, None))
            continue
        style, s = plan[i]
        _, d_in, d_out, _ = info[i]
        t1 = Point(v.x - d_in[0] * s, v.y - d_in[1] * s)
        t2 = Point(v.x + d_out[0] * s, v.y + d_out[1] * s)
        if style == "chamfer":
            seg = Line(t1, t2)
        else:
            left = (-d_in[1], d_in[0])  # inward side for a counter-clockwise loop
            center = Point(t1.x + left[0] * s, t1.y + left[1] * s)
            seg = Arc(center, s, _angle(-left[0], -left[1]), _angle(d_in[0], d_in[1]))
        entries.append((t1, t2, seg))

    segments = []
    for i in range(n):
        _, prev_exit, _ = entries[i - 1]
        entry, _, corner = entries[i]
        segments.append(Line(prev_exit, entry))
        if corner is not None:
            segments.append(corner)
    return Loop(segments)
