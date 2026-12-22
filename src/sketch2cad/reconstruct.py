"""Turn raw detections into clean, dimensioned CAD geometry (a FlatPattern).

Method (``reconstruct``):

1. **Straighten.** The drawing's overall rotation on the page is estimated from
   the cut lines (length-weighted mean of 4*angle) and undone for every
   primitive.
2. **Graph.** ``graph.build_graph`` turns the strokes into a planar graph: the
   outer loop is the outline, inner loops are cutouts, circles are holes,
   slots stay obround slots and bend lines are stretched onto the outline.
3. **Scale.** Pixels become mm from the known overall width and/or height of
   the (axis-snapped) outline, both given meaning x and y are scaled
   separately, or fall back to assuming an A4 page.
4. **Snap, per loop** (``_shape_loop``). Every straight edge within
   ``angle_snap_deg`` of horizontal/vertical becomes exactly so (about its
   midpoint) and edges within ``chamfer_snap_deg`` of 45 degrees become exactly
   45 degrees; other chamfers keep their angle. Corners are recomputed as
   intersections of the neighbouring edges, so the loop stays closed, and
   rounded to ``grid_mm``. An arc between two lines whose sweep matches the
   corner's turn is a **fillet**: the corner and the radius (to the grid) are
   snapped and the tangent points are recomputed from the snapped lines, so
   the arc is exactly tangent. Any other arc keeps its endpoints (corners on
   the grid) and a grid radius. Fillets and chamfers smaller than two stroke
   widths are not drawable, so they become sharp corners.
5. **Features.** Holes and slots are rounded to the grid; bend lines are
   snapped, then stretched exactly to the final outline (arcs included).
6. **Validate.** Anything that would make an invalid part is dropped with a
   warning rather than exported. A pattern that still fails ``validate()`` is
   never returned: the result is then ``pattern=None`` with warnings.

If the graph has no closed outer loop (or the graph path cannot produce a valid
pattern) the previous method is used as a fallback and a warning says so: the
outline is the convex hull of the cut lines. That keeps plain rectangles at
least as good as before.

Bend direction, angle and radius are not written on the drawing yet (that
needs dimension/annotation reading), so they are filled with defaults and
flagged in ``metadata["assumed"]``.

Conventions: the graph is in page pixels with y down. The loop shaping works
in a y-up frame (``(x, -y)`` in pixels, then mm), where CAD arcs run
counter-clockwise from start to end. A page-pixel ``ArcSegment`` runs through
*increasing* page angle, which is clockwise on the page; its angles negate
when converted (``cad_start = -page_end``, ``cad_end = -page_start``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .detect import Detections, Segment, merge_collinear
from .geometry import Arc, BendLine, FlatPattern, Hole, Line, Loop, Point
from .graph import SketchGraph, build_graph
from .primitives import ArcSegment, Circle, Slot
from .synthetic import obround_slot


@dataclass
class ReconstructOptions:
    width_mm: float | None = None  # true overall width of the outline
    height_mm: float | None = None  # true overall height; with width, scales x and y separately
    page_long_side_mm: float = 297.0  # fallback scale: assume an A4 page
    thickness: float = 1.0
    grid_mm: float = 0.5
    angle_snap_deg: float = 5.0  # edges this close to horizontal/vertical become exactly so
    chamfer_snap_deg: float = 4.0  # slanted edges this close to 45 degrees become exactly 45
    min_corner_strokes: float = 2.0  # fillets / chamfers smaller than this many stroke widths become sharp corners
    bend_direction: str = "up"
    bend_angle: float = 90.0
    # WP11 (opt-in; the defaults leave every existing result unchanged): refine the geometry with the constraint
    # solver (solve.py) using written dimensions. ``dimensions`` are ``dimensions.DimensionInput``s.
    solve: bool = False
    dimensions: list | None = None
    solve_options: object | None = None  # solve.SolveOptions
    alignment: object | None = None  # solve.Alignment, for pattern_mm inputs


@dataclass
class Reconstruction:
    pattern: FlatPattern | None
    px_per_mm: float
    rotation_deg: float
    warnings: list[str] = field(default_factory=list)
    used_fallback: bool = False  # True if the convex-hull outline path produced the pattern
    frame: tuple | None = None  # (x0, y0, ppm_x, ppm_y) of the graph path's pixel -> mm mapping (y-up px)
    solve_report: object | None = None  # solve.SolveReport when ReconstructOptions.solve was used


# --------------------------------------------------------------------------- #
# Geometry helpers (page pixels) - also used by the convex-hull fallback
# --------------------------------------------------------------------------- #


def _dominant_rotation(lines: list[Segment]) -> float:
    """Rotation (deg) that best aligns the lines with the x/y axes.

    Uses the length-weighted circular mean of 4*angle, so 0, 90, 180 and 270
    degrees all count as "aligned".
    """
    if not lines:
        return 0.0
    a = np.radians([s.angle_deg for s in lines]) * 4
    L = np.array([s.length for s in lines])
    return math.degrees(math.atan2((L * np.sin(a)).sum(), (L * np.cos(a)).sum()) / 4)


def _rotate(p, c, deg: float) -> np.ndarray:
    r = math.radians(deg)
    m = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    return (np.asarray(p, float) - c) @ m.T + c


def _snap_segment(s: Segment, snap_deg: float) -> Segment:
    """Make a nearly horizontal/vertical segment exactly so (about its midpoint)."""
    a = s.angle_deg
    p0, p1 = np.array(s.p0), np.array(s.p1)
    mid = (p0 + p1) / 2
    if min(a, 180 - a) <= snap_deg:  # horizontal
        return Segment((p0[0], mid[1]), (p1[0], mid[1]))
    if abs(a - 90) <= snap_deg:  # vertical
        return Segment((mid[0], p0[1]), (mid[0], p1[1]))
    return s


def _line_intersection(a: Segment, b: Segment) -> np.ndarray | None:
    p, r = np.array(a.p0), np.subtract(a.p1, a.p0)
    q, s = np.array(b.p0), np.subtract(b.p1, b.p0)
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9 * max(np.linalg.norm(r) * np.linalg.norm(s), 1e-9):
        return None
    t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den
    return p + t * r


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(float)


def _dist_to_polygon(p: np.ndarray, poly: np.ndarray) -> float:
    best = math.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def _polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def build_outline(lines: list[Segment], size: float) -> tuple[np.ndarray | None, list[Segment]]:
    """Closed *convex* outline polygon (page px) from cut lines (the fallback method).

    Returns (vertices, unused lines).
    """
    if len(lines) < 3:
        return None, lines
    ends = np.array([p for s in lines for p in (s.p0, s.p1)], float)
    hull = _convex_hull(ends)
    tol = 0.03 * size
    outer, inner = [], []
    for s in lines:
        mid = (np.array(s.p0) + np.array(s.p1)) / 2
        (outer if _dist_to_polygon(mid, hull) < tol else inner).append(s)
    # Pieces of one outline edge: on the hull and pointing the same way. Join
    # them however wide the gap (a bend crossing or a pen skip can split an edge).
    outer = merge_collinear(outer, 0.0, size, gap_frac=1.0, offset_frac=0.025, angle_tol=6.0)
    if len(outer) < 3:
        return None, lines
    centre = np.mean([(np.array(s.p0) + np.array(s.p1)) / 2 for s in outer], axis=0)
    outer.sort(key=lambda s: math.atan2(*(((np.array(s.p0) + np.array(s.p1)) / 2 - centre)[::-1])))
    verts = []
    for i in range(len(outer)):
        v = _line_intersection(outer[i - 1], outer[i])
        if v is None:
            return None, lines
        verts.append(v)
    poly = np.array(verts)
    if _polygon_area(poly) < 0.6 * _polygon_area(hull):
        return None, lines
    return poly, inner


def _clip_line_to_polygon(seg: Segment, poly: np.ndarray) -> Segment | None:
    """The chord where the infinite line through ``seg`` crosses the polygon."""
    hits = []
    for i in range(len(poly)):
        edge = Segment(tuple(poly[i]), tuple(poly[(i + 1) % len(poly)]))
        x = _line_intersection(seg, edge)
        if x is None:
            continue
        a, b = poly[i], poly[(i + 1) % len(poly)]
        t = ((x - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12)
        if -1e-6 <= t <= 1 + 1e-6:
            hits.append(x)
    if len(hits) < 2:
        return None
    d = np.subtract(seg.p1, seg.p0)
    d = d / max(np.linalg.norm(d), 1e-12)
    ts = [float((h - np.array(seg.p0)) @ d) for h in hits]
    a, b = hits[int(np.argmin(ts))], hits[int(np.argmax(ts))]
    return Segment(tuple(a), tuple(b))


# --------------------------------------------------------------------------- #
# Loop shaping (y-up frame: pixels with y negated, or mm)
# --------------------------------------------------------------------------- #


_CLUSTER_STROKES = 1.0  # parallel edges closer than this many stroke widths are one line


class _Degenerate(Exception):
    """A loop collapsed (too few corners) while being shaped."""


@dataclass
class _Item:
    """One graph edge in loop traversal order, in the y-up frame."""

    kind: str  # 'line' | 'arc'
    a: np.ndarray  # start node
    b: np.ndarray  # end node
    center: np.ndarray | None = None
    radius: float = 0.0
    ccw: bool = True  # arcs: traversed counter-clockwise (CAD sense)
    sweep: float = 0.0  # arcs: swept angle in degrees (0..360)


def _up(p) -> np.ndarray:
    """Page px (y down) -> y-up frame."""
    return np.array([float(p[0]), -float(p[1])])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.zeros(2)


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _loop_items(graph: SketchGraph, loop: list[tuple[int, bool]]) -> list[_Item]:
    """Graph loop -> items in traversal order, in the y-up frame.

    A graph arc runs node_a -> node_b through increasing page angle (clockwise
    on the page = clockwise in CAD), so a forward traversal is clockwise and a
    reversed one counter-clockwise.
    """
    items = []
    for eid, rev in loop:
        e = graph.edges[eid]
        na, nb = (e.node_b, e.node_a) if rev else (e.node_a, e.node_b)
        a, b = _up(graph.nodes[na].xy), _up(graph.nodes[nb].xy)
        if e.kind == "arc":
            g = e.geometry
            items.append(_Item("arc", a, b, _up(g.center), float(g.radius), bool(rev), float(g.sweep_deg)))
        else:
            items.append(_Item("line", a, b))
    return items


def _map_items(items: list[_Item], x0: float, y0: float, ppm_x: float, ppm_y: float, ppm: float) -> list[_Item]:
    def m(p):
        return np.array([(p[0] - x0) / ppm_x, (p[1] - y0) / ppm_y])

    return [_Item(it.kind, m(it.a), m(it.b), None if it.center is None else m(it.center), it.radius / ppm,
                  it.ccw, it.sweep) for it in items]


def _circle_points(line_p, line_d, c, r, near) -> np.ndarray:
    """Point of line (p + t d) / circle intersection nearest to ``near``; the foot of the
    centre on the line if the line misses the circle."""
    f = line_p - c
    b = float(f @ line_d)
    disc = b * b - float(f @ f) + r * r
    if disc < 0:
        return line_p - float((line_p - c) @ line_d) * line_d
    s = math.sqrt(disc)
    cands = [line_p + (-b - s) * line_d, line_p + (-b + s) * line_d]
    return min(cands, key=lambda q: float(np.hypot(*(q - near))))


def _circle_circle(c1, r1, c2, r2, near) -> np.ndarray | None:
    d = float(np.hypot(*(c2 - c1)))
    if d < 1e-9 or d > r1 + r2 or d < abs(r1 - r2):
        return None
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h = math.sqrt(max(r1 * r1 - a * a, 0.0))
    u = (c2 - c1) / d
    base = c1 + a * u
    n = np.array([-u[1], u[0]])
    cands = [base + h * n, base - h * n]
    return min(cands, key=lambda q: float(np.hypot(*(q - near))))


def _angle_deg(v: np.ndarray) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


def _arc_extent(c: np.ndarray, r: float, a0: float, sweep: float) -> list[np.ndarray]:
    """End points and axis-extreme points of a CCW arc (y-up)."""
    pts = [c + r * np.array([math.cos(math.radians(a0)), math.sin(math.radians(a0))]),
           c + r * np.array([math.cos(math.radians(a0 + sweep)), math.sin(math.radians(a0 + sweep))])]
    for k in range(4):
        if (90 * k - a0) % 360.0 <= sweep:
            pts.append(c + r * np.array([math.cos(math.radians(90 * k)), math.sin(math.radians(90 * k))]))
    return pts


def _segments_bbox(segs: list) -> tuple[float, float, float, float]:
    pts: list[np.ndarray] = []
    for s in segs:
        if isinstance(s, Line):
            pts += [np.array([s.start.x, s.start.y]), np.array([s.end.x, s.end.y])]
        else:
            pts += _arc_extent(np.array([s.center.x, s.center.y]), s.radius, s.start_angle, s.sweep)
    P = np.array(pts)
    return float(P[:, 0].min()), float(P[:, 0].max()), float(P[:, 1].min()), float(P[:, 1].max())


def _grid(v, g: float | None):
    if not g:
        return v
    return np.round(np.asarray(v, float) / g) * g


def _snap_tolerance(base_deg: float, length: float, stroke: float) -> float:
    """Angle tolerance for snapping one edge: the global one, widened for short edges, whose ends
    cannot be placed better than about 2.5 stroke widths (capped at 12 degrees)."""
    if stroke <= 0 or length <= 0:
        return base_deg
    return min(max(base_deg, math.degrees(math.atan2(2.5 * stroke, length))), 12.0)


def _shape_loop(items: list[_Item], snap_deg: float, chamfer_deg: float, grid: float | None,
                min_corner: float, stroke: float = 0.0,
                dropped: list[tuple[str, float]] | None = None) -> list[Line | Arc]:
    """Clean one loop (see the module docstring, step 4). Works in a y-up frame.

    ``grid`` None means no rounding (used to measure extents); ``min_corner`` is the
    smallest fillet radius / chamfer leg that is kept and ``stroke`` the pen width, both in the frame's units.
    Corner features turned into sharp corners are appended to ``dropped`` as ("radius" | "chamfer", size).
    """
    n = len(items)
    if n < 3:
        raise _Degenerate("fewer than three edges")
    unit_dir = [_unit(it.b - it.a) if it.kind == "line" else None for it in items]

    # ---- role of every item ---- #
    role: list[str] = []
    fillet_r: dict[int, float] = {}
    for i, it in enumerate(items):
        pi, ni = (i - 1) % n, (i + 1) % n
        prv, nxt = items[pi], items[ni]
        if it.kind == "arc":
            if prv.kind == "line" and nxt.kind == "line":
                u, w = unit_dir[pi], unit_dir[ni]
                turn = math.degrees(math.atan2(_cross(u, w), float(u @ w)))
                if it.radius < min_corner and 30 <= abs(turn) <= 165:
                    role.append("drop")  # smaller than a pen stroke, however badly it fits a fillet
                    if dropped is not None:
                        dropped.append(("radius", it.radius))
                    continue
                if (turn > 0) == it.ccw and 15 <= abs(turn) <= 165 and abs(abs(turn) - it.sweep) <= 25:
                    if it.radius < min_corner:
                        role.append("drop")
                        if dropped is not None:
                            dropped.append(("radius", it.radius))
                    else:
                        role.append("fillet")
                        fillet_r[i] = it.radius
                    continue
            role.append("arc")
        else:
            d = unit_dir[i]
            length = float(np.hypot(*(it.b - it.a)))
            ang = abs(math.degrees(math.atan2(d[1], d[0])))
            slanted = min(ang % 90, 90 - ang % 90) > _snap_tolerance(snap_deg, length, stroke)
            if (slanted and min_corner > 0 and length / math.sqrt(2) < min_corner
                    and prv.kind == "line" and nxt.kind == "line"):
                u, w = unit_dir[pi], unit_dir[ni]
                if abs(math.degrees(math.atan2(_cross(u, w), float(u @ w)))) >= 60:
                    role.append("drop")
                    if dropped is not None:
                        dropped.append(("chamfer", length / math.sqrt(2)))
                    continue
            role.append("line")

    # ---- primitives (kept lines/arcs) and the fillet that sits before each ---- #
    first = next((i for i in range(n) if role[i] in ("line", "arc")), None)
    if first is None:
        raise _Degenerate("no edges left")
    prims: list[int] = []
    v_fillet: list[float | None] = []
    pending: float | None = None
    for k in range(n):
        i = (first + k) % n
        if role[i] in ("line", "arc"):
            prims.append(i)
            v_fillet.append(pending)
            pending = None
        elif role[i] == "fillet":
            pending = max(pending or 0.0, fillet_r[i])
    if pending is not None and v_fillet[0] is None:
        v_fillet[0] = pending
    if len(prims) < 3:
        raise _Degenerate("fewer than three edges")

    # ---- snapped line of every kept straight edge: (point, direction) ---- #
    lines: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in prims:
        it = items[i]
        if it.kind != "line":
            continue
        mid = (it.a + it.b) / 2
        d = unit_dir[i]
        ang = math.degrees(math.atan2(d[1], d[0]))
        a180 = abs(ang)
        tol = _snap_tolerance(snap_deg, float(np.hypot(*(it.b - it.a))), stroke)
        if min(a180, 180 - a180) <= tol:  # horizontal
            d2 = np.array([1.0 if d[0] >= 0 else -1.0, 0.0])
            lines[i] = (np.array([mid[0], float(_grid(mid[1], grid))]), d2)
        elif abs(a180 - 90) <= tol:  # vertical
            d2 = np.array([0.0, 1.0 if d[1] >= 0 else -1.0])
            lines[i] = (np.array([float(_grid(mid[0], grid)), mid[1]]), d2)
        elif abs((a180 % 90) - 45) <= max(chamfer_deg, tol - snap_deg + chamfer_deg):
            sx, sy = (1.0 if d[0] >= 0 else -1.0), (1.0 if d[1] >= 0 else -1.0)
            d2 = np.array([sx, sy]) / math.sqrt(2)
            if sx * sy > 0:  # line x - y = k
                k = float(_grid(mid[0] - mid[1], grid))
            else:  # line x + y = k
                k = float(_grid(mid[0] + mid[1], grid))
            lines[i] = (np.array([k, 0.0]), d2)
        else:
            lines[i] = (mid, d)

    # ---- parallel edges at (nearly) the same position are one line: take their mean position ---- #
    if stroke > 0 and _CLUSTER_STROKES > 0:
        for axis in (0, 1):  # 0: vertical edges (x), 1: horizontal edges (y)
            ids = [i for i, (p_, d_) in lines.items() if abs(d_[axis]) < 1e-12 and abs(d_[1 - axis]) > 0.5]
            ids.sort(key=lambda i: lines[i][0][axis])
            group: list[int] = []
            for i in ids + [None]:
                if group and (i is None or lines[i][0][axis] - lines[group[0]][0][axis] > _CLUSTER_STROKES * stroke):
                    wts = [float(np.hypot(*(items[g].b - items[g].a))) for g in group]
                    pos = float(np.average([lines[g][0][axis] for g in group], weights=wts))
                    pos = float(_grid(pos, grid))
                    for g in group:
                        pt = lines[g][0].copy()
                        pt[axis] = pos
                        lines[g] = (pt, lines[g][1])
                    group = []
                if i is not None:
                    group.append(i)

    # ---- corners ---- #
    allpts = np.array([p for it in items for p in (it.a, it.b)])
    maxd_plain = max(0.1 * float(np.hypot(*(allpts.max(axis=0) - allpts.min(axis=0)))), 6 * stroke) + 1e-9
    m = len(prims)
    verts: list[np.ndarray] = []
    for j in range(m):
        ia, ib = prims[j - 1], prims[j]
        A, B = items[ia], items[ib]
        node = (A.b + B.a) / 2
        # a corner replaced by a fillet/chamfer lies further from the edge ends than a plain one
        maxd = math.inf if (prims[j] - prims[j - 1]) % n > 1 else maxd_plain
        v = node
        if A.kind == "line" and B.kind == "line":
            (pa, da), (pb, db) = lines[ia], lines[ib]
            den = _cross(da, db)
            if abs(den) > 0.139:  # sin 8 degrees: nearly parallel lines have no usable corner
                t = _cross(pb - pa, db) / den
                cand = pa + t * da
                if float(np.hypot(*(cand - node))) <= maxd:
                    v = cand
        elif A.kind == "line" and B.kind == "arc":
            pa, da = lines[ia]
            cand = _circle_points(pa, da, B.center, B.radius, node)
            if float(np.hypot(*(cand - node))) <= maxd:
                v = cand
        elif A.kind == "arc" and B.kind == "line":
            pb, db = lines[ib]
            cand = _circle_points(pb, db, A.center, A.radius, node)
            if float(np.hypot(*(cand - node))) <= maxd:
                v = cand
        else:
            cand = _circle_circle(A.center, A.radius, B.center, B.radius, node)
            if cand is not None and float(np.hypot(*(cand - node))) <= maxd:
                v = cand
        verts.append(np.asarray(_grid(v, grid), float))

    # ---- merge corners that coincide after rounding (the edge between them has collapsed) ---- #
    j = 0
    while j < len(verts) and len(verts) >= 3:
        k = (j + 1) % len(verts)
        if float(np.hypot(*(verts[k] - verts[j]))) < 1e-9:
            # drop edge j and the later of the two corners; the kept corner loses any fillet
            drop_v = j if k == 0 else k
            keep_v = k if k == 0 else j
            del prims[j]
            del verts[drop_v]
            del v_fillet[drop_v]
            v_fillet[keep_v - (1 if keep_v > drop_v else 0)] = None
            continue
        j += 1
    m = len(prims)
    if m < 3 or len(verts) != m:
        raise _Degenerate("loop collapsed")

    # ---- fillets: snapped radius, tangent points from the snapped corners ---- #
    radius: list[float] = [0.0] * m
    turn_sign: list[float] = [0.0] * m
    half_tan: list[float] = [0.0] * m
    for j in range(m):
        r = v_fillet[j]
        if not r or items[prims[j - 1]].kind != "line" or items[prims[j]].kind != "line":
            continue
        u = _unit(verts[j] - verts[j - 1])
        w = _unit(verts[(j + 1) % m] - verts[j])
        cr, dt = _cross(u, w), float(u @ w)
        theta = math.atan2(abs(cr), dt)
        if theta < math.radians(1.0) or theta > math.radians(175.0):
            continue
        if grid:
            r = max(grid, round(r / grid) * grid)
        radius[j] = r
        turn_sign[j] = 1.0 if cr > 0 else -1.0
        half_tan[j] = math.tan(theta / 2)
    for _ in range(4):
        changed = False
        for j in range(m):
            k = (j + 1) % m
            if radius[j] <= 0 and radius[k] <= 0:
                continue
            length = float(np.hypot(*(verts[k] - verts[j])))
            ta, tb = radius[j] * half_tan[j], radius[k] * half_tan[k]
            if ta + tb > 0.999 * length:
                f = 0.999 * length / (ta + tb)
                for q in (j, k):
                    if radius[q] > 0:
                        radius[q] = (math.floor(radius[q] * f / grid + 1e-9) * grid) if grid else radius[q] * f
                        if radius[q] < (grid or 0.0) or radius[q] <= 0:
                            radius[q] = 0.0
                changed = True
        if not changed:
            break
    entry = [v.copy() for v in verts]
    exit_ = [v.copy() for v in verts]
    fillet_arc: list[Arc | None] = [None] * m
    for j in range(m):
        if radius[j] <= 0:
            continue
        u = _unit(verts[j] - verts[j - 1])
        w = _unit(verts[(j + 1) % m] - verts[j])
        t = radius[j] * half_tan[j]
        t1, t2 = verts[j] - u * t, verts[j] + w * t
        normal = np.array([-u[1], u[0]]) if turn_sign[j] > 0 else np.array([u[1], -u[0]])
        c = t1 + normal * radius[j]
        a1, a2 = _angle_deg(t1 - c), _angle_deg(t2 - c)
        entry[j], exit_[j] = t1, t2
        fillet_arc[j] = (Arc(Point(*map(float, c)), float(radius[j]), a1, a2) if turn_sign[j] > 0
                         else Arc(Point(*map(float, c)), float(radius[j]), a2, a1))

    # ---- output segments ---- #
    out: list[Line | Arc] = []
    for j in range(m):
        if fillet_arc[j] is not None:
            out.append(fillet_arc[j])
        k = (j + 1) % m
        it = items[prims[j]]
        if it.kind == "line":
            p, q = exit_[j], entry[k]
            if float(np.hypot(*(q - p))) > 1e-9:
                out.append(Line(Point(*map(float, p)), Point(*map(float, q))))
        else:
            a, b = verts[j], verts[k]
            chord = float(np.hypot(*(b - a)))
            r = it.radius
            if grid:
                r = max(grid, round(r / grid) * grid)
            r = max(r, chord / 2 + 1e-9)
            h = chord / 2
            dd = math.sqrt(max(r * r - h * h, 0.0))
            left = np.array([-(b - a)[1], (b - a)[0]]) / chord
            minor = it.sweep <= 180.0
            side = (1.0 if it.ccw else -1.0) * (1.0 if minor else -1.0)
            c = (a + b) / 2 + side * dd * left
            a1, a2 = _angle_deg(a - c), _angle_deg(b - c)
            out.append(Arc(Point(*map(float, c)), float(r), a1, a2) if it.ccw else Arc(Point(*map(float, c)), float(r), a2, a1))
    if len(out) < 3:
        raise _Degenerate("loop collapsed")
    return out


# --------------------------------------------------------------------------- #
# Bends
# --------------------------------------------------------------------------- #


def _line_hits(p: np.ndarray, d: np.ndarray, segs: list) -> list[float]:
    """Parameters t (p + t d) where the infinite line crosses the loop's segments."""
    ts: list[float] = []
    for s in segs:
        if isinstance(s, Line):
            a = np.array([s.start.x, s.start.y])
            e = np.array([s.end.x, s.end.y]) - a
            den = _cross(d, e)
            if abs(den) < 1e-9 * max(float(np.hypot(*e)), 1e-9):
                continue
            t = _cross(a - p, e) / den
            u = _cross(a - p, d) / den
            if -1e-9 <= u <= 1 + 1e-9:
                ts.append(t)
        else:
            c = np.array([s.center.x, s.center.y])
            f = p - c
            b = float(f @ d)
            disc = b * b - float(f @ f) + s.radius ** 2
            if disc < 0:
                continue
            for sg in ((-1.0, 1.0) if disc > 1e-12 else (0.0,)):
                t = -b + sg * math.sqrt(disc)
                q = p + t * d - c
                if (math.degrees(math.atan2(q[1], q[0])) - s.start_angle) % 360.0 <= s.sweep + 1e-7:
                    ts.append(t)
    return sorted(ts)


def _bend_chord(p0: np.ndarray, p1: np.ndarray, boundary: Loop) -> tuple[np.ndarray, np.ndarray] | None:
    """The stretch of the line p0-p1 that runs inside ``boundary`` (edge to edge), choosing the
    one that overlaps the drawn bend the most."""
    length = float(np.hypot(*(p1 - p0)))
    if length < 1e-9:
        return None
    d = (p1 - p0) / length
    ts = _line_hits(p0, d, boundary.segments)
    uniq: list[float] = []
    for t in ts:
        if not uniq or t - uniq[-1] > 1e-6:
            uniq.append(t)
    best, best_overlap = None, 1e-6
    for ta, tb in zip(uniq[:-1], uniq[1:]):
        mid = p0 + (ta + tb) / 2 * d
        if not boundary.contains(Point(float(mid[0]), float(mid[1]))):
            continue
        overlap = min(tb, length) - max(ta, 0.0)
        if overlap > best_overlap:
            best, best_overlap = (ta, tb), overlap
    if best is None:
        return None
    return p0 + best[0] * d, p0 + best[1] * d


# --------------------------------------------------------------------------- #
# Validation and repair
# --------------------------------------------------------------------------- #


def _repair(pattern: FlatPattern, warnings: list[str]) -> bool:
    """Drop features until ``pattern.validate()`` is clean. False if it cannot be repaired."""
    for _ in range(len(pattern.holes) + len(pattern.cutouts) + len(pattern.bends) + 2):
        problems = pattern.validate()
        if not problems:
            return True
        msg = problems[0]
        kind, _, rest = msg.partition(" ")
        head = rest.split(":")[0]
        idx = int(head) if head.isdigit() else None
        lists = {"hole": pattern.holes, "bend": pattern.bends, "cutout": pattern.cutouts}
        if kind in lists and idx is not None and idx < len(lists[kind]):
            lists[kind].pop(idx)
            warnings.append(f"Dropped a feature that would make an invalid part ({msg}).")
        else:
            warnings.append(f"Pattern is invalid: {msg}")
            return False
    return not pattern.validate()


# --------------------------------------------------------------------------- #
# Graph path
# --------------------------------------------------------------------------- #


def _rotate_detections(det: Detections, centre: np.ndarray, rot: float) -> Detections:
    if abs(rot) < 1e-12:
        return det

    def P(p):
        q = _rotate(p, centre, -rot)
        return (float(q[0]), float(q[1]))

    return Detections(
        cut_lines=[Segment(P(s.p0), P(s.p1)) for s in det.cut_lines],
        bend_lines=[Segment(P(s.p0), P(s.p1)) for s in det.bend_lines],
        holes=[Circle(P(c.center), c.radius) for c in det.holes],
        slots=[Slot(P(s.center), s.length, s.width, (s.angle_deg - rot) % 180.0) for s in det.slots],
        arcs=[ArcSegment(P(a.center), a.radius, (a.start_deg - rot) % 360.0, (a.end_deg - rot) % 360.0)
              for a in det.arcs],
        stroke_width=det.stroke_width, drawing_size=det.drawing_size)


def _scale(opt: ReconstructOptions, ext_w: float, ext_h: float, page_shape, warnings: list[str]) -> tuple[float, float]:
    h_px, w_px = page_shape[:2]
    if opt.width_mm and opt.height_mm:
        # Both known: each direction gets its own exact scale, which also absorbs
        # small hand-drawing and perspective errors in the proportions.
        return ext_w / opt.width_mm, ext_h / opt.height_mm
    if opt.width_mm:
        return ext_w / opt.width_mm, ext_w / opt.width_mm
    if opt.height_mm:
        return ext_h / opt.height_mm, ext_h / opt.height_mm
    warnings.append("No dimension given: scale assumes the page is A4. Pass --width-mm and/or "
                    "--height-mm for real dimensions.")
    s = max(w_px, h_px) / opt.page_long_side_mm
    return s, s


def _holes_and_slots(rdet: Detections, to_mm, ppm: float, ppm_x: float, ppm_y: float, g: float,
                     warnings: list[str]) -> tuple[list[Hole], list[Loop]]:
    holes = []
    for c in rdet.holes:
        holes.append(Hole(to_mm(c.center), max(g, round(2 * c.radius / ppm / g) * g)))
    cutouts = []
    for s in rdet.slots:
        centre_mm = to_mm(s.center)
        angle = s.angle_deg % 180
        vertical = 45 < angle < 135
        ppm_long, ppm_short = (ppm_y, ppm_x) if vertical else (ppm_x, ppm_y)
        length = round(s.length / ppm_long / g) * g
        width = round(s.width / ppm_short / g) * g
        if width <= 0 or length <= width:
            warnings.append("A slot was too small to rebuild and was dropped.")
            continue
        cutouts.append(obround_slot(centre_mm, length, width, vertical))
    return holes, cutouts


def _merge_hull_edges(rdet: Detections) -> Detections | None:
    """Join cut-line pieces that lie along the convex hull and point the same way, however wide the gap
    (a bend crossing or a pen skip can split an outline edge). None if nothing was joined."""
    lines = rdet.cut_lines
    if len(lines) < 4:
        return None
    size = rdet.drawing_size or float(np.ptp(np.array([p for s in lines for p in (s.p0, s.p1)]), axis=0).max())
    hull = _convex_hull(np.array([p for s in lines for p in (s.p0, s.p1)], float))
    outer, inner = [], []
    for s in lines:
        mid = (np.array(s.p0) + np.array(s.p1)) / 2
        (outer if _dist_to_polygon(mid, hull) < 0.03 * size else inner).append(s)
    merged = merge_collinear(outer, 0.0, size, gap_frac=1.0, offset_frac=0.025, angle_tol=6.0)
    if len(merged) >= len(outer):
        return None
    return Detections(cut_lines=merged + inner, bend_lines=rdet.bend_lines, holes=rdet.holes, slots=rdet.slots,
                      arcs=rdet.arcs, stroke_width=rdet.stroke_width, drawing_size=rdet.drawing_size)


def _reconstruct_graph(graph: SketchGraph, rdet: Detections, det: Detections, page_shape,
                       opt: ReconstructOptions, rot: float, warnings: list[str]) -> Reconstruction | None:
    """Reconstruction from a sketch graph with a closed outer loop. None means it could not be shaped
    into a valid pattern."""
    outer = _loop_items(graph, graph.outer)
    inner = [_loop_items(graph, loop) for loop in graph.inner]
    thr_px = opt.min_corner_strokes * det.stroke_width  # smallest drawable corner feature

    # Pass 1 (pixels): axis-snapped outline, to get its extent for the scale.
    try:
        segs0 = _shape_loop(outer, opt.angle_snap_deg, opt.chamfer_snap_deg, None, thr_px, det.stroke_width)
    except _Degenerate as e:
        warnings.append(f"Outline could not be shaped ({e}).")
        return None
    x0, x1, y0, y1 = _segments_bbox(segs0)
    ppm_x, ppm_y = _scale(opt, x1 - x0, y1 - y0, page_shape, warnings)
    ppm = (ppm_x + ppm_y) / 2
    g = opt.grid_mm

    def to_mm(p) -> Point:
        q = _up(p)
        return Point(float(round((q[0] - x0) / ppm_x / g) * g), float(round((q[1] - y0) / ppm_y / g) * g))

    # Pass 2 (mm): snap, round, rebuild.
    thr_mm = thr_px / ppm
    dropped: list[tuple[str, float]] = []
    try:
        boundary = Loop(_shape_loop(_map_items(outer, x0, y0, ppm_x, ppm_y, ppm), opt.angle_snap_deg,
                                    opt.chamfer_snap_deg, g, thr_mm, det.stroke_width / ppm, dropped))
    except _Degenerate as e:
        warnings.append(f"Outline collapsed after snapping to the grid ({e}).")
        return None
    cutouts: list[Loop] = []
    for k, items in enumerate(inner):
        try:
            cutouts.append(Loop(_shape_loop(_map_items(items, x0, y0, ppm_x, ppm_y, ppm), opt.angle_snap_deg,
                                            opt.chamfer_snap_deg, g, thr_mm, det.stroke_width / ppm, dropped)))
        except _Degenerate as e:
            warnings.append(f"An inner loop was dropped ({e}).")
    warnings.extend(graph.warnings)
    for kind, label in (("radius", "corner radii"), ("chamfer", "chamfers")):
        sizes = [z for k, z in dropped if k == kind]
        if sizes:
            warnings.append(f"{len(sizes)} {label} smaller than {thr_mm:.1f} mm (largest {max(sizes):.1f} mm) were "
                            "drawn too small to read and became sharp corners.")

    holes, slot_loops = _holes_and_slots(rdet, to_mm, ppm, ppm_x, ppm_y, g, warnings)

    bend_lines: list[BendLine] = []
    for b in graph.bends:
        q0, q1 = _up(b.segment.p0), _up(b.segment.p1)
        p0 = np.array([(q0[0] - x0) / ppm_x, (q0[1] - y0) / ppm_y])
        p1 = np.array([(q1[0] - x0) / ppm_x, (q1[1] - y0) / ppm_y])
        d = p1 - p0
        ang = abs(math.degrees(math.atan2(d[1], d[0])))
        mid = (p0 + p1) / 2
        if min(ang, 180 - ang) <= opt.angle_snap_deg:  # horizontal
            p0, p1 = np.array([p0[0], float(_grid(mid[1], g))]), np.array([p1[0], float(_grid(mid[1], g))])
        elif abs(ang - 90) <= opt.angle_snap_deg:  # vertical
            p0, p1 = np.array([float(_grid(mid[0], g)), p0[1]]), np.array([float(_grid(mid[0], g)), p1[1]])
        else:
            p0, p1 = _grid(p0, g), _grid(p1, g)
        chord = _bend_chord(p0, p1, boundary)
        if chord is None:
            warnings.append("A bend line did not cross the outline and was dropped.")
            continue
        bend_lines.append(BendLine(Point(float(chord[0][0]), float(chord[0][1])),
                                   Point(float(chord[1][0]), float(chord[1][1])), opt.bend_direction,
                                   opt.bend_angle, opt.thickness))

    pattern = FlatPattern(
        boundary=boundary,
        thickness=opt.thickness,
        holes=holes,
        cutouts=slot_loops + cutouts,
        bends=bend_lines,
        metadata={
            "source": "sketch2cad.reconstruct",
            "px_per_mm": ppm,
            "rotation_deg": rot,
            "assumed": ["thickness", "bend direction", "bend angle", "bend radius"]
            + ([] if (opt.width_mm or opt.height_mm) else ["scale (A4 page)"]),
        },
    )
    if not _repair(pattern, warnings):
        return None
    return Reconstruction(pattern, ppm, rot, warnings, frame=(x0, y0, ppm_x, ppm_y))


# --------------------------------------------------------------------------- #
# Convex-hull fallback (the previous method)
# --------------------------------------------------------------------------- #


def _reconstruct_convex(det: Detections, page_shape, opt: ReconstructOptions, rot: float,
                        warnings: list[str]) -> Reconstruction:
    h_px, w_px = page_shape[:2]
    centre = np.array([w_px / 2, h_px / 2])

    def R(p):
        return _rotate(p, centre, -rot)

    def Rseg(s: Segment) -> Segment:
        return _snap_segment(Segment(tuple(R(s.p0)), tuple(R(s.p1))), opt.angle_snap_deg)

    cut = [Rseg(s) for s in det.cut_lines]
    bends = [Rseg(s) for s in det.bend_lines]

    size = det.drawing_size or float(math.hypot(w_px, h_px))
    poly, unused = build_outline(cut, size)
    if poly is None:
        return Reconstruction(None, 0.0, rot, warnings + ["Could not find a closed outline in the cut lines."], True)
    if unused:
        warnings.append(f"{len(unused)} unconnected cut line(s) lie inside the outline and were ignored: the outline is "
                        "probably concave and a notch or step was probably lost (the convex fallback can only "
                        "produce a convex outline, so do not trust this shape).")

    ppm_x, ppm_y = _scale(opt, float(np.ptp(poly[:, 0])), float(np.ptp(poly[:, 1])), page_shape, warnings)
    ppm = (ppm_x + ppm_y) / 2
    x0, y_top = float(poly[:, 0].min()), float(poly[:, 1].max())
    g = opt.grid_mm

    def to_mm(p) -> Point:
        x = (p[0] - x0) / ppm_x
        y = (y_top - p[1]) / ppm_y  # page y points down; CAD y points up
        return Point(float(round(x / g) * g), float(round(y / g) * g))

    verts = [to_mm(v) for v in poly]
    dedup = [v for i, v in enumerate(verts) if v.distance_to(verts[i - 1]) > 1e-9]
    if len(dedup) < 3:
        return Reconstruction(None, ppm, rot, warnings + ["Outline collapsed after snapping to the grid."], True)
    boundary = Loop([Line(dedup[i], dedup[(i + 1) % len(dedup)]) for i in range(len(dedup))])
    poly_mm = np.array([[v.x, v.y] for v in dedup])

    bend_lines: list[BendLine] = []
    for b in bends:
        p0, p1 = to_mm(b.p0), to_mm(b.p1)
        chord = _clip_line_to_polygon(Segment((p0.x, p0.y), (p1.x, p1.y)), poly_mm)
        if chord is None:
            warnings.append("A bend line did not cross the outline and was dropped.")
            continue
        bend_lines.append(BendLine(Point(float(chord.p0[0]), float(chord.p0[1])),
                                   Point(float(chord.p1[0]), float(chord.p1[1])), opt.bend_direction, opt.bend_angle,
                                   opt.thickness))

    holes, cutouts = _holes_and_slots(_rotate_detections(det, centre, rot), to_mm, ppm, ppm_x, ppm_y, g, warnings)

    pattern = FlatPattern(
        boundary=boundary,
        thickness=opt.thickness,
        holes=holes,
        cutouts=cutouts,
        bends=bend_lines,
        metadata={
            "source": "sketch2cad.reconstruct",
            "px_per_mm": ppm,
            "rotation_deg": rot,
            "assumed": ["thickness", "bend direction", "bend angle", "bend radius"]
            + ([] if (opt.width_mm or opt.height_mm) else ["scale (A4 page)"]),
        },
    )
    if not _repair(pattern, warnings):
        return Reconstruction(None, ppm, rot, warnings, True)
    return Reconstruction(pattern, ppm, rot, warnings, True)


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #


def reconstruct(det: Detections, page_shape: tuple[int, int], options: ReconstructOptions | None = None) -> Reconstruction:
    """Detections in page px -> validated FlatPattern in mm (y up, origin at the
    outline's bottom-left). Never returns a pattern that fails ``validate()``.

    With ``options.solve`` the geometry is built without grid rounding and refined by ``solve.solve_pattern``
    (WP11); if the solver cannot be used the normal (grid) result is returned with a warning.
    """
    opt = options or ReconstructOptions()
    if not opt.solve:
        return _reconstruct_core(det, page_shape, opt)
    from dataclasses import replace

    from . import solve as S

    rec = _reconstruct_core(det, page_shape, replace(opt, grid_mm=1e-6))
    if rec.pattern is None or rec.used_fallback or rec.frame is None:
        out = _reconstruct_core(det, page_shape, opt)
        out.warnings.append("Constraint solver skipped: no graph-based reconstruction to refine.")
        return out
    h_px, w_px = page_shape[:2]
    x0, y0, ppm_x, ppm_y = rec.frame
    frame = S.PixelFrame((w_px / 2, h_px / 2), rec.rotation_deg, x0, y0, ppm_x, ppm_y)
    res = S.solve_pattern(rec.pattern, opt.dimensions, opt.solve_options, frame=frame, align=opt.alignment,
                          scale_given=bool(opt.width_mm or opt.height_mm), page_long_mm=max(h_px, w_px) / rec.px_per_mm)
    if not res.report.solved:
        out = _reconstruct_core(det, page_shape, opt)
        out.warnings.extend(res.report.warnings)
        out.solve_report = res.report
        return out
    rec.pattern = res.pattern
    rec.px_per_mm = rec.px_per_mm / res.scale
    rec.solve_report = res.report
    return rec


def _reconstruct_core(det: Detections, page_shape: tuple[int, int], opt: ReconstructOptions) -> Reconstruction:
    warnings: list[str] = []
    rot = _dominant_rotation(det.cut_lines)

    h_px, w_px = page_shape[:2]
    rdet = _rotate_detections(det, np.array([w_px / 2, h_px / 2]), rot)
    promoted: Reconstruction | None = None  # a result that needed a bend line as an outline edge: last resort
    tried: list[Detections] = [rdet]
    try:
        merged = _merge_hull_edges(rdet)
    except Exception:
        merged = None
    if merged is not None:
        tried.append(merged)
    for k, d in enumerate(tried):
        try:
            graph = build_graph(d)
            if not graph.outer:
                warnings.extend(graph.warnings)
                continue
            local: list[str] = []
            rec = _reconstruct_graph(graph, rdet, det, page_shape, opt, rot, local)
        except Exception as e:  # a defensive net: the fallback below must still get its chance
            warnings.append(f"Graph reconstruction failed ({type(e).__name__}: {e}).")
            continue
        if rec is None or rec.pattern is None:
            warnings.extend(local)
            continue
        if k:
            local.append("Joined split outline edges before building the graph.")
            if graph.dangling:
                local.append(f"{len(graph.dangling)} unconnected cut line(s) lie inside the outline: the part probably "
                             "has a notch or step that was lost when the outline was joined across the gap.")
        if any("missing outline edge" in w for w in graph.warnings):
            # An outline that only closes through a bend line is more likely a gap in the drawing than a
            # dashed outline edge: prefer the other methods and keep this one as a last resort.
            if promoted is None:
                rec.warnings = warnings + local
                promoted = rec
            continue
        rec.warnings = warnings + local
        return rec

    warnings.append("The sketch graph has no usable closed outer loop: fell back to the convex-hull outline (a concave part comes out as its hull).")
    try:
        rec = _reconstruct_convex(det, page_shape, opt, rot, warnings)
    except Exception as e:
        warnings.append(f"Convex fallback failed ({type(e).__name__}: {e}).")
        rec = Reconstruction(None, 0.0, rot, warnings, True)
    if rec.pattern is None and promoted is not None:
        return promoted
    return rec
