"""Turn raw detections into clean, dimensioned CAD geometry (a FlatPattern).

Steps:

1. **Straighten**: find the drawing's overall rotation on the page from the cut
   lines and undo it, then snap nearly horizontal/vertical lines exactly.
2. **Outline**: order the outer cut lines around the drawing and intersect
   neighbours to get a closed polygon (exact corners, no overshoot or gaps).
3. **Scale**: convert pixels to mm from the known overall width and/or height
   (both: x and y scaled separately), or fall back to assuming an A4 page.
4. **Snap**: round positions and sizes to a drawing grid (0.5 mm by default);
   stretch bend lines exactly to the outline.
5. **Validate**: anything that would make an invalid part is dropped with a
   warning rather than exported.

Bend direction, angle and radius are not written on the drawing yet (that
needs dimension/annotation reading), so they are filled with defaults and
flagged in ``metadata["assumed"]``.

Known limitation (v1): the outline is built from the cut lines on the convex
hull of the drawing, so convex outlines (rectangles, chamfered plates) work but
notched or L-shaped outlines do not yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .detect import Detections, Segment, merge_collinear
from .geometry import BendLine, FlatPattern, Hole, Line, Loop, Point
from .synthetic import obround_slot


@dataclass
class ReconstructOptions:
    width_mm: float | None = None  # true overall width of the outline
    height_mm: float | None = None  # true overall height; with width, scales x and y separately
    page_long_side_mm: float = 297.0  # fallback scale: assume an A4 page
    thickness: float = 1.0
    grid_mm: float = 0.5
    angle_snap_deg: float = 5.0
    bend_direction: str = "up"
    bend_angle: float = 90.0


@dataclass
class Reconstruction:
    pattern: FlatPattern | None
    px_per_mm: float
    rotation_deg: float
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Geometry helpers (page pixels)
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
    """Closed outline polygon (page px) from cut lines. Returns (vertices, unused lines)."""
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
# Main entry
# --------------------------------------------------------------------------- #


def reconstruct(det: Detections, page_shape: tuple[int, int], options: ReconstructOptions | None = None) -> Reconstruction:
    """Detections in page px -> validated FlatPattern in mm (y up, origin at the
    outline's bottom-left)."""
    opt = options or ReconstructOptions()
    warnings: list[str] = []
    h_px, w_px = page_shape[:2]
    centre = np.array([w_px / 2, h_px / 2])

    # 1. Straighten.
    rot = _dominant_rotation(det.cut_lines)

    def R(p):
        return _rotate(p, centre, -rot)

    def Rseg(s: Segment) -> Segment:
        return _snap_segment(Segment(tuple(R(s.p0)), tuple(R(s.p1))), opt.angle_snap_deg)

    cut = [Rseg(s) for s in det.cut_lines]
    bends = [Rseg(s) for s in det.bend_lines]

    # 2. Outline.
    size = det.drawing_size or float(math.hypot(w_px, h_px))
    poly, unused = build_outline(cut, size)
    if poly is None:
        return Reconstruction(None, 0.0, rot, ["Could not find a closed outline in the cut lines."])
    if unused:
        warnings.append(f"{len(unused)} cut line(s) inside the outline were ignored (internal cut lines "
                        "other than holes and slots are not supported yet).")

    # 3. Scale.
    ext_w = float(np.ptp(poly[:, 0]))
    ext_h = float(np.ptp(poly[:, 1]))
    if opt.width_mm and opt.height_mm:
        # Both known: each direction gets its own exact scale, which also absorbs
        # small hand-drawing and perspective errors in the proportions.
        ppm_x, ppm_y = ext_w / opt.width_mm, ext_h / opt.height_mm
    elif opt.width_mm:
        ppm_x = ppm_y = ext_w / opt.width_mm
    elif opt.height_mm:
        ppm_x = ppm_y = ext_h / opt.height_mm
    else:
        ppm_x = ppm_y = max(w_px, h_px) / opt.page_long_side_mm
        warnings.append("No dimension given: scale assumes the page is A4. Pass --width-mm and/or "
                        "--height-mm for real dimensions.")
    ppm = (ppm_x + ppm_y) / 2

    x0, y_top = float(poly[:, 0].min()), float(poly[:, 1].max())
    g = opt.grid_mm

    def to_mm(p) -> Point:
        x = (p[0] - x0) / ppm_x
        y = (y_top - p[1]) / ppm_y  # page y points down; CAD y points up
        return Point(float(round(x / g) * g), float(round(y / g) * g))

    # 4a. Outline loop (snapped to grid). Keep counter-clockwise order in CAD.
    verts = [to_mm(v) for v in poly]
    dedup = [v for i, v in enumerate(verts) if v.distance_to(verts[i - 1]) > 1e-9]
    if len(dedup) < 3:
        return Reconstruction(None, ppm, rot, warnings + ["Outline collapsed after snapping to the grid."])
    boundary = Loop([Line(dedup[i], dedup[(i + 1) % len(dedup)]) for i in range(len(dedup))])
    poly_mm = np.array([[v.x, v.y] for v in dedup])

    # 4b. Bends, stretched exactly to the snapped outline.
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

    # 4c. Holes and slots.
    holes = []
    for c in det.holes:
        centre_mm = to_mm(R(c.center))
        dia = max(g, round(2 * c.radius / ppm / g) * g)
        holes.append(Hole(centre_mm, dia))
    cutouts = []
    for s in det.slots:
        centre_mm = to_mm(R(s.center))
        angle = (s.angle_deg - rot) % 180  # page angle (y down) after straightening
        vertical = 45 < angle < 135
        ppm_long, ppm_short = (ppm_y, ppm_x) if vertical else (ppm_x, ppm_y)
        length = round(s.length / ppm_long / g) * g
        width = round(s.width / ppm_short / g) * g
        if width <= 0 or length <= width:
            warnings.append("A slot was too small to rebuild and was dropped.")
            continue
        cutouts.append(obround_slot(centre_mm, length, width, vertical))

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

    # 5. Validate; drop offending features rather than export a broken part.
    for _ in range(len(holes) + len(cutouts) + len(bend_lines) + 1):
        problems = pattern.validate()
        if not problems:
            break
        msg = problems[0]
        kind, _, rest = msg.partition(" ")
        idx = int(rest.split(":")[0]) if rest.split(":")[0].isdigit() else None
        if kind == "hole" and idx is not None:
            pattern.holes.pop(idx)
        elif kind == "bend" and idx is not None:
            pattern.bends.pop(idx)
        else:
            warnings.append(f"Pattern is invalid: {msg}")
            break
        warnings.append(f"Dropped a feature that would make an invalid part ({msg}).")
    return Reconstruction(pattern, ppm, rot, warnings)
