"""Place hand-drafting annotations on a generated flat pattern.

Method. Annotations are placed greedily, most important first, each one tried
at several candidate positions until it passes three tests:

1. **Clear of the part.** Every annotation stroke (text box, dimension line,
   extension lines, leader, arrowheads) stays at least ``PART_LINE_CLEAR`` mm (``PART_TEXT_CLEAR`` for text boxes) from
   boundary, cutouts, holes and bend lines. These are centre-line distances that include
   the half pen widths, so a visible gap remains between the inked edges. Exceptions: a
   leader's end and arrowhead, which end *on* their target, and the first 2 mm of an
   extension line. Extension lines start a small gap from the part (1.5 mm, or more where a fillet curves
   away), as drafting convention asks, and dimension lines never touch it.
2. **Clear of other annotations** (``ANN_CLEAR`` mm between any two strokes or
   text boxes).
3. **Text not inside a hole or cutout.**

Dimensions (``kind="length"``) measure between two *features*: a vertical (or
horizontal) boundary segment, a hole centre, a bend line or a boundary vertex.
The value is computed from the refs (``annotations.true_distance``), never from
the drawn line, so it is exact. A dimension line sits either outside the part
(extension lines run from the features to it) or, for edge-to-hole distances,
just beside the hole inside the part, where the near end stops a short gap
before the edge.

Order, with per-drawing density ``d`` in [0, 1] deciding which groups appear:
overall width (always), overall height, notch/step/tab/chamfer dimensions, hole
position dimensions, hole spacing, bend positions, Ø callouts ("2x Ø6" for
repeated holes), R callouts for fillets, bend notes, thickness.

All random draws come from a dedicated stream, so the part geometry is
identical with annotations on or off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..annotations import Annotation, CharBox, boundary_vertices, format_number, part_polylines, true_distance
from ..geometry import Arc, FlatPattern, Line, Point, segment_pairs_touch
from ..handwriting import layout_text, sample_hand

# Clearances are between ink *edges*, so they add the half stroke widths to a visible gap. Placement happens
# before a pen is chosen, so it assumes the widest pens: part outline 1.5 mm (marker at full pressure) and
# annotation strokes 1.2 mm (the thinner annotation pen at the same pressure).
PART_PEN_MM = 1.5
ANN_PEN_MM = 1.2
_HALF_WIDTHS = 0.5 * (PART_PEN_MM + ANN_PEN_MM)
PART_LINE_CLEAR = 1.0 + _HALF_WIDTHS  # mm, annotation line work to part geometry (centre line to centre line)
PART_TEXT_CLEAR = 1.5 + _HALF_WIDTHS  # mm, text box to part geometry
ANN_CLEAR = 1.0 + ANN_PEN_MM  # mm, between any two annotations
EXT_TRIM = 2.0  # the first 2 mm of an extension line (its start gap) is exempt from the part clearance
LEADER_TRIM = 2.5  # likewise the last 2.5 mm of a leader, which ends on its target
EXT_START_CLEAR = 1.2  # but an extension line still starts at least this far from the part
EXT_GAPS = (1.5, 2.5, 4.0, 6.0, 9.0)  # extension line start gap from the part, mm
EXT_OVER = 1.8  # extension lines run this far past the dimension line
TIP_GAP = 3.6  # inside dimensions stop this far from the edge they measure to
TEXT_GAP = 0.9  # text rect to dimension line


# --------------------------------------------------------------------------- #
# Geometry tests
# --------------------------------------------------------------------------- #


def _segs(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return poly[:-1], poly[1:]


def _pt_seg(p: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    d = s1 - s0
    length = (d * d).sum(-1)
    t = np.clip(((p - s0) * d).sum(-1) / np.where(length == 0, 1.0, length), 0.0, 1.0)
    return np.linalg.norm(p - (s0 + t[..., None] * d), axis=-1)


def min_distance(a0, a1, b0, b1) -> float:
    """Minimum distance between two sets of segments (0 if any pair touches)."""
    if len(a0) == 0 or len(b0) == 0:
        return math.inf
    p0, p1 = a0[:, None, :], a1[:, None, :]
    q0, q1 = b0[None, :, :], b1[None, :, :]
    d = np.minimum(np.minimum(_pt_seg(p0, q0, q1), _pt_seg(p1, q0, q1)),
                   np.minimum(_pt_seg(q0, p0, p1), _pt_seg(q1, p0, p1)))
    d = np.where(segment_pairs_touch(a0, a1, b0, b1), 0.0, d)
    return float(d.min())


def _in_quad(pts: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """True for each point strictly inside the convex quad."""
    inside = np.ones(len(pts), bool)
    sign = 0.0
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        cross = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
        if sign == 0.0:
            sign = 1.0 if (b[0] - a[0]) * (quad[2][1] - a[1]) - (b[1] - a[1]) * (quad[2][0] - a[0]) > 0 else -1.0
        inside &= cross * sign > 0
    return inside


@dataclass
class Shape:
    """Line work (``poly`` None) or a filled convex quad (text box) with its outline segments."""

    a0: np.ndarray
    a1: np.ndarray
    verts: np.ndarray
    poly: np.ndarray | None = None

    @classmethod
    def line(cls, pts) -> Shape:
        pts = np.asarray(pts, float)
        return cls(pts[:-1], pts[1:], pts)

    @classmethod
    def quad(cls, q) -> Shape:
        q = np.asarray(q, float)
        return cls(q, np.roll(q, -1, axis=0), q, q)


def shape_distance(s: Shape, t: Shape) -> float:
    """Distance between shapes (0 if they touch or one contains the other). Far-apart shapes return
    a bounding-box lower bound (always above 3 mm), which is all callers compare against."""
    slo, shi, tlo, thi = s.verts.min(axis=0), s.verts.max(axis=0), t.verts.min(axis=0), t.verts.max(axis=0)
    gap = float(np.maximum(np.maximum(slo - thi, tlo - shi), 0.0).max())
    if gap > 3.0:
        return gap
    if s.poly is not None and bool(_in_quad(t.verts, s.poly).any()):
        return 0.0
    if t.poly is not None and bool(_in_quad(s.verts, t.poly).any()):
        return 0.0
    return min_distance(s.a0, s.a1, t.a0, t.a1)


def annotation_shapes(ann: Annotation, for_part: bool = False) -> list[Shape]:
    """Strokes of an annotation as shapes.

    With ``for_part`` the strokes that legitimately start or end at the part are left out or
    trimmed: the last ``LEADER_TRIM`` mm of a leader with its arrowhead, and the first
    ``EXT_TRIM`` mm of each extension line.
    """
    shapes: list[Shape] = []
    if ann.dim_line is not None:
        shapes.append(Shape.line(ann.dim_line))
    for e in ann.ext_lines:
        e = np.array(e, float)
        if for_part:
            d = e[1] - e[0]
            length = float(np.linalg.norm(d))
            if length <= EXT_TRIM + 0.5:
                continue
            e = np.array([e[0] + d / length * EXT_TRIM, e[1]])
        shapes.append(Shape.line(e))
    if ann.leader is not None:
        pts = np.array(ann.leader, float)
        if for_part and len(pts) >= 2:
            d = pts[-1] - pts[-2]
            length = float(np.linalg.norm(d))
            pts = pts.copy()
            if length > LEADER_TRIM + 0.5:
                pts[-1] = pts[-1] - d / length * LEADER_TRIM
            else:
                pts = pts[:-1]
        if len(pts) >= 2:
            shapes.append(Shape.line(pts))
    for s, on_target in ann.arrowhead_strokes():
        if for_part and on_target:
            continue
        if len(s) >= 2:
            shapes.append(Shape.line(s))
    shapes.append(Shape.quad(ann.text_rect()))
    return shapes


# --------------------------------------------------------------------------- #
# Placement context
# --------------------------------------------------------------------------- #


@dataclass
class Feat:
    """A thing a dimension can measure to, in the dimension's own frame.

    ``coord`` runs along the dimension, ``lo``/``hi`` is the extent across it.
    ``kind`` is "edge" (segment, bend) or "point" (hole centre, vertex).
    """

    ref: dict
    coord: float
    lo: float
    hi: float
    kind: str
    r: float = 0.0

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)


class _Ctx:
    def __init__(self, pattern: FlatPattern, rng: np.random.Generator, density: float, cfg) -> None:
        self.p = pattern
        self.rng = rng
        self.d = density
        self.cfg = cfg
        polys = part_polylines(pattern)
        self.part0 = np.vstack([q[:-1] for q in polys])
        self.part1 = np.vstack([q[1:] for q in polys])
        pts = pattern.boundary.ordered_points(arc_samples=64)
        xs, ys = [q.x for q in pts], [q.y for q in pts]
        self.bbox = (min(xs), min(ys), max(xs), max(ys))
        self.hand = sample_hand(rng)
        self.H = float(rng.uniform(3.0, 4.6))
        self.arrow = str(rng.choice(["arrow", "arrow", "arrow", "tick", "dot"]))
        if rng.random() < 0.04:
            self.arrow = "none"
        self.placed: list[list[Shape]] = []
        self.verts = boundary_vertices(pattern.boundary)

    # -- bookkeeping ------------------------------------------------------- #

    def chance(self, threshold: float) -> bool:
        """Include an optional item: never below ``threshold``, increasingly likely above it."""
        if self.d < threshold:
            return False
        return bool(self.rng.random() < min(1.0, 0.4 + 2.0 * (self.d - threshold)))

    def part_near(self, lo: np.ndarray, hi: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
        """Part segments whose bounding box comes within ``margin`` of the box (lo, hi)."""
        keep = ((np.maximum(self.part0[:, 0], self.part1[:, 0]) >= lo[0] - margin)
                & (np.minimum(self.part0[:, 0], self.part1[:, 0]) <= hi[0] + margin)
                & (np.maximum(self.part0[:, 1], self.part1[:, 1]) >= lo[1] - margin)
                & (np.minimum(self.part0[:, 1], self.part1[:, 1]) <= hi[1] + margin))
        return self.part0[keep], self.part1[keep]

    def clear_line(self, pts, margin: float = PART_LINE_CLEAR) -> bool:
        pts = np.asarray(pts, float)
        q0, q1 = self.part_near(pts.min(axis=0), pts.max(axis=0), margin)
        return min_distance(pts[:-1], pts[1:], q0, q1) >= margin

    def _text_in_void(self, ann: Annotation) -> bool:
        centre = Point(*np.mean(ann.text_rect(), axis=0))
        for h in self.p.holes:
            if h.center.distance_to(centre) < h.radius:
                return True
        return any(c.contains(centre) for c in self.p.cutouts)

    def fits(self, ann: Annotation) -> bool:
        for s in annotation_shapes(ann, for_part=True):
            margin = PART_TEXT_CLEAR if s.poly is not None else PART_LINE_CLEAR
            q0, q1 = self.part_near(s.verts.min(axis=0), s.verts.max(axis=0), margin)
            if len(q0) == 0:
                continue
            if shape_distance(s, Shape(q0, q1, np.vstack([q0, q1]))) < margin:
                return False
        if self._text_in_void(ann):
            return False
        mine = annotation_shapes(ann)
        for other in self.placed:
            for s in mine:
                for t in other:
                    if shape_distance(s, t) < ANN_CLEAR:
                        return False
        return True

    def commit(self, ann: Annotation) -> bool:
        if not self.fits(ann):
            return False
        self.placed.append(annotation_shapes(ann))
        self.p.annotations.append(ann)
        return True

    # -- building ------------------------------------------------------------- #

    def text_height(self) -> float:
        return round(self.H * float(self.rng.uniform(0.94, 1.06)), 2)

    def new_hand(self) -> dict:
        return {**self.hand, "seed": int(self.rng.integers(0, 2**31 - 1))}

    def make(self, kind: str, text: str, value: float, target: dict, anchor, rotation: float, height: float,
             hand: dict, **geom) -> Annotation:
        lay = layout_text(text, anchor, height, rotation, hand)
        return Annotation(
            kind=kind, text=text, value=float(value), target=target,
            text_anchor=[float(anchor[0]), float(anchor[1])], text_height=float(height),
            text_rotation=float(rotation),
            char_boxes=[CharBox(c.char, [[float(x), float(y)] for x, y in c.polygon]) for c in lay.chars],
            arrow=geom.pop("arrow", self.arrow), hand=hand, **geom,
        )

    def half_extents(self, text: str, height: float, rotation: float, hand: dict) -> tuple[float, float]:
        r = layout_text(text, (0.0, 0.0), height, rotation, hand).rect
        return float((r[:, 0].max() - r[:, 0].min()) / 2), float((r[:, 1].max() - r[:, 1].min()) / 2)


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #


def _features(ctx: _Ctx, axis: str) -> list[Feat]:
    """Things measurable along ``axis`` ("x": coordinates are x, extents are y; "y": swapped)."""
    p = ctx.p
    feats: list[Feat] = []
    ix, iy = (0, 1) if axis == "x" else (1, 0)
    for i, seg in enumerate(p.boundary.segments):
        if not isinstance(seg, Line):
            continue
        a, b = (seg.start.x, seg.start.y), (seg.end.x, seg.end.y)
        if abs(a[ix] - b[ix]) < 1e-9 and abs(a[iy] - b[iy]) >= 3.0:
            feats.append(Feat({"boundary_segment": i}, a[ix], min(a[iy], b[iy]), max(a[iy], b[iy]), "edge"))
    for i, h in enumerate(p.holes):
        c = (h.center.x, h.center.y)
        feats.append(Feat({"hole": i}, c[ix], c[iy], c[iy], "point", h.radius))
    for i, bnd in enumerate(p.bends):
        a, b = (bnd.start.x, bnd.start.y), (bnd.end.x, bnd.end.y)
        if abs(a[ix] - b[ix]) < 1e-9 and abs(a[iy] - b[iy]) > 0:
            feats.append(Feat({"bend": i}, a[ix], min(a[iy], b[iy]), max(a[iy], b[iy]), "edge"))
    return feats


def _world(axis: str, u: float, v: float) -> list[float]:
    return [u, v] if axis == "x" else [v, u]


def _dim_geometry(ctx: _Ctx, axis: str, fa: Feat, fb: Feat, d_pos: float):
    """Lines of a dimension between two features with its dimension line at ``d_pos`` across.

    Returns ``(fa, fb, value, target, dim_line, ext_lines, (u0, u1))`` (features ordered by
    coordinate), or None if it cannot be drawn clear of the part.
    """
    if fa.coord > fb.coord:
        fa, fb = fb, fa
    value = abs(fb.coord - fa.coord)
    if value < 3.0 or abs(value - round(value, 2)) > 1e-9:
        return None
    ends: list[float] = []
    exts: list[list[list[float]]] = []
    for f, other in ((fa, fb), (fb, fa)):
        s = 1.0 if other.coord > f.coord else -1.0
        if f.kind == "edge":
            if f.lo + 2.0 < d_pos < f.hi - 2.0:  # inside: the near end stops a short gap before the edge
                ends.append(f.coord + s * TIP_GAP)
                continue
            dv = 1.0 if d_pos >= f.hi - 2.0 else -1.0
            base = f.hi if dv > 0 else f.lo
        else:
            if abs(d_pos - f.mid) < f.r + 3.0:
                return None
            dv = 1.0 if d_pos > f.mid else -1.0
            base = f.mid + dv * f.r
        for gap in EXT_GAPS:  # start a small gap from the part, further out where a fillet curves away
            start, end = base + dv * gap, d_pos + dv * EXT_OVER
            if (end - start) * dv < 1.0:
                return None
            line = [_world(axis, f.coord, start), _world(axis, f.coord, end)]
            d_ext = np.array(line[1]) - np.array(line[0])
            cut = np.array(line[0]) + d_ext / (np.linalg.norm(d_ext) or 1.0) * min(EXT_TRIM, 0.5 * np.linalg.norm(d_ext))
            if (ctx.clear_line([line[0], line[0]], EXT_START_CLEAR) and ctx.clear_line([cut.tolist(), line[1]])):
                exts.append(line)
                ends.append(f.coord)
                break
        else:
            return None
    if ends[1] - ends[0] < 6.0:
        return None
    dim_line = [_world(axis, ends[0], d_pos), _world(axis, ends[1], d_pos)]
    if not ctx.clear_line(dim_line):
        return None
    target = {"type": "distance", "a": fa.ref, "b": fb.ref, "axis": axis}
    if abs(true_distance(ctx.p, target) - value) > 1e-6:
        return None
    return value, target, dim_line, exts, (ends[0], ends[1])


def _try_dim(ctx: _Ctx, axis: str, fa: Feat, fb: Feat, d_positions: list[float]) -> bool:
    for d_pos in d_positions:
        geom = _dim_geometry(ctx, axis, fa, fb, float(d_pos))
        if geom is None:
            continue
        value, target, dim_line, exts, (u0, u1) = geom
        text = format_number(value)
        for side in ctx.rng.permutation([1, -1]):
            vertical_rot = bool(ctx.rng.random() < 0.7)
            height = ctx.text_height()
            hand = ctx.new_hand()
            rot = 0.0 if axis == "x" else (90.0 if vertical_rot else 0.0)
            ex, ey = ctx.half_extents(text, height, rot, hand)
            um = 0.5 * (u0 + u1)
            across = d_pos + int(side) * ((ey if axis == "x" else ex) + TEXT_GAP)
            ann = ctx.make("length", text, value, target, _world(axis, um, across), rot, height, hand,
                           dim_line=dim_line, ext_lines=exts)
            if ctx.commit(ann):
                return True
    return False


# --------------------------------------------------------------------------- #
# Dimension groups
# --------------------------------------------------------------------------- #


def _outside_positions(ctx: _Ctx, axis: str, offsets=(9.0, 13.0, 18.0, 24.0, 31.0)) -> list[float]:
    """Candidate dimension-line positions outside the part, nearest first, random side first."""
    x0, y0, x1, y1 = ctx.bbox
    lo, hi = (y0, y1) if axis == "x" else (x0, x1)
    out: list[float] = []
    first = int(ctx.rng.integers(0, 2))
    for off in offsets:
        o = off + float(ctx.rng.uniform(-1.5, 1.5))
        pair = [lo - o, hi + o]
        out += pair if first == 0 else pair[::-1]
    return out


def _extreme_features(ctx: _Ctx, axis: str, side: int) -> tuple[Feat, Feat] | None:
    """The boundary segments at the two extremes along ``axis``; where several lie on the same
    extreme line (notches), take the one reaching furthest toward ``side`` (+1 high, -1 low)."""
    segs = [f for f in _features(ctx, axis) if "boundary_segment" in f.ref]
    if len(segs) < 2:
        return None
    lo_c, hi_c = min(f.coord for f in segs), max(f.coord for f in segs)
    lows = [f for f in segs if abs(f.coord - lo_c) < 1e-9]
    highs = [f for f in segs if abs(f.coord - hi_c) < 1e-9]

    def pick(group: list[Feat]) -> Feat:
        return max(group, key=lambda f: f.hi) if side > 0 else min(group, key=lambda f: f.lo)

    a, b = pick(lows), pick(highs)
    return (a, b) if a is not b else None


def _overall(ctx: _Ctx, axis: str) -> bool:
    x0, y0, x1, y1 = ctx.bbox
    mid = 0.5 * ((y0 + y1) if axis == "x" else (x0 + x1))
    for d_pos in _outside_positions(ctx, axis):
        ext = _extreme_features(ctx, axis, 1 if d_pos > mid else -1)
        if ext is not None and _try_dim(ctx, axis, ext[0], ext[1], [d_pos]):
            return True
    return False


def _step_dims(ctx: _Ctx, count: int) -> None:
    for _ in range(count):
        axis = "x" if ctx.rng.random() < 0.5 else "y"
        segs = [f for f in _features(ctx, axis) if "boundary_segment" in f.ref]
        if len(segs) < 3:
            continue
        for _ in range(6):
            i, j = (int(v) for v in ctx.rng.choice(len(segs), 2, replace=False))
            fa, fb = segs[i], segs[j]
            if abs(fa.coord - fb.coord) < 6.0:
                continue
            if _try_dim(ctx, axis, fa, fb, _outside_positions(ctx, axis, (9.0, 14.0, 20.0, 28.0))):
                break


def _chamfer_dims(ctx: _Ctx, count: int) -> None:
    n = len(ctx.p.boundary.segments)
    cands = []
    for i, seg in enumerate(ctx.p.boundary.segments):
        if isinstance(seg, Line) and abs(seg.start.x - seg.end.x) > 1e-9 and abs(seg.start.y - seg.end.y) > 1e-9:
            cands.append(i)
    ctx.rng.shuffle(cands)
    for i in cands[:count]:
        va, vb = ctx.verts[i], ctx.verts[(i + 1) % n]
        axis = "x" if ctx.rng.random() < 0.5 else "y"
        ix, iy = (0, 1) if axis == "x" else (1, 0)
        fa = Feat({"vertex": i}, (va.x, va.y)[ix], (va.x, va.y)[iy], (va.x, va.y)[iy], "point", 0.0)
        fb = Feat({"vertex": (i + 1) % n}, (vb.x, vb.y)[ix], (vb.x, vb.y)[iy], (vb.x, vb.y)[iy], "point", 0.0)
        _try_dim(ctx, axis, fa, fb, _outside_positions(ctx, axis, (7.0, 11.0, 16.0, 22.0)))


def _hole_position_dims(ctx: _Ctx, count: int) -> None:
    holes = list(range(len(ctx.p.holes)))
    ctx.rng.shuffle(holes)
    done = 0
    for hi in holes:
        if done >= count:
            break
        axes = ["x", "y"]
        ctx.rng.shuffle(axes)
        for axis in axes:
            feats = _features(ctx, axis)
            hole = next(f for f in feats if f.ref == {"hole": hi})
            edges = sorted(
                (f for f in feats if "boundary_segment" in f.ref and f.lo + 2.0 < hole.mid < f.hi - 2.0),
                key=lambda f: abs(f.coord - hole.coord),
            )
            if not edges:
                continue
            d_pos = []
            for k in (4.0, 5.5, 7.5):
                sides = [1.0, -1.0]
                ctx.rng.shuffle(sides)
                d_pos += [hole.mid + s * (hole.r + k) for s in sides]
            if _try_dim(ctx, axis, edges[0], hole, d_pos):
                done += 1
                break


def _hole_spacing_dims(ctx: _Ctx, count: int) -> None:
    n = len(ctx.p.holes)
    if n < 2:
        return
    for _ in range(count):
        a, b = (int(v) for v in ctx.rng.choice(n, 2, replace=False))
        axis = "x" if ctx.rng.random() < 0.5 else "y"
        feats = {f.ref["hole"]: f for f in _features(ctx, axis) if "hole" in f.ref}
        fa, fb = feats[a], feats[b]
        d_pos = []
        for k in (3.0, 5.0, 8.0):
            d_pos += [max(fa.mid + fa.r, fb.mid + fb.r) + k, min(fa.mid - fa.r, fb.mid - fb.r) - k]
        _try_dim(ctx, axis, fa, fb, d_pos)


def _bend_dims(ctx: _Ctx, count: int) -> None:
    for _ in range(count):
        axis = "x" if ctx.rng.random() < 0.5 else "y"
        feats = _features(ctx, axis)
        bends = [f for f in feats if "bend" in f.ref]
        others = [f for f in feats if "boundary_segment" in f.ref or "bend" in f.ref]
        if not bends:
            continue
        fa = bends[int(ctx.rng.integers(0, len(bends)))]
        cands = [f for f in others if f.ref != fa.ref and abs(f.coord - fa.coord) >= 6.0]
        if not cands:
            continue
        fb = cands[int(ctx.rng.integers(0, len(cands)))]
        _try_dim(ctx, axis, fa, fb, _outside_positions(ctx, axis, (9.0, 14.0, 20.0, 28.0)))


# --------------------------------------------------------------------------- #
# Callouts, notes
# --------------------------------------------------------------------------- #


def _try_leader(ctx: _Ctx, kind: str, text: str, value: float, target: dict, surface: np.ndarray,
                outward: float | None, extra: dict | None = None) -> bool:
    """Text with a leader to ``surface``. ``outward`` is a preferred direction (degrees) or None."""
    height = ctx.text_height()
    hand = ctx.new_hand()
    ex, ey = ctx.half_extents(text, height, 0.0, hand)
    angles = []
    for _ in range(14):
        if outward is None or ctx.rng.random() < 0.35:
            angles.append(float(ctx.rng.uniform(0, 360)))
        else:
            angles.append(outward + float(ctx.rng.uniform(-35, 35)))
    for ang in angles:
        u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        for length in (5.0, 7.0, 10.0, 14.0):
            tip_end = surface + u * length
            if abs(u[0]) >= 0.35:
                centre = tip_end + np.array([math.copysign(ex + 1.2, u[0]), 0.0])
            else:
                centre = tip_end + np.array([0.0, math.copysign(ey + 1.2, u[1])])
            ann = ctx.make(kind, text, value, target, centre.tolist(), 0.0, height, hand,
                           leader=[tip_end.tolist(), surface.tolist()], extra=extra or {})
            if ctx.commit(ann):
                return True
    return False


def _diameter_callouts(ctx: _Ctx) -> None:
    holes = ctx.p.holes
    groups: dict[float, list[int]] = {}
    for i, h in enumerate(holes):
        groups.setdefault(h.diameter, []).append(i)
    for dia, idxs in groups.items():
        if not ctx.chance(0.25):
            continue
        use_count = len(idxs) > 1 and ctx.rng.random() < 0.6
        members = idxs if use_count else [idxs[0]] if len(idxs) == 1 else [int(ctx.rng.choice(idxs))]
        text = (f"{len(idxs)}x " if use_count else "") + "Ø" + format_number(dia)
        order = list(members)
        ctx.rng.shuffle(order)
        # With a "2x" count one leader goes to one of the holes; try each until one is placeable.
        for i in order:
            h = holes[i]
            ang = float(ctx.rng.uniform(0, 360))
            surf = np.array([h.center.x + h.radius * math.cos(math.radians(ang)),
                             h.center.y + h.radius * math.sin(math.radians(ang))])
            extra = {"count": len(idxs), "also": [j for j in idxs if j != i]} if use_count else {}
            if _try_leader(ctx, "diameter", text, dia, {"type": "hole", "index": i}, surf, ang, extra):
                break


def _fillet_callouts(ctx: _Ctx) -> None:
    arcs = [i for i, s in enumerate(ctx.p.boundary.segments) if isinstance(s, Arc) and s.sweep < 359]
    ctx.rng.shuffle(arcs)
    for i in arcs[:3]:
        if not ctx.chance(0.35):
            continue
        a = ctx.p.boundary.segments[i]
        mid = math.radians(a.start_angle + a.sweep / 2)
        surf = np.array([a.center.x + a.radius * math.cos(mid), a.center.y + a.radius * math.sin(mid)])
        _try_leader(ctx, "radius", "R" + format_number(a.radius), a.radius, {"type": "boundary_arc", "index": i},
                    surf, math.degrees(mid))
        if ctx.rng.random() < 0.6:
            break  # usually one R callout stands for all equal corners


def _bend_notes(ctx: _Ctx) -> None:
    """A note beside each bend line. From density 0.5 up every bend gets one wherever any free spot
    exists: both sides of the line, many positions along it, and a few distances from it."""
    for i, b in enumerate(ctx.p.bends):
        if ctx.d < 0.5 and not ctx.chance(0.2):
            continue
        with_r = bool(ctx.rng.random() < 0.3)
        text = f"{'UP' if b.direction == 'up' else 'DN'} {format_number(b.angle)}°"
        if with_r:
            text += f" R{format_number(b.inner_radius)}"
        extra = {"direction": b.direction, "angle": float(b.angle),
                 "inner_radius": float(b.inner_radius) if with_r else None}
        dx, dy = b.end.x - b.start.x, b.end.y - b.start.y
        horizontal = abs(dx) >= abs(dy)
        rot = 0.0 if horizontal else 90.0
        height = ctx.text_height()
        hand = ctx.new_hand()
        ex, ey = ctx.half_extents(text, height, rot, hand)
        base = (ey if horizontal else ex) + PART_TEXT_CLEAR + 0.4
        ts = [0.5, 0.3, 0.7, 0.15, 0.85, 0.4, 0.6, 0.22, 0.78, 0.08, 0.92]
        done = False
        for extra_off in (0.0, 2.5, 5.0):
            for t in ts:
                for side in ctx.rng.permutation([1.0, -1.0]):
                    p = np.array([b.start.x + dx * t, b.start.y + dy * t])
                    n = np.array([0.0, side]) if horizontal else np.array([side, 0.0])
                    ann = ctx.make("bend_note", text, b.angle, {"type": "bend", "index": i},
                                   (p + n * (base + extra_off)).tolist(), rot, height, hand, extra=extra)
                    if ctx.commit(ann):
                        done = True
                        break
                if done:
                    break
            if done:
                break


def _thickness_note(ctx: _Ctx) -> None:
    t = ctx.p.thickness
    text = "T=" + format_number(t)
    height = ctx.text_height()
    hand = ctx.new_hand()
    ex, ey = ctx.half_extents(text, height, 0.0, hand)
    x0, y0, x1, y1 = ctx.bbox
    for _ in range(60):
        cx = float(ctx.rng.uniform(x0 - 10, x1 + 10))
        cy = float(ctx.rng.uniform(y0 - 14, y1 + 14))
        ann = ctx.make("thickness", text, t, {"type": "part"}, [cx, cy], 0.0, height, hand)
        if ctx.commit(ann):
            return


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def annotate_pattern(pattern: FlatPattern, rng: np.random.Generator, cfg=None) -> list[Annotation]:
    """Fill ``pattern.annotations`` from the dedicated stream ``rng``. Returns the list."""
    lo, hi = getattr(cfg, "annotation_density", (0.0, 1.0))
    density = float(rng.uniform(lo, hi))
    pattern.annotations = []
    ctx = _Ctx(pattern, rng, density, cfg)
    n_holes = len(pattern.holes)

    _overall(ctx, "x")
    if ctx.d >= 0.12 or ctx.rng.random() < 0.1:
        _overall(ctx, "y")
    if ctx.d >= 0.1:
        # Cover the whole drawing before details: extra step/notch/tab dimensions on non-rectangular outlines.
        extra_v = len(pattern.boundary.segments) > 4
        if extra_v and ctx.chance(0.35):
            _step_dims(ctx, 1 + int(ctx.rng.integers(0, 3)) * (ctx.d > 0.6))
        if ctx.chance(0.5):
            _chamfer_dims(ctx, 1)
    if pattern.bends and ctx.d >= 0.5:
        _bend_notes(ctx)  # first, so nothing else takes the room beside the bend lines
    if n_holes and ctx.chance(0.3):
        _hole_position_dims(ctx, 1 + int(ctx.d * n_holes * ctx.rng.uniform(0.2, 0.9)))
    if n_holes > 1 and ctx.chance(0.6):
        _hole_spacing_dims(ctx, 1)
    if pattern.bends and ctx.chance(0.45):
        _bend_dims(ctx, 1 + int(ctx.d > 0.7))
    if n_holes:
        _diameter_callouts(ctx)
    _fillet_callouts(ctx)
    if pattern.bends and ctx.d < 0.5:
        _bend_notes(ctx)
    if ctx.chance(0.5) and ctx.rng.random() < float(getattr(cfg, "annotation_thickness_prob", 0.5)):
        _thickness_note(ctx)
    return pattern.annotations

