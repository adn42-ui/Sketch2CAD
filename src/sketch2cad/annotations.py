"""Drafting annotations on a flat pattern (ground truth, schema 0.2).

An :class:`Annotation` is one thing a person wrote on the drawing: a length
dimension, a hole diameter, a fillet radius, a bend note or a thickness note.
It records *what it says* (``text``, ``value``), *what it refers to*
(``target``) and *how it was drawn* (dimension line, extension lines, leader,
arrowhead style, text box and per-character boxes), all in millimetres, CAD
y-up, like the rest of the pattern.

Targets (``target`` dict)::

    {"type": "distance", "a": REF, "b": REF, "axis": "x" | "y" | "aligned"}
    {"type": "hole", "index": i}            # diameter callout
    {"type": "boundary_arc", "index": i}    # fillet radius callout
    {"type": "bend", "index": i}            # bend note
    {"type": "part"}                        # thickness

with ``REF`` one of ``{"boundary_segment": i}``, ``{"hole": i}`` (its centre),
``{"bend": i}`` or ``{"vertex": i}``. ``vertex i`` is the junction where
boundary segment ``i`` starts when the boundary is walked in order (see
:func:`boundary_vertices`). For axis ``"x"`` the distance is the difference of
the refs' x coordinates (a segment must then be vertical, a bend vertical),
for ``"y"`` the difference of y coordinates, and for ``"aligned"`` the
straight-line distance between two point refs (hole centres, vertices).

``value`` is the true number (mm for lengths, diameter and radius; degrees for
a bend note). Bend notes keep the full parse in ``extra``:
``{"direction": "up", "angle": 90.0, "inner_radius": 1.0 | None}``. A repeated
hole callout ("2x Ø6") has ``extra = {"count": 2, "also": [j, ...]}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

KINDS = ("length", "diameter", "radius", "angle", "bend_note", "thickness")
ARROWS = ("arrow", "tick", "dot", "none")


def format_number(v: float) -> str:
    """Drafting style: no trailing zeros ("120", "37.5", "2.25")."""
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


@dataclass
class CharBox:
    char: str
    polygon: list[list[float]]  # four [x, y] corners, mm

    def to_dict(self) -> dict:
        return {"char": self.char, "polygon": self.polygon}

    @classmethod
    def from_dict(cls, d: dict) -> CharBox:
        return cls(d["char"], [[float(x), float(y)] for x, y in d["polygon"]])


@dataclass
class Annotation:
    kind: str
    text: str
    value: float
    target: dict
    text_anchor: list[float]  # centre of the text box, mm
    text_height: float  # digit height, mm
    text_rotation: float = 0.0  # degrees, counter-clockwise
    char_boxes: list[CharBox] = field(default_factory=list)
    dim_line: list[list[float]] | None = None  # two endpoints
    ext_lines: list[list[list[float]]] = field(default_factory=list)  # each [[x0, y0], [x1, y1]]
    leader: list[list[float]] | None = None  # polyline; its last point is on the target
    arrow: str = "arrow"
    hand: dict = field(default_factory=dict)  # writer: slant_deg, width, spacing, jitter, seed
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown annotation kind {self.kind!r}")
        if self.arrow not in ARROWS:
            raise ValueError(f"unknown arrow style {self.arrow!r}")

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "text": self.text,
            "value": float(self.value),
            "target": self.target,
            "text_anchor": [float(v) for v in self.text_anchor],
            "text_height": float(self.text_height),
            "text_rotation": float(self.text_rotation),
            "char_boxes": [c.to_dict() for c in self.char_boxes],
            "dim_line": self.dim_line,
            "ext_lines": self.ext_lines,
            "leader": self.leader,
            "arrow": self.arrow,
            "hand": self.hand,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Annotation:
        return cls(
            kind=d["kind"],
            text=d["text"],
            value=float(d["value"]),
            target=d["target"],
            text_anchor=[float(v) for v in d["text_anchor"]],
            text_height=float(d["text_height"]),
            text_rotation=float(d.get("text_rotation", 0.0)),
            char_boxes=[CharBox.from_dict(c) for c in d.get("char_boxes", [])],
            dim_line=d.get("dim_line"),
            ext_lines=d.get("ext_lines", []),
            leader=d.get("leader"),
            arrow=d.get("arrow", "arrow"),
            hand=d.get("hand", {}),
            extra=d.get("extra", {}),
        )

    # ---- geometry derived from the stored fields -------------------------- #

    def text_layout(self):
        """Re-run the deterministic handwriting layout (strokes and boxes)."""
        from .handwriting import layout_text

        return layout_text(self.text, self.text_anchor, self.text_height, self.text_rotation, self.hand)

    def arrowhead_strokes(self, size: float = 2.6) -> list[tuple[np.ndarray, bool]]:
        """Arrowhead strokes as ``(polyline, on_target)``; ``on_target`` strokes sit on
        the feature the annotation refers to (a leader end) and may touch it."""
        from .handwriting import arrowhead_strokes

        out: list[tuple[np.ndarray, bool]] = []
        if self.dim_line is not None and self.arrow != "none":
            p0, p1 = np.array(self.dim_line[0], float), np.array(self.dim_line[1], float)
            d = p1 - p0
            if np.linalg.norm(d) > 1e-9:
                out += [(s, False) for s in arrowhead_strokes(p0, -d, self.arrow, size)]
                out += [(s, False) for s in arrowhead_strokes(p1, d, self.arrow, size)]
        if self.leader is not None and len(self.leader) >= 2 and self.arrow != "none":
            tip, prev = np.array(self.leader[-1], float), np.array(self.leader[-2], float)
            style = self.arrow if self.arrow in ("arrow", "dot") else "arrow"
            out += [(s, True) for s in arrowhead_strokes(tip, tip - prev, style, size)]
        return out

    def graphics_polylines(self) -> list[np.ndarray]:
        """Dimension, extension and leader lines (not arrowheads, not text)."""
        out = []
        if self.dim_line is not None:
            out.append(np.array(self.dim_line, float))
        out += [np.array(e, float) for e in self.ext_lines]
        if self.leader is not None:
            out.append(np.array(self.leader, float))
        return out

    def text_rect(self) -> np.ndarray:
        """(4, 2) box around the whole text (conservative: includes margins)."""
        if not self.char_boxes:
            return np.array([self.text_anchor] * 4, float)
        key = (self.text, tuple(self.text_anchor), self.text_height, self.text_rotation, self.hand.get("seed"))
        cached = self.__dict__.get("_rect_cache")
        if cached is None or cached[0] != key:
            cached = (key, self.text_layout().rect)
            self.__dict__["_rect_cache"] = cached
        return cached[1]

    def points(self) -> np.ndarray:
        """Every point of the annotation's drawn geometry, (N, 2)."""
        pts = [p for g in self.graphics_polylines() for p in g]
        pts += [p for s, _ in self.arrowhead_strokes() for p in s]
        pts += [p for c in self.char_boxes for p in c.polygon]
        pts += list(self.text_rect())
        return np.array(pts, float).reshape(-1, 2)


# --------------------------------------------------------------------------- #
# Geometry helpers that need the pattern (imports are local: geometry imports this module)
# --------------------------------------------------------------------------- #


def boundary_vertices(loop) -> list:
    """Junction points of a loop, one per segment: ``vertices[i]`` is where
    segment ``i`` starts when the loop is walked in order."""
    from .geometry import Point

    segs = loop.segments
    n = len(segs)
    if n < 2:
        raise ValueError("a loop needs at least two segments")

    def ends(s):
        return (s.start, s.end)

    first_a, first_b = ends(segs[0])
    nxt = ends(segs[1])
    d_exit_b = min(first_b.distance_to(nxt[0]), first_b.distance_to(nxt[1]))
    d_exit_a = min(first_a.distance_to(nxt[0]), first_a.distance_to(nxt[1]))
    start, exit_pt = (first_a, first_b) if d_exit_b <= d_exit_a else (first_b, first_a)
    verts = [Point(start.x, start.y)]
    for s in segs[1:]:
        a, b = ends(s)
        if exit_pt.distance_to(a) <= exit_pt.distance_to(b):
            entry, exit_pt = a, b
        else:
            entry, exit_pt = b, a
        verts.append(Point(entry.x, entry.y))
    return verts


def ref_coordinate(pattern, ref: dict, axis: str) -> float:
    """The coordinate a dimension ref contributes along ``axis`` ("x" or "y")."""
    from .geometry import Line

    if "boundary_segment" in ref:
        i = int(ref["boundary_segment"])
        seg = pattern.boundary.segments[i]
        if not isinstance(seg, Line):
            raise ValueError("boundary_segment ref must be a line")
        a, b = (seg.start.x, seg.end.x) if axis == "x" else (seg.start.y, seg.end.y)
        if abs(a - b) > 1e-6:
            raise ValueError(f"segment {i} is not perpendicular to the {axis} axis")
        return a
    if "hole" in ref:
        c = pattern.holes[int(ref["hole"])].center
        return c.x if axis == "x" else c.y
    if "bend" in ref:
        bend = pattern.bends[int(ref["bend"])]
        a, b = (bend.start.x, bend.end.x) if axis == "x" else (bend.start.y, bend.end.y)
        if abs(a - b) > 1e-6:
            raise ValueError("bend is not perpendicular to the dimension axis")
        return a
    if "vertex" in ref:
        v = boundary_vertices(pattern.boundary)[int(ref["vertex"])]
        return v.x if axis == "x" else v.y
    raise ValueError(f"unknown ref {ref!r}")


def ref_point(pattern, ref: dict):
    """A point ref (hole centre or boundary vertex) as ``(x, y)``."""
    if "hole" in ref:
        c = pattern.holes[int(ref["hole"])].center
        return c.x, c.y
    if "vertex" in ref:
        v = boundary_vertices(pattern.boundary)[int(ref["vertex"])]
        return v.x, v.y
    raise ValueError(f"{ref!r} is not a point ref")


def true_distance(pattern, target: dict) -> float:
    """The real distance a ``{"type": "distance"}`` target measures."""
    if target.get("type") != "distance":
        raise ValueError("not a distance target")
    axis = target["axis"]
    if axis in ("x", "y"):
        return abs(ref_coordinate(pattern, target["a"], axis) - ref_coordinate(pattern, target["b"], axis))
    (xa, ya), (xb, yb) = ref_point(pattern, target["a"]), ref_point(pattern, target["b"])
    return math.hypot(xa - xb, ya - yb)


def part_polylines(pattern, arc_samples: int = 24) -> list[np.ndarray]:
    """Everything drawn as part geometry, as mm polylines: boundary, cutouts, holes, bend lines."""
    from .geometry import Arc

    out: list[np.ndarray] = []
    for loop in [pattern.boundary, *pattern.cutouts]:
        for seg in loop.segments:
            pts = seg.sample(arc_samples if isinstance(seg, Arc) else 2)
            out.append(np.array([[p.x, p.y] for p in pts]))
    for h in pattern.holes:
        t = np.linspace(0, 2 * math.pi, 49)
        out.append(np.column_stack([h.center.x + h.radius * np.cos(t), h.center.y + h.radius * np.sin(t)]))
    for b in pattern.bends:
        out.append(np.array([[b.start.x, b.start.y], [b.end.x, b.end.y]]))
    return out


def annotated_extent(pattern, pad: float = 1.0) -> tuple[float, float, float, float]:
    """(min_x, min_y, max_x, max_y) in mm of the boundary plus all annotation ink.

    Use this (``make_render_info`` does) so the canvas has room for dimensions
    that sit outside the outline.
    """
    pts = pattern.boundary.ordered_points(arc_samples=64)
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    lo = np.array([min(xs), min(ys)])
    hi = np.array([max(xs), max(ys)])
    for ann in pattern.annotations:
        a = ann.points()
        lo = np.minimum(lo, a.min(axis=0) - pad)
        hi = np.maximum(hi, a.max(axis=0) + pad)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def char_boxes_px(pattern, to_px) -> list[dict]:
    """Per-annotation character boxes in pixels.

    ``to_px`` maps an (N, 2) mm array to (N, 2) pixels (for example
    ``SampleLabels.mm_to_sketch_px`` or ``mm_to_photo_px``). Returns
    ``[{"annotation": k, "text": ..., "kind": ..., "chars": [{"char": c, "box": [[u, v] x4]}]}]``.
    """
    out = []
    for k, ann in enumerate(pattern.annotations):
        chars = [{"char": c.char, "box": np.asarray(to_px(np.array(c.polygon))).tolist()} for c in ann.char_boxes]
        out.append({"annotation": k, "text": ann.text, "kind": ann.kind, "chars": chars})
    return out
