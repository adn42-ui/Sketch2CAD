"""Ground-truth geometry for sheet-metal flat patterns.

This module is the contract between every stage of Sketch2CAD: the synthetic
generator writes it, the recognizers predict it, the evaluator compares it and
the DXF exporter reads it. The JSON layout is documented in
docs/ground_truth_format.md.

Conventions
-----------
* Units are millimetres.
* Coordinates are CAD-style: origin at the bottom-left, x to the right, y up.
  (Image pixel coordinates have y pointing down; convert at the image boundary.)
* Angles are in degrees. Arcs run counter-clockwise from ``start_angle`` to
  ``end_angle``, the same convention as DXF ARC entities.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Union

import numpy as np

from .annotations import Annotation

SCHEMA_VERSION = "0.2"
#: Versions ``from_dict`` can read (0.1 has no annotations).
SUPPORTED_SCHEMAS = ("0.1", "0.2")

#: Two points closer than this (mm) count as the same point.
TOLERANCE = 1e-6


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def to_list(self) -> list[float]:
        return [self.x, self.y]

    @classmethod
    def from_list(cls, xy: list[float]) -> Point:
        return cls(float(xy[0]), float(xy[1]))


@dataclass(frozen=True)
class Line:
    start: Point
    end: Point

    @property
    def length(self) -> float:
        return self.start.distance_to(self.end)

    def sample(self, n: int = 2) -> list[Point]:
        """Points from start to end inclusive."""
        return [
            Point(
                self.start.x + (self.end.x - self.start.x) * i / (n - 1),
                self.start.y + (self.end.y - self.start.y) * i / (n - 1),
            )
            for i in range(n)
        ]

    def distance_to_point(self, p: Point) -> float:
        dx, dy = self.end.x - self.start.x, self.end.y - self.start.y
        length_sq = dx * dx + dy * dy
        if length_sq == 0:
            return self.start.distance_to(p)
        t = ((p.x - self.start.x) * dx + (p.y - self.start.y) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        return p.distance_to(Point(self.start.x + t * dx, self.start.y + t * dy))

    def to_dict(self) -> dict:
        return {"type": "line", "start": self.start.to_list(), "end": self.end.to_list()}


@dataclass(frozen=True)
class Arc:
    center: Point
    radius: float
    start_angle: float  # degrees, counter-clockwise from +x
    end_angle: float

    @property
    def sweep(self) -> float:
        """Counter-clockwise sweep in degrees, in (0, 360]."""
        s = (self.end_angle - self.start_angle) % 360.0
        return 360.0 if s == 0 else s

    def point_at(self, angle_deg: float) -> Point:
        a = math.radians(angle_deg)
        return Point(
            self.center.x + self.radius * math.cos(a),
            self.center.y + self.radius * math.sin(a),
        )

    @property
    def start(self) -> Point:
        return self.point_at(self.start_angle)

    @property
    def end(self) -> Point:
        return self.point_at(self.end_angle)

    def sample(self, n: int = 16) -> list[Point]:
        """Points from start to end (counter-clockwise) inclusive."""
        return [self.point_at(self.start_angle + self.sweep * i / (n - 1)) for i in range(n)]

    def distance_to_point(self, p: Point) -> float:
        angle = math.degrees(math.atan2(p.y - self.center.y, p.x - self.center.x))
        if (angle - self.start_angle) % 360.0 <= self.sweep:
            return abs(p.distance_to(self.center) - self.radius)
        return min(p.distance_to(self.start), p.distance_to(self.end))

    def to_dict(self) -> dict:
        return {
            "type": "arc",
            "center": self.center.to_list(),
            "radius": self.radius,
            "start_angle": self.start_angle,
            "end_angle": self.end_angle,
        }


Segment = Union[Line, Arc]


def segment_from_dict(d: dict) -> Segment:
    if d["type"] == "line":
        return Line(Point.from_list(d["start"]), Point.from_list(d["end"]))
    if d["type"] == "arc":
        return Arc(
            Point.from_list(d["center"]),
            float(d["radius"]),
            float(d["start_angle"]),
            float(d["end_angle"]),
        )
    raise ValueError(f"unknown segment type: {d['type']!r}")


# --------------------------------------------------------------------------- #
# Polyline intersection helpers (used by validation)
# --------------------------------------------------------------------------- #


def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Cross product (b - a) x (c - a), broadcast over the leading axes."""
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def _on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray, eps: float) -> np.ndarray:
    """True where p lies inside the bounding box of segment ab (p assumed collinear)."""
    return (
        (np.minimum(a[..., 0], b[..., 0]) - eps <= p[..., 0])
        & (p[..., 0] <= np.maximum(a[..., 0], b[..., 0]) + eps)
        & (np.minimum(a[..., 1], b[..., 1]) - eps <= p[..., 1])
        & (p[..., 1] <= np.maximum(a[..., 1], b[..., 1]) + eps)
    )


def segment_pairs_touch(a0, a1, b0, b1, eps: float = 1e-9) -> np.ndarray:
    """Vectorised segment-segment test. Inputs are (n, 2) and (m, 2) arrays of
    endpoints; returns an (n, m) boolean matrix that is True where segment
    ``a[i]`` crosses or touches segment ``b[j]`` (touching includes sharing an
    endpoint and collinear overlap).
    """
    a0, a1 = np.asarray(a0, float)[:, None, :], np.asarray(a1, float)[:, None, :]
    b0, b1 = np.asarray(b0, float)[None, :, :], np.asarray(b1, float)[None, :, :]
    d1, d2 = _orient(b0, b1, a0), _orient(b0, b1, a1)
    d3, d4 = _orient(a0, a1, b0), _orient(a0, a1, b1)
    proper = (d1 * d2 < 0) & (d3 * d4 < 0)
    touch = (
        ((np.abs(d1) <= eps) & _on_segment(b0, b1, a0, eps))
        | ((np.abs(d2) <= eps) & _on_segment(b0, b1, a1, eps))
        | ((np.abs(d3) <= eps) & _on_segment(a0, a1, b0, eps))
        | ((np.abs(d4) <= eps) & _on_segment(a0, a1, b1, eps))
    )
    return proper | touch


def _closed_edges(points: list[Point]) -> tuple[np.ndarray, np.ndarray]:
    pts = np.array([[p.x, p.y] for p in points], dtype=float)
    return pts, np.roll(pts, -1, axis=0)


# --------------------------------------------------------------------------- #
# Loops (outer boundary, internal cutouts)
# --------------------------------------------------------------------------- #


@dataclass
class Loop:
    """A closed chain of lines and arcs.

    Segments are listed in order around the loop. Each segment may be stored in
    either direction (an arc is always stored counter-clockwise, so a clockwise
    turn appears reversed); consecutive segments only have to share an endpoint.
    """

    segments: list[Segment]

    def ordered_points(self, arc_samples: int = 16, tol: float = 1e-3) -> list[Point]:
        """Walk the loop and return its outline as a polyline.

        Raises ValueError if the segments do not form a single closed chain.
        """
        if not self.segments:
            raise ValueError("loop has no segments")
        if len(self.segments) == 1:
            seg = self.segments[0]
            if isinstance(seg, Arc) and seg.sweep == 360.0:
                return seg.sample(arc_samples)[:-1]
            raise ValueError("a single-segment loop must be a full circle")

        def pts(seg: Segment) -> list[Point]:
            return seg.sample(arc_samples) if isinstance(seg, Arc) else seg.sample(2)

        first, second = self.segments[0], self.segments[1]
        first_pts = pts(first)
        # Orient the first segment so its exit touches the second segment.
        if min(first_pts[-1].distance_to(second.start), first_pts[-1].distance_to(second.end)) > tol:
            first_pts.reverse()
        entry, outline = first_pts[0], first_pts[:-1]
        exit_point = first_pts[-1]

        for i, seg in enumerate(self.segments[1:], start=1):
            seg_pts = pts(seg)
            if exit_point.distance_to(seg_pts[0]) <= tol:
                pass
            elif exit_point.distance_to(seg_pts[-1]) <= tol:
                seg_pts.reverse()
            else:
                raise ValueError(f"loop is broken between segment {i - 1} and segment {i}")
            outline.extend(seg_pts[:-1])
            exit_point = seg_pts[-1]

        if exit_point.distance_to(entry) > tol:
            raise ValueError("loop is not closed: last segment does not return to the first")
        return outline

    def contains(self, p: Point) -> bool:
        """Even-odd point-in-polygon test on the sampled outline."""
        poly = self.ordered_points(arc_samples=64)
        inside = False
        j = len(poly) - 1
        for i in range(len(poly)):
            a, b = poly[i], poly[j]
            if (a.y > p.y) != (b.y > p.y):
                x_cross = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
                if p.x < x_cross:
                    inside = not inside
            j = i
        return inside

    def distance_to_point(self, p: Point) -> float:
        return min(seg.distance_to_point(p) for seg in self.segments)

    def is_simple(self, arc_samples: int = 16, eps: float = 1e-9) -> bool:
        """True if the outline never crosses or touches itself (a full circle counts)."""
        if len(self.segments) == 1:
            return True
        a0, a1 = _closed_edges(self.ordered_points(arc_samples=arc_samples))
        hit = segment_pairs_touch(a0, a1, a0, a1, eps)
        n = len(a0)
        idx = np.arange(n)
        gap = np.abs(idx[:, None] - idx[None, :])
        non_adjacent = (gap > 1) & (gap < n - 1)  # edges that do not share a vertex
        return not bool((hit & non_adjacent).any())

    def intersects(self, other: Loop, arc_samples: int = 16, eps: float = 1e-9) -> bool:
        """True if the two outlines cross or touch."""
        a0, a1 = _closed_edges(self.ordered_points(arc_samples=arc_samples))
        b0, b1 = _closed_edges(other.ordered_points(arc_samples=arc_samples))
        return bool(segment_pairs_touch(a0, a1, b0, b1, eps).any())

    def to_dict(self) -> dict:
        return {"segments": [s.to_dict() for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict) -> Loop:
        return cls([segment_from_dict(s) for s in d["segments"]])


# --------------------------------------------------------------------------- #
# Sheet-metal features
# --------------------------------------------------------------------------- #


@dataclass
class Hole:
    """A round hole cut through the sheet."""

    center: Point
    diameter: float

    @property
    def radius(self) -> float:
        return self.diameter / 2

    def to_dict(self) -> dict:
        return {"center": self.center.to_list(), "diameter": self.diameter}

    @classmethod
    def from_dict(cls, d: dict) -> Hole:
        return cls(Point.from_list(d["center"]), float(d["diameter"]))


@dataclass
class BendLine:
    """A straight fold line, running edge to edge across the flat pattern.

    ``direction`` follows the usual drawing convention: "up" folds toward the
    viewer, "down" away from the viewer, as seen from the side the pattern is
    drawn on.
    """

    start: Point
    end: Point
    direction: Literal["up", "down"]
    angle: float  # bend angle in degrees, 0 < angle <= 180
    inner_radius: float  # mm

    @property
    def line(self) -> Line:
        return Line(self.start, self.end)

    def to_dict(self) -> dict:
        return {
            "start": self.start.to_list(),
            "end": self.end.to_list(),
            "direction": self.direction,
            "angle": self.angle,
            "inner_radius": self.inner_radius,
        }

    @classmethod
    def from_dict(cls, d: dict) -> BendLine:
        return cls(
            Point.from_list(d["start"]),
            Point.from_list(d["end"]),
            d["direction"],
            float(d["angle"]),
            float(d["inner_radius"]),
        )


# --------------------------------------------------------------------------- #
# The whole pattern
# --------------------------------------------------------------------------- #


@dataclass
class FlatPattern:
    boundary: Loop
    thickness: float  # mm
    holes: list[Hole] = field(default_factory=list)
    cutouts: list[Loop] = field(default_factory=list)
    bends: list[BendLine] = field(default_factory=list)
    material: str | None = None
    metadata: dict = field(default_factory=dict)  # e.g. generator name, seed
    annotations: list[Annotation] = field(default_factory=list)  # drafting dimensions, callouts, notes
    units: str = "mm"
    schema_version: str = SCHEMA_VERSION

    # ---- validation -------------------------------------------------------- #

    def validate(self, tol: float = 1e-3) -> list[str]:
        """Return a list of problems; an empty list means the pattern is valid."""
        problems: list[str] = []

        if self.units != "mm":
            problems.append(f"units must be 'mm', got {self.units!r}")
        if self.thickness <= 0:
            problems.append("thickness must be positive")

        loops_ok = True
        try:
            self.boundary.ordered_points(tol=tol)
        except ValueError as e:
            problems.append(f"boundary: {e}")
            loops_ok = False
        for i, cutout in enumerate(self.cutouts):
            try:
                cutout.ordered_points(tol=tol)
            except ValueError as e:
                problems.append(f"cutout {i}: {e}")
                loops_ok = False

        if loops_ok:
            problems.extend(self._validate_loops())

        for i, seg in enumerate(self.boundary.segments):
            if isinstance(seg, Arc) and seg.radius <= 0:
                problems.append(f"boundary segment {i}: arc radius must be positive")

        for i, h in enumerate(self.holes):
            if h.diameter <= 0:
                problems.append(f"hole {i}: diameter must be positive")
                continue
            if loops_ok and not self.boundary.contains(h.center):
                problems.append(f"hole {i}: center is outside the boundary")
            elif loops_ok and self.boundary.distance_to_point(h.center) < h.radius - tol:
                problems.append(f"hole {i}: crosses the boundary")
            for j in range(i):
                other = self.holes[j]
                if h.center.distance_to(other.center) < h.radius + other.radius - tol:
                    problems.append(f"hole {i}: overlaps hole {j}")
            if loops_ok:
                for j, cutout in enumerate(self.cutouts):
                    if cutout.contains(h.center) or cutout.distance_to_point(h.center) < h.radius - tol:
                        problems.append(f"hole {i}: overlaps cutout {j}")

        for i, b in enumerate(self.bends):
            if b.direction not in ("up", "down"):
                problems.append(f"bend {i}: direction must be 'up' or 'down'")
            if not 0 < b.angle <= 180:
                problems.append(f"bend {i}: angle must be in (0, 180]")
            if b.inner_radius < 0:
                problems.append(f"bend {i}: inner_radius must be >= 0")
            if b.line.length <= tol:
                problems.append(f"bend {i}: has zero length")
            if loops_ok:
                for name, p in (("start", b.start), ("end", b.end)):
                    if self.boundary.distance_to_point(p) > tol:
                        problems.append(f"bend {i}: {name} point is not on the boundary")
                problems.extend(self._validate_bend_path(i, b, tol))

        return problems

    def _validate_loops(self) -> list[str]:
        """Self-intersection, and cutouts inside the boundary and apart from each other."""
        problems: list[str] = []
        if not self.boundary.is_simple():
            problems.append("boundary: crosses or touches itself")
        for i, cutout in enumerate(self.cutouts):
            if not cutout.is_simple():
                problems.append(f"cutout {i}: crosses or touches itself")
            elif cutout.intersects(self.boundary):
                problems.append(f"cutout {i}: crosses or touches the boundary")
            elif not self.boundary.contains(cutout.ordered_points()[0]):
                problems.append(f"cutout {i}: is outside the boundary")
        for i, a in enumerate(self.cutouts):
            for j in range(i):
                b = self.cutouts[j]
                if a.intersects(b):
                    problems.append(f"cutout {i}: overlaps cutout {j}")
                elif a.contains(b.ordered_points()[0]) or b.contains(a.ordered_points()[0]):
                    problems.append(f"cutout {i}: is nested with cutout {j}")
        return problems

    def _validate_bend_path(self, i: int, b: BendLine, tol: float) -> list[str]:
        """The bend must run through the part: inside the boundary and clear of cutouts and holes."""
        problems: list[str] = []
        length = b.line.length
        if length <= tol:
            return problems
        ux, uy = (b.end.x - b.start.x) / length, (b.end.y - b.start.y) / length
        trim = min(0.01, length / 4)  # ends sit on the boundary; test the part between them
        inner0 = Point(b.start.x + ux * trim, b.start.y + uy * trim)
        inner1 = Point(b.end.x - ux * trim, b.end.y - uy * trim)
        mid = Point((b.start.x + b.end.x) / 2, (b.start.y + b.end.y) / 2)
        a0, a1 = np.array([[inner0.x, inner0.y]]), np.array([[inner1.x, inner1.y]])
        for name, loop in [("boundary", self.boundary)] + [(f"cutout {j}", c) for j, c in enumerate(self.cutouts)]:
            e0, e1 = _closed_edges(loop.ordered_points())
            if segment_pairs_touch(a0, a1, e0, e1).any():
                problems.append(f"bend {i}: crosses the {name}")
        if not self.boundary.contains(mid):
            problems.append(f"bend {i}: runs outside the boundary")
        for j, h in enumerate(self.holes):
            if Line(b.start, b.end).distance_to_point(h.center) < h.radius - tol:
                problems.append(f"bend {i}: crosses hole {j}")
        return problems

    # ---- JSON -------------------------------------------------------------- #

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "units": self.units,
            "thickness": self.thickness,
            "material": self.material,
            "boundary": self.boundary.to_dict(),
            "holes": [h.to_dict() for h in self.holes],
            "cutouts": [c.to_dict() for c in self.cutouts],
            "bends": [b.to_dict() for b in self.bends],
            "metadata": self.metadata,
            "annotations": [a.to_dict() for a in self.annotations],
        }

    @classmethod
    def from_dict(cls, d: dict) -> FlatPattern:
        version = d.get("schema_version")
        if version not in SUPPORTED_SCHEMAS:
            raise ValueError(f"unsupported schema_version {version!r}, expected one of {SUPPORTED_SCHEMAS}")
        return cls(
            boundary=Loop.from_dict(d["boundary"]),
            thickness=float(d["thickness"]),
            holes=[Hole.from_dict(h) for h in d.get("holes", [])],
            cutouts=[Loop.from_dict(c) for c in d.get("cutouts", [])],
            bends=[BendLine.from_dict(b) for b in d.get("bends", [])],
            material=d.get("material"),
            metadata=d.get("metadata", {}),
            annotations=[Annotation.from_dict(a) for a in d.get("annotations", [])],
            units=d.get("units", "mm"),
            schema_version=SCHEMA_VERSION,  # a 0.1 file is upgraded in memory
        )

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> FlatPattern:
        """Load from a JSON string or a path to a .json file."""
        if isinstance(source, Path) or (isinstance(source, str) and source.strip().endswith(".json")):
            source = Path(source).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(source))


def rectangle(width: float, height: float, origin: Point = Point(0, 0)) -> Loop:
    """Convenience: a counter-clockwise rectangular loop."""
    x0, y0 = origin.x, origin.y
    corners = [Point(x0, y0), Point(x0 + width, y0), Point(x0 + width, y0 + height), Point(x0, y0 + height)]
    return Loop([Line(corners[i], corners[(i + 1) % 4]) for i in range(4)])
