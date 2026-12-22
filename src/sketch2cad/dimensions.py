"""The contract between dimension reading (WP10) and constraint solving (WP11).

A :class:`DimensionInput` is one written dimension, in a form the solver can use without knowing where it came
from: ground truth (development), WP10's reader, or a value a user typed in. It says *what* is measured
(``kind``, ``target``), *how much* (``value``), and *how far it can be trusted* (``reliability``).

Reliability rules (the solver must honour them):

* ``"hard"``: reading and association both unambiguous. The solver may treat the value as a hard
  constraint, but must still report a contradiction (e.g. disagreement with the drawing beyond the WP11
  tolerance, or with other hard values) instead of distorting the geometry to satisfy it.
* ``"candidate"``: a plausible value that must never be applied silently. Typical cases: an ambiguous
  reading (``alternatives`` lists the other values), or an ambiguous association (``target_candidates``).
  The solver may use it only to *check* or *rank*, and must report what it did with it.
* Anything unreadable or unassigned is not converted at all; :func:`from_read_annotations` returns it in
  the ``rejected`` list so it can still be reported to the user.

Targets use the ground-truth vocabulary (docs/ground_truth_format.md)::

    {"type": "distance", "a": REF, "b": REF, "axis": "x" | "y" | "aligned"}
    {"type": "hole", "index": i} | {"type": "boundary_arc", "index": i} | {"type": "bend", "index": i}
    {"type": "part"}

Indices are only meaningful in their ``frame``: ``"pattern_mm"`` indexes a FlatPattern (boundary segments,
holes, bends; mm, y up), ``"page_px"`` indexes a ``Detections`` (cut_lines, holes, bend_lines, arcs; page px,
y down). Because indices differ between the two, every input also carries ``anchors``: the coordinates of
the referenced features in the same frame (``{"a": [[x, y], ...], "b": [[x, y], ...]}`` for distances: a
segment or bend gives its two end points, a hole or vertex one point; ``{"feature": [...]}`` otherwise). A
consumer that works on different feature lists matches by anchors, not by index.

Units: lengths, diameters, radii and thickness in mm; angles and bend angles in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("length", "diameter", "radius", "angle", "bend_note", "thickness")
RELIABILITY = ("hard", "candidate")
SOURCES = ("ground_truth", "wp10", "user")
FRAMES = ("pattern_mm", "page_px")


@dataclass
class DimensionInput:
    id: str
    kind: str
    value: float
    target: dict
    reliability: str
    confidence: float  # 0..1; 1.0 for ground truth and user input
    source: str
    frame: str
    anchors: dict = field(default_factory=dict)
    count: int | None = None  # "2x Ø6" -> 2
    extra: dict = field(default_factory=dict)  # bend notes: direction, angle, inner_radius
    alternatives: list[float] = field(default_factory=list)  # other plausible values, best first
    target_candidates: list[dict] = field(default_factory=list)  # other plausible targets, best first
    text: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        if self.reliability not in RELIABILITY:
            raise ValueError(f"unknown reliability {self.reliability!r}")
        if self.source not in SOURCES:
            raise ValueError(f"unknown source {self.source!r}")
        if self.frame not in FRAMES:
            raise ValueError(f"unknown frame {self.frame!r}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be in [0, 1]")

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "value": float(self.value), "target": self.target,
                "reliability": self.reliability, "confidence": float(self.confidence), "source": self.source,
                "frame": self.frame, "anchors": self.anchors, "count": self.count, "extra": self.extra,
                "alternatives": [float(v) for v in self.alternatives],
                "target_candidates": self.target_candidates, "text": self.text}

    @classmethod
    def from_dict(cls, d: dict) -> DimensionInput:
        return cls(d["id"], d["kind"], float(d["value"]), d["target"], d["reliability"], float(d["confidence"]),
                   d["source"], d["frame"], d.get("anchors", {}), d.get("count"), d.get("extra", {}),
                   [float(v) for v in d.get("alternatives", [])], d.get("target_candidates", []),
                   d.get("text", ""))


# --------------------------------------------------------------------------- #
# Anchors
# --------------------------------------------------------------------------- #


def _pattern_ref_points(pattern, ref: dict) -> list[list[float]]:
    from .annotations import boundary_vertices

    if "boundary_segment" in ref:
        s = pattern.boundary.segments[int(ref["boundary_segment"])]
        return [[s.start.x, s.start.y], [s.end.x, s.end.y]]
    if "hole" in ref:
        c = pattern.holes[int(ref["hole"])].center
        return [[c.x, c.y]]
    if "bend" in ref:
        b = pattern.bends[int(ref["bend"])]
        return [[b.start.x, b.start.y], [b.end.x, b.end.y]]
    if "vertex" in ref:
        v = boundary_vertices(pattern.boundary)[int(ref["vertex"])]
        return [[v.x, v.y]]
    raise ValueError(f"unknown ref {ref!r}")


def pattern_anchors(pattern, target: dict) -> dict:
    """Anchors (mm, y up) of a ground-truth target on ``pattern``."""
    t = target.get("type")
    if t == "distance":
        return {"a": _pattern_ref_points(pattern, target["a"]), "b": _pattern_ref_points(pattern, target["b"])}
    if t == "hole":
        h = pattern.holes[int(target["index"])]
        return {"feature": [[h.center.x, h.center.y]]}
    if t == "boundary_arc":
        s = pattern.boundary.segments[int(target["index"])]
        return {"feature": [[s.center.x, s.center.y]]}
    if t == "bend":
        return {"feature": _pattern_ref_points(pattern, {"bend": target["index"]})}
    return {}


# --------------------------------------------------------------------------- #
# Converters
# --------------------------------------------------------------------------- #


def from_ground_truth(pattern) -> list[DimensionInput]:
    """Every annotation of a schema-0.2 pattern as a hard, ground-truth input (frame ``pattern_mm``)."""
    out = []
    for i, a in enumerate(pattern.annotations):
        count = a.extra.get("count") if isinstance(a.extra, dict) else None
        out.append(DimensionInput(
            id=f"gt{i}", kind=a.kind, value=float(a.value), target=a.target, reliability="hard",
            confidence=1.0, source="ground_truth", frame="pattern_mm", anchors=pattern_anchors(pattern, a.target),
            count=count, extra=dict(a.extra), text=a.text))
    return out


def _px_anchors(det, target: dict | None) -> dict:
    if not target or det is None:
        return {}

    def pts(ref: dict) -> list[list[float]]:
        if "boundary_segment" in ref:
            s = det.cut_lines[int(ref["boundary_segment"])]
            return [list(map(float, s.p0)), list(map(float, s.p1))]
        if "bend" in ref:
            s = det.bend_lines[int(ref["bend"])]
            return [list(map(float, s.p0)), list(map(float, s.p1))]
        if "hole" in ref:
            return [list(map(float, det.holes[int(ref["hole"])].center))]
        return []

    t = target.get("type")
    if t == "distance":
        return {"a": pts(target["a"]), "b": pts(target["b"])}
    if t == "hole":
        return {"feature": pts({"hole": target["index"]})}
    if t == "bend":
        return {"feature": pts({"bend": target["index"]})}
    if t == "boundary_arc":
        return {"feature": [list(map(float, det.arcs[int(target["index"])].center))]}
    return {}


def from_read_annotations(reads, det=None) -> tuple[list[DimensionInput], list]:
    """Convert WP10 ``ReadAnnotation`` results (frame ``page_px``; values in mm as written).

    Returns ``(inputs, rejected)``. ``usable`` readings become ``hard``; an ambiguous reading or an ambiguous
    association with a best guess becomes ``candidate``; unreadable or unassigned readings are rejected
    (returned untouched so they can be reported). ``det`` (the Detections the targets index) fills anchors.
    """
    inputs, rejected = [], []
    for i, r in enumerate(reads):
        if r.kind not in KINDS or r.parse_status == "unreadable" or r.status == "unassigned":
            rejected.append(r)
            continue
        if r.usable:
            value, target, rel = r.value, r.target, "hard"
        else:
            value = r.value
            if value is None and r.alternatives:
                value = r.alternatives[0].get("value")
            target = r.target if r.target is not None else (r.candidates[0]["target"] if r.candidates else None)
            rel = "candidate"
        if value is None or target is None:
            rejected.append(r)
            continue
        alts = [float(a["value"]) for a in r.alternatives
                if a.get("value") is not None and float(a["value"]) != float(value)]
        cands = [c["target"] for c in r.candidates if c.get("target") != target]
        inputs.append(DimensionInput(
            id=f"wp10_{i}", kind=r.kind, value=float(value), target=target, reliability=rel,
            confidence=float(min(max(r.confidence, 0.0), 1.0)), source="wp10", frame="page_px",
            anchors=_px_anchors(det, target), count=r.count, extra=dict(r.extra), alternatives=alts,
            target_candidates=cands, text=r.text))
    return inputs, rejected
