"""Link each parsed annotation to the feature it dimensions (architecture section 4.4).

Inputs are in page pixels (y down): parsed texts with their boxes (:mod:`sketch2cad.annotate.textread`),
the detected features (a :class:`~sketch2cad.detect.Detections`), and the dimension *graphics*, a plain
list of line segments (dimension, extension and leader lines; arrowheads are not needed). All distances
are measured in glyph heights ``H`` of the text being associated, because the page scale in mm is not
known yet.

Per kind:

* **length** (a dimension line with extension lines). The dimension line is the axis-parallel segment
  beside the text that spans the text's position. At each of its two ends the feature is found like a
  draughtsman reads it: an *extension line* that touches the end starts a small gap from the feature
  and points at it, so the feature is the first thing hit when the extension line is continued (a hole
  whose centre lies on the line, an edge or bend line that continues it); with no extension line the
  end stops a short gap before an edge, so the nearest edge across the end is taken. The result is two
  refs and an axis (``x`` = measured across the page, ``y`` = down it).
* **diameter / radius**: the leader is the segment with an end at the text; its other end lies on the
  rim of the hole (or on the fillet arc). With no leader the callout is *unassigned* and the nearest
  holes are listed as candidates, never picked.
* **bend_note**: nearest bend line whose span the text sits beside (text running along the bend line).
* **thickness**: the whole part.

Doubt is explicit: association ``status`` is ``ok``, ``ambiguous`` (two candidates are about equally
good; they are listed in ``candidates``) or ``unassigned`` (nothing fits). ``target`` is only filled
for ``ok``, and ``value`` only when the *reading* is ``ok`` too, so a consumer cannot use a doubtful
value by accident. The best guesses stay available in ``candidates`` / ``alternatives``.

Targets use the ground-truth vocabulary (docs/ground_truth_format.md), with indices into the
*detected* lists: ``boundary_segment`` = ``Detections.cut_lines`` index, ``bend`` = ``bend_lines``,
``hole`` = ``holes``, ``boundary_arc`` = ``arcs``.

Conflicts: after association the scale (px per mm) is estimated from the other lengths and diameters
(median of measured / written, leaving the annotation itself out); a value that disagrees with its
own measured distance by more than 15 % gets ``conflict`` set. Nothing is corrected here (the solver,
WP11, decides).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .parse import ParsedText, Reading

CONFLICT_TOL = 0.15


# --------------------------------------------------------------------------- #
# Result type
# --------------------------------------------------------------------------- #


@dataclass
class ReadAnnotation:
    """The architecture section 3 ``annotate/Annotation``, named so it cannot be confused with the
    ground-truth ``sketch2cad.annotations.Annotation``."""

    text: str
    value: float | None  # None unless the reading is unambiguous
    kind: str
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 page px
    target: dict | None  # None unless the association is unambiguous
    confidence: float  # parse confidence x association confidence
    status: str  # association status: ok | ambiguous | unassigned
    parse_status: str = "ok"  # ok | ambiguous | unreadable
    parse_confidence: float = 0.0
    assoc_confidence: float = 0.0
    count: int | None = None
    extra: dict = field(default_factory=dict)
    candidates: list[dict] = field(default_factory=list)  # [{"target": {...}, "score": float}], best first
    alternatives: list[dict] = field(default_factory=list)  # other readings (ParsedText.alternatives)
    polygon: list[list[float]] = field(default_factory=list)
    conflict: dict | None = None
    measured_px: float | None = None  # length: distance between the two refs on the page

    @property
    def usable(self) -> bool:
        """Reading and association both unambiguous: safe to hand to the solver as a hard value."""
        return self.status == "ok" and self.parse_status == "ok" and self.value is not None

    def to_dict(self) -> dict:
        return {"text": self.text, "value": self.value, "kind": self.kind, "bbox": list(self.bbox),
                "target": self.target, "confidence": self.confidence, "status": self.status,
                "parse_status": self.parse_status, "parse_confidence": self.parse_confidence,
                "assoc_confidence": self.assoc_confidence, "count": self.count, "extra": self.extra,
                "candidates": self.candidates, "alternatives": self.alternatives, "polygon": self.polygon,
                "conflict": self.conflict, "measured_px": self.measured_px}

    @classmethod
    def from_dict(cls, d: dict) -> ReadAnnotation:
        return cls(d["text"], d.get("value"), d["kind"], tuple(d["bbox"]), d.get("target"), d["confidence"],
                   d["status"], d.get("parse_status", "ok"), d.get("parse_confidence", 0.0),
                   d.get("assoc_confidence", 0.0), d.get("count"), d.get("extra", {}), d.get("candidates", []),
                   d.get("alternatives", []), d.get("polygon", []), d.get("conflict"), d.get("measured_px"))


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def _arr(p) -> np.ndarray:
    return np.asarray(p, float)


def pt_seg_dist(p, a, b) -> float:
    p, a, b = _arr(p), _arr(a), _arr(b)
    d = b - a
    L = float(d @ d)
    t = 0.0 if L < 1e-12 else min(max(float((p - a) @ d) / L, 0.0), 1.0)
    return float(np.linalg.norm(p - (a + t * d)))


def _segs_cross(a0, a1, b0, b1) -> bool:
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return o(a0, a1, b0) * o(a0, a1, b1) < 0 and o(b0, b1, a0) * o(b0, b1, a1) < 0


def seg_seg_dist(a0, a1, b0, b1) -> float:
    if _segs_cross(a0, a1, b0, b1):
        return 0.0
    return min(pt_seg_dist(a0, b0, b1), pt_seg_dist(a1, b0, b1), pt_seg_dist(b0, a0, a1), pt_seg_dist(b1, a0, a1))


def poly_seg_dist(poly, a, b) -> float:
    poly = [_arr(p) for p in poly]
    return min(seg_seg_dist(poly[i], poly[(i + 1) % len(poly)], a, b) for i in range(len(poly)))


def pt_poly_dist(p, poly) -> float:
    poly = [_arr(q) for q in poly]
    x, y = float(p[0]), float(p[1])
    inside = False
    for i in range(len(poly)):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0:
            inside = not inside
    if inside:
        return 0.0
    return min(pt_seg_dist(p, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def _angle(v) -> float:
    return math.degrees(math.atan2(v[1], v[0])) % 180.0


def _adiff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _seg_pts(s) -> tuple[np.ndarray, np.ndarray]:
    return _arr(s.p0), _arr(s.p1)


# --------------------------------------------------------------------------- #
# Per-kind association
# --------------------------------------------------------------------------- #


@dataclass
class _Result:
    target: dict | None
    status: str
    conf: float
    candidates: list[dict]
    measured_px: float | None = None
    measured_value_px: float | None = None  # diameter / radius measured on the page, px
    via: str = ""  # "leader" | "rim" (nearest rim, weaker evidence) | ""


def _margin_conf(scores: list[float], tol: float, ambiguous_ratio: float = 1.6) -> tuple[float, bool]:
    """Confidence from the best score (smaller is better) and its runner-up; second flag = ambiguous."""
    base = float(np.exp(-0.5 * (scores[0] / tol) ** 2)) if tol > 0 else 1.0  # tol <= 0: distance is no quality measure
    if len(scores) == 1:
        return base, False
    eps = 0.15 * tol if tol > 0 else 0.05  # scores are in glyph heights
    ratio = (scores[1] + eps) / (scores[0] + eps)
    if ratio < ambiguous_ratio:
        return base * 0.5, True
    return base * (1.0 - 1.0 / (ratio * ratio + 1.0) * 0.5), False


def _associate_leader(txt: dict, det, graphics, circles: bool) -> _Result:
    """Ø (circles=True) or R (arcs) callout through its leader."""
    poly, H = txt["polygon"], txt["height"]
    tips = []
    for s in graphics:
        p0, p1 = _seg_pts(s)
        d0, d1 = pt_poly_dist(p0, poly), pt_poly_dist(p1, poly)
        near, far, dn = (p0, p1, d0) if d0 <= d1 else (p1, p0, d1)
        if dn <= 0.9 * H and np.linalg.norm(far - near) >= 0.8 * H:
            tips.append((dn, far, near))
    # follow a bent leader: a segment that starts where the previous one ends
    chained = []
    for dn, far, near in tips:
        cur = far
        for _ in range(2):
            nxt = None
            for s in graphics:
                p0, p1 = _seg_pts(s)
                for a, b in ((p0, p1), (p1, p0)):
                    if np.linalg.norm(a - cur) <= 0.25 * H and np.linalg.norm(b - near) > np.linalg.norm(cur - near) + 0.3 * H:
                        nxt = b
            if nxt is None:
                break
            cur = nxt
        chained.append((dn, cur))
    feats = det.holes if circles else det.arcs
    key = "hole" if circles else "boundary_arc"
    results = []
    for dn, tip in chained:
        for i, f in enumerate(feats):
            c = _arr(f.center)
            rim = abs(float(np.linalg.norm(_arr(tip) - c)) - f.radius)
            if not circles:  # the tip must also lie on the arc's sweep
                ang = math.degrees(math.atan2(tip[1] - c[1], tip[0] - c[0])) % 360.0
                off = (ang - f.start_deg) % 360.0
                if off > f.sweep_deg + 12.0:
                    continue
            results.append((rim + 0.35 * dn, i))
    if not results:
        near = _nearest(det, txt, feats, key)
        return _Result(None, "unassigned", 0.0, near)
    results.sort()
    best_per_feat: dict[int, float] = {}
    for sc, i in results:
        best_per_feat.setdefault(i, sc)
    ranked = sorted((sc, i) for i, sc in best_per_feat.items())
    cands = [{"target": ({"type": "hole", "index": i} if circles else {"type": "boundary_arc", "index": i}), "score": float(sc / H)}
             for sc, i in ranked[:3]]
    if ranked[0][0] > 0.8 * H:
        return _Result(None, "unassigned", 0.0, cands)
    conf, amb = _margin_conf([sc / H for sc, _ in ranked], 0.35)
    if amb:
        return _Result(None, "ambiguous", conf, cands)
    f = feats[ranked[0][1]]
    return _Result(cands[0]["target"], "ok", conf, cands, None, 2 * f.radius if circles else f.radius, via="leader")


def _corridor_evidence(ink, q: np.ndarray, c: np.ndarray, r: float) -> float | None:
    """Fraction of the straight way from text point ``q`` to the rim of circle (``c``, ``r``) that is ink."""
    if ink is None:
        return None
    v = q - c
    n = float(np.linalg.norm(v))
    if n < 1e-6 or n <= r:
        return 1.0
    rim = c + v / n * r
    steps = max(3, int(np.linalg.norm(q - rim) / 1.5))
    pts = rim[None] + np.linspace(0.0, 1.0, steps)[:, None] * (q - rim)[None]
    h, w = ink.shape[:2]
    hit = 0
    for x, y in pts:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h and ink[max(yi - 2, 0):yi + 3, max(xi - 2, 0):xi + 3].any():
            hit += 1
    return hit / len(pts)


def _nearest_poly_point(poly, c: np.ndarray) -> np.ndarray:
    poly = [_arr(p) for p in poly]
    best, bp = 1e18, poly[0]
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        d = b - a
        L = float(d @ d)
        t = 0.0 if L < 1e-12 else min(max(float((c - a) @ d) / L, 0.0), 1.0)
        q = a + t * d
        dd = float(np.linalg.norm(c - q))
        if dd < best:
            best, bp = dd, q
    return bp


def _associate_rim(txt: dict, det, circles: bool, ink) -> _Result:
    """Callout with no leader to follow: the feature whose rim is nearest to the text. ``ok`` only when
    that is unambiguous (the only feature in reach, or a clear margin to the next, or ink joins the text
    to it and to no other); otherwise ``ambiguous`` with the nearest features listed."""
    poly, H = txt["polygon"], txt["height"]
    feats = det.holes if circles else det.arcs
    ct = np.mean(_arr(poly), axis=0)
    cands = []
    for i, f in enumerate(feats):
        c = _arr(f.center)
        gap = pt_poly_dist(c, poly) - f.radius
        if gap < -0.5 * H or gap > 4.0 * H:
            continue
        if not circles:  # the text must lie on the side of the arc's sweep
            ang = math.degrees(math.atan2(ct[1] - c[1], ct[0] - c[0])) % 360.0
            if (ang - f.start_deg) % 360.0 > f.sweep_deg + 30.0:
                continue
        q = _nearest_poly_point(poly, c)
        cands.append((max(gap, 0.0), i, _corridor_evidence(ink, q, c, f.radius)))
    if not cands:
        return _Result(None, "unassigned", 0.0, _nearest(det, txt, feats, "hole" if circles else "arc"))
    cands.sort()
    t = "hole" if circles else "boundary_arc"
    lst = [{"target": {"type": t, "index": i}, "score": float(g / H), "evidence": ev} for g, i, ev in cands[:4]]
    best, rest = cands[0], cands[1:]
    if best[0] > 2.5 * H:  # too far to be the one the text is next to
        return _Result(None, "unassigned", 0.0, lst)
    ev_b = best[2]
    linked = best[0] <= 1.5 * H or ev_b is None or ev_b >= 0.5
    margin = (not rest) or rest[0][0] - best[0] >= 1.0 * H
    sole = ev_b is not None and ev_b >= 0.5 and all((x[2] is not None and x[2] < 0.35) for x in rest)
    if linked and (margin or sole):
        conf = 0.7 * float(np.exp(-0.5 * (best[0] / (2.0 * H)) ** 2))
        f = feats[best[1]]
        return _Result(lst[0]["target"], "ok", conf, lst, None, 2 * f.radius if circles else f.radius, via="rim")
    return _Result(None, "ambiguous", 0.3, lst, None, None, via="rim")


def _nearest(det, txt, feats, key) -> list[dict]:
    c = np.mean(_arr(txt["polygon"]), axis=0)
    H = txt["height"]
    order = sorted(range(len(feats)), key=lambda i: np.linalg.norm(_arr(feats[i].center) - c))
    t = "hole" if key == "hole" else "boundary_arc"
    return [{"target": {"type": t, "index": i}, "score": float(np.linalg.norm(_arr(feats[i].center) - c) / H)} for i in order[:3]]


def _associate_bend(txt: dict, det) -> _Result:
    poly, H = txt["polygon"], txt["height"]
    c = np.mean(_arr(poly), axis=0)
    tdir = _angle(txt["direction"])
    scored = []
    for i, b in enumerate(det.bend_lines):
        p0, p1 = _seg_pts(b)
        L = float(np.linalg.norm(p1 - p0))
        if L < 1e-6:
            continue
        u = (c - p0) @ (p1 - p0) / L
        if not (-0.2 * L <= u <= 1.2 * L):
            continue
        dist = pt_seg_dist(c, p0, p1)
        pen = 1.0 if _adiff(tdir, _angle(p1 - p0)) <= 25.0 else 2.5  # text runs along its bend line
        scored.append((dist * pen, i))
    if not scored:
        return _Result(None, "unassigned", 0.0, [])
    scored.sort()
    cands = [{"target": {"type": "bend", "index": i}, "score": float(sc / H)} for sc, i in scored[:3]]
    if scored[0][0] > 5.0 * H:
        return _Result(None, "unassigned", 0.0, cands)
    conf, amb = _margin_conf([sc / H for sc, _ in scored], 2.5, 1.5)
    if amb:
        return _Result(None, "ambiguous", conf, cands)
    return _Result(cands[0]["target"], "ok", conf, cands)


def _ref_of(kind: str, i: int) -> dict:
    return {"boundary_segment": i} if kind == "cut" else ({"bend": i} if kind == "bend" else {"hole": i})


def _pos(det, kind: str, i: int):
    return {"cut": lambda: det.cut_lines[i], "bend": lambda: det.bend_lines[i], "hole": lambda: det.holes[i]}[kind]()


def _find_dim_line(txt: dict, graphics) -> tuple[list[tuple[float, int]], float]:
    poly, H = txt["polygon"], txt["height"]
    c = np.mean(_arr(poly), axis=0)
    out = []
    for gi, s in enumerate(graphics):
        p0, p1 = _seg_pts(s)
        L = float(np.linalg.norm(p1 - p0))
        if L < 1.1 * H:
            continue
        ang = _angle(p1 - p0)
        if min(_adiff(ang, 0.0), _adiff(ang, 90.0)) > 10.0:
            continue
        u = float((c - p0) @ (p1 - p0)) / L
        if not (-0.3 * H <= u <= L + 0.3 * H):
            continue
        gap = poly_seg_dist(poly, p0, p1)
        if gap <= 0.9 * H:
            out.append((gap, gi))
    out.sort()
    return out, H


def _is_graphic(line, graphics, H: float) -> bool:
    """A detected line that lies (mostly) along a dimension-graphics segment is that graphic, not a feature:
    dashes of an extension line are routed as a bend line by the classical detector."""
    l0, l1 = _seg_pts(line)
    L = float(np.linalg.norm(l1 - l0))
    if L < 1e-6:
        return False
    d = (l1 - l0) / L
    n = np.array([-d[1], d[0]])
    tol = max(0.3 * H, 4.0)
    for g in graphics:
        g0, g1 = _seg_pts(g)
        if _adiff(_angle(g1 - g0), _angle(d)) > 6.0:
            continue
        if abs(float((g0 - l0) @ n)) > tol or abs(float((g1 - l0) @ n)) > tol:
            continue
        lo, hi = sorted([float((g0 - l0) @ d), float((g1 - l0) @ d)])
        if min(hi, L) - max(lo, 0.0) >= 0.6 * L:
            return True
    return False


def _continues_edge(line, cut_lines, H: float) -> bool:
    """A detected bend line that is the straight continuation of a part edge (it starts where an edge
    ends, on the same line) is the extension line of a dimension, not a bend: a real bend line meets the
    outline from the side."""
    l0, l1 = _seg_pts(line)
    L = float(np.linalg.norm(l1 - l0))
    if L < 1e-6:
        return False
    d = (l1 - l0) / L
    n = np.array([-d[1], d[0]])
    tol = max(0.3 * H, 4.0)
    for c in cut_lines:
        c0, c1 = _seg_pts(c)
        if np.linalg.norm(c1 - c0) < 1.0 * H or _adiff(_angle(c1 - c0), _angle(d)) > 6.0:
            continue
        if abs(float((c0 - l0) @ n)) > tol or abs(float((c1 - l0) @ n)) > tol:
            continue
        lo, hi = sorted([float((c0 - l0) @ d), float((c1 - l0) @ d)])
        if min(abs(hi - 0.0), abs(lo - L), abs(lo - 0.0), abs(hi - L)) <= 4.0 * H and min(hi, L) - max(lo, 0.0) <= 0.2 * L:
            return True
    return False


def _ray_hits(det, e: np.ndarray, t: np.ndarray, a: np.ndarray, tol_c: float, H: float, s_min: float, s_max: float, skip_bends=()):
    """Features met by the ray from ``e`` along ``t`` (``a`` is across it): holes whose centre lies on the
    ray, edges and bend lines that continue it. Returns ``[(distance along the ray, kind, index)]``."""
    out = []
    for i, h in enumerate(det.holes):
        c = _arr(h.center)
        if abs(float((c - e) @ a)) <= tol_c + 0.1 * h.radius:
            s_ = float((c - e) @ t) - h.radius
            if s_min <= s_ <= s_max:
                out.append((s_, "hole", i))
    for kind, lines in (("cut", det.cut_lines), ("bend", det.bend_lines)):
        for i, ln in enumerate(lines):
            l0, l1 = _seg_pts(ln)
            if np.linalg.norm(l1 - l0) < 1e-6 or _adiff(_angle(l1 - l0), _angle(t)) > 14.0:
                continue
            if kind == "bend" and i in skip_bends:
                continue
            if abs(float(((l0 + l1) / 2 - e) @ a)) > tol_c:
                continue
            lo, hi = sorted([float((l0 - e) @ t), float((l1 - e) @ t)])
            if hi < s_min:
                continue
            s_ = max(lo, s_min)
            if s_ <= s_max:
                out.append((s_, kind, i))
    return out


@dataclass
class _End:
    e: np.ndarray
    has_ext: bool
    tip: list  # candidates across the end of an inside dimension [(distance, kind, index)]
    hits: dict  # direction sign (+1 / -1 along the perpendicular) -> [(distance, kind, index)]


def _end_candidates(det, e: np.ndarray, a: np.ndarray, o: np.ndarray, graphics, skip: int, H: float, skip_bends=()) -> _End:
    """Everything that could be the feature at one end ``e`` of a dimension line with axis ``a`` (unit,
    along the line); ``o`` points away from the other end. Which side of the line the part is on is
    decided for the whole dimension (``_associate_length``): a short extension line overshoots the
    dimension line, so its own direction is not a reliable pointer."""
    n = np.array([-a[1], a[0]])
    tol_c = max(0.45 * H, 2.0)
    has_ext = False
    for gi, s in enumerate(graphics):
        if gi == skip:
            continue
        p0, p1 = _seg_pts(s)
        if np.linalg.norm(p1 - p0) >= 0.7 * H and _adiff(_angle(p1 - p0), _angle(n)) <= 14.0 and pt_seg_dist(e, p0, p1) <= 0.9 * H:
            has_ext = True
            break
    tip: list = []
    if not has_ext:
        for kind, lines in (("cut", det.cut_lines), ("bend", det.bend_lines)):  # an inside dimension stops short of its edge
            for i, ln in enumerate(lines):
                l0, l1 = _seg_pts(ln)
                if np.linalg.norm(l1 - l0) < 1e-6 or _adiff(_angle(l1 - l0), _angle(n)) > 14.0:
                    continue
                s_ = float(((l0 + l1) / 2 - e) @ o)
                lat0, lat1 = sorted([float((l0 - e) @ n), float((l1 - e) @ n)])
                if -0.4 * H <= s_ <= 2.4 * H and lat0 - 0.5 * H <= 0.0 <= lat1 + 0.5 * H:
                    tip.append((max(s_, 0.0), kind, i))
    hits = {sg: sorted(_ray_hits(det, e, sg * n, a, tol_c, H, 0.3 * H, 25.0 * H, skip_bends)) for sg in (1, -1)}
    return _End(e, has_ext, sorted(tip), hits)


def _resolve_end(det, end: _End, sign: int, a: np.ndarray, H: float):
    """(feature, coordinate along a, confidence, candidates) of one end for the chosen side."""
    how = "ext" if end.has_ext else ("tip" if end.tip else "blind")
    cands = end.hits[sign] if how != "tip" else end.tip
    coord = float(end.e @ a)
    if not cands:
        return None, coord, 0.0, []
    best = cands[0]
    tol_c = max(0.45 * H, 2.0)
    rest = [c for c in cands[1:] if not (c[1] == best[1] and c[1] != "hole" and _same_line(det, best, c, a, tol_c))]
    scores = [best[0] / H] + [c[0] / H for c in rest]
    conf, amb = _margin_conf(scores, 0.0, 1.25)
    conf *= {"ext": 1.0, "tip": 0.85, "blind": 0.6}[how]
    f = _pos(det, best[1], best[2])
    coord = float(_arr(f.center) @ a) if best[1] == "hole" else float(((_arr(f.p0) + _arr(f.p1)) / 2) @ a)
    return ((best[1], best[2]) if not amb else ("amb", -1)), coord, conf, [(c[1], c[2], c[0] / H) for c in cands[:3]]


def _same_line(det, c1, c2, a, tol) -> bool:
    l1 = _pos(det, c1[1], c1[2])
    l2 = _pos(det, c2[1], c2[2])
    m1 = (_arr(l1.p0) + _arr(l1.p1)) / 2
    m2 = (_arr(l2.p0) + _arr(l2.p1)) / 2
    return abs(float((m1 - m2) @ a)) <= 0.5 * tol


def _associate_length(txt: dict, det, graphics, round2: bool = False) -> _Result:
    dims, H = _find_dim_line(txt, graphics)
    if not dims:
        return _Result(None, "unassigned", 0.0, [])
    gap, gi = dims[0]
    p0, p1 = _seg_pts(graphics[gi])
    a = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    axis = "x" if abs(a[0]) >= abs(a[1]) else "y"
    amb_dim = len(dims) > 1 and dims[1][0] < gap + 0.25 * H and _adiff(_angle(_arr(graphics[dims[1][1]].p1) - _arr(graphics[dims[1][1]].p0)), _angle(a)) > 20
    n = np.array([-a[1], a[0]])
    skip_bends = {i for i, b in enumerate(det.bend_lines) if _is_graphic(b, graphics, H) or _continues_edge(b, det.cut_lines, H)} if round2 else ()
    ends = [_end_candidates(det, p0, a, -a, graphics, gi, H, skip_bends), _end_candidates(det, p1, a, a, graphics, gi, H, skip_bends)]

    def cost(sg: int) -> float:  # how far the nearest hits are on this side of the dimension line
        c = 0.0
        for en in ends:
            if en.has_ext or not en.tip:
                c += en.hits[sg][0][0] / H if en.hits[sg] else 40.0
        return c

    c_pos, c_neg = cost(1), cost(-1)
    sign = 1 if c_pos <= c_neg else -1
    side_amb = abs(c_pos - c_neg) < 1.5 and min(c_pos, c_neg) < 40.0 and any(en.has_ext or not en.tip for en in ends)
    f0, c0, k0, cand0 = _resolve_end(det, ends[0], sign, a, H)
    f1, c1, k1, cand1 = _resolve_end(det, ends[1], sign, a, H)
    if side_amb:
        amb_dim = True
    cands = []
    for f, c in ((f0, cand0), (f1, cand1)):
        cands.append(c)
    if f0 is None or f1 is None:
        return _Result(None, "unassigned", 0.0, _flat_cands(cands, axis))
    if f0[0] == "amb" or f1[0] == "amb" or amb_dim:
        return _Result(None, "ambiguous", 0.5 * min(k0, k1), _flat_cands(cands, axis))
    if f0 == f1:
        return _Result(None, "unassigned", 0.0, _flat_cands(cands, axis))
    target = {"type": "distance", "a": _ref_of(*f0), "b": _ref_of(*f1), "axis": axis}
    conf = min(k0, k1) * float(np.exp(-0.5 * (gap / (0.6 * H)) ** 2) * 0.5 + 0.5)
    return _Result(target, "ok", conf, [{"target": target, "score": 1.0 - conf}], abs(c1 - c0))


def _flat_cands(cands, axis) -> list[dict]:
    out = []
    for c in cands:
        for kind, i, s in c[:2]:
            out.append({"target": {"type": "distance_end", "ref": _ref_of(kind, i), "axis": axis}, "score": float(s)})
    return out


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def _bbox(poly) -> tuple[float, float, float, float]:
    p = _arr(poly)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def associate(texts, det, graphics, ink=None, round2: bool = True) -> list[ReadAnnotation]:
    """Associate parsed texts with detected features.

    ``texts``: iterable of objects with ``parsed`` (:class:`ParsedText`), ``polygon`` (4 corners, page
    px), ``height`` (glyph height px) and ``direction`` (reading direction), e.g.
    :class:`sketch2cad.annotate.textread.TextRead`. ``det``: a ``Detections``. ``graphics``: line
    segments (objects with ``p0``, ``p1``) of the dimension graphics.

    ``ink`` (optional, binary page image) and ``round2`` switch on the round-2 additions: a diameter or
    radius without a leader is linked to the nearest rim when that is unambiguous (``ink`` gives the
    leader evidence), the written size is checked against the scale of the other dimensions, and a
    length whose digits disagree with the scale but fit with a decimal point moved is made ambiguous.
    ``round2=False`` reproduces the round-1 behaviour exactly.
    """
    out: list[ReadAnnotation] = []
    ratios: list[tuple[int, float, bool]] = []  # (annotation index, measured px per written unit, strong evidence)
    vias: dict[int, str] = {}
    for t in texts:
        pt: ParsedText = t.parsed
        txt = {"polygon": t.polygon, "height": max(float(t.height), 1.0), "direction": t.direction}
        if pt.status == "unreadable" or pt.kind == "unknown":
            res = _Result(None, "unassigned", 0.0, [])
        elif pt.kind == "length":
            res = _associate_length(txt, det, graphics, round2)
        elif pt.kind in ("diameter", "radius"):
            circles = pt.kind == "diameter"
            res = _associate_leader(txt, det, graphics, circles)
            if round2 and res.status == "unassigned":
                rim = _associate_rim(txt, det, circles, ink)
                if rim.status != "unassigned" or not res.candidates:
                    res = rim
        elif pt.kind == "bend_note":
            res = _associate_bend(txt, det)
        elif pt.kind == "thickness":
            res = _Result({"type": "part"}, "ok", 1.0, [{"target": {"type": "part"}, "score": 0.0}])
        else:  # angle: nothing in the generator refers an angle to a feature
            res = _Result(None, "unassigned", 0.0, [])
        alts = [a.to_dict() for a in pt.alternatives]
        if pt.status != "ok":
            alts = [Reading(pt.text, pt.kind, pt.value, pt.count, pt.extra, pt.best_prob).to_dict()] + alts if pt.value is not None else alts
        ra = ReadAnnotation(
            text=pt.text, value=pt.value if pt.status == "ok" else None, kind=pt.kind, bbox=_bbox(t.polygon),
            target=res.target if res.status == "ok" else None,
            confidence=float(pt.confidence * res.conf) if pt.status != "unreadable" else 0.0, status=res.status,
            parse_status=pt.status, parse_confidence=pt.confidence, assoc_confidence=res.conf, count=pt.count,
            extra=pt.extra, candidates=res.candidates, alternatives=alts,
            polygon=[list(map(float, p)) for p in t.polygon], measured_px=res.measured_px)
        if res.via:
            vias[len(out)] = res.via
            ra.extra = {**ra.extra, "via": res.via}
        if ra.usable and pt.value and pt.value > 0:
            if pt.kind == "length" and res.measured_px:
                ratios.append((len(out), res.measured_px / pt.value, True))
            elif pt.kind in ("diameter", "radius") and res.measured_value_px:
                ratios.append((len(out), res.measured_value_px / pt.value, res.via != "rim"))
        out.append(ra)
    for k, r, _ in ratios:  # conflicts, with the scale from the *other* dimensions
        others = [x for j, x, strong in ratios if j != k and strong]
        if len(others) < 2:
            continue
        s = float(np.median(others))
        ra = out[k]
        expected_px = ra.value * s
        measured = ra.measured_px if ra.kind == "length" else r * ra.value
        if s > 0 and abs(measured - expected_px) > CONFLICT_TOL * expected_px:
            ra.conflict = {"measured_px": float(measured), "expected_px": float(expected_px), "px_per_unit": s,
                           "deviation": float(abs(measured - expected_px) / expected_px)}
    if round2:
        _scale_checks(out, det, ratios, texts)
        from . import calibrate

        for ra in out:  # the raw product is kept; ``confidence`` becomes a calibrated probability of being fully right
            if ra.parse_status != "unreadable":
                ra.extra = {**ra.extra, "raw_confidence": float(ra.confidence)}
                ra.confidence = calibrate.apply(ra.confidence)
    return out


# --------------------------------------------------------------------------- #
# Checks against the scale of the other dimensions (round 2)
# --------------------------------------------------------------------------- #

SIZE_TOL = 0.15  # a hole or arc matches a written size when its measured size is within this of the scale prediction
DECIMAL_TOL = 0.10  # a decimal variant of a length fits the scale when within this


def _scale_from(ratios, skip: int | None) -> float | None:
    vals = [x for j, x, strong in ratios if j != skip and strong]
    return float(np.median(vals)) if len(vals) >= 2 else None


def _decimal_variants(text: str) -> list[str]:
    """The number with its decimal point removed, or put in at each position (only grammar-valid numbers)."""
    from .parse import classify

    base = text.replace(" ", "")
    if not re.fullmatch(r"[0-9.]+", base):
        return []
    digits = base.replace(".", "")
    out = []
    for k in range(1, len(digits) + 1):
        cand = digits[:k] + ("." + digits[k:] if k < len(digits) else "")
        if cand != base and classify(cand) == "length":
            out.append(cand)
    return out


def _scale_checks(out: list[ReadAnnotation], det, ratios, texts) -> None:
    for k, ra in enumerate(out):
        s = _scale_from(ratios, k)
        if s is None or s <= 0:
            continue
        if ra.kind == "length" and ra.parse_status == "ok" and ra.status == "ok" and ra.measured_px and ra.value:
            if abs(ra.measured_px - ra.value * s) <= CONFLICT_TOL * ra.value * s:
                continue
            fits = []
            for v in _decimal_variants(ra.text):
                val = float(v)
                if abs(ra.measured_px - val * s) <= DECIMAL_TOL * val * s:
                    fits.append((abs(ra.measured_px - val * s) / (val * s), v))
            if len(fits) >= 1:
                fits.sort()
                if len(fits) > 1 and fits[1][0] < 2.0 * fits[0][0] + 0.02:
                    continue  # two variants fit about equally: nothing to offer
                _demote_decimal(ra, fits[0][1])
        elif ra.kind in ("diameter", "radius") and ra.parse_status == "ok" and ra.value and ra.candidates:
            via = ra.extra.get("via")
            if via == "leader":
                continue
            feats = det.holes if ra.kind == "diameter" else det.arcs
            fits = []
            for c in ra.candidates:
                t = c["target"]
                if t.get("type") not in ("hole", "boundary_arc"):
                    continue
                f = feats[t["index"]]
                size = 2 * f.radius if ra.kind == "diameter" else f.radius
                if abs(size - ra.value * s) <= SIZE_TOL * ra.value * s:
                    fits.append(c)
            if ra.status == "ok":
                chosen = ra.target
                if chosen is not None and not any(c["target"] == chosen for c in fits) and fits:
                    ra.status, ra.target = "ambiguous", None  # the written size fits another feature, not this one
                    ra.assoc_confidence = min(ra.assoc_confidence, 0.3)
                    ra.confidence = ra.parse_confidence * ra.assoc_confidence
                    ra.extra = {**ra.extra, "size_disagrees": True}
            elif ra.status == "ambiguous" and len(fits) == 1 and fits[0].get("score", 9.9) <= 3.0:
                ra.status, ra.target = "ok", fits[0]["target"]
                ra.assoc_confidence = 0.55
                ra.confidence = ra.parse_confidence * ra.assoc_confidence
                ra.extra = {**ra.extra, "via": "rim+size"}


def _demote_decimal(ra: ReadAnnotation, variant: str) -> None:
    """The written digits disagree with the scale and one decimal-point placement agrees: the reading
    becomes ambiguous (never silently corrected), the variant is listed."""
    from .parse import canonical_text, classify, interpret

    orig = ra.text.replace(" ", "")
    first = Reading(ra.text, ra.kind, float(orig), None, {}, ra.parse_confidence * 0.5, orig).to_dict()
    kind = classify(variant)
    value, count, extra = interpret(variant, kind)
    alt = Reading(canonical_text(variant, kind), kind, value, count, extra, ra.parse_confidence * 0.5, variant).to_dict()
    ra.alternatives = [first, alt] + [a for a in ra.alternatives if a.get("value") not in (first["value"], value)]
    ra.value = None
    ra.parse_status = "ambiguous"
    ra.parse_confidence = min(ra.parse_confidence, 0.35)
    ra.confidence = ra.parse_confidence * ra.assoc_confidence
    ra.extra = {**ra.extra, "decimal_suspect": variant}
