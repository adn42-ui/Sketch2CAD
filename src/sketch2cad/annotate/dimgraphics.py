"""Dimension graphics for association, found from the text outwards (WP10 round 2).

The separator (WP8) labels dimension lines, extension lines and leaders, but on synthetic drawings it
loses many of them: a dimension line is called part ink, an extension line that continues a part
edge is taken for the edge, a line is cut into pieces by its arrowheads, a leader is swallowed by the
text mask. Association (:mod:`sketch2cad.annotate.associate`) only needs plain segments, so this
module builds the list it is given:

1. :func:`repair_graphics` joins collinear fragments (a dimension line is broken by its arrowhead or
   its text, an extension line by an arrowhead crossing it) and extends a dimension line to the
   extension line it was meant to reach (the arrowhead hides the last few pixels).
2. :func:`recover_from_text` starts at each *length* text that has no dimension line beside it, looks
   in the ink the separator did not call dimension (all long straight strokes outside the text) for an
   axis-parallel stroke beside the text that spans it, and adds that stroke, and the strokes crossing it
   near its ends, as graphics. Only strokes at the text are added, never a part edge somewhere else.

Everything is in page pixels, y down. Nothing here reads the ground truth.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..ink.separate import find_segments
from ..primitives import Segment
from .associate import poly_seg_dist


def _a(p) -> np.ndarray:
    return np.asarray(p, float)


def _ang(d) -> float:
    return math.degrees(math.atan2(d[1], d[0])) % 180.0


def _adiff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _len(s) -> float:
    return float(np.linalg.norm(_a(s.p1) - _a(s.p0)))


def merge_collinear(segs: list[Segment], H: float, gap_h: float = 2.5, tol_px: float = 5.0) -> list[Segment]:
    """Join segments that lie on one line and are at most ``gap_h`` glyph heights apart."""
    segs = [Segment(tuple(map(float, s.p0)), tuple(map(float, s.p1))) for s in segs]
    changed = True
    while changed:
        changed = False
        for i in range(len(segs)):
            a0, a1 = _a(segs[i].p0), _a(segs[i].p1)
            La = np.linalg.norm(a1 - a0)
            if La < 1e-6:
                continue
            da = (a1 - a0) / La
            na = np.array([-da[1], da[0]])
            for j in range(i + 1, len(segs)):
                b0, b1 = _a(segs[j].p0), _a(segs[j].p1)
                Lb = np.linalg.norm(b1 - b0)
                if Lb < 1e-6 or _adiff(_ang(da), _ang(b1 - b0)) > 4.0:
                    continue
                if abs((b0 - a0) @ na) > tol_px or abs((b1 - a0) @ na) > tol_px:
                    continue
                ts = sorted([0.0, La, float((b0 - a0) @ da), float((b1 - a0) @ da)])
                lo_a, hi_a = 0.0, La
                lo_b, hi_b = sorted([float((b0 - a0) @ da), float((b1 - a0) @ da)])
                gap = max(lo_b - hi_a, lo_a - hi_b, 0.0)
                if gap > gap_h * H:
                    continue
                lo, hi = ts[0], ts[-1]
                segs[i] = Segment(tuple(a0 + da * lo), tuple(a0 + da * hi))
                del segs[j]
                changed = True
                break
            if changed:
                break
    return segs


def extend_to_crossings(segs: list[Segment], H: float, reach_h: float = 3.0) -> list[Segment]:
    """Extend each end of an axis-parallel segment to the perpendicular segment it was meant to reach
    (the crossing lies within ``reach_h`` glyph heights beyond the end, and inside the other segment)."""
    out = []
    for s in segs:
        p0, p1 = _a(s.p0), _a(s.p1)
        L = np.linalg.norm(p1 - p0)
        if L < 1.1 * H:
            out.append(s)
            continue
        d = (p1 - p0) / L
        ang = _ang(d)
        if min(_adiff(ang, 0.0), _adiff(ang, 90.0)) > 10.0:
            out.append(s)
            continue
        ends = [0.0, L]
        for k, sign in ((0, -1.0), (1, 1.0)):
            best = None
            for t in segs:
                if t is s:
                    continue
                q0, q1 = _a(t.p0), _a(t.p1)
                Lt = np.linalg.norm(q1 - q0)
                if Lt < 0.7 * H or _adiff(_ang(q1 - q0), ang + 90.0) > 12.0:
                    continue
                e = (q1 - q0) / Lt
                A = np.array([d, -e]).T
                try:
                    ta, tb = np.linalg.solve(A, q0 - p0)
                except np.linalg.LinAlgError:
                    continue
                beyond = (ta - L) if sign > 0 else (-ta)
                if -0.5 * H <= beyond <= reach_h * H and -0.5 * H <= tb <= Lt + 0.5 * H and beyond > 0.0:
                    if best is None or beyond < best[0]:
                        best = (beyond, ta)
            if best is not None:
                ends[k] = best[1]
        out.append(Segment(tuple(p0 + d * ends[0]), tuple(p0 + d * ends[1])))
    return out


def repair_graphics(segs: list[Segment], H: float) -> list[Segment]:
    return extend_to_crossings(merge_collinear(segs, H), H)


def page_strokes(binary: np.ndarray, text_px: np.ndarray, w: float, size: float, H: float) -> list[Segment]:
    """All long straight strokes of the page ink outside the text (part edges, dimension lines, extension
    lines alike), as segments."""
    m = (binary > 0).astype(np.uint8)
    if text_px is not None:
        m = m & (1 - cv2.dilate((text_px > 0).astype(np.uint8), np.ones((3, 3), np.uint8)))
    if not m.any():
        return []
    segs = find_segments(m, w, size, max(1.2 * H, 6.0))
    return [Segment((float(x.p0[0]), float(x.p0[1])), (float(x.p1[0]), float(x.p1[1]))) for x in segs]


def _beside(txt_poly, H: float, s) -> bool:
    """Is axis-parallel segment ``s`` a dimension-line candidate for the text (spans it, close to it)?"""
    p0, p1 = _a(s.p0), _a(s.p1)
    L = np.linalg.norm(p1 - p0)
    if L < 1.1 * H:
        return False
    ang = _ang(p1 - p0)
    if min(_adiff(ang, 0.0), _adiff(ang, 90.0)) > 10.0:
        return False
    c = np.mean(_a(txt_poly), axis=0)
    u = float((c - p0) @ (p1 - p0)) / L
    return -0.3 * H <= u <= L + 0.3 * H and poly_seg_dist(txt_poly, p0, p1) <= 0.9 * H


def recover_from_text(reads, strokes: list[Segment], gr: list[Segment]) -> list[Segment]:
    """Graphics for length texts that have no dimension line beside them: the nearest axis-parallel
    stroke beside the text and the strokes crossing it near its ends."""
    gr = list(gr)
    added: list[Segment] = []
    for r in reads:
        pt = r.parsed
        if pt.status == "unreadable" or pt.kind != "length":
            continue
        H = max(float(r.height), 1.0)
        if any(_beside(r.polygon, H, s) for s in gr + added):
            continue
        cands = [(poly_seg_dist(r.polygon, _a(s.p0), _a(s.p1)), s) for s in strokes if _beside(r.polygon, H, s)]
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        gap0, line = cands[0]
        if len(cands) > 1 and cands[1][0] < gap0 + 0.2 * H and _adiff(_ang(_a(cands[1][1].p1) - _a(cands[1][1].p0)),
                                                                      _ang(_a(line.p1) - _a(line.p0))) > 20:
            continue  # two lines of different direction equally near: no guess
        added.append(line)
        p0, p1 = _a(line.p0), _a(line.p1)
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        for t in strokes:
            q0, q1 = _a(t.p0), _a(t.p1)
            Lt = np.linalg.norm(q1 - q0)
            if t is line or Lt < 0.7 * H or _adiff(_ang(q1 - q0), _ang(d) + 90.0) > 12.0:
                continue
            e = (q1 - q0) / Lt
            try:
                ta, tb = np.linalg.solve(np.array([d, -e]).T, q0 - p0)
            except np.linalg.LinAlgError:
                continue
            L = np.linalg.norm(p1 - p0)
            near_end = min(abs(ta), abs(ta - L)) <= 1.3 * H
            if near_end and -0.4 * H <= tb <= Lt + 0.4 * H:
                added.append(t)
    return gr + [a for k, a in enumerate(added) if not any(a is b for b in added[:k])]


def build_graphics(binary: np.ndarray, det, reads, sep_graphics: list[Segment], H: float) -> list[Segment]:
    """The dimension graphics handed to association: separator output, repaired, plus what the text-outward
    search recovers."""
    cl = det.ink_classes
    text_px = (cl.labels == 4) if cl is not None else None
    strokes = page_strokes(binary, text_px, det.stroke_width, det.drawing_size, H)
    gr = repair_graphics(sep_graphics, H)
    gr = recover_from_text(reads, strokes, gr)
    return repair_graphics(gr, H)
