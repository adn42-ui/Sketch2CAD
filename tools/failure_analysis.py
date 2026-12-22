"""Failure analysis of end-to-end reconstruction on synthetic "varied" photos.

Analysis only: no pipeline code is changed. For every drawing that is not "fully correct"
(``bench_reconstruct`` definition) it finds the first stage that went wrong, by comparing the stage
output with ground truth and by *counterfactual repair*: a suspected error is fixed in the detections
(a missed edge is added, a spurious line removed, ...) and the unchanged ``reconstruct`` is rerun. An
error is a cause only if repairing it (alone, or with others) makes the drawing fully correct.

Method per drawing (see docs/failure_analysis_varied.md for the plain-language version):

1. **Preprocess** - paper not found, or the ground-truth outline mapped to the page does not lie on the ink.
2. **Detection diffs** - detections are compared with the ground truth drawn on the page (``PageFrame``):
   missed outline / cutout edges, chamfer<->arc confusion, spurious lines and arcs, dashed bend read as
   cut, missed / false holes, slots and bends, rectangular cutout read as slot, wrong hole size.
3. **Repair search** - each diff has a repair. Repairs are applied cumulatively in priority order until the
   drawing is fully correct, then pruned to a minimal set. One-element set = a *sole cause*; several = a
   *compound* failure (primary = highest-priority member of the minimal set).
4. If no repair set works but all-ground-truth detections do: *detection precision* (no categorical error,
   positions / sizes just too inexact). If even ground-truth detections fail: graph / reconstruct / metric.

Oracle ladder: the fully-correct rate when parts of the detections are replaced by ground truth, and when
all of them are, with endpoint noise of 0, 1, 2 and 3 px.

Usage (from the repository root, ``PYTHONPATH=src``)::

    python tools/failure_analysis.py run --seeds 8100 8200 --n 100 --cache outputs/fa_cache.pkl
    python tools/failure_analysis.py report --cache outputs/fa_cache.pkl --out docs/failure_analysis_varied.md
    python tools/failure_analysis.py examples --cache outputs/fa_cache.pkl --out-dir docs/examples/failures

``run`` is the slow step (about 10 s per drawing per core); ``report`` and ``examples`` read its cache.
"""

from __future__ import annotations

import argparse
import copy
import math
import pickle
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from sketch2cad.bench_detect import (PageFrame, _arc_match, _hole_match, _match, _segment_match, _slot_match,
                                     ground_truth_in_page)
from sketch2cad.bench_reconstruct import _extent, _is_slot, score_patterns
from sketch2cad.camera import photograph
from sketch2cad.detect import detect
from sketch2cad.geometry import Arc
from sketch2cad.preprocess import PaperNotFound, preprocess
from sketch2cad.primitives import ArcSegment, Circle, Segment, Slot
from sketch2cad.reconstruct import ReconstructOptions, reconstruct
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import sketchify
from sketch2cad.synthetic import GeneratorConfig, generate_pattern

PX_PER_MM_SKETCH = 4.0
TOL_MM = 1.5  # a ground-truth edge point counts as detected if a detected line is this close ...
TOL_DEG = 6.0  # ... and this parallel
FOUND_COVER = 0.9  # fraction of a ground-truth edge that must be covered to call it found
LEN_BINS = (5.0, 10.0, 20.0)  # missed-edge length bins in stroke widths

# Priority of detection categories when a drawing needs several repairs (first = most upstream/obvious).
PRIORITY = [
    "missed outline edge", "outline edge partly detected", "missed cutout edge", "chamfer reported as arc", "arc reported as chamfer",
    "arc found with wrong radius or sweep", "spurious line", "spurious arc", "dashed bend read as cut",
    "rectangular cutout read as slot", "rectangular cutout read as hole", "missed hole", "false hole", "hole size wrong", "missed slot",
    "false slot", "slot size or position wrong", "missed bend", "false bend", "bend truncated",
    "sub-drawable corner kept as chamfer",
]


# --------------------------------------------------------------------------- #
# Small geometry helpers (page px)
# --------------------------------------------------------------------------- #


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _pts_to_seg_dist(pts: np.ndarray, s: Segment) -> np.ndarray:
    a, b = np.array(s.p0), np.array(s.p1)
    ab = b - a
    t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
    return np.hypot(*(pts - (a + t[:, None] * ab)).T)


def _sample(s: Segment, step: float) -> np.ndarray:
    n = max(6, int(s.length / step))
    t = (np.arange(n) + 0.5) / n
    return np.array(s.p0) + t[:, None] * (np.array(s.p1) - np.array(s.p0))


def _cover(g: Segment, preds: list[Segment], ppm: float, skip: set[int] = frozenset()) -> float:
    """Fraction of ground-truth segment ``g`` lying within TOL_MM / TOL_DEG of some detected segment."""
    pts = _sample(g, 0.5 * ppm)
    ok = np.zeros(len(pts), bool)
    for k, p in enumerate(preds):
        if k in skip or p.length < 1e-6 or _angle_diff(p.angle_deg, g.angle_deg) > TOL_DEG:
            continue
        ok |= _pts_to_seg_dist(pts, p) <= TOL_MM * ppm
    return float(ok.mean())


def _arc_page(a: Arc, frame: PageFrame) -> ArcSegment:
    c = frame.px(a.center.x, a.center.y)
    return ArcSegment(c, a.radius * frame.px_per_mm, (-a.end_angle) % 360.0, (-a.start_angle) % 360.0)


def _line_page(s, frame: PageFrame) -> Segment:
    return Segment(frame.px(s.start.x, s.start.y), frame.px(s.end.x, s.end.y))


@dataclass
class GTLine:
    seg: Segment
    where: str  # "outline" or "cutout"
    cutout: int  # index into the rectangular cutouts (-1 for the outline)
    chamfer: bool
    size_px: float  # chamfer leg or the full length for an axis-aligned line


@dataclass
class GTArc:
    arc: ArcSegment
    where: str
    cutout: int


def _gt_items(gt, frame: PageFrame):
    lines: list[GTLine] = []
    arcs: list[GTArc] = []
    cutout_boxes: list[tuple[float, float, float, float]] = []
    for s in gt.boundary.segments:
        if isinstance(s, Arc):
            arcs.append(GTArc(_arc_page(s, frame), "outline", -1))
        else:
            seg = _line_page(s, frame)
            slanted = abs(s.end.x - s.start.x) > 1e-6 and abs(s.end.y - s.start.y) > 1e-6
            lines.append(GTLine(seg, "outline", -1, slanted, seg.length / math.sqrt(2) if slanted else seg.length))
    k = 0
    for loop in gt.cutouts:
        if _is_slot(loop):
            continue
        xs, ys = [], []
        for s in loop.segments:
            if isinstance(s, Arc):
                arcs.append(GTArc(_arc_page(s, frame), "cutout", k))
                xs += [s.center.x - s.radius, s.center.x + s.radius]
                ys += [s.center.y - s.radius, s.center.y + s.radius]
            else:
                seg = _line_page(s, frame)
                lines.append(GTLine(seg, "cutout", k, False, seg.length))
                xs += [s.start.x, s.end.x]
                ys += [s.start.y, s.end.y]
        p0, p1 = frame.px(min(xs), max(ys)), frame.px(max(xs), min(ys))
        cutout_boxes.append((p0[0], p0[1], p1[0], p1[1]))
        k += 1
    return lines, arcs, cutout_boxes


# --------------------------------------------------------------------------- #
# Detection diffs and their repairs
# --------------------------------------------------------------------------- #


@dataclass
class Diff:
    cat: str
    detail: str = ""
    size_strokes: float = 0.0  # length / size of the item in stroke widths (where meaningful)
    where: tuple[float, float] | None = None  # page px, for annotation
    rm: dict = field(default_factory=dict)  # kind -> set of detection indices to remove
    add: dict = field(default_factory=dict)  # kind -> list of items to add


def _len_bin(strokes: float) -> str:
    if strokes < LEN_BINS[0]:
        return f"< {LEN_BINS[0]:g} stroke widths"
    if strokes < LEN_BINS[1]:
        return f"{LEN_BINS[0]:g}-{LEN_BINS[1]:g}"
    if strokes < LEN_BINS[2]:
        return f"{LEN_BINS[1]:g}-{LEN_BINS[2]:g}"
    return f"> {LEN_BINS[2]:g}"


def find_diffs(gt, gtdet, det, frame: PageFrame) -> list[Diff]:
    """Categorical differences between the detections and the ground truth."""
    ppm = frame.px_per_mm
    w = det.stroke_width
    lines, arcs, boxes = _gt_items(gt, frame)
    diffs: list[Diff] = []
    used_cut: set[int] = set()  # detected lines explained by some diff already
    used_arc: set[int] = set()
    skip_cutouts: set[int] = set()

    # ---- slots, holes (first: a rectangular cutout read as a slot explains missing cutout edges) ----
    n_ok, _ = 0, None
    gt_slots, gt_holes = gtdet.slots, gtdet.holes
    sm = sorted((e, i, j) for i, p in enumerate(det.slots) for j, g in enumerate(gt_slots)
                if (e := _slot_match(p, g, ppm)) is not None)
    s_used_p, s_used_g = set(), set()
    for _, i, j in sm:
        if i not in s_used_p and j not in s_used_g:
            s_used_p.add(i)
            s_used_g.add(j)
    hm = sorted((e, i, j) for i, p in enumerate(det.holes) for j, g in enumerate(gt_holes)
                if (e := _hole_match(p, g, ppm)) is not None)
    h_used_p, h_used_g = set(), set()
    for _, i, j in hm:
        if i not in h_used_p and j not in h_used_g:
            h_used_p.add(i)
            h_used_g.add(j)
            # a matched hole must also round to the true diameter on the 0.5 mm grid
            d = 2 * det.holes[i].radius / ppm
            if abs(round(d / 0.5) * 0.5 - 2 * gt_holes[j].radius / ppm) > 1e-6:
                diffs.append(Diff("hole size wrong", f"measured {d:.2f} mm, true {2 * gt_holes[j].radius / ppm:.1f} mm",
                                  where=gt_holes[j].center, rm={"hole": {i}}, add={"hole": [gt_holes[j]]}))
    # pred slots on rectangular cutouts
    for i, p in enumerate(det.slots):
        if i in s_used_p:
            continue
        k = next((k for k, b in enumerate(boxes) if b[0] - 2 * ppm <= p.center[0] <= b[2] + 2 * ppm
                  and b[1] - 2 * ppm <= p.center[1] <= b[3] + 2 * ppm), None)
        if k is not None and k not in skip_cutouts:
            skip_cutouts.add(k)
            cl = [x.seg for x in lines if x.cutout == k]
            ca = [x.arc for x in arcs if x.cutout == k]
            diffs.append(Diff("rectangular cutout read as slot", where=p.center, rm={"slot": {i}},
                              add={"cut": cl, "arc": ca}))
            s_used_p.add(i)
    for j, g in enumerate(gt_slots):
        if j in s_used_g:
            continue
        near = [(math.dist(p.center, g.center), i) for i, p in enumerate(det.slots)
                if i not in s_used_p and math.dist(p.center, g.center) <= 4 * ppm]
        if near:
            i = min(near)[1]
            s_used_p.add(i)
            diffs.append(Diff("slot size or position wrong", where=g.center, rm={"slot": {i}}, add={"slot": [g]}))
            continue
        hole_near = [i for i, p in enumerate(det.holes) if i not in h_used_p and math.dist(p.center, g.center) <= 4 * ppm]
        diffs.append(Diff("missed slot", "read as a hole" if hole_near else "", where=g.center, add={"slot": [g]},
                          rm={"hole": set(hole_near[:1])} if hole_near else {}))
        if hole_near:
            h_used_p.add(hole_near[0])
    for i, p in enumerate(det.slots):
        if i not in s_used_p:
            diffs.append(Diff("false slot", where=p.center, rm={"slot": {i}}))
    for j, g in enumerate(gt_holes):
        if j in h_used_g:
            continue
        near = [(math.dist(p.center, g.center), i) for i, p in enumerate(det.holes)
                if i not in h_used_p and math.dist(p.center, g.center) <= max(1.5 * ppm, 0.6 * g.radius)]
        if near:  # found, but position or size beyond the benchmark tolerance
            i = min(near)[1]
            h_used_p.add(i)
            diffs.append(Diff("hole size wrong", "position/size beyond tolerance", where=g.center,
                              rm={"hole": {i}}, add={"hole": [g]}))
            continue
        diffs.append(Diff("missed hole", where=g.center, add={"hole": [g]}))
    for i, p in enumerate(det.holes):
        if i in h_used_p:
            continue
        k = next((k for k, b in enumerate(boxes) if b[0] - 2 * ppm <= p.center[0] <= b[2] + 2 * ppm
                  and b[1] - 2 * ppm <= p.center[1] <= b[3] + 2 * ppm and k not in skip_cutouts), None)
        if k is not None:
            skip_cutouts.add(k)
            diffs.append(Diff("rectangular cutout read as hole", where=p.center, rm={"hole": {i}},
                              add={"cut": [x.seg for x in lines if x.cutout == k], "arc": [x.arc for x in arcs if x.cutout == k]}))
        else:
            diffs.append(Diff("false hole", where=p.center, rm={"hole": {i}}))

    # ---- bends ----
    bm = sorted((e, i, j) for i, p in enumerate(det.bend_lines) for j, g in enumerate(gtdet.bend_lines)
                if (e := _segment_match(p, g, ppm)) is not None)
    b_used_p, b_used_g = set(), set()
    for _, i, j in bm:
        if i not in b_used_p and j not in b_used_g:
            b_used_p.add(i)
            b_used_g.add(j)
    for j, g in enumerate(gtdet.bend_lines):
        if j in b_used_g:
            continue
        mid = np.array(g.p0) / 2 + np.array(g.p1) / 2
        # a cut line along the bend: the dashed bend was read as a cut line
        cut_k = [k for k, c in enumerate(det.cut_lines) if k not in used_cut and _angle_diff(c.angle_deg, g.angle_deg) <= TOL_DEG
                 and _cover(g, [c], ppm) >= 0.4]
        part = [i for i, p in enumerate(det.bend_lines) if i not in b_used_p and _angle_diff(p.angle_deg, g.angle_deg) <= 3
                and float(_pts_to_seg_dist(mid[None], p)[0]) <= 2.0 * ppm]
        if cut_k:
            used_cut.update(cut_k)
            diffs.append(Diff("dashed bend read as cut", where=tuple(mid), rm={"cut": set(cut_k)}, add={"bend": [g]}))
        elif part:
            b_used_p.add(part[0])
            diffs.append(Diff("bend truncated", where=tuple(mid), rm={"bend": {part[0]}}, add={"bend": [g]}))
        else:
            diffs.append(Diff("missed bend", where=tuple(mid), add={"bend": [g]}))
    for i, p in enumerate(det.bend_lines):
        if i not in b_used_p:
            diffs.append(Diff("false bend", where=tuple((np.array(p.p0) + np.array(p.p1)) / 2), rm={"bend": {i}}))

    def on_line(c: Segment, g: Segment) -> bool:
        if _angle_diff(c.angle_deg, g.angle_deg) > TOL_DEG:
            return False
        return float((_pts_to_seg_dist(_sample(c, 0.5 * ppm), g) <= TOL_MM * ppm).mean()) >= 0.6

    def nbr_fix(points, where: str, cutout: int):
        """Detected lines running along the ground-truth lines that touch ``points`` (closure over collinear
        neighbours) and the ground-truth lines that replace them, so a repaired corner is self-consistent."""
        gset = {j for j, gl in enumerate(lines) if gl.where == where and gl.cutout == cutout
                and any(min(math.dist(pt, gl.seg.p0), math.dist(pt, gl.seg.p1)) <= 1.5 * ppm for pt in points)}
        rm: set[int] = set()
        changed = True
        while changed:
            changed = False
            for k, c in enumerate(det.cut_lines):
                if k not in rm and c.length > 1e-6 and any(on_line(c, lines[j].seg) for j in gset):
                    rm.add(k)
                    changed = True
                    gset |= {j2 for j2, gl2 in enumerate(lines) if j2 not in gset and on_line(c, gl2.seg)}
        return rm, [lines[j].seg for j in sorted(gset)]

    # ---- arcs ----
    drawable = lambda r: r >= 2 * w
    am = sorted((e, i, j) for i, p in enumerate(det.arcs) for j, g in enumerate(arcs)
                if drawable(g.arc.radius) and (e := _arc_match(p, g.arc, ppm)) is not None)
    a_used_p, a_used_g = set(), set()
    for _, i, j in am:
        if i not in a_used_p and j not in a_used_g:
            a_used_p.add(i)
            a_used_g.add(j)
    # ---- chamfers / lines ----
    line_cover = []
    for gl in lines:
        line_cover.append(_cover(gl.seg, det.cut_lines, ppm))

    def near_ends(c0, c1, p, q, tol):
        return ((math.dist(c0, p) <= tol and math.dist(c1, q) <= tol) or (math.dist(c0, q) <= tol and math.dist(c1, p) <= tol))

    for j, ga in enumerate(arcs):
        if j in a_used_g or not drawable(ga.arc.radius) or ga.cutout in skip_cutouts:
            continue
        # arc reported as a chamfer (or as a short straight line): detected line(s) lying along the arc
        apts = np.array([ga.arc.point_at((ga.arc.start_deg + t * ga.arc.sweep_deg)) for t in np.linspace(0, 1, 24)])
        band = 0.35 * ga.arc.radius + TOL_MM * ppm
        ch = []
        for k, c in enumerate(det.cut_lines):
            if k in used_cut or c.length < 2 * w:
                continue
            q = _sample(c, 0.5 * ppm)
            dmin = np.min(np.hypot(q[:, None, 0] - apts[None, :, 0], q[:, None, 1] - apts[None, :, 1]), axis=1)
            if np.all(dmin <= band) and c.length <= 1.3 * math.dist(ga.arc.p0, ga.arc.p1) + 2 * ppm:
                ch.append(k)
        if not ch:
            ch = [k for k, c in enumerate(det.cut_lines) if k not in used_cut
                  and near_ends(c.p0, c.p1, ga.arc.p0, ga.arc.p1, 2.5 * ppm)]
        same_centre = [i for i, p in enumerate(det.arcs) if i not in a_used_p
                       and math.dist(p.center, ga.arc.center) <= max(2.5 * ppm, 0.4 * ga.arc.radius)]
        if ch:
            used_cut.update(ch)
            nr, na = nbr_fix([ga.arc.p0, ga.arc.p1], ga.where, ga.cutout)
            diffs.append(Diff("arc reported as chamfer", f"radius {ga.arc.radius / ppm:.1f} mm", ga.arc.radius / w,
                              ga.arc.center, rm={"cut": set(ch) | nr}, add={"arc": [ga.arc], "cut": na}))
        elif same_centre:
            a_used_p.add(same_centre[0])
            nr, na = nbr_fix([ga.arc.p0, ga.arc.p1], ga.where, ga.cutout)
            diffs.append(Diff("arc found with wrong radius or sweep", f"radius {ga.arc.radius / ppm:.1f} mm", ga.arc.radius / w,
                              ga.arc.center, rm={"arc": {same_centre[0]}, "cut": nr}, add={"arc": [ga.arc], "cut": na}))
        else:
            nr, na = nbr_fix([ga.arc.p0, ga.arc.p1], ga.where, ga.cutout)
            diffs.append(Diff("missed arc", f"radius {ga.arc.radius / ppm:.1f} mm", ga.arc.radius / w, ga.arc.center,
                              rm={"cut": nr}, add={"arc": [ga.arc], "cut": na}))

    missed_cut: dict[int, list] = {}
    for gl, cov in zip(lines, line_cover):
        if cov >= FOUND_COVER or gl.cutout in skip_cutouts:
            continue
        if gl.chamfer and gl.size_px < 2 * w:
            continue  # below the drawable threshold: not required
        # chamfer reported as an arc: a detected arc with end points on the chamfer's ends
        ar = [i for i, p in enumerate(det.arcs) if i not in used_arc and (
            near_ends(p.p0, p.p1, gl.seg.p0, gl.seg.p1, 3 * ppm)
            or (max(_pts_to_seg_dist(np.array([p.p0, p.p1]), gl.seg)) <= 2.5 * ppm and math.dist(p.p0, p.p1) >= 0.4 * gl.seg.length))]
        if gl.chamfer and ar:
            used_arc.add(ar[0])
            a_used_p.add(ar[0])
            nr, na = nbr_fix([gl.seg.p0, gl.seg.p1], gl.where, gl.cutout)
            diffs.append(Diff("chamfer reported as arc", f"leg {gl.size_px / ppm:.1f} mm", gl.size_px / w,
                              tuple(np.array(gl.seg.p0) / 2 + np.array(gl.seg.p1) / 2), rm={"arc": {ar[0]}, "cut": nr},
                              add={"cut": [gl.seg] + na}))
            continue
        mid = tuple(np.array(gl.seg.p0) / 2 + np.array(gl.seg.p1) / 2)
        if gl.where == "cutout":
            missed_cut.setdefault(gl.cutout, []).append((gl, cov))
            continue
        diffs.append(Diff("missed outline edge" if cov < 0.2 else "outline edge partly detected",
                          f"{gl.seg.length / ppm:.1f} mm{' chamfer' if gl.chamfer else ''}, covered {cov:.0%}",
                          gl.seg.length / w, mid, add={"cut": [gl.seg]}))
    for k, items in missed_cut.items():
        total = sum(1 for x in lines if x.cutout == k)
        diffs.append(Diff("missed cutout edge", f"{len(items)} of {total} edges", float(np.mean([g.seg.length for g, _ in items])) / w,
                          items[0][0].seg.p0, add={"cut": [g.seg for g, _ in items]}))

    # ---- spurious lines ----
    all_gt_cut = [x.seg for x in lines]
    for k, c in enumerate(det.cut_lines):
        if k in used_cut or c.length < 1e-6:
            continue
        pts = _sample(c, 0.5 * ppm)
        on = np.zeros(len(pts), bool)
        for g in all_gt_cut:
            if _angle_diff(g.angle_deg, c.angle_deg) <= TOL_DEG:
                on |= _pts_to_seg_dist(pts, g) <= TOL_MM * ppm
        if on.mean() >= 0.6:
            continue
        onb = np.zeros(len(pts), bool)
        for g in gtdet.bend_lines:
            if _angle_diff(g.angle_deg, c.angle_deg) <= TOL_DEG:
                onb |= _pts_to_seg_dist(pts, g) <= TOL_MM * ppm
        if onb.mean() >= 0.6:
            continue  # reported through the bend diff above if the bend was missed; otherwise harmless duplicate
        # a tiny (sub-drawable) fillet or chamfer kept as a line
        tiny = any(near_ends(c.p0, c.p1, g.arc.p0, g.arc.p1, 2.5 * ppm) and not drawable(g.arc.radius) for g in arcs)
        tiny |= any(gl.chamfer and gl.size_px < 2 * w and near_ends(c.p0, c.p1, gl.seg.p0, gl.seg.p1, 2.5 * ppm) for gl in lines)
        mid = tuple(np.array(c.p0) / 2 + np.array(c.p1) / 2)
        near_circle = any(math.dist(mid, h.center) <= h.radius + 3 * w for h in gtdet.holes + [Circle(s.center, s.length / 2) for s in gtdet.slots])
        diffs.append(Diff("sub-drawable corner kept as chamfer" if tiny else "spurious line",
                          ("near a hole or slot; " if near_circle else "") + f"{c.length / ppm:.1f} mm, on-edge {on.mean():.0%}",
                          c.length / w, mid, rm={"cut": {k}}))
    # ---- spurious arcs ----
    for i, p in enumerate(det.arcs):
        if i in a_used_p or i in used_arc:
            continue
        if any(math.dist(p.center, g.arc.center) <= max(1.5 * ppm, 0.3 * g.arc.radius) for g in arcs):
            continue  # on a (don't-care or already handled) real arc
        diffs.append(Diff("spurious arc", f"radius {p.radius / ppm:.1f} mm", p.radius / w, p.center, rm={"arc": {i}}))
    return diffs


def apply_fixes(det, fixes: list[Diff]):
    d = copy.deepcopy(det)
    rm: dict[str, set] = defaultdict(set)
    add: dict[str, list] = defaultdict(list)
    for f in fixes:
        for k, v in f.rm.items():
            rm[k] |= v
        for k, v in f.add.items():
            add[k] += list(v)
    for kind, attr in (("cut", "cut_lines"), ("arc", "arcs"), ("bend", "bend_lines"), ("hole", "holes"), ("slot", "slots")):
        old = getattr(det, attr)
        seen, uniq = set(), []
        for x in add[kind]:
            if id(x) not in seen:
                seen.add(id(x))
                uniq.append(x)
        setattr(d, attr, [x for i, x in enumerate(old) if i not in rm[kind]] + [copy.deepcopy(x) for x in uniq])
    return d


GROUP_OF = {
    "missed outline edge": {"outline"}, "outline edge partly detected": {"outline"}, "missed cutout edge": {"outline"},
    "chamfer reported as arc": {"outline"}, "arc reported as chamfer": {"outline"}, "missed arc": {"outline"},
    "arc found with wrong radius or sweep": {"outline"}, "spurious line": {"outline"}, "spurious arc": {"outline"},
    "sub-drawable corner kept as chamfer": {"outline"}, "dashed bend read as cut": {"bends", "outline"},
    "rectangular cutout read as slot": {"outline", "slots"}, "rectangular cutout read as hole": {"outline", "holes"},
    "hole size wrong": {"holes"}, "missed hole": {"holes"}, "false hole": {"holes"}, "missed slot": {"slots", "holes"},
    "false slot": {"slots"}, "slot size or position wrong": {"slots"}, "missed bend": {"bends"}, "false bend": {"bends"},
    "bend truncated": {"bends"},
}


# --------------------------------------------------------------------------- #
# Evaluation of one detection set
# --------------------------------------------------------------------------- #


CONSISTENT = False  # --metric consistent: the 1 mm outline test is made against the sharpened ground truth


def evaluate(gt, det, page_shape, both=True) -> dict:
    width, height = _extent(gt)
    rec = reconstruct(det, page_shape, ReconstructOptions(width_mm=width, height_mm=height if both else None,
                                                          thickness=gt.thickness))
    if rec.pattern is None:
        return {"ok": False, "fc": False, "rec": rec}
    s = score_patterns(gt, rec.pattern, det.stroke_width, rec.px_per_mm, both)
    res = {"ok": True, "fc": bool(s["fully_correct"]), "rec": rec, "score": s}
    if CONSISTENT:
        res["fc"] = bool(consistent_fc(gt, res, 2 * det.stroke_width / rec.px_per_mm))
    return res


def _jitter(det, rng, noise_px: float):
    """Endpoint noise like bench_reconstruct.gt_detections: sigma = noise/3, clipped at noise."""
    def n(s):
        return float(np.clip(rng.normal(0.0, s / 3.0), -s, s)) if s > 0 else 0.0

    def jit(p, s=noise_px):
        return (p[0] + n(s), p[1] + n(s))

    d = copy.deepcopy(det)
    d.cut_lines = [Segment(jit(s.p0), jit(s.p1)) for s in det.cut_lines]
    d.bend_lines = [Segment(jit(s.p0), jit(s.p1)) for s in det.bend_lines]
    d.arcs = [ArcSegment(jit(a.center, noise_px / 2), a.radius + n(noise_px / 2), (a.start_deg + n(1.0)) % 360.0,
                         (a.end_deg + n(1.0)) % 360.0) for a in det.arcs]
    d.holes = [Circle(jit(c.center, noise_px / 2), c.radius) for c in det.holes]
    return d


def _minimal_groups(gt, det, gtdet, shape) -> list[str]:
    """Smallest set of detection groups that, replaced by ground truth, make the drawing fully correct."""
    import itertools
    names = ["outline", "bends", "holes", "slots"]
    for r in range(1, 5):
        for combo in itertools.combinations(names, r):
            d = copy.deepcopy(det)
            if "holes" in combo:
                d.holes = copy.deepcopy(gtdet.holes)
            if "slots" in combo:
                d.slots = copy.deepcopy(gtdet.slots)
            if "bends" in combo:
                d.bend_lines = copy.deepcopy(gtdet.bend_lines)
            if "outline" in combo:
                d.cut_lines, d.arcs = copy.deepcopy(gtdet.cut_lines), copy.deepcopy(gtdet.arcs)
            if evaluate(gt, d, shape)["fc"]:
                return list(combo)
    return []


def failed_clauses(s: dict | None) -> list[str]:
    """Which parts of the 'fully correct' definition fail."""
    if s is None:
        return ["no pattern"]
    out = []
    if not s["topology_ok"]:
        out.append("topology")
    if s["hausdorff"] > 1.0:
        out.append("outline > 1 mm")
    for k in ("holes", "slots", "bends"):
        if not (s[k][0] == s[k][1] == s[k][2]):
            out.append(f"{k} count")
    if not s["cutouts_ok"]:
        out.append("cutout count")
    if any(e > 1.0 for e in s["hole_center_err"] + s["slot_center_err"] + s["bend_err"] + s["cutout_center_err"]):
        out.append("position > 1 mm")
    if any(abs(e) > 1e-9 for e in s["hole_dia_err"]):
        out.append("hole diameter not exact")
    return out


def recon_cause(gt, res: dict, thr_mm: float) -> str:
    """Why a drawing fails even with ground-truth detections (graph / reconstruct / metric)."""
    rec = res["rec"]
    if not res["ok"]:
        return "reconstruct: no pattern returned"
    s = res["score"]
    if rec.used_fallback:
        return "graph: outer loop did not close, convex fallback used"
    sizes = [a.radius for loop in [gt.boundary] + gt.cutouts if loop is gt.boundary or not _is_slot(loop)
             for a in loop.segments if isinstance(a, Arc)]
    sizes += [seg.length / math.sqrt(2) for seg in gt.boundary.segments if not isinstance(seg, Arc)
              and abs(seg.end.x - seg.start.x) > 1e-6 and abs(seg.end.y - seg.start.y) > 1e-6]
    near = any(abs(z - thr_mm) <= 0.3 for z in sizes)
    if not s["topology_ok"]:
        return ("metric artefact: corner feature within 0.3 mm of the drawable threshold" if near
                else "reconstruct: corner feature dropped or kept against the threshold")
    cl = failed_clauses(s)
    if consistent_fc(gt, res, thr_mm):
        return "metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test"
    if "outline > 1 mm" in cl:
        return "reconstruct: outline moved more than 1 mm (snap/grid)"
    if any("count" in c for c in cl):
        return "reconstruct: feature dropped or added"
    if "position > 1 mm" in cl:
        return "reconstruct: feature position beyond 1 mm"
    if "hole diameter not exact" in cl:
        return "reconstruct: hole diameter rounding"
    return "undetermined"


# --------------------------------------------------------------------------- #
# One drawing
# --------------------------------------------------------------------------- #


def build_sample(seed: int, i: int):
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, GeneratorConfig.varied())
    info = make_render_info(gt, PX_PER_MM_SKETCH, margin_mm=float(rng.uniform(15, 40)))
    sketch, style = sketchify(gt, info, rng)
    photo, _, _ = photograph(sketch, rng)
    try:
        pre = preprocess(photo)
    except PaperNotFound:
        return gt, info, style, sketch, photo, None
    return gt, info, style, sketch, photo, pre


def outline_on_ink(gt, frame: PageFrame, mask: np.ndarray) -> float:
    """Fraction of ground-truth outline points (mapped to the page) with ink within 2.5 mm."""
    dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
    ok = n = 0
    for s in gt.boundary.segments:
        if isinstance(s, Arc):
            continue
        seg = _line_page(s, frame)
        for x, y in _sample(seg, 0.5 * frame.px_per_mm):
            xi, yi = int(round(x)), int(round(y))
            n += 1
            if 0 <= yi < dt.shape[0] and 0 <= xi < dt.shape[1] and dt[yi, xi] <= 2.5 * frame.px_per_mm:
                ok += 1
    return ok / max(n, 1)


def sharpened_polygon(gt, thr_mm: float):
    """Outline polygon of the ground truth with corner features below the drawable threshold made sharp."""
    from sketch2cad.bench_reconstruct import sharpened_segments
    from sketch2cad.geometry import Line, Loop, Point
    segs = []
    for it in sharpened_segments(gt.boundary, thr_mm):
        if it[0] == "line":
            segs.append(Line(Point(float(it[1][0]), float(it[1][1])), Point(float(it[2][0]), float(it[2][1]))))
        else:
            segs.append(it[1])
    try:
        pts = Loop(segs).ordered_points(arc_samples=64, tol=1e-2)
    except ValueError:
        return None
    return np.array([[q.x, q.y] for q in pts])


def consistent_fc(gt, res: dict, thr_mm: float) -> bool | None:
    """'Fully correct' with the outline test (1 mm Hausdorff) made against the *sharpened* ground truth, i.e. not
    penalising corner features the topology test already ignores. None if it cannot be computed."""
    from sketch2cad.bench_reconstruct import _loop_polygon, outline_hausdorff
    if not res["ok"]:
        return False
    s = res["score"]
    pos = (all(e <= 1.0 for e in s["hole_center_err"] + s["slot_center_err"] + s["bend_err"] + s["cutout_center_err"])
           and all(abs(e) < 1e-9 for e in s["hole_dia_err"]))
    poly = sharpened_polygon(gt, thr_mm)
    if poly is None:
        return None
    h = outline_hausdorff(poly, _loop_polygon(res["rec"].pattern.boundary))
    return bool(s["counts_ok"] and s["cutouts_ok"] and s["topology_ok"] and h <= 1.0 and pos)


def rebuild_gt(seed: int, i: int):
    """Ground truth and render info only (cheap; same random stream as ``build_sample``)."""
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, GeneratorConfig.varied())
    info = make_render_info(gt, PX_PER_MM_SKETCH, margin_mm=float(rng.uniform(15, 40)))
    return gt, info


def front_end(seed: int, i: int) -> dict:
    """Everything that needs the (slow) photo -> preprocess -> detect run; cached for reuse."""
    gt, info, style, sketch, photo, pre = build_sample(seed, i)
    out = {"seed": seed, "i": i, "family": gt.metadata.get("shape", "?"), "ink": style.ink,
           "stroke_px_sketch": style.stroke_px, "stroke_mm": style.stroke_px / PX_PER_MM_SKETCH,
           "paper_found": pre is not None}
    if pre is None:
        return out
    frame = PageFrame(info, pre.page.shape[1] / sketch.shape[1], pre.page.shape[0] / sketch.shape[0])
    out.update(det=detect(pre.mask), page_shape=pre.page.shape, sx=frame.sx, sy=frame.sy,
               on_ink=outline_on_ink(gt, frame, pre.mask))
    return out


def analyse_back(fe: dict) -> dict:
    """Stage-by-stage analysis of one drawing from its cached front-end result."""
    seed, i = fe["seed"], fe["i"]
    gt, info = rebuild_gt(seed, i)
    row: dict = {k: fe[k] for k in ("seed", "i", "family", "ink", "stroke_px_sketch", "stroke_mm", "paper_found")}
    row.update(n_holes=len(gt.holes), n_bends=len(gt.bends), n_slots=sum(_is_slot(c) for c in gt.cutouts),
               n_cutouts=sum(not _is_slot(c) for c in gt.cutouts),
               n_fillets=sum(isinstance(x, Arc) for x in gt.boundary.segments),
               n_chamfers=sum((not isinstance(x, Arc)) and abs(x.end.x - x.start.x) > 1e-6 and abs(x.end.y - x.start.y) > 1e-6
                              for x in gt.boundary.segments),
               gt_width=_extent(gt)[0], gt_height=_extent(gt)[1])
    if not fe["paper_found"]:
        row.update(ok=False, fc=False, primary="preprocess: paper not found", stage="preprocess", secondary=[],
                   diffs=[], ladder={})
        return row
    det, shape = fe["det"], fe["page_shape"]
    frame = PageFrame(info, fe["sx"], fe["sy"])
    row["px_per_mm"] = frame.px_per_mm
    row["stroke_px"] = det.stroke_width
    row["stroke_mm_det"] = det.stroke_width / frame.px_per_mm
    row["on_ink"] = fe["on_ink"]
    real = evaluate(gt, det, shape)
    row["ok"], row["fc"] = real["ok"], real["fc"]
    row["fallback"] = bool(real["ok"] and real["rec"].used_fallback)
    row["warnings"] = list(real["rec"].warnings)
    row["clauses"] = failed_clauses(real.get("score"))
    thr_mm = 2 * det.stroke_width / frame.px_per_mm
    row["thr_mm"] = thr_mm
    row["fc_consistent"] = consistent_fc(gt, real, thr_mm)
    gtdet = ground_truth_in_page(gt, frame)
    gtdet.stroke_width, gtdet.drawing_size = det.stroke_width, det.drawing_size

    def with_gt(*kinds):
        d = copy.deepcopy(det)
        if "holes" in kinds:
            d.holes = copy.deepcopy(gtdet.holes)
        if "slots" in kinds:
            d.slots = copy.deepcopy(gtdet.slots)
        if "bends" in kinds:
            d.bend_lines = copy.deepcopy(gtdet.bend_lines)
        if "outline" in kinds:
            d.cut_lines, d.arcs = copy.deepcopy(gtdet.cut_lines), copy.deepcopy(gtdet.arcs)
        return d

    ladder = {"real": real["fc"]}
    ladder_c = {"real": row["fc_consistent"]}
    for name, kinds in (("gt holes", ("holes",)), ("gt slots", ("slots",)), ("gt bends", ("bends",)),
                        ("gt outline", ("outline",)), ("gt holes+slots", ("holes", "slots")),
                        ("gt holes+slots+bends", ("holes", "slots", "bends")),
                        ("gt outline+bends", ("outline", "bends")),
                        ("gt outline+holes+slots", ("outline", "holes", "slots"))):
        r_ = evaluate(gt, with_gt(*kinds), shape)
        ladder[name] = r_["fc"]
        ladder_c[name] = consistent_fc(gt, r_, thr_mm)
    top = evaluate(gt, with_gt("holes", "slots", "bends", "outline"), shape)
    ladder["gt all (0 px)"] = top["fc"]
    ladder_c["gt all (0 px)"] = consistent_fc(gt, top, thr_mm)
    rng = np.random.default_rng([seed, i, 99])
    for npx in (1.0, 2.0, 3.0):
        r_ = evaluate(gt, _jitter(with_gt("holes", "slots", "bends", "outline"), rng, npx), shape)
        ladder[f"gt all + {npx:g} px noise"] = r_["fc"]
        ladder_c[f"gt all + {npx:g} px noise"] = consistent_fc(gt, r_, thr_mm)
    row["ladder"], row["ladder_consistent"] = ladder, ladder_c

    diffs = find_diffs(gt, gtdet, det, frame)
    row["diffs"] = [(d.cat, d.detail, d.size_strokes, d.where) for d in diffs]
    row["secondary"] = []
    row["repair"] = None
    if real["fc"]:
        row["stage"], row["primary"] = "none", "fully correct"
        return row
    if row["on_ink"] < 0.85:
        row["stage"], row["primary"] = "preprocess", "preprocess: true outline > 2.5 mm off the ink (rectification or extreme hand wobble; not separable)"
        row["secondary"] = sorted({d.cat for d in diffs})
        return row

    if top["fc"]:
        ordered = sorted(diffs, key=lambda d: (PRIORITY.index(d.cat) if d.cat in PRIORITY else 99))
        sole = [d for d in ordered if evaluate(gt, apply_fixes(det, [d]), shape)["fc"]]
        minimal = None
        if sole:
            minimal = [sole[0]]
        elif diffs:
            cum: list[Diff] = []
            for d in ordered:
                cum.append(d)
                if evaluate(gt, apply_fixes(det, cum), shape)["fc"]:
                    break
            else:
                cum = []
            if cum:
                keep = list(cum)
                for d in list(cum):
                    trial = [x for x in keep if x is not d]
                    if trial and evaluate(gt, apply_fixes(det, trial), shape)["fc"]:
                        keep = trial
                minimal = keep
        row["n_sole"] = len(sole)
        row["stage"] = "detection"
        if minimal:
            row["repair"] = [(d.cat, d.detail, d.size_strokes) for d in minimal]
            prim = sorted(minimal, key=lambda d: PRIORITY.index(d.cat) if d.cat in PRIORITY else 99)[0]
            row["primary"], row["primary_detail"], row["primary_size"] = prim.cat, prim.detail, prim.size_strokes
            row["primary_where"] = prim.where
            row["compound"] = len(minimal) > 1
            row["secondary"] = sorted({d.cat for d in diffs if d is not prim})
        else:
            # Piecewise repairs mix exact ground truth into a hand-wobbled drawing and may not fit together.
            # Fall back on whole groups replaced consistently, and attribute to the diffs inside the groups.
            groups = _minimal_groups(gt, det, gtdet, shape)
            row["groups"] = groups
            row["compound"] = len(groups) > 1
            inside = [d for d in diffs if GROUP_OF.get(d.cat, set()) & set(groups)]
            if inside:
                prim = sorted(inside, key=lambda d: PRIORITY.index(d.cat) if d.cat in PRIORITY else 99)[0]
                row["primary"], row["primary_detail"], row["primary_size"] = prim.cat, prim.detail, prim.size_strokes
                row["primary_where"] = prim.where
                row["attr"] = "group"
                row["repair"] = [(d.cat, d.detail, d.size_strokes) for d in inside]
                row["secondary"] = sorted({d.cat for d in diffs if d is not prim})
            else:
                row["primary"] = "line/arc/feature geometry too inexact (no categorical error): " + " + ".join(groups) \
                    if groups else "undetermined (no group repair works)"
                row["secondary"] = sorted({d.cat for d in diffs})
    else:
        row["stage"] = "recon"
        row["primary"] = recon_cause(gt, top, thr_mm)
        row["secondary"] = sorted({d.cat for d in diffs})
        row["recon_detail"] = {"clauses": failed_clauses(top.get("score")), "fc_consistent": consistent_fc(gt, top, thr_mm),
                               "warnings": list(top["rec"].warnings)}
    return row


def analyse(args) -> dict:
    global CONSISTENT
    seed, i = args[0], args[1]
    CONSISTENT = bool(args[3]) if len(args) > 3 else False
    fe = args[2] if len(args) > 2 and args[2] is not None else front_end(seed, i)
    return {"fe": fe, "row": analyse_back(fe)}


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_run(a):
    jobs = [(s, i) for s in a.seeds for i in range(a.n)]
    fe_path = Path(a.fe) if a.fe else Path(a.cache).with_suffix(".fe.pkl")
    cached = {}
    flag = a.metric == "consistent"
    if a.reuse and fe_path.exists():
        with open(fe_path, "rb") as f:
            cached = pickle.load(f)
        jobs = [(s, i, cached.get((s, i)), flag) for s, i in jobs]
    else:
        jobs = [(s, i, None, flag) for s, i in jobs]
    with Pool(a.procs) as pool:
        res = []
        for k, r in enumerate(pool.imap(analyse, jobs, chunksize=1)):
            res.append(r)
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{len(jobs)}", file=sys.stderr, flush=True)
    Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    with open(a.cache, "wb") as f:
        pickle.dump([r["row"] for r in res], f)
    if not a.reuse:
        with open(fe_path, "wb") as f:
            pickle.dump({(r["row"]["seed"], r["row"]["i"]): r["fe"] for r in res}, f)
    print(f"saved {len(res)} rows to {a.cache}")


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs="+", default=[8100, 8200])
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--procs", type=int, default=6)
    r.add_argument("--cache", default="outputs/fa_cache.pkl")
    r.add_argument("--metric", choices=("strict", "consistent"), default="strict",
                   help="strict: bench_reconstruct's fully correct; consistent: the 1 mm outline test against the sharpened truth")
    r.add_argument("--fe", default=None, help="path of the front-end cache (default <cache>.fe.pkl)")
    r.add_argument("--reuse", action="store_true", help="reuse the cached photo/detect results (<cache>.fe.pkl): fast re-analysis")
    r.set_defaults(fn=cmd_run)
    try:
        from failure_report import add_report_commands
    except ImportError:
        add_report_commands = lambda sub: None
    add_report_commands(sub)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
