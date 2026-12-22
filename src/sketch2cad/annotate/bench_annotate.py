"""Benchmark for annotation parsing and association (WP10) on SYNTHETIC annotated drawings.

Every number this module prints is synthetic (our own generator and hand-writing simulation); there
are no real-sketch results yet. Drawings are generated exactly as ``bench_ink`` does
(``GeneratorConfig.annotated()`` -> ``augment_pattern`` -> ``preprocess``).

Three levels, so a failure can be located:

1. **Oracle text, oracle geometry.** The ground-truth character boxes are cropped from the rendered,
   rectified page and read by the real recogniser; association uses the ground-truth geometry (part
   features and dimension graphics, mapped to page pixels). Measures parsing and association alone.
2. **Oracle geometry, real text pipeline.** Word boxes from the WP8 separator are grouped into lines,
   cut into characters (``textread``), recognised and parsed; association still uses the ground truth.
3. **End to end.** As 2, but association uses the real detection (``detect(separate=True)``) and the
   dimension segments the separator labelled. Detected features are compared with the ground truth
   by geometry when a target is scored.

Scoring (per ground-truth annotation; a predicted line is matched to the annotation whose character
boxes it covers):

* *correct* = matched, reading ``ok``, association ``ok``, kind equal, value equal (1e-6) and target
  equal. This is the WP10 done-when metric ("correctly valued and targeted", target 85 % at level 3).
* *target equal*: length refs are compared by their coordinate along the dimension axis (within
  1.5 mm on the page) and by what they are (edge / hole / bend); a boundary vertex counts as an edge
  because a drawing cannot tell them apart. Holes, arcs and bend lines are matched by geometry (1.5 mm
  centre, 2 mm line offset). A ``2x Ø6`` callout is correct for any hole of the group.
* abstentions (ambiguous / unreadable / unassigned) are not correct; ``recoverable`` counts those whose
  best guess was right.

Also reported: string accuracy before and after context, status counts, accuracy of the ``ok``
annotations (wrong-but-confident is the worst failure), a calibration table, and, string-level only
(character-aligned inside strings whose slot count equals the text length; this is NOT WP9's
per-character metric), the 0 and x results after context.

Command line (development seeds only; reserved seeds are refused)::

    python -m sketch2cad.annotate.bench_annotate --n 100 --seed 7400
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..annotations import boundary_vertices
from ..augment import augment_pattern
from ..detect import Detections, detect
from ..evalset import check_seed
from ..geometry import Arc, FlatPattern, Line
from ..ink.separate import find_segments
from ..preprocess import PaperNotFound, preprocess
from ..primitives import ArcSegment, Circle, Segment
from ..synthetic import GeneratorConfig, generate_pattern
from .associate import ReadAnnotation, associate
from .parse import ParseParams, ParsedText, DEFAULT, normalise_text, parse_probs
from .recognise import CharRecogniser, box_frame, to_gray
from .textread import TextRead, read_slots, read_text

TARGET = 0.85  # WP10 done-when, end to end
POS_TOL_MM = 1.5
ROUND2 = True  # WP10 round 2 additions (graphics repair and recovery); --round1 switches them off for a before/after run
LEVELS = ("oracle text + oracle geometry", "oracle geometry, real text pipeline", "end to end (real detection)")


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #


@dataclass
class Sample:
    pattern: FlatPattern
    page: np.ndarray
    gray: np.ndarray
    mask: np.ndarray
    to_page: object
    ppm: float
    char_polys: list[list[np.ndarray]]  # per annotation, per character: (4, 2) px, BL BR TR TL
    gt_det: Detections
    gt_graphics: list[Segment]


def make_sample(seed: int, i: int) -> Sample | None:
    rng = np.random.default_rng([seed, i])
    pattern = generate_pattern(rng, GeneratorConfig.annotated())
    ppm = float(rng.uniform(4.0, 10.0))
    sketch, photo, info, H, style, cam, labels, _ = augment_pattern(pattern, rng, ppm, return_labels=True)
    try:
        pre = preprocess(photo)
    except PaperNotFound:
        return None
    Mt = pre.M @ H

    def to_page(pts_mm):
        pts = np.asarray(pts_mm, float).reshape(-1, 2)
        u = (pts[:, 0] - info.pattern_min_x + info.margin_mm) * info.px_per_mm
        v = (info.pattern_max_y - pts[:, 1] + info.margin_mm) * info.px_per_mm
        return cv2.perspectiveTransform(np.column_stack([u, v]).reshape(-1, 1, 2).astype(np.float32), Mt).reshape(-1, 2)

    p = to_page([[0, 0], [100, 0]])
    page_ppm = float(np.hypot(*(p[1] - p[0]))) / 100
    char_polys = [[to_page(c.polygon) for c in a.char_boxes] for a in pattern.annotations]
    det, graphics = ground_truth_scene(pattern, to_page, page_ppm)
    return Sample(pattern, pre.page, to_gray(pre.page), pre.mask, to_page, page_ppm, char_polys, det, graphics)


def ground_truth_scene(pattern: FlatPattern, to_page, ppm: float) -> tuple[Detections, list[Segment]]:
    """The part as ``Detections`` and every annotation line as a ``Segment``, in page px. Index order:
    ``cut_lines`` = boundary lines then cutout lines; ``arcs`` = boundary arcs then cutout arcs;
    ``holes`` and ``bend_lines`` in pattern order."""
    det = Detections()

    def pt(p):
        q = to_page([[p.x, p.y]])[0]
        return (float(q[0]), float(q[1]))

    for loop in [pattern.boundary, *pattern.cutouts]:
        for seg in loop.segments:
            if isinstance(seg, Arc):
                c = pt(seg.center)
                det.arcs.append(ArcSegment(c, seg.radius * ppm, (-seg.end_angle) % 360.0, (-seg.start_angle) % 360.0))
            else:
                det.cut_lines.append(Segment(pt(seg.start), pt(seg.end)))
    for b in pattern.bends:
        det.bend_lines.append(Segment(pt(b.start), pt(b.end)))
    for h in pattern.holes:
        det.holes.append(Circle(pt(h.center), h.radius * ppm))
    graphics: list[Segment] = []
    for a in pattern.annotations:
        polys = []
        if a.dim_line is not None:
            polys.append(np.array(a.dim_line, float))
        polys += [np.array(e, float) for e in a.ext_lines]
        if a.leader is not None:
            polys.append(np.array(a.leader, float))
        for pl in polys:
            q = to_page(pl)
            for u, v in zip(q[:-1], q[1:]):
                graphics.append(Segment((float(u[0]), float(u[1])), (float(v[0]), float(v[1]))))
    return det, graphics


def _poly_mask(shape, polys) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
    return m.astype(bool)


# --------------------------------------------------------------------------- #
# The three levels
# --------------------------------------------------------------------------- #


def oracle_reads(rec: CharRecogniser, s: Sample, params: ParseParams) -> list[TextRead | None]:
    """Level 1: one reading per ground-truth annotation from its ground-truth character boxes."""
    out: list[TextRead | None] = []
    for polys in s.char_polys:
        if not polys:
            out.append(None)
            continue
        probs = read_slots(rec, s.gray, polys)
        fr = [box_frame(p) for p in polys]
        H = max(f[4] for f in fr) / 1.2
        ex = fr[-1][0] - fr[0][0]
        ex = ex / (np.linalg.norm(ex) or 1.0) if len(polys) > 1 else fr[0][1]
        pts = np.vstack(polys).astype(np.float32)
        box = cv2.boxPoints(cv2.minAreaRect(pts))
        out.append(TextRead(box.tolist(), parse_probs(probs, params), probs, float(H), (float(ex[0]), float(ex[1]))))
    return out


def detected_graphics(det: Detections, binary_w: float, size: float, H: float) -> list[Segment]:
    cl = det.ink_classes
    if cl is None:
        return []
    m = (cl.labels == 3).astype(np.uint8)
    if not m.any():
        return []
    segs = find_segments(m, binary_w, size, max(1.2 * H, 6.0))
    return [Segment((float(x.p0[0]), float(x.p0[1])), (float(x.p1[0]), float(x.p1[1]))) for x in segs]


def feature_detected(s: Sample, det: Detections, gi: int) -> bool | None:
    """Was the hole / fillet arc a diameter or radius callout refers to detected at all (centre within tolerance)?"""
    gtt = s.pattern.annotations[gi].target
    tol = POS_TOL_MM * s.ppm
    if gtt["type"] == "hole":
        c = s.to_page([[s.pattern.holes[gtt["index"]].center.x, s.pattern.holes[gtt["index"]].center.y]])[0]
        return any(np.linalg.norm(np.array(h.center) - c) <= max(tol, 0.4 * h.radius) for h in det.holes)
    if gtt["type"] == "boundary_arc":
        seg = s.pattern.boundary.segments[gtt["index"]]
        c = s.to_page([[seg.center.x, seg.center.y]])[0]
        return any(np.linalg.norm(np.array(a.center) - c) <= max(tol, 0.3 * seg.radius * s.ppm) for a in det.arcs)
    return None


def _sample_points(a, b, step: float = 2.0) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.hypot(*(b - a)) / step))
    t = np.linspace(0.0, 1.0, n)[:, None]
    return a + t * (b - a)


def graphic_stage(s: Sample, det: Detections, gr: list[Segment], gi: int, w: float) -> dict:
    """Where the graphic a ground-truth annotation needs is lost (WP10 round 2 instrumentation).

    The needed graphic is the dimension line (length) or the leader (diameter, radius; its last
    segment, the one touching the text). Stages: ``ink`` (the line is in the binary ink), ``label``
    (what the separator called that ink: ``dim`` / ``cut`` / ``text`` / ``other`` / ``split`` when
    mixed) and ``found`` (a detected dimension segment lies along it)."""
    gt = s.pattern.annotations[gi]
    if gt.kind == "length" and gt.dim_line is not None:
        pl = np.asarray(gt.dim_line, float)
    elif gt.kind in ("diameter", "radius") and gt.leader is not None:
        pl = np.asarray(gt.leader, float)
    else:
        return {"gfx_req": None}
    q = s.to_page(pl)
    pts = np.vstack([_sample_points(u, v) for u, v in zip(q[:-1], q[1:])])
    h, wd = s.mask.shape[:2]
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, wd - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    r = max(1, int(round(1.5 * w)))
    ink_n = cv2.dilate((s.mask > 0).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    on_ink = ink_n[yi, xi] > 0
    cov = float(on_ink.mean())
    out = {"gfx_req": "dim_line" if gt.kind == "length" else "leader", "gfx_ink": cov}
    labels = det.ink_classes.labels if det.ink_classes is not None else None
    lab = "none"
    if cov >= 0.6 and labels is not None:
        fr = {}
        for name, v in (("cut", (1, 2)), ("dim", (3,)), ("text", (4,)), ("other", (0, 5))):
            m = np.isin(labels, v).astype(np.uint8)
            m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            fr[name] = float(m[yi, xi][on_ink].mean())
        # a point carries several names where the dilated classes touch; the dominant name wins
        lab = max(fr, key=lambda k: fr[k])
        if fr["dim"] >= 0.8:
            lab = "dim"
        elif 0.35 <= fr["dim"] < 0.8:
            lab = "split"
        out["gfx_frac"] = fr
    elif cov >= 0.6:
        lab = "nolabels"
    out["gfx_label"] = lab if cov >= 0.6 else "no_ink"
    # found: fraction of the line within 1.5 w of a detected, aligned segment
    cover = np.zeros(len(pts), bool)
    ang_gt = [math.degrees(math.atan2(v[1] - u[1], v[0] - u[0])) % 180 for u, v in zip(q[:-1], q[1:])]
    d_gt = np.hypot(*(q[-1] - q[0]))
    for sg in gr:
        d = np.subtract(sg.p1, sg.p0)
        L = float(np.hypot(*d))
        if L < 1e-6:
            continue
        ang = math.degrees(math.atan2(d[1], d[0])) % 180
        if not any(min(abs(ang - g), 180 - abs(ang - g)) <= 8 for g in ang_gt):
            continue
        u_ = d / L
        rel = pts - np.asarray(sg.p0)
        along = rel @ u_
        perp = np.abs(rel @ np.array([-u_[1], u_[0]]))
        cover |= (perp <= 2.0 * w + 2) & (along >= -w) & (along <= L + w)
    out["gfx_found"] = float(cover.mean())
    return out


def build_graphics(s: Sample, det: Detections, reads: list, sep_graphics: list[Segment]) -> list[Segment]:
    """Graphics handed to association at level 3: separator output repaired and completed from the text outwards."""
    from .dimgraphics import build_graphics as _bg
    Hs = [r.height for r in reads]
    H = float(np.median(Hs)) if Hs else 0.016 * det.drawing_size
    return _bg(s.mask, det, reads, sep_graphics, H)


@dataclass
class Prediction:
    ra: ReadAnnotation
    read: TextRead
    gt_index: int | None = None  # matched ground-truth annotation


def match_predictions(s: Sample, preds: list[Prediction]) -> None:
    """Greedy one-to-one match of predicted lines to ground-truth annotations by character-box coverage."""
    shape = s.gray.shape
    gms = [(_poly_mask(shape, p) if p else None) for p in s.char_polys]
    pairs = []
    for pi, pr in enumerate(preds):
        pm = _poly_mask(shape, [pr.read.polygon])
        parea = max(int(pm.sum()), 1)
        for gi, gm in enumerate(gms):
            if gm is None:
                continue
            inter = int((pm & gm).sum())
            cover = inter / max(int(gm.sum()), 1)
            if cover >= 0.6 and inter / parea >= 0.25:
                pairs.append((cover, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    for _, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            preds[pi].gt_index = gi
            used_p.add(pi)
            used_g.add(gi)


# --------------------------------------------------------------------------- #
# Target scoring
# --------------------------------------------------------------------------- #


def _coord(line_or_pt, axis: str) -> float:
    i = 0 if axis == "x" else 1
    if hasattr(line_or_pt, "p0"):
        return 0.5 * (line_or_pt.p0[i] + line_or_pt.p1[i])
    return line_or_pt[i]


def _gt_ref(s: Sample, ref: dict, axis: str) -> tuple[str, float]:
    i = 0 if axis == "x" else 1
    if "boundary_segment" in ref:
        seg = s.pattern.boundary.segments[int(ref["boundary_segment"])]
        q = s.to_page([[seg.start.x, seg.start.y], [seg.end.x, seg.end.y]])
        return "edge", float(q[:, i].mean())
    if "vertex" in ref:
        v = boundary_vertices(s.pattern.boundary)[int(ref["vertex"])]
        return "edge", float(s.to_page([[v.x, v.y]])[0][i])
    if "hole" in ref:
        h = s.pattern.holes[int(ref["hole"])]
        return "hole", float(s.to_page([[h.center.x, h.center.y]])[0][i])
    b = s.pattern.bends[int(ref["bend"])]
    q = s.to_page([[b.start.x, b.start.y], [b.end.x, b.end.y]])
    return "bend", float(q[:, i].mean())


def _pred_ref(det: Detections, ref: dict, axis: str) -> tuple[str, float]:
    if "boundary_segment" in ref:
        return "edge", _coord(det.cut_lines[ref["boundary_segment"]], axis)
    if "bend" in ref:
        return "bend", _coord(det.bend_lines[ref["bend"]], axis)
    return "hole", _coord(det.holes[ref["hole"]].center, axis)


def _line_match(pred: Segment, gt: Segment, tol: float) -> bool:
    d = np.subtract(gt.p1, gt.p0)
    L = float(np.hypot(*d))
    if L < 1e-6:
        return False
    d = d / L
    n = np.array([-d[1], d[0]])
    pd = np.subtract(pred.p1, pred.p0)
    ang = abs(math.degrees(math.atan2(pd[1], pd[0])) - math.degrees(math.atan2(d[1], d[0]))) % 180
    if min(ang, 180 - ang) > 5:
        return False
    mid = (np.array(pred.p0) + np.array(pred.p1)) / 2
    return abs(float((mid - gt.p0) @ n)) <= tol and abs(float((mid - gt.p0) @ d) - L / 2) <= 0.7 * L + tol


def target_correct(s: Sample, gt_index: int, ra: ReadAnnotation, det: Detections) -> bool:
    gt = s.pattern.annotations[gt_index]
    t, gtt = ra.target, gt.target
    if t is None or t.get("type") != gtt["type"]:
        return False
    tol = POS_TOL_MM * s.ppm
    if gtt["type"] == "part":
        return True
    if gtt["type"] == "distance":
        if t["axis"] != gtt["axis"]:
            return False
        g = sorted([_gt_ref(s, gtt["a"], gtt["axis"]), _gt_ref(s, gtt["b"], gtt["axis"])], key=lambda r: r[1])
        p = sorted([_pred_ref(det, t["a"], t["axis"]), _pred_ref(det, t["b"], t["axis"])], key=lambda r: r[1])
        return all(a[0] == b[0] and abs(a[1] - b[1]) <= tol for a, b in zip(g, p))
    if gtt["type"] == "hole":
        ok = [gtt["index"], *gt.extra.get("also", [])]
        c = np.array(det.holes[t["index"]].center)
        return any(np.linalg.norm(c - s.to_page([[s.pattern.holes[j].center.x, s.pattern.holes[j].center.y]])[0]) <= max(tol, 0.4 * det.holes[t["index"]].radius) for j in ok)
    if gtt["type"] == "boundary_arc":
        a = det.arcs[t["index"]]
        seg = s.pattern.boundary.segments[gtt["index"]]
        c = s.to_page([[seg.center.x, seg.center.y]])[0]
        return bool(np.linalg.norm(np.array(a.center) - c) <= max(tol, 0.3 * seg.radius * s.ppm)
                    and abs(a.radius - seg.radius * s.ppm) <= 0.3 * seg.radius * s.ppm + tol)
    if gtt["type"] == "bend":
        b = s.pattern.bends[gtt["index"]]
        q = s.to_page([[b.start.x, b.start.y], [b.end.x, b.end.y]])
        return _line_match(det.bend_lines[t["index"]], Segment(tuple(q[0]), tuple(q[1])), 2.0 * s.ppm)
    return False


def candidate_correct(s: Sample, gt_index: int, ra: ReadAnnotation, det: Detections) -> bool:
    """Would the best candidate target have been right? (for 'recoverable' abstentions)"""
    if not ra.candidates:
        return False
    tmp = ReadAnnotation(ra.text, ra.value, ra.kind, ra.bbox, ra.candidates[0]["target"], 0, "ok")
    if tmp.target.get("type") == "distance_end":
        return False
    try:
        return target_correct(s, gt_index, tmp, det)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# One sample, three levels
# --------------------------------------------------------------------------- #


def score_level(s: Sample, preds: list[Prediction], det: Detections, level: int, gr: list[Segment] | None = None,
                sample: int = 0) -> list[dict]:
    """One record per ground-truth annotation (matched or not) plus one per unmatched prediction."""
    rows = []
    by_gt = {p.gt_index: p for p in preds if p.gt_index is not None}
    for gi, gt in enumerate(s.pattern.annotations):
        if not s.char_polys[gi]:
            continue
        row = {"level": level, "gt": gi, "kind": gt.kind, "found": gi in by_gt, "text": gt.text, "sample": sample}
        if gr is not None:
            row.update(graphic_stage(s, det, gr, gi, det.stroke_width))
            row["feat_detected"] = feature_detected(s, det, gi)
        pr = by_gt.get(gi)
        if pr is not None:
            ra, pt = pr.ra, pr.read.parsed
            gt_norm = normalise_text(gt.text)
            pred_norm = normalise_text(pt.text) if pt.text else ""
            row.update(
                pred_text=pt.text, parse_status=ra.parse_status, assoc_status=ra.status, conf=ra.confidence,
                parse_conf=ra.parse_confidence, string_after=pred_norm == gt_norm and pt.kind != "unknown",
                string_before=pt.argmax_text == gt_norm, changed=pt.context_changed,
                kind_ok=pt.kind == gt.kind, value_ok=pt.value is not None and abs(pt.value - gt.value) < 1e-6,
                n_slots=len(pr.read.probs), len_h=float(max(np.linalg.norm(np.subtract(pr.read.polygon[1], pr.read.polygon[0])), np.linalg.norm(np.subtract(pr.read.polygon[3], pr.read.polygon[0])))) / max(pr.read.height, 1.0), conflict=ra.conflict is not None, argmax=pt.argmax_text, best_raw=pred_norm)
            row["target_ok"] = bool(ra.status == "ok" and target_correct(s, gi, ra, det))
            row["target_best_ok"] = bool(row["target_ok"] or (ra.status != "ok" and candidate_correct(s, gi, ra, det)))
            row["correct"] = bool(ra.usable and row["kind_ok"] and row["value_ok"] and row["target_ok"])
            row["value_correct"] = bool(ra.parse_status == "ok" and row["kind_ok"] and row["value_ok"])
            row["alt_has_truth"] = any(abs(a["value"] - gt.value) < 1e-6 and a["kind"] == gt.kind for a in ra.alternatives)
            row["best_guess_right"] = bool(row["kind_ok"] and row["value_ok"] or row["alt_has_truth"])
            row["recoverable"] = bool(not row["correct"] and row["best_guess_right"] and row["target_best_ok"])
            if pt.status != "unreadable":
                row["probs"] = pr.read.probs
        else:
            row.update(correct=False, value_correct=False, target_ok=False)
        rows.append(row)
    spurious = [p for p in preds if p.gt_index is None]
    rows.append({"level": level, "spurious": len(spurious),
                 "spurious_ok": sum(1 for p in spurious if p.ra.parse_status == "ok" and p.ra.status == "ok"),
                 "spurious_parse_ok": sum(1 for p in spurious if p.ra.parse_status == "ok")})
    return rows


def run_sample(rec: CharRecogniser, seed: int, i: int, params: ParseParams = DEFAULT, levels=(1, 2, 3)) -> dict | None:
    s = make_sample(seed, i)
    if s is None:
        return None
    ink = s.mask > 0
    rows: list[dict] = []
    timing = {}
    if 1 in levels:
        reads = oracle_reads(rec, s, params)
        texts = [r for r in reads if r is not None]
        ras = associate(texts, s.gt_det, s.gt_graphics, ink, ROUND2)
        it = iter(zip(texts, ras))
        preds = []
        for gi, r in enumerate(reads):
            if r is None:
                continue
            tr, ra = next(it)
            preds.append(Prediction(ra, tr, gi))
        rows += score_level(s, preds, s.gt_det, 1, None, i)
    if 2 in levels or 3 in levels:
        t0 = time.perf_counter()
        det = detect(s.mask, separate=True)
        timing["detect"] = time.perf_counter() - t0
        cl = det.ink_classes
        t0 = time.perf_counter()
        if cl is not None and det.text_boxes:
            reads = read_text(rec, s.gray, (s.mask > 0).astype(np.uint8), det.text_boxes, params)
        else:
            reads = []
        timing["read"] = time.perf_counter() - t0
        if 2 in levels:
            ras = associate(reads, s.gt_det, s.gt_graphics, ink, ROUND2)
            preds = [Prediction(ra, r) for r, ra in zip(reads, ras)]
            match_predictions(s, preds)
            rows += score_level(s, preds, s.gt_det, 2, None, i)
        if 3 in levels:
            Hs = [r.height for r in reads]
            Hm = float(np.median(Hs)) if Hs else 0.016 * det.drawing_size
            gr = detected_graphics(det, det.stroke_width, det.drawing_size, Hm)
            if ROUND2:
                gr = build_graphics(s, det, reads, gr)
            ras = associate(reads, det, gr, ink, ROUND2)
            preds = [Prediction(ra, r) for r, ra in zip(reads, ras)]
            match_predictions(s, preds)
            rows += score_level(s, preds, det, 3, gr, i)
    return {"rows": rows, "timing": timing}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _rate(a: int, b: int) -> str:
    return f"{a}/{b} = {a / b:.3f}" if b else f"{a}/0 = n/a"


def calibration(rows: list[dict], key: str, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001)) -> list[str]:
    out = [f"{'confidence bin':<16} {'n':>5} {'mean conf':>10} {'accuracy':>9}"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r in rows if lo <= r["conf" if key == "conf" else "parse_conf"] < hi]
        if not sel:
            out.append(f"[{lo:.2f}, {min(hi, 1.0):.2f}) {0:>5}")
            continue
        acc = np.mean([r["correct"] if key == "conf" else r["value_correct"] for r in sel])
        out.append(f"[{lo:.2f}, {min(hi, 1.0):.2f}) {len(sel):>5} {np.mean([r['conf' if key == 'conf' else 'parse_conf'] for r in sel]):>10.3f} {acc:>9.3f}")
    return out


def _chars(rows: list[dict]) -> list[str]:
    """0 and x results inside strings, character-aligned where the slot count equals the text length."""
    stats = {"0": [0, 0, 0], "x": [0, 0, 0], "digit-vs-letter": [0, 0, 0]}  # n, argmax right, context right
    for r in rows:
        if not r.get("found") or "argmax" not in r:
            continue
        gtn = normalise_text(r["text"])
        am, bt = r["argmax"], r["best_raw"]
        if not (len(am) == len(gtn) == len(bt)):
            continue
        for g, a, b in zip(gtn, am, bt):
            if g in "0x":
                stats[g][0] += 1
                stats[g][1] += a == g
                stats[g][2] += b == g
    lines = []
    for g, (n, a, b) in stats.items():
        if g == "digit-vs-letter":
            continue
        lines.append(f"  '{g}': n={n}  argmax (lookalikes collapsed to {'x' if g == 'x' else '0 vs O kept'}) correct {a / max(n, 1):.3f}  after context {b / max(n, 1):.3f}")
    return lines


def stage_breakdown(all_rows: dict[int, list[dict]]) -> list[str]:
    """Per-stage loss at level 3 for the annotations that need a dimension line (length) or a leader
    (diameter, radius). Every annotation is counted once, at the first stage that fails."""
    r3 = [r for r in all_rows.get(3, []) if r.get("gfx_req")]
    if not r3:
        return []
    l2 = {(r["sample"], r["gt"]): r for r in all_rows.get(2, []) if "gt" in r}
    out = ["=== Where dimension lines and leaders are lost (level 3; synthetic) ===",
           "annotations needing a graphic (length: its dimension line; diameter/radius: its leader), first failing stage:"]
    hdr = f"{'':<10}{'n':>5}{'no text':>9}{'no ink':>8}{'as cut':>8}{'as text':>9}{'split':>7}{'other':>7}{'dim, not found':>16}{'found, not used':>17}{'used wrong':>12}{'used right':>12}"
    out.append(hdr)
    for kind in ("length", "diameter", "radius", "all"):
        rr = [r for r in r3 if kind == "all" or r["kind"] == kind]
        if not rr:
            continue
        c = Counter()
        for r in rr:
            if not r["found"]:
                c["no text"] += 1
            elif r["assoc_status"] == "ok":  # linked by whatever means (graphics, or the nearest rim)
                c["used right" if r["target_ok"] else "used wrong"] += 1
            elif r["gfx_label"] == "no_ink":
                c["no ink"] += 1
            elif r["gfx_label"] in ("cut", "text", "split", "other", "nolabels"):
                c["as " + r["gfx_label"] if r["gfx_label"] in ("cut", "text") else r["gfx_label"]] += 1
            elif r["gfx_found"] < 0.7:
                c["dim, not found"] += 1
            else:
                c["found, not used"] += 1
        g = c.get
        out.append(f"{kind:<10}{len(rr):>5}{g('no text', 0):>9}{g('no ink', 0):>8}{g('as cut', 0):>8}{g('as text', 0):>9}{g('split', 0):>7}"
                   f"{g('other', 0):>7}{g('dim, not found', 0):>16}{g('found, not used', 0):>17}{g('used wrong', 0):>12}{g('used right', 0):>12}")
    # text found, per graphic status, and the same text with ground-truth graphics (level 2)
    fnd = [r for r in r3 if r["found"]]
    gt_ok = sum(1 for r in fnd if l2.get((r["sample"], r["gt"]), {}).get("target_ok"))
    for kind in ("length", "diameter", "radius"):
        kr = [r for r in r3 if r["kind"] == kind]
        if kr:
            lc = Counter(r["gfx_label"] for r in kr)
            out.append(f"  separator view of the {'dimension line' if kind == 'length' else 'leader'}s of all {len(kr)} {kind} annotations (text found or not): "
                       + ", ".join(f"{k} {lc[k]}" for k in ("dim", "cut", "text", "split", "other", "no_ink") if lc[k])
                       + f"; a detected segment lies along >=70% of the line: {sum(r['gfx_found'] >= 0.7 for r in kr)}")
    dr = [r for r in fnd if r["kind"] in ("diameter", "radius")]
    if dr:
        out.append(f"  diameter/radius texts found: {len(dr)}; their hole/arc detected at all: {sum(bool(r.get('feat_detected')) for r in dr)}; "
                   f"targeted right: {sum(r['target_ok'] for r in dr)}")
    out.append(f"text found {len(fnd)}/{len(r3)}; of those target right with ground-truth graphics (level 2) {gt_ok}, "
               f"with detected graphics (level 3) {sum(1 for r in fnd if r['target_ok'])}")
    ink = [r for r in fnd if r["gfx_label"] != "no_ink"]
    out.append(f"  among found texts: line missing from the ink {len(fnd) - len(ink)}; in ink {len(ink)}, of which "
               f"labelled dim {sum(r['gfx_label'] == 'dim' for r in ink)} (found as a segment >=70%: "
               f"{sum(r['gfx_label'] == 'dim' and r['gfx_found'] >= 0.7 for r in ink)})")
    out.append("")
    return out


def summarise(all_rows: dict[int, list[dict]], header: str = "") -> str:
    lines = [header] if header else []
    lines.append("ALL NUMBERS ARE SYNTHETIC (generated drawings, simulated handwriting and photos); no real-sketch results exist.")
    lines.append("")
    summary = []
    for lvl in sorted(all_rows):
        rows = [r for r in all_rows[lvl] if "gt" in r]
        n = len(rows)
        found = [r for r in rows if r["found"]]
        nf = len(found)
        corr = sum(r["correct"] for r in rows)
        valued = sum(r["value_correct"] for r in rows)
        targeted = sum(r.get("target_ok", False) for r in rows)
        ok_rows = [r for r in found if r["parse_status"] == "ok"]
        usable = [r for r in found if r["parse_status"] == "ok" and r["assoc_status"] == "ok"]
        spur = [r for r in all_rows[lvl] if "spurious" in r]
        lines.append(f"=== Level {lvl}: {LEVELS[lvl - 1]} ===")
        lines.append(f"ground-truth annotations {n}; found by a text line {_rate(nf, n)}")
        lines.append(f"CORRECT (read ok, associated ok, kind + value + target right): {_rate(corr, n)}"
                     f"   {'(target ' + format(TARGET, '.0%') + (' MET)' if corr / max(n, 1) >= TARGET else ' MISSED)') if lvl == 3 else ''}")
        lines.append(f"  correctly valued (reading ok, kind + value right): {_rate(valued, n)}")
        lines.append(f"  correctly targeted (association ok and right):    {_rate(targeted, n)}")
        lines.append(f"  recoverable (abstained, but best guess and best candidate target both right): {sum(r.get('recoverable', False) for r in rows)}")
        lines.append(f"  lenient (best guesses, ignoring abstentions): "
                     f"{_rate(sum(bool(r.get('best_guess_right') and r.get('target_best_ok')) for r in rows), n)}")
        for kind in ("length", "diameter", "radius", "bend_note", "thickness"):
            kr = [r for r in rows if r["kind"] == kind]
            if kr:
                lines.append(f"    {kind:<10} correct {_rate(sum(r['correct'] for r in kr), len(kr))}   found {_rate(sum(r['found'] for r in kr), len(kr))}")
        lines.append(f"  string accuracy before context (argmax) {_rate(sum(r['string_before'] for r in found), nf)}   after context {_rate(sum(r['string_after'] for r in found), nf)}")
        ch = [r for r in found if r["changed"]]
        lines.append(f"  context changed the argmax reading in {len(ch)} of {nf} strings: now right {sum(r['string_after'] for r in ch)}, "
                     f"argmax was right {sum(r['string_before'] for r in ch)}; "
                     f"context broke {sum(r['string_before'] and not r['string_after'] for r in found)} argmax-correct strings")
        pc = Counter(r["parse_status"] for r in found)
        ac = Counter(r["assoc_status"] for r in found)
        lines.append(f"  reading status: ok {pc['ok']}, ambiguous {pc['ambiguous']}, unreadable {pc['unreadable']}"
                     f"   | association status: ok {ac['ok']}, ambiguous {ac['ambiguous']}, unassigned {ac['unassigned']}")
        lines.append(f"  readings marked ok: value+kind right {_rate(sum(r['value_correct'] for r in ok_rows), len(ok_rows))};"
                     f" readings AND association ok: fully right {_rate(sum(r['correct'] for r in usable), len(usable))}"
                     f" (wrong but confident: {sum(not r['correct'] for r in usable)})")
        lines.append(f"  ambiguous readings: {pc['ambiguous']} ({pc['ambiguous'] / max(nf, 1):.3f}), of which the best guess was right "
                     f"{sum(r['value_correct'] or (r['kind_ok'] and r['value_ok']) for r in found if r['parse_status'] == 'ambiguous')}, "
                     f"the truth was among the listed alternatives {sum(r['alt_has_truth'] for r in found if r['parse_status'] == 'ambiguous')}")
        lines.append(f"  unreadable: {pc['unreadable']} ({pc['unreadable'] / max(nf, 1):.3f}); association unassigned/ambiguous: "
                     f"{ac['unassigned'] + ac['ambiguous']} ({(ac['unassigned'] + ac['ambiguous']) / max(nf, 1):.3f})")
        lines.append(f"  conflicts flagged (>15% length disagreement) on matched annotations: {sum(r['conflict'] for r in found)}")
        sp = sum(r["spurious"] for r in spur)
        if sp or lvl > 1:
            lines.append(f"  spurious text lines (not matching any annotation): {sp}; of those read ok and associated ok: "
                         f"{sum(r['spurious_ok'] for r in spur)}, read ok: {sum(r['spurious_parse_ok'] for r in spur)}")
        lines.append("  calibration of the final confidence against full correctness:")
        lines += ["    " + x for x in calibration(found, "conf")]
        lines.append("  calibration of the reading confidence against 'reading right (ok, kind + value)':")
        lines += ["    " + x for x in calibration([r for r in found if r["parse_status"] != "unreadable"], "parse")]
        if lvl == 1:
            lines.append("  0 / x inside strings (string-level, character-aligned; not WP9's per-character metric):")
            lines += _chars(found)
        lines.append("")
        summary.append((lvl, n, nf, corr, valued, targeted))
    lines += stage_breakdown(all_rows)
    lines.append("Summary (synthetic): level | annotations | found | correct | valued | targeted")
    for lvl, n, nf, corr, valued, targeted in summary:
        lines.append(f"  {lvl}  {n:>5}  {nf / max(n, 1):.3f}  {corr / max(n, 1):.3f}  {valued / max(n, 1):.3f}  {targeted / max(n, 1):.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark annotation parsing + association (synthetic data only).")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--final-test", action="store_true", help="run a frozen final-test block (milestones only)")
    ap.add_argument("--levels", default="1,2,3")
    ap.add_argument("--round1", action="store_true", help="switch the WP10 round-2 additions off (before/after runs)")
    ap.add_argument("--out", default=None, help="also write the report here")
    ap.add_argument("--dump", default=None, help="pickle the per-annotation rows here (without probabilities)")
    args = ap.parse_args(argv)
    check_seed(args.seed, args.final_test)
    global ROUND2
    ROUND2 = not args.round1
    if args.round1:  # the round-1 separator as well (extension-line corner rule)
        from ..ink import separate as _sep
        _sep.EXT_CORNER_STROKES = 1e9
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    levels = tuple(int(x) for x in args.levels.split(","))
    rec = CharRecogniser.load()
    all_rows: dict[int, list[dict]] = {lv: [] for lv in levels}
    skipped = 0
    errors: list[str] = []
    times: dict[str, list[float]] = {}
    for i in range(args.n):
        try:
            res = run_sample(rec, args.seed, i, DEFAULT, levels)
        except Exception as exc:  # report, never hide: a crash 30 minutes in costs more than a counted error
            errors.append(f"sample {i}: {type(exc).__name__}: {exc}")
            print(errors[-1], file=sys.stderr)
            continue
        if res is None:
            skipped += 1
            continue
        for r in res["rows"]:
            all_rows[r["level"]].append(r)
        for k, v in res["timing"].items():
            times.setdefault(k, []).append(v)
    if args.dump:
        import pickle
        with open(args.dump, "wb") as f:
            pickle.dump({lv: [{k: v for k, v in r.items() if k != "probs"} for r in rows] for lv, rows in all_rows.items()}, f)
    text = summarise(all_rows, f"WP10 bench_annotate  seed {args.seed}  n {args.n}  (paper not found: {skipped})")
    if errors:
        text += f"\nSAMPLES THAT RAISED AN EXCEPTION (excluded from every number above): {len(errors)}\n" + "\n".join(errors[:10])
    if times:
        text += "\n" + "  ".join(f"mean {k} {1000 * np.mean(v):.0f} ms" for k, v in times.items())
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
