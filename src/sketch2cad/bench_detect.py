"""Score feature detection against ground truth on synthetic photos.

Runs the full front end (photo -> preprocess -> detect) and matches each
detection to a ground-truth feature of the same kind. Errors are in mm on the
drawing.

Match rules (each ground-truth feature matches at most one detection):

* hole:      centre within max(1 mm, 0.4 r) and radius within max(0.5 mm, 0.25 r)
* slot:      centre within 2 mm, length and width within 25 %, axis within 10 deg
* bend line: direction within 3 deg, midpoint within 2 mm of the line,
             and covering at least 60 % of it
* cut line:  same rule as bend lines
* arc:       centre within max(1.5 mm, 0.3 r), radius within 20 %, and the
             detected sweep covers at least 60 % of the ground-truth sweep.
             Arcs are a scored kind only when the ground truth contains arcs;
             otherwise the number of predicted arcs is reported as false
             positives.
             Don't-care rule: a ground-truth arc whose radius is below
             ``DRAWABLE_RADIUS_FACTOR`` (2) x the detected stroke width (in
             page px) cannot be drawn distinguishably from a sharp corner. It
             counts neither as a hit nor as a miss, and a predicted arc whose
             centre is within the usual tolerance of such an arc (any radius)
             is not a false positive. The number excluded is reported.

Ground truth cut lines are the outline segments plus the straight edges of
non-slot cutouts (rectangular cutouts); their corner arcs are ground-truth
arcs. Obround cutouts (two arcs) are ground-truth slots.

Command line::

    python -m sketch2cad.bench_detect --n 100 [--shapes classic|varied|annotated] [--separate | --no-separate]

``--shapes annotated`` is the varied generator plus hand-drafted annotations (dimensions, callouts,
text). Annotation separation (experimental, ``detect(separate=True)``) is ON by default for
``--shapes annotated`` and OFF for classic/varied, matching ``detect``'s own default;
``--separate`` / ``--no-separate`` force it either way. The ground truth is the part only.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .camera import photograph
from .detect import ArcSegment, Circle, Detections, Segment, Slot, detect
from .geometry import Arc, FlatPattern
from .preprocess import PaperNotFound, preprocess
from .render import RenderInfo, make_render_info
from .sketchify import sketchify
from .synthetic import GeneratorConfig, generate_pattern
from .evalset import check_seed

#: Ground-truth arcs below this many stroke widths of radius are "don't care".
DRAWABLE_RADIUS_FACTOR = 2.0


@dataclass
class PageFrame:
    """Ideal mapping from drawing mm to rectified-page px for one sample."""

    info: RenderInfo
    sx: float
    sy: float

    @property
    def px_per_mm(self) -> float:
        return self.info.px_per_mm * (self.sx + self.sy) / 2

    def px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        u, v = self.info.to_px(type("P", (), {"x": x_mm, "y": y_mm})())
        return u * self.sx, v * self.sy


def ground_truth_in_page(pattern: FlatPattern, frame: PageFrame) -> Detections:
    gt = Detections()
    for seg in pattern.boundary.segments:
        if isinstance(seg, Arc):
            # geometry angles are CCW with y up; the page has y down, so they negate.
            gt.arcs.append(ArcSegment(frame.px(seg.center.x, seg.center.y), seg.radius * frame.px_per_mm,
                                      (-seg.end_angle) % 360.0, (-seg.start_angle) % 360.0))
            continue
        gt.cut_lines.append(Segment(frame.px(seg.start.x, seg.start.y), frame.px(seg.end.x, seg.end.y)))
    for b in pattern.bends:
        gt.bend_lines.append(Segment(frame.px(b.start.x, b.start.y), frame.px(b.end.x, b.end.y)))
    for h in pattern.holes:
        gt.holes.append(Circle(frame.px(h.center.x, h.center.y), h.radius * frame.px_per_mm))
    for loop in pattern.cutouts:
        arcs = [s for s in loop.segments if isinstance(s, Arc)]
        if len(arcs) == 2:
            c0, c1 = frame.px(arcs[0].center.x, arcs[0].center.y), frame.px(arcs[1].center.x, arcs[1].center.y)
            r = arcs[0].radius * frame.px_per_mm
            angle = math.degrees(math.atan2(c1[1] - c0[1], c1[0] - c0[0])) % 180
            gt.slots.append(Slot(((c0[0] + c1[0]) / 2, (c0[1] + c1[1]) / 2), math.dist(c0, c1) + 2 * r, 2 * r, angle))
            continue
        for seg in loop.segments:  # rectangular cutout: edges are cut lines, corners are arcs
            if isinstance(seg, Arc):
                gt.arcs.append(ArcSegment(frame.px(seg.center.x, seg.center.y), seg.radius * frame.px_per_mm,
                                          (-seg.end_angle) % 360.0, (-seg.start_angle) % 360.0))
            else:
                gt.cut_lines.append(Segment(frame.px(seg.start.x, seg.start.y), frame.px(seg.end.x, seg.end.y)))
    return gt


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _segment_match(pred: Segment, gt: Segment, ppm: float) -> float | None:
    """Return midpoint offset (mm) if pred matches gt, else None."""
    if _angle_diff(pred.angle_deg, gt.angle_deg) > 3:
        return None
    g0, g1 = np.array(gt.p0), np.array(gt.p1)
    d = (g1 - g0) / max(np.linalg.norm(g1 - g0), 1e-9)
    nrm = np.array([-d[1], d[0]])
    mid = (np.array(pred.p0) + np.array(pred.p1)) / 2
    offset = abs(float((mid - g0) @ nrm)) / ppm
    if offset > 2.0:
        return None
    t0, t1 = sorted([float((np.array(pred.p0) - g0) @ d), float((np.array(pred.p1) - g0) @ d)])
    glen = float(np.linalg.norm(g1 - g0))
    overlap = max(0.0, min(t1, glen) - max(t0, 0.0))
    if overlap < 0.6 * glen:
        return None
    return offset


def _hole_match(pred: Circle, gt: Circle, ppm: float) -> float | None:
    dc = math.dist(pred.center, gt.center) / ppm
    r = gt.radius / ppm
    if dc > max(1.0, 0.4 * r) or abs(pred.radius - gt.radius) / ppm > max(0.5, 0.25 * r):
        return None
    return dc


def _slot_match(pred: Slot, gt: Slot, ppm: float) -> float | None:
    dc = math.dist(pred.center, gt.center) / ppm
    if dc > 2.0 or _angle_diff(pred.angle_deg, gt.angle_deg) > 10:
        return None
    if abs(pred.length - gt.length) > 0.25 * gt.length or abs(pred.width - gt.width) > 0.25 * gt.width:
        return None
    return dc


def _arc_match(pred: ArcSegment, gt: ArcSegment, ppm: float) -> float | None:
    dc = math.dist(pred.center, gt.center) / ppm
    r = gt.radius / ppm
    if dc > max(1.5, 0.3 * r) or abs(pred.radius - gt.radius) > 0.2 * gt.radius:
        return None
    # overlap of the two angular intervals, in degrees
    a0, g0 = pred.start_deg, (gt.start_deg - pred.start_deg) % 360.0
    overlap = 0.0
    for shift in (-360.0, 0.0, 360.0):
        lo = max(0.0, g0 + shift)
        hi = min(pred.sweep_deg, g0 + shift + gt.sweep_deg)
        overlap += max(0.0, hi - lo)
    if overlap < 0.6 * gt.sweep_deg:
        return None
    return dc


def _match(preds, gts, fn, ppm) -> tuple[int, list[float]]:
    """Greedy one-to-one matching by error. Returns (matches, errors)."""
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            e = fn(p, g, ppm)
            if e is not None:
                pairs.append((e, i, j))
    pairs.sort()
    used_p, used_g, errs = set(), set(), []
    for e, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            errs.append(e)
    return len(errs), errs


KINDS = {
    "hole": ("holes", _hole_match),
    "slot": ("slots", _slot_match),
    "bend_line": ("bend_lines", _segment_match),
    "cut_line": ("cut_lines", _segment_match),
}


def config_for(shapes: str):
    return {"classic": None, "varied": GeneratorConfig.varied(), "annotated": GeneratorConfig.annotated()}[shapes]


def score_sample(seed: int, i: int, shapes: str = "classic", separate: bool = False) -> dict:
    rng = np.random.default_rng([seed, i])
    pattern = generate_pattern(rng, config_for(shapes))
    info = make_render_info(pattern, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, style = sketchify(pattern, info, rng)
    photo, _, _ = photograph(sketch, rng)
    row = {"ink": style.ink, "ok": False}
    try:
        result = preprocess(photo)
    except PaperNotFound:
        return row
    row["ok"] = True
    frame = PageFrame(info, result.page.shape[1] / sketch.shape[1], result.page.shape[0] / sketch.shape[0])
    t0 = time.perf_counter()
    det = detect(result.mask, separate=separate)
    row["time"] = time.perf_counter() - t0
    gt = ground_truth_in_page(pattern, frame)
    for kind, (attr, fn) in KINDS.items():
        preds, gts = getattr(det, attr), getattr(gt, attr)
        m, errs = _match(preds, gts, fn, frame.px_per_mm)
        row[kind] = {"tp": m, "pred": len(preds), "gt": len(gts), "errs": errs}
    ppm = frame.px_per_mm
    cutoff = DRAWABLE_RADIUS_FACTOR * det.stroke_width
    gt_arcs = [a for a in gt.arcs if a.radius >= cutoff]
    dont_care = [a for a in gt.arcs if a.radius < cutoff]
    m, errs = _match(det.arcs, gt_arcs, _arc_match, ppm)
    # predicted arcs not matched to a drawable arc but sitting on a don't-care one are ignored
    pairs = sorted((e, i, j) for i, p in enumerate(det.arcs) for j, g in enumerate(gt_arcs)
                   if (e := _arc_match(p, g, ppm)) is not None)
    used = set()
    used_g = set()
    for _, i, j in pairs:
        if i not in used and j not in used_g:
            used.add(i)
            used_g.add(j)
    ignored = sum(1 for i, p in enumerate(det.arcs) if i not in used and any(
        math.dist(p.center, g.center) / ppm <= max(1.5, 0.3 * g.radius / ppm) for g in dont_care))
    row["arc"] = {"tp": m, "pred": len(det.arcs) - ignored, "gt": len(gt_arcs), "errs": errs,
                  "excluded": len(dont_care), "ignored": ignored}
    return row


def summarise(rows: list[dict]) -> str:
    ok = [r for r in rows if r["ok"]]
    lines = [f"samples: {len(rows)}   preprocessed: {len(ok)}"]
    lines.append(f"{'feature':<10} {'gt':>5} {'pred':>5} {'precision':>10} {'recall':>8} {'F1':>6} {'mean err mm':>12}")
    for kind in KINDS:
        tp = sum(r[kind]["tp"] for r in ok)
        pred = sum(r[kind]["pred"] for r in ok)
        gt = sum(r[kind]["gt"] for r in ok)
        errs = [e for r in ok for e in r[kind]["errs"]]
        p = tp / pred if pred else float("nan")
        rc = tp / gt if gt else float("nan")
        f1 = 2 * p * rc / (p + rc) if pred and gt and (p + rc) else float("nan")
        lines.append(f"{kind:<10} {gt:>5} {pred:>5} {p:>10.3f} {rc:>8.3f} {f1:>6.3f} "
                     f"{(np.mean(errs) if errs else float('nan')):>12.3f}")
    by_ink = defaultdict(lambda: [0, 0, 0])
    for r in ok:
        for kind in KINDS:
            by_ink[r["ink"]][0] += r[kind]["tp"]
            by_ink[r["ink"]][1] += r[kind]["pred"]
            by_ink[r["ink"]][2] += r[kind]["gt"]
    lines.append("all features by ink:")
    for ink, (tp, pred, gt) in sorted(by_ink.items()):
        lines.append(f"  {ink:<8} precision {tp / max(pred, 1):.3f}  recall {tp / max(gt, 1):.3f}")
    arc_gt = sum(r["arc"]["gt"] for r in ok)
    arc_pred = sum(r["arc"]["pred"] for r in ok)
    excl = sum(r["arc"]["excluded"] for r in ok)
    ign = sum(r["arc"]["ignored"] for r in ok)
    if arc_gt or excl:
        tp = sum(r["arc"]["tp"] for r in ok)
        errs = [e for r in ok for e in r["arc"]["errs"]]
        p = tp / arc_pred if arc_pred else float("nan")
        rc = tp / arc_gt if arc_gt else float("nan")
        f1 = 2 * p * rc / (p + rc) if arc_pred and arc_gt and (p + rc) else float("nan")
        lines.append(f"{'arc':<10} {arc_gt:>5} {arc_pred:>5} {p:>10.3f} {rc:>8.3f} {f1:>6.3f} "
                     f"{(np.mean(errs) if errs else float('nan')):>12.3f}")
        lines.append(f"arcs: {excl} ground-truth arcs with radius < {DRAWABLE_RADIUS_FACTOR:g} x stroke width "
                     f"excluded (don't care); {ign} predicted arcs on them ignored")
    else:
        lines.append(f"arcs: no ground-truth arcs; predicted {arc_pred} "
                     f"({arc_pred / max(len(ok), 1):.3f} false positives per drawing)")
    times = [r["time"] for r in ok]
    lines.append(f"mean detect() time per drawing: {np.mean(times) * 1000:.0f} ms")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark feature detection on synthetic photos.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--final-test", action="store_true", help="run a frozen final-test block (milestones only; see docs/EVALUATION_LOG.md)")
    parser.add_argument("--shapes", choices=("classic", "varied", "annotated"), default="classic")
    sep = parser.add_mutually_exclusive_group()
    sep.add_argument("--separate", dest="separate", action="store_true", default=None,
                     help="force experimental annotation separation on")
    sep.add_argument("--no-separate", dest="separate", action="store_false",
                     help="detect on all ink (no annotation separation)")
    args = parser.parse_args(argv)
    check_seed(args.seed, args.final_test)
    separate = (args.shapes == "annotated") if args.separate is None else args.separate
    print(summarise([score_sample(args.seed, i, args.shapes, separate) for i in range(args.n)]))


if __name__ == "__main__":
    main()
