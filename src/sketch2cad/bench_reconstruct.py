"""End-to-end accuracy: synthetic photo -> DXF geometry, compared in mm.

The true outline width (and with ``--both`` also the height) is given to the
reconstruction, as a user would type it, so every other number measures what
the pipeline recovered by itself.

Shape-agnostic metrics (``--shapes classic`` is the original rectangle-only
generator, ``--shapes varied`` is L/T/U/notch/tab outlines with chamfers,
fillets and rectangular cutouts):

* **outline IoU**: intersection over union of the reconstructed and true outline
  polygons (arcs sampled), both placed with their bounding-box corner at the
  origin. Reported as mean, median, and the 10th percentile (the worst decile;
  for IoU the low tail is the interesting one).
* **outline Hausdorff**: symmetric Hausdorff distance in mm between the two
  outlines (median / p90).
* **outline topology right**: same number of lines and of arcs in the boundary
  after treating ground-truth chamfers and fillets smaller than the *drawable
  threshold* as sharp corners. The threshold is two stroke widths in mm at that
  drawing's scale (the stroke width in px is measured by the detector; the scale
  is the reconstruction's px/mm): a corner feature thinner than two pen strokes
  cannot be drawn, so the ground truth is not penalised when it is missing.
  The chamfer size is its leg length (length / sqrt 2), the fillet size its radius.
* **cutouts** (rectangular, not slots): matched by polygon centroid within 2 mm;
  count right, and the relative area error of the matched ones.
* hole centre / diameter, slot, bend position errors, feature counts as before.
* **fully correct**: outline topology right, outline Hausdorff and every hole /
  slot / bend / cutout position within 1 mm, hole diameters exact, and every
  feature count right. ``fully correct (legacy)`` is the old definition (height
  error only instead of topology + Hausdorff) so classic numbers stay comparable
  with ``docs/reconstruct_baseline.txt``.

Command line::

    python -m sketch2cad.bench_reconstruct --n 100 --both
    python -m sketch2cad.bench_reconstruct --n 100 --shapes varied --both
    python -m sketch2cad.bench_reconstruct --gt-driven --n 200 --seed 3100

``--gt-driven`` isolates reconstruction from detection: it feeds ``reconstruct``
Detections derived from the ground truth (``bench_detect.ground_truth_in_page``) with endpoint noise, for varied patterns with
width and height given. A drawing passes if the outline topology is right, every
vertex of the outline and of every cutout is within 0.5 mm of the (sharpened)
ground truth, and all cutouts are found.
"""

from __future__ import annotations

import argparse
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .bench_detect import PageFrame, ground_truth_in_page
from .camera import photograph
from .detect import Detections, detect
from .geometry import Arc, FlatPattern, Line, Loop, Point
from .preprocess import PaperNotFound, preprocess
from .primitives import ArcSegment, Segment
from .reconstruct import ReconstructOptions, reconstruct
from .render import make_render_info
from .sketchify import sketchify
from .synthetic import GeneratorConfig, generate_pattern
from .evalset import check_seed

POS_TOL = 1.0  # mm, "correct" position
CUTOUT_MATCH = 2.0  # mm, centroid distance to match a cutout
VERTEX_TOL = 0.5  # mm, GT-driven acceptance: every vertex within this


# --------------------------------------------------------------------------- #
# Geometry metrics
# --------------------------------------------------------------------------- #


def _loop_polygon(loop: Loop, arc_samples: int = 64) -> np.ndarray:
    return np.array([[p.x, p.y] for p in loop.ordered_points(arc_samples=arc_samples)])


def _extent(p: FlatPattern) -> tuple[float, float]:
    poly = _loop_polygon(p.boundary)
    return float(np.ptp(poly[:, 0])), float(np.ptp(poly[:, 1]))


def _is_slot(loop: Loop) -> bool:
    return sum(isinstance(s, Arc) for s in loop.segments) == 2


def _slot_params(loop) -> tuple[float, float, float, float]:
    arcs = [s for s in loop.segments if isinstance(s, Arc)]
    c0, c1 = arcs[0].center, arcs[1].center
    r = arcs[0].radius
    return (c0.x + c1.x) / 2, (c0.y + c1.y) / 2, c0.distance_to(c1) + 2 * r, 2 * r


def _centroid_area(poly: np.ndarray) -> tuple[tuple[float, float], float]:
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2
    if abs(a) < 1e-12:
        return (float(x.mean()), float(y.mean())), 0.0
    return (float(((x + x1) * cr).sum() / (6 * a)), float(((y + y1) * cr).sum() / (6 * a))), abs(float(a))


def outline_iou(a: np.ndarray, b: np.ndarray, px_per_mm: float = 5.0) -> float:
    """IoU of two polygons (mm), each translated so its bounding-box corner is the origin."""
    a = a - a.min(axis=0)
    b = b - b.min(axis=0)
    size = np.ceil(np.maximum(a.max(axis=0), b.max(axis=0)) * px_per_mm).astype(int) + 3
    shift = 4

    def mask(poly):
        m = np.zeros((size[1], size[0]), np.uint8)
        pts = np.round(poly * px_per_mm * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(m, [pts], 1, cv2.LINE_8, shift)
        return m

    ma, mb = mask(a), mask(b)
    union = int(np.count_nonzero(ma | mb))
    return float(np.count_nonzero(ma & mb)) / union if union else 0.0


def _densify(poly: np.ndarray, step: float = 0.25) -> np.ndarray:
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        n = max(1, int(math.ceil(float(np.hypot(*(q - p))) / step)))
        out.append(p + (q - p) * (np.arange(n)[:, None] / n))
    return np.concatenate(out)


def outline_hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Hausdorff distance (mm) between two polygon outlines (bounding-box corners aligned)."""
    a = _densify(a - a.min(axis=0))
    b = _densify(b - b.min(axis=0))
    return float(max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max()))


def _line_intersection(p0, p1, q0, q1) -> np.ndarray | None:
    r, s = p1 - p0, q1 - q0
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    t = ((q0 - p0)[0] * s[1] - (q0 - p0)[1] * s[0]) / den
    return p0 + t * r


def sharpened_segments(loop: Loop, threshold_mm: float) -> list[tuple]:
    """Loop segments with corner features below the drawable threshold turned into sharp corners.

    Returns ``[("line", p, q) | ("arc", Arc)]``. A feature is a chamfer (a line that is neither
    horizontal nor vertical; size = leg = length / sqrt 2) or a fillet (any arc; size = radius).
    """
    items: list[list] = []
    for s in loop.segments:
        if isinstance(s, Arc):
            items.append(["arc", s, s.radius])
        else:
            p, q = np.array([s.start.x, s.start.y]), np.array([s.end.x, s.end.y])
            slanted = abs(q[0] - p[0]) > 1e-6 and abs(q[1] - p[1]) > 1e-6
            items.append(["line", p, q, s.length / math.sqrt(2) if slanted else None])
    i = 0
    while i < len(items):
        it = items[i]
        size = it[2] if it[0] == "arc" else it[3]
        if size is not None and size < threshold_mm and len(items) > 3:
            a, b = items[i - 1], items[(i + 1) % len(items)]
            if a[0] == "line" and b[0] == "line":
                corner = _line_intersection(a[1], a[2], b[1], b[2])
                if corner is not None:
                    a[2], b[1] = corner, corner
                    del items[i]
                    i = max(i - 1, 0)
                    continue
        i += 1
    return [(it[0], it[1], it[2]) if it[0] == "line" else ("arc", it[1]) for it in items]


def _vertices(items: list[tuple]) -> np.ndarray:
    pts = []
    for it in items:
        if it[0] == "line":
            pts += [it[1], it[2]]
        else:
            pts += [np.array([it[1].start.x, it[1].start.y]), np.array([it[1].end.x, it[1].end.y])]
    return np.array(pts)


def _loop_vertices(loop: Loop) -> np.ndarray:
    return _vertices([("line", np.array([s.start.x, s.start.y]), np.array([s.end.x, s.end.y]))
                      if isinstance(s, Line) else ("arc", s) for s in loop.segments])


def _vertex_error(gt_vertices: np.ndarray, got_vertices: np.ndarray) -> float:
    """Largest distance from any vertex of one set to the nearest vertex of the other."""
    return float(max(cKDTree(got_vertices).query(gt_vertices)[0].max(),
                     cKDTree(gt_vertices).query(got_vertices)[0].max()))


def _counts(items: list[tuple]) -> tuple[int, int]:
    return sum(it[0] == "line" for it in items), sum(it[0] == "arc" for it in items)


def _match_points(gt: list[tuple], got: list[tuple], max_d: float = 5.0) -> list[tuple[int, int, float]]:
    pairs = sorted((math.dist(g[:2], q[:2]), i, j) for i, g in enumerate(gt) for j, q in enumerate(got))
    used_g, used_q, out = set(), set(), []
    for d, i, j in pairs:
        if d <= max_d and i not in used_g and j not in used_q:
            used_g.add(i)
            used_q.add(j)
            out.append((i, j, d))
    return out


def _match_cutouts(gt: FlatPattern, got: FlatPattern, threshold_mm: float) -> dict:
    """Rectangular (non-slot) cutouts matched by centroid; area error and vertex error of the matches."""
    g_loops = [c for c in gt.cutouts if not _is_slot(c)]
    q_loops = [c for c in got.cutouts if not _is_slot(c)]
    gi = [(*_centroid_area(_loop_polygon(c, 32))[0], c) for c in g_loops]
    qi = [(*_centroid_area(_loop_polygon(c, 32))[0], c) for c in q_loops]
    m = _match_points([g[:2] for g in gi], [q[:2] for q in qi], CUTOUT_MATCH)
    area_err, centre_err, vert_err = [], [], []
    for i, j, d in m:
        ga = _centroid_area(_loop_polygon(gi[i][2], 32))[1]
        qa = _centroid_area(_loop_polygon(qi[j][2], 32))[1]
        area_err.append(abs(qa - ga) / ga if ga else 0.0)
        centre_err.append(d)
        vert_err.append(_vertex_error(_vertices(sharpened_segments(gi[i][2], threshold_mm)),
                                      _loop_vertices(qi[j][2])))
    return {"cutouts": (len(g_loops), len(q_loops), len(m)), "cutout_area_err": area_err,
            "cutout_center_err": centre_err, "cutout_vertex_err": vert_err}


def score_patterns(gt: FlatPattern, got: FlatPattern, stroke_px: float, ppm: float, both: bool,
                   given: tuple[float, float] | None = None) -> dict:
    """Metrics of one reconstruction against its ground truth (all in mm)."""
    row: dict = {}
    thr = 2.0 * stroke_px / ppm if ppm > 0 else 0.0
    width, height = given if given else _extent(gt)
    gw, gh = _extent(got)
    row["height_err"] = abs(gh - height)
    row["drawable_threshold_mm"] = thr

    gpoly, qpoly = _loop_polygon(gt.boundary), _loop_polygon(got.boundary)
    row["iou"] = outline_iou(gpoly, qpoly)
    row["hausdorff"] = outline_hausdorff(gpoly, qpoly)
    gsharp = sharpened_segments(gt.boundary, thr)
    row["topology_ok"] = _counts(gsharp) == _counts(
        [("line",) if isinstance(s, Line) else ("arc",) for s in got.boundary.segments])
    row["outline_vertex_err"] = _vertex_error(_vertices(gsharp), _loop_vertices(got.boundary))

    gh_ = [(h.center.x, h.center.y, h.diameter) for h in gt.holes]
    qh_ = [(h.center.x, h.center.y, h.diameter) for h in got.holes]
    m = _match_points(gh_, qh_)
    row["hole_center_err"] = [d for _, _, d in m]
    row["hole_dia_err"] = [qh_[j][2] - gh_[i][2] for i, j, _ in m]
    row["holes"] = (len(gh_), len(qh_), len(m))

    gs = [_slot_params(c) for c in gt.cutouts if _is_slot(c)]
    qs = [_slot_params(c) for c in got.cutouts if _is_slot(c)]
    ms = _match_points(gs, qs)
    row["slot_center_err"] = [d for _, _, d in ms]
    row["slot_len_err"] = [qs[j][2] - gs[i][2] for i, j, _ in ms]
    row["slot_wid_err"] = [qs[j][3] - gs[i][3] for i, j, _ in ms]
    row["slots"] = (len(gs), len(qs), len(ms))

    row.update(_match_cutouts(gt, got, thr))

    def bend_key(b):  # position across the bend: y for horizontal bends, x for vertical
        horiz = abs(b.end.y - b.start.y) < abs(b.end.x - b.start.x)
        return ("h", b.start.y) if horiz else ("v", b.start.x)

    gb = [bend_key(b) for b in gt.bends]
    qb = [bend_key(b) for b in got.bends]
    errs, used = [], set()
    for k, pos in gb:
        cands = [(abs(pos - qpos), j) for j, (qk, qpos) in enumerate(qb) if qk == k and j not in used]
        if cands and min(cands)[0] <= 5.0:
            d, j = min(cands)
            used.add(j)
            errs.append(d)
    row["bend_err"] = errs
    row["bends"] = (len(gb), len(qb), len(errs))

    counts_ok = all(row[k][0] == row[k][1] == row[k][2] for k in ("holes", "slots", "bends"))
    row["counts_ok"] = counts_ok
    cutouts_ok = row["cutouts"][0] == row["cutouts"][1] == row["cutouts"][2]
    row["cutouts_ok"] = cutouts_ok
    positions_ok = (
        all(e <= POS_TOL for e in row["hole_center_err"] + row["slot_center_err"] + row["bend_err"]
            + row["cutout_center_err"])
        and all(abs(e) < 1e-9 for e in row["hole_dia_err"])
    )
    row["fully_correct_legacy"] = counts_ok and row["height_err"] <= POS_TOL and positions_ok
    row["fully_correct"] = (counts_ok and cutouts_ok and row["topology_ok"] and row["hausdorff"] <= POS_TOL
                            and positions_ok)
    # EXTRA column (option B, never replaces the headline): same test, but the outline is compared with the ground
    # truth whose sub-drawable corner features are made sharp (as the topology test already does).
    try:
        pts = Loop([Line(Point(float(it[1][0]), float(it[1][1])), Point(float(it[2][0]), float(it[2][1])))
                    if it[0] == "line" else it[1] for it in gsharp]).ordered_points(arc_samples=64, tol=1e-2)
        spoly = np.array([[q.x, q.y] for q in pts])
        row["hausdorff_sharpened"] = outline_hausdorff(spoly, qpoly)
    except ValueError:
        row["hausdorff_sharpened"] = row["hausdorff"]
    row["fully_correct_sharpened"] = (counts_ok and cutouts_ok and row["topology_ok"]
                                      and row["hausdorff_sharpened"] <= POS_TOL and positions_ok)
    return row


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #


def make_sample(seed: int, i: int, shapes: str = "classic"):
    """Generate one synthetic photo and run the front end.

    Returns ``(gt, det, page_shape, ink)``, or ``None`` if the page was not found.
    """
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, GeneratorConfig.varied() if shapes == "varied" else None)
    info = make_render_info(gt, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, style = sketchify(gt, info, rng)
    photo, _, _ = photograph(sketch, rng)
    try:
        pre = preprocess(photo)
    except PaperNotFound:
        return None
    return gt, detect(pre.mask), pre.page.shape, style.ink


def score_detections(gt: FlatPattern, det: Detections, page_shape, ink: str, both: bool = False) -> dict:
    row: dict = {"ok": False, "ink": ink}
    width, height = _extent(gt)
    opts = ReconstructOptions(width_mm=width, height_mm=height if both else None, thickness=gt.thickness)
    rec = reconstruct(det, page_shape, opts)
    if rec.pattern is None:
        return row
    assert not rec.pattern.validate(), "reconstruct returned an invalid pattern"
    row["ok"] = True
    row["fallback"] = rec.used_fallback
    row.update(score_patterns(gt, rec.pattern, det.stroke_width, rec.px_per_mm, both))
    return row


def score_sample(seed: int, i: int, both: bool = False, shapes: str = "classic") -> dict:
    sample = make_sample(seed, i, shapes)
    if sample is None:
        return {"ok": False, "ink": "?"}
    gt, det, page_shape, ink = sample
    return score_detections(gt, det, page_shape, ink, both)


# --------------------------------------------------------------------------- #
# Ground-truth-driven check (reconstruction without detection)
# --------------------------------------------------------------------------- #


def gt_detections(pattern: FlatPattern, rng: np.random.Generator, noise_px: float = 3.0, px_per_mm: float = 4.0,
                  stroke_px: float = 3.5) -> tuple[Detections, tuple[int, int]]:
    """Detections derived from the ground truth, with endpoint noise.

    Boundary and rectangular-cutout lines and arcs, bend lines, holes and slots come from
    ``bench_detect.ground_truth_in_page`` (which includes the rectangular cutouts' lines and arcs). Every line
    and bend endpoint moves by Gaussian noise per coordinate with sigma ``noise_px / 3`` (so
    ``noise_px`` is the 3-sigma bound, and noise is clipped at it); arc centres and radii by half of
    that, arc angles by up to 1 degree, hole centres by half of it. Returns the
    detections and the page shape.
    """
    info = make_render_info(pattern, px_per_mm, margin_mm=20.0)
    frame = PageFrame(info, 1.0, 1.0)
    det = ground_truth_in_page(pattern, frame)

    def noise(s: float) -> float:  # Gaussian with sigma = s / 3, never beyond +-s
        return float(np.clip(rng.normal(0.0, s / 3.0), -s, s)) if s > 0 else 0.0

    def jit(p, s=noise_px):
        return (p[0] + noise(s), p[1] + noise(s))

    det.cut_lines = [Segment(jit(s.p0), jit(s.p1)) for s in det.cut_lines]
    det.bend_lines = [Segment(jit(s.p0), jit(s.p1)) for s in det.bend_lines]
    det.arcs = [ArcSegment(jit(a.center, noise_px / 2), a.radius + noise(noise_px / 2),
                           (a.start_deg + noise(1.0)) % 360.0,
                           (a.end_deg + noise(1.0)) % 360.0) for a in det.arcs]
    for c in det.holes:
        c.center = jit(c.center, noise_px / 2)
    pts = np.array([p for s in det.cut_lines for p in (s.p0, s.p1)])
    det.stroke_width = stroke_px
    det.drawing_size = float(np.hypot(*(pts.max(axis=0) - pts.min(axis=0))))
    return det, (info.height_px, info.width_px)


def score_gt_driven(seed: int, i: int, noise_px: float = 3.0, stroke_px: float = 3.5) -> dict:
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, GeneratorConfig.varied())
    det, shape = gt_detections(gt, rng, noise_px, stroke_px=stroke_px)
    width, height = _extent(gt)
    rec = reconstruct(det, shape, ReconstructOptions(width_mm=width, height_mm=height, thickness=gt.thickness))
    row: dict = {"ok": rec.pattern is not None, "shape": gt.metadata.get("shape", "rectangle"), "pass": False}
    if rec.pattern is None:
        return row
    assert not rec.pattern.validate(), "reconstruct returned an invalid pattern"
    row["fallback"] = rec.used_fallback
    s = score_patterns(gt, rec.pattern, det.stroke_width, rec.px_per_mm, True, (width, height))
    row.update({k: s[k] for k in ("topology_ok", "outline_vertex_err", "iou", "hausdorff", "cutouts", "cutout_vertex_err",
                                  "holes", "slots", "bends")})
    vertex_ok = (row["outline_vertex_err"] <= VERTEX_TOL + 1e-6
                 and all(e <= VERTEX_TOL + 1e-6 for e in s["cutout_vertex_err"]))
    cutouts_ok = s["cutouts"][0] == s["cutouts"][1] == s["cutouts"][2]
    row["pass"] = bool(row["topology_ok"] and vertex_ok and cutouts_ok)
    row["cause"] = None if row["pass"] else _failure_cause(gt, row, s, cutouts_ok)
    return row


def _failure_cause(gt: FlatPattern, row: dict, s: dict, cutouts_ok: bool) -> str:
    """Why a GT-driven drawing failed. A corner feature (chamfer leg or fillet radius, of the outline or a
    cutout) is "near the threshold" when it is within 0.3 mm of the drawable threshold."""
    thr = s["drawable_threshold_mm"]
    sizes = [a.radius for loop in [gt.boundary] + gt.cutouts if loop is gt.boundary or not _is_slot(loop)
             for a in loop.segments if isinstance(a, Arc)]
    sizes += [seg.length / math.sqrt(2) for seg in gt.boundary.segments if isinstance(seg, Line)
              and abs(seg.end.x - seg.start.x) > 1e-6 and abs(seg.end.y - seg.start.y) > 1e-6]
    near = any(abs(z - thr) <= 0.3 for z in sizes)
    small = any(0 < z < thr - 0.3 for z in sizes)
    worst = max([row["outline_vertex_err"]] + list(s["cutout_vertex_err"]))
    if not row["topology_ok"]:
        if near:
            return "topology wrong: corner feature within 0.3 mm of the drawable threshold (ambiguous)"
        return "topology wrong: smaller corner feature kept" if small else "topology wrong: other"
    if not cutouts_ok:
        return "cutout not found"
    if worst > 1.0:
        return ("vertex > 1 mm: corner feature near the threshold" if near
                else "vertex > 1 mm: edge noise beyond one grid cell")
    return "vertex 0.5-1 mm: grid rounding (edge and extent noise)"


def summarise_gt_driven(rows: list[dict], noise_px: float) -> str:
    ok = [r for r in rows if r["ok"]]
    out = [f"GT-driven reconstruction (endpoint noise 3-sigma bound +-{noise_px:g} px, width+height given)",
           f"drawings: {len(rows)}   reconstructed: {len(ok)}   via convex fallback: {sum(r.get('fallback', False) for r in ok)}",
           f"{'pass (topology + every vertex <= 0.5 mm + cutouts)':<52} {100 * np.mean([r['pass'] for r in rows]):.1f}%",
           f"{'  topology right':<52} {100 * np.mean([r.get('topology_ok', False) for r in rows]):.1f}%",
           f"{'  worst vertex error median / p90 / max (mm)':<52} "
           + " / ".join(f"{f(np.array([r['outline_vertex_err'] for r in ok])):.2f}"
                        for f in (np.median, lambda v: np.percentile(v, 90), np.max)),
           f"{'  outline IoU median / p10':<52} {np.median([r['iou'] for r in ok]):.4f} / "
           f"{np.percentile([r['iou'] for r in ok], 10):.4f}"]
    by_shape: dict[str, list[bool]] = {}
    for r in rows:
        by_shape.setdefault(r["shape"], []).append(r["pass"])
    causes: dict[str, int] = {}
    for r in rows:
        if r.get("cause"):
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
        elif not r["ok"]:
            causes["no pattern"] = causes.get("no pattern", 0) + 1
    out.append("failures by cause: " + ("none" if not causes else "; ".join(
        f"{v} x {k}" for k, v in sorted(causes.items(), key=lambda kv: -kv[1]))))
    out.append("pass by outline family: " + "  ".join(f"{k} {100 * np.mean(v):.0f}% (n={len(v)})"
                                                      for k, v in sorted(by_shape.items())))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def summarise(rows: list[dict]) -> str:
    ok = [r for r in rows if r["ok"]]
    out = [f"drawings: {len(rows)}   reconstructed: {len(ok)}   valid pattern: {100 * len(ok) / max(len(rows), 1):.1f}%"
           f"   via convex fallback: {sum(r.get('fallback', False) for r in ok)}"]

    def stat(name, values, unit="mm"):
        v = np.array(values, float)
        if len(v) == 0:
            return f"{name:<22} (none)"
        return (f"{name:<22} mean {np.mean(np.abs(v)):.2f} {unit}   median {np.median(np.abs(v)):.2f}   "
                f"p90 {np.percentile(np.abs(v), 90):.2f}   bias {np.mean(v):+.2f}")

    if ok:
        iou = np.array([r["iou"] for r in ok])
        out.append(f"{'outline IoU':<22} mean {iou.mean():.4f}   median {np.median(iou):.4f}   "
                   f"p10 {np.percentile(iou, 10):.4f}   min {iou.min():.4f}")
        out.append(stat("outline Hausdorff", [r["hausdorff"] for r in ok]))
        out.append(f"{'outline topology right':<22} {100 * np.mean([r['topology_ok'] for r in ok]):.1f}% of drawings "
                   f"(corner features under 2 stroke widths ignored; median threshold "
                   f"{np.median([r['drawable_threshold_mm'] for r in ok]):.2f} mm)")
    out.append(stat("outline height error", [r["height_err"] for r in ok]))
    out.append(stat("hole centre error", [e for r in ok for e in r["hole_center_err"]]))
    dia = [e for r in ok for e in r["hole_dia_err"]]
    out.append(stat("hole diameter error", dia))
    if dia:
        out.append(f"{'hole diameter exact':<22} {100 * np.mean(np.abs(dia) < 1e-9):.1f}%")
    out.append(stat("slot centre error", [e for r in ok for e in r["slot_center_err"]]))
    out.append(stat("slot length error", [e for r in ok for e in r["slot_len_err"]]))
    out.append(stat("slot width error", [e for r in ok for e in r["slot_wid_err"]]))
    out.append(stat("bend position error", [e for r in ok for e in r["bend_err"]]))
    out.append(stat("cutout centre error", [e for r in ok for e in r["cutout_center_err"]]))
    out.append(stat("cutout area error", [100 * e for r in ok for e in r["cutout_area_err"]], "%"))
    for k in ("holes", "slots", "bends", "cutouts"):
        g = sum(r[k][0] for r in ok)
        q = sum(r[k][1] for r in ok)
        m = sum(r[k][2] for r in ok)
        out.append(f"{k:<22} true {g}  found {q}  matched {m}")
    if ok:
        out.append(f"{'feature counts right':<22} {100 * np.mean([r['counts_ok'] for r in ok]):.1f}% of drawings (holes, slots, bends)")
        out.append(f"{'cutout count right':<22} {100 * np.mean([r['cutouts_ok'] for r in ok]):.1f}% of drawings")
        out.append(f"{'fully correct':<22} {100 * np.mean([r['fully_correct'] for r in ok]):.1f}% of drawings "
                   f"(topology right, outline + positions within {POS_TOL:g} mm, diameters exact, all counts right)")
        out.append(f"{'fully correct (legacy)':<22} {100 * np.mean([r['fully_correct_legacy'] for r in ok]):.1f}% of drawings "
                   f"(old definition: counts right, height within {POS_TOL:g} mm, positions, diameters)")
        out.append(f"{'fully correct (B, extra)':<22} {100 * np.mean([r['fully_correct_sharpened'] for r in ok]):.1f}% of drawings "
                   f"(EXTRA, not the headline: outline tested against the ground truth with sub-drawable corners made sharp)")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="End-to-end reconstruction accuracy on synthetic photos.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--final-test", action="store_true", help="run a frozen final-test block (milestones only; see docs/EVALUATION_LOG.md)")
    parser.add_argument("--both", action="store_true", help="give both width and height (default: width only)")
    parser.add_argument("--shapes", choices=("classic", "varied"), default="classic",
                        help="classic: rectangles only; varied: L/T/U/notch/tab outlines, chamfers, fillets, cutouts")
    parser.add_argument("--gt-driven", action="store_true",
                        help="feed reconstruct() noisy ground-truth detections instead of detecting (varied shapes)")
    parser.add_argument("--noise-px", type=float, default=3.0, help="endpoint noise for --gt-driven (default 3 px)")
    parser.add_argument("--stroke-px", type=float, default=3.5, help="pen width for --gt-driven (default 3.5 px at 4 px/mm)")
    args = parser.parse_args(argv)
    check_seed(args.seed, args.final_test)
    if args.gt_driven:
        print(summarise_gt_driven([score_gt_driven(args.seed, i, args.noise_px, args.stroke_px) for i in range(args.n)], args.noise_px))
        return
    print(summarise([score_sample(args.seed, i, args.both, args.shapes) for i in range(args.n)]))


if __name__ == "__main__":
    main()
