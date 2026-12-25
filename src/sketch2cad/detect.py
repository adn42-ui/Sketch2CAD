"""Detection of sheet-metal features in an ink mask (orchestrator and facade).

Input: the binary ink mask of a rectified page (from ``preprocess``).
Output: ``Detections`` in page pixels:

* ``holes``      circles (centre, radius)
* ``slots``      obround slots (centre, length, width, angle)
* ``bend_lines`` dashed lines (two endpoints)
* ``cut_lines``  solid straight lines (two endpoints)
* ``arcs``       circular arcs: curved edges and corner fillets
                 (``ArcSegment``, angle convention documented in ``primitives``)

The page scale in mm is not known at this stage, so every threshold is
relative to two measured quantities: the stroke width and the size of the
drawing.

The work is split over three modules:

* ``ink.classical`` decides what each ink component is (hole / slot / dash /
  solid linework) and groups dashes into bend lines.
* ``primitives`` fits geometry (circles, lines, ...) and extracts straight
  cut lines from the solid linework by sequential RANSAC.
* this module wires them together (``detect``), holds ``Detections`` and
  ``draw_detections``, and re-exports the public names that other modules
  import from here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .ink.classes import BEND, CUT, InkClasses, TextBox
from .ink.classical import classify_ink, separate_annotations
from .primitives import (  # noqa: F401  (re-exported for compatibility)
    ArcSegment,
    Circle,
    Segment,
    Slot,
    estimate_stroke_width,
    extend_over_pen_skips,
    extend_to_cut_lines,
    fit_circle,
    find_arcs,
    gap_is_occupied,
    fit_line,
    merge_collinear,
    near_segments,
    ransac_segments,
    recover_short_segments,
    recover_corner_fillets,
    refit_corner_arcs,
    skeleton_points,
    snap_lines_to_arcs,
)


@dataclass
class Detections:
    cut_lines: list[Segment] = field(default_factory=list)
    bend_lines: list[Segment] = field(default_factory=list)
    holes: list[Circle] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    arcs: list[ArcSegment] = field(default_factory=list)
    stroke_width: float = 0.0
    drawing_size: float = 0.0
    #: Word boxes of the handwritten text found among the ink (page px; see ``ink.classes.TextBox``).
    text_boxes: list[TextBox] = field(default_factory=list)
    #: Per-pixel ink classes (cut / bend / dimension / text) behind the detections; None without separation.
    ink_classes: InkClasses | None = None


def detect(mask: np.ndarray, seed: int = 0, separate: bool = False, corner_fillets: bool = False) -> Detections:
    """Detect holes, slots, bend lines and cut lines in an ink mask (255 = ink).

    With ``separate=True`` (experimental, off by default: WP8 has not met its acceptance targets and
    it can still change results on some drawings without annotations) the annotations (dimension
    graphics and handwritten text) are first
    taken out of the ink (``ink.classical.separate_annotations``) and only the part ink is analysed;
    ``Detections.text_boxes`` and ``ink_classes`` report what was taken out. A drawing without
    annotations goes through unchanged.

    ``corner_fillets=True`` (opt-in, off by default; docs/corners_holes.md) also looks for small fillets and chamfers
    (3 stroke widths and up) at gaps between two lines. On development seeds it gained a little on the photo
    chain without annotations but lowered the outline topology rate on rectangles, so it is not the default.
    """
    binary = (mask > 0).astype(np.uint8)
    out = Detections()
    if not binary.any():
        return out
    w = estimate_stroke_width(binary)
    ys, xs = np.nonzero(binary)
    size = float(math.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    full_bends: list[Segment] = []
    if separate:
        classes = separate_annotations(binary, w, size)
        out.ink_classes, out.text_boxes = classes, classes.text_boxes
        if (classes.labels > CUT).any() and (classes.labels == CUT).any():  # something was taken out
            full_bends = _protect_bend_dashes(classes, binary, w, size)
            binary = classes.part_ink()
            ys, xs = np.nonzero(binary)
            size = float(math.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    out.stroke_width, out.drawing_size = w, size

    routing = classify_ink(binary, w, size)
    out.holes, out.slots, out.bend_lines = routing.holes, routing.slots, routing.bend_lines
    if full_bends:  # bend lines are found on the full ink: separation never costs a bend line
        out.bend_lines = full_bends
    solid_mask = routing.solid_mask
    if out.ink_classes is not None and out.bend_lines:
        _mark_bends(out.ink_classes, out.bend_lines, w, binary)

    pts = skeleton_points(solid_mask)
    if len(pts) and out.bend_lines:
        # Stray dashes along a bend line (including end dashes touching the
        # outline) belong to it, not to the cut geometry. The small notch this
        # leaves where the bend meets the outline is bridged by edge merging.
        ext = 0.06 * size
        stretched = []
        for b in out.bend_lines:
            d = np.subtract(b.p1, b.p0) / max(b.length, 1e-9)
            stretched.append(Segment(tuple(np.array(b.p0) - d * ext), tuple(np.array(b.p1) + d * ext)))
        pts = pts[~near_segments(pts, stretched, 1.5 * w + 0.005 * size)]
    if len(pts):
        # Arcs first, so straight-line RANSAC cannot swallow a corner fillet.
        # (Own rng: the line RANSAC sequence is unchanged on arc-free drawings.)
        out.arcs, pts = find_arcs(pts, w, size, np.random.default_rng([seed, 1]))
    short: list[Segment] = []
    if len(pts):
        segs = ransac_segments(pts, w, size, np.random.default_rng(seed))
        segs = extend_over_pen_skips(segs, pts, w, size)
        # Chamfers, notch and tab edges are shorter than the RANSAC minimum: they are
        # skeleton paths between the ends of the segments found so far.
        short = recover_short_segments(pts, segs, out.arcs, w, size) if segs else []
        out.cut_lines = merge_collinear(
            segs, w, size, veto=(lambda a, b: gap_is_occupied(a, b, short, w)) if short else None)
    out.cut_lines += short
    if out.arcs:
        # Corner fillets: radius from the circle tangent to both neighbouring lines
        # (robust for thick strokes); fillets too small to draw become sharp corners.
        out.cut_lines, out.arcs = refit_corner_arcs(out.cut_lines, out.arcs, binary, w, size)
    # Small fillets (and chamfers) that the free arc search cannot see leave a gap between two lines.
    if corner_fillets:
        out.cut_lines, out.arcs = recover_corner_fillets(out.cut_lines, out.arcs, binary, w, size)
    if out.arcs:
        out.cut_lines, out.arcs = snap_lines_to_arcs(out.cut_lines, out.arcs, w)
    # Bend lines run edge to edge: stretch each to the outline it crosses.
    out.bend_lines = [extend_to_cut_lines(b, out.cut_lines, 0.6 * size) for b in out.bend_lines]
    return out


def _protect_bend_dashes(classes: InkClasses, binary: np.ndarray, w: float, size: float) -> list[Segment]:
    """Dashes that classical routing groups into a bend line stay part ink: the separator may have taken
    some of them for text or dimension graphics. (The routing is run on the full ink only for drawings
    where the separator took something out.)"""
    pre = classify_ink(binary, w, size)
    if not pre.bend_lines:
        return []
    guard = np.zeros(binary.shape, np.uint8)
    thick = int(round(2 * (1.5 * w + 0.005 * size)))
    for b in pre.bend_lines:
        cv2.line(guard, (int(round(b.p0[0])), int(round(b.p0[1]))), (int(round(b.p1[0])), int(round(b.p1[1]))), 1, thick)
    back = (guard > 0) & (binary > 0) & (classes.labels > CUT)
    classes.labels[back] = CUT
    return pre.bend_lines


def _mark_bends(classes: InkClasses, bend_lines: list[Segment], w: float, part: np.ndarray) -> None:
    """Relabel the part ink that lies along detected bend lines as BEND."""
    band = np.zeros(part.shape, np.uint8)
    for b in bend_lines:
        cv2.line(band, (int(round(b.p0[0])), int(round(b.p0[1]))), (int(round(b.p1[0])), int(round(b.p1[1]))), 1,
                 max(1, int(round(1.5 * w))))
    classes.labels[(band > 0) & (classes.labels == CUT)] = BEND


def draw_detections(page: np.ndarray, det: Detections) -> np.ndarray:
    """Overlay: cut lines red, bend lines green, holes blue, slots magenta, arcs orange."""
    vis = page.copy() if page.ndim == 3 else cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    t = max(2, int(round(det.stroke_width)))

    def P(p):
        return (int(round(p[0])), int(round(p[1])))

    for s in det.cut_lines:
        cv2.line(vis, P(s.p0), P(s.p1), (0, 0, 230), t, cv2.LINE_AA)
    for s in det.bend_lines:
        cv2.line(vis, P(s.p0), P(s.p1), (0, 170, 0), t, cv2.LINE_AA)
    for c in det.holes:
        cv2.circle(vis, P(c.center), int(round(c.radius)), (230, 90, 0), t, cv2.LINE_AA)
    for s in det.slots:
        box = cv2.boxPoints(((s.center[0], s.center[1]), (s.length, s.width), s.angle_deg))
        cv2.polylines(vis, [box.astype(np.int32)], True, (200, 0, 200), t, cv2.LINE_AA)
    for a in det.arcs:
        cv2.ellipse(vis, P(a.center), (int(round(a.radius)),) * 2, 0, a.start_deg,
                    a.start_deg + a.sweep_deg, (0, 140, 255), t, cv2.LINE_AA)
    return vis
