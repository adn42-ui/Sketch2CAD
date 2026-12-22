"""Classical ink classification: decide what each ink component is.

Method, per connected component of the (pen-skip-bridged) ink mask:

1. A closed, round component is a **hole** (least-squares circle fit, small
   residual, stroke goes most of the way round).
2. A closed, elongated component with a stadium shape is a **slot**.
3. A short, straight component is a **dash** candidate; dashes that line up
   (same direction, same line, small gaps) are grouped into a **bend line**.
4. Everything else is solid linework and is returned as a mask for the
   primitive extraction stage (``primitives``).

Leftover solid pieces that lie close together are regrouped and tested
again as hole / slot, because a hole or slot drawn with strokes that do not
quite meet falls apart into several components.

Thresholds are relative to the stroke width ``w`` and the drawing size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..primitives import (
    Circle,
    Segment,
    Slot,
    angular_coverage,
    fit_circle,
    fit_line,
    merge_collinear,
    segment_from_points,
    skeleton_points,
    stadium_residual,
)


@dataclass
class InkRouting:
    """Result of routing ink components."""

    holes: list[Circle] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    bend_lines: list[Segment] = field(default_factory=list)
    solid_mask: np.ndarray | None = None  # uint8, 1 = solid linework left over


def _try_hole(pts: np.ndarray, w: float, size: float, comp: np.ndarray) -> Circle | None:
    if len(pts) < 12:
        return None
    cx, cy, r, rms = fit_circle(pts)
    # The ring only needs paper in the middle (radius above half a stroke).
    if not (0.6 * w <= r <= 0.15 * size):
        return None
    ix, iy = int(round(cx)), int(round(cy))
    if not (0 <= iy < comp.shape[0] and 0 <= ix < comp.shape[1]) or comp[iy, ix]:
        return None
    if rms > 0.08 * r + 0.35 * w:
        return None
    if angular_coverage(pts, cx, cy) < 0.75:
        return None
    return Circle((cx, cy), r)


#: Below this end radius (in stroke widths) a stroke hides the shape of the ends: no verdict, so
#: the candidate stays a slot (calibrated on the generator: rectangles start at about 2.5).
SLOT_VERDICT_R = 2.75


def _has_round_ends(pts: np.ndarray, center: np.ndarray, direction: np.ndarray, half: float,
                    radius: float, box: np.ndarray) -> bool:
    """Do the ends of a stadium candidate look semicircular rather than square?

    A rectangle, sharp or with small corner radii, has points beyond the
    semicircle (up to 0.41 r outside it) and its bounding-box corners lie on the
    ink; an obround's corners are empty (0.41 r from the nearest ink point).
    Two measures, both relative to the end radius ``r`` (calibrated on the
    synthetic generator: obrounds give p90 <= 0.08, corners >= 0.39; rectangles
    p90 >= 0.09 and corners <= 0.34 almost always):

    * p90 of the distance of the end-cap points from the end circles,
    * mean distance of the four bounding-box corners to the nearest ink point
      (the more telling of the two: 0.41 for an ideal obround, 0 for a sharp rectangle).
    """
    t = (pts - center) @ direction
    cap = np.abs(t) > half
    if cap.sum() < 4:
        return True
    ends = np.outer(np.sign(t[cap]) * half, direction) + center
    dev = np.abs(np.hypot(*(pts[cap] - ends).T) - radius)
    p90 = float(np.percentile(dev, 90)) / radius
    corner = float(np.mean([np.min(np.hypot(*(pts - b).T)) for b in box])) / radius
    return corner >= 0.40 or (corner >= 0.36 and p90 <= 0.2) or (p90 <= 0.1 and corner >= 0.3)


def _try_slot(pts: np.ndarray, w: float, size: float) -> Slot | None:
    if len(pts) < 20:
        return None
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts.astype(np.float32))
    length, width = max(rw, rh), min(rw, rh)
    if width < 1.2 * w or length > 0.4 * size or length / max(width, 1e-6) < 1.6:
        return None
    a = math.radians(ang if rw >= rh else ang + 90)
    direction = np.array([math.cos(a), math.sin(a)])
    center = np.array([cx, cy])
    radius = width / 2
    half = length / 2 - radius
    if stadium_residual(pts, center, half, radius, direction) > 0.1 * radius + 0.3 * w:
        return None
    if angular_coverage(pts, cx, cy) < 0.8:  # must be (nearly) closed
        return None
    if radius >= SLOT_VERDICT_R * w and not _has_round_ends(pts, np.array([cx, cy]), direction, half, radius, np.array(
            cv2.boxPoints(((cx, cy), (rw, rh), ang)))):
        # (A stroke that thick relative to the end radius hides the ends' shape: no verdict.)
        return None  # straight ends: a rectangular cutout, left to the line/arc path
    return Slot((float(cx), float(cy)), float(length), float(width), math.degrees(a) % 180.0)


def _dash_segment(pts: np.ndarray, w: float, size: float) -> Segment | None:
    if len(pts) < 2:
        return None
    seg = segment_from_points(pts)
    if not (1.5 * w <= seg.length <= 0.12 * size):
        return None
    c, d = fit_line(pts)
    off = np.abs((pts - c) @ np.array([-d[1], d[0]]))
    if off.max() > max(1.0, 0.6 * w) + 0.08 * seg.length:  # must be straight
        return None
    return seg


def _group_dashes(dashes: list[Segment], w: float, size: float, min_dashes: int = 3) -> tuple[list[Segment], list[int]]:
    """Chain collinear dashes into lines. Returns (bend lines, indices of dashes used)."""
    n = len(dashes)
    if n == 0:
        return [], []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dirs, mids = [], []
    for s in dashes:
        d = np.subtract(s.p1, s.p0)
        dirs.append(d / max(np.linalg.norm(d), 1e-9))
        mids.append(np.add(s.p0, s.p1) / 2)
    max_gap = 0.08 * size
    max_offset = max(2.0, 1.2 * w) + 0.004 * size
    for i in range(n):
        for j in range(i + 1, n):
            if abs(float(np.dot(dirs[i], dirs[j]))) < math.cos(math.radians(12)):
                continue
            d = dirs[i] if dashes[i].length >= dashes[j].length else dirs[j]
            rel = mids[j] - mids[i]
            if abs(rel[0] * d[1] - rel[1] * d[0]) > max_offset:
                continue
            along = abs(float(rel @ d)) - (dashes[i].length + dashes[j].length) / 2
            if along > max_gap:
                continue
            parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    lines, used = [], []
    for members in groups.values():
        if len(members) < min_dashes:
            continue
        pts = np.array([p for k in members for p in (dashes[k].p0, dashes[k].p1)])
        lines.append(segment_from_points(pts))
        used.extend(members)
    return lines, used



def classify_ink(binary: np.ndarray, w: float, size: float) -> InkRouting:
    """Route every ink component of ``binary`` (uint8, 1 = ink) to a kind."""
    out = InkRouting()
    # Bridge tiny pen skips inside strokes, without merging separate dashes.
    k = max(3, int(round(w)) | 1)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels = cv2.connectedComponents(closed, connectivity=8)

    solid_mask = np.zeros_like(binary)
    dashes: list[Segment] = []
    dash_labels: list[int] = []
    for lab in range(1, n):
        # Group pixels using the bridged image, but measure shape on the original
        # ink: bridging fills the middle of small holes.
        comp = (labels == lab) & (binary > 0)
        pts = skeleton_points(comp)
        if len(pts) == 0:
            continue
        hole = _try_hole(pts, w, size, comp)
        if hole:
            out.holes.append(hole)
            continue
        slot = _try_slot(pts, w, size)
        if slot:
            out.slots.append(slot)
            continue
        dash = _dash_segment(pts, w, size)
        if dash:
            dashes.append(dash)
            dash_labels.append(lab)
            continue
        solid_mask |= comp.astype(np.uint8)

    out.bend_lines, used = _group_dashes(dashes, w, size)
    # A missed dash or two can break one bend line into pieces; join them.
    out.bend_lines = merge_collinear(out.bend_lines, w, size, gap_frac=0.3)
    used_set = set(used)
    for i, lab in enumerate(dash_labels):  # dashes that didn't join a line are solid bits
        if i not in used_set:
            solid_mask |= ((labels == lab) & (binary > 0)).astype(np.uint8)

    # Slots and holes drawn as separate strokes that don't quite meet fall apart
    # into pieces. Group nearby leftover pieces and test each group again.
    gap = int(round(max(2.0 * w, 0.015 * size)))
    if gap > 0 and solid_mask.any():
        grown = cv2.dilate(solid_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1,) * 2))
        m, clusters = cv2.connectedComponents(grown, connectivity=8)
        for c in range(1, m):
            region = (clusters == c) & (solid_mask > 0)
            ys_c, xs_c = np.nonzero(region)
            if len(xs_c) == 0 or max(np.ptp(xs_c), np.ptp(ys_c)) > 0.4 * size:
                continue  # too big to be a slot or hole (e.g. the outline)
            pts_c = skeleton_points(region)
            found = _try_hole(pts_c, w, size, region) or _try_slot(pts_c, w, size)
            if isinstance(found, Circle):
                out.holes.append(found)
            elif isinstance(found, Slot):
                out.slots.append(found)
            else:
                continue
            solid_mask[region] = 0
    out.solid_mask = solid_mask
    return out


from .separate import separate_annotations  # noqa: E402,F401  (annotation / part separation)
