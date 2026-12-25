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


def inner_region(comp: np.ndarray) -> np.ndarray | None:
    """Pixel coordinates (x, y) of the largest paper region enclosed by the ink component ``comp``,
    or None if the component encloses no paper (an open stroke, or a ring closed up by a thick pen)."""
    m = np.pad((comp > 0).astype(np.uint8), 1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    best, best_area = None, 0
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if x == 0 or y == 0 or x + bw == m.shape[1] or y + bh == m.shape[0]:
            continue  # touches the border: outside paper
        if area > best_area:
            best, best_area = k, area
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    return np.column_stack([xs, ys]).astype(np.float64) - 1.0


#: Smallest inner opening (px, short side) on which the end shape can be judged at all.
MIN_INNER_SIDE = 6.0
#: From this short side (px) on the finer end test is used as well.
FINE_INNER_SIDE = 20.0
#: End-cap width ratios (see ``inner_end_ratios``) above which the opening has square ends. Calibrated on
#: the synthetic generator, tuning seeds 1000-1099 (openings of 20 px or more): round holes and obround
#: slots give at most 0.60 / 0.77 at depth 0.075 / 0.15 of the short side (ideal 0.53 / 0.71); rounded
#: rectangular cutouts give 0.56-0.71 / 0.76-0.85 and sharp rectangles about 1. Smaller openings (6-20 px)
#: are noisier (round holes up to 0.83 at depth 0.15), so only a clearly square verdict is taken there.
SQUARE_RATIO_FINE = 0.63   # at depth 0.075, openings of FINE_INNER_SIDE or more
SQUARE_RATIO_COARSE = 0.80  # at depth 0.15, openings of FINE_INNER_SIDE or more
SQUARE_RATIO_SMALL = 0.88   # at depth 0.15, openings from MIN_INNER_SIDE up


def inner_end_ratios(inner: np.ndarray) -> tuple[float, float, float] | None:
    """How full the ends of the paper region enclosed by a closed stroke are.

    The region is the part of the sheet that the pen ring surrounds; its shape does not depend on the
    pen's width. Along the long axis of its minimum-area rectangle, take the slab at each end that is
    ``d`` times the short side deep and compare its cross width with the full width: a rectangle fills
    the slab (ratio about 1), a semicircular end cap leaves 2 sqrt(d (1 - d)) (0.53 at d = 0.075, 0.71 at
    0.15), a rounded rectangle lies in between. Returns (short side in px, ratio at d = 0.075, ratio at
    d = 0.15), the ratios averaged over both ends, or None if there are too few pixels.
    """
    if len(inner) < 20:
        return None
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(inner.astype(np.float32))
    a = math.radians(ang if rw >= rh else ang + 90)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    rel = inner - np.array([cx, cy])
    t, s = rel @ u, rel @ v
    full = float(np.ptp(s)) + 1.0
    out = []
    for d in (0.075, 0.15):
        depth = max(1.0, d * full)
        out.append(float(np.mean([(float(np.ptp(s[np.abs(t - end) <= depth])) + 1.0) / full
                                   for end in (t.max(), t.min())])))
    return full, out[0], out[1]


#: Gaps up to this many stroke widths in a ring (pen skips) are closed to find the paper it surrounds.
SEAL_GAP_W = 5.0


def sealed_inner_region(comp: np.ndarray, w: float) -> np.ndarray | None:
    """``inner_region`` of a pen ring that may have gaps (a skip of the pen leaves the paper inside
    connected to the outside): the ring is closed by up to ``SEAL_GAP_W`` stroke widths if need be."""
    inner = inner_region(comp)
    if inner is not None:
        return inner
    k = int(round(SEAL_GAP_W * w)) | 1
    sealed = cv2.morphologyEx((comp > 0).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return inner_region(sealed)


def region_is_square(inner: np.ndarray | None) -> bool | None:
    """Does a paper region (pixel coordinates) have square rather than round ends? None: no verdict."""
    ratios = None if inner is None else inner_end_ratios(inner)
    if ratios is None or ratios[0] < MIN_INNER_SIDE:
        return None
    full, r_fine, r_coarse = ratios
    if full >= FINE_INNER_SIDE:
        return r_fine > SQUARE_RATIO_FINE or r_coarse > SQUARE_RATIO_COARSE
    return r_coarse > SQUARE_RATIO_SMALL


def opening_is_square(comp: np.ndarray | None, w: float | None = None) -> bool | None:
    """Does the paper enclosed by the closed ink component have square (not round) ends? None (no verdict)
    if there is no such paper or it is too small to tell. Used to keep rectangular cutouts out of holes and slots."""
    if comp is None:
        return None
    return region_is_square(inner_region(comp) if w is None else sealed_inner_region(comp, w))


def ring_radius(comp: np.ndarray, fit_r: float, w: float) -> float:
    """Centre-line radius of a closed pen ring from its ink area (stroke-width model).

    A ring of centre-line radius ``r`` and stroke width ``t`` has paper area ``A_in = pi (r - t/2)^2`` inside
    and ink area ``A_ink = 2 pi r t``, so ``sqrt(A_in / pi) = r - t/2`` and ``sqrt((A_in + A_ink) / pi) = r + t/2``
    whatever ``t`` is: their mean is ``r``. The radius of a circle fitted to the skeleton instead comes out
    small by an amount that grows with the stroke width (the thinned stroke drifts to the inner side and the
    pen wobble pulls a least-squares fit inwards). The area estimate is used when it agrees with the fit
    to within about a third of a stroke width (otherwise the component holds more than the ring, e.g. a
    touching dash, or the ring is not closed) and ``fit_r`` is returned unchanged.
    """
    inner = inner_region(comp)
    if inner is None:
        return fit_r
    a_in = float(len(inner))
    a_ink = float((comp > 0).sum())
    r_area = 0.5 * (math.sqrt(a_in / math.pi) + math.sqrt((a_in + a_ink) / math.pi))
    return r_area if abs(r_area - fit_r) <= 0.35 * w + 1.0 else fit_r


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
    if opening_is_square(comp, w):
        return None  # square-ish opening: a rectangular cutout, left to the line/arc path
    return Circle((cx, cy), ring_radius(comp, r, w))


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


def _try_slot(pts: np.ndarray, w: float, size: float, comp: np.ndarray | None = None) -> Slot | None:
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
    if opening_is_square(comp, w):
        return None  # straight ends: a rectangular cutout, left to the line/arc path
    if radius >= SLOT_VERDICT_R * w and not _has_round_ends(pts, np.array([cx, cy]), direction, half, radius, np.array(
            cv2.boxPoints(((cx, cy), (rw, rh), ang)))):
        # (A stroke that thick relative to the end radius hides the ends' shape: no verdict.)
        return None  # straight ends: a rectangular cutout, left to the line/arc path
    return Slot((float(cx), float(cy)), float(length), float(width), math.degrees(a) % 180.0)


#: Pen skips of up to this many stroke widths are closed when looking for the paper a ring of ink encloses.
ENCLOSED_SEAL_W = 3.0
#: A ring-shaped paper region counts as a hole if a circle fits its edge this well (rms, fraction of the radius, plus
#: a third of a stroke width) and its minimum-area rectangle is at most this elongated.
ENCLOSED_ROUND_RMS = 0.08
ENCLOSED_MAX_ELONGATION = 1.3
#: A round region fills pi/4 = 0.79 of its minimum-area rectangle, a (rounded) square or rectangle 0.9 or more.
ENCLOSED_MAX_FILL = 0.87
#: At least this fraction of the pixels around the region must be ink (a U-shaped notch closed by a nearby dash
#: is not a ring).
ENCLOSED_MIN_RING = 0.85


def enclosed_round_holes(solid: np.ndarray, w: float, size: float) -> list[Circle]:
    """Holes whose ring of ink merged with other ink (a ring that touches the outline, a bend dash or another
    feature fails the component tests of ``_try_hole``) found through the paper they enclose.

    The paper regions of the ink picture that are completely enclosed (first as they are, then with pen skips of
    up to ``ENCLOSED_SEAL_W`` stroke widths closed) and round are holes. The size comes from the region's area plus half the ring's measured
    thickness (median over the directions in which the ring stands free of other ink), the same
    mean-of-inner-and-outer-radius model as ``ring_radius``. The ring's ink is removed from ``solid`` in place
    (a band around the circle: a line that touches the ring loses only the stretch inside it).
    """
    if not solid.any():
        return []
    found = _enclosed_pass(solid, solid, w, size)
    k = int(round(ENCLOSED_SEAL_W * w)) | 1
    sealed = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return found + _enclosed_pass(solid, sealed, w, size)


def _enclosed_pass(solid: np.ndarray, closed: np.ndarray, w: float, size: float) -> list[Circle]:
    """One pass of ``enclosed_round_holes``: the enclosed paper regions of the ink picture ``closed``."""
    pad = np.pad((closed > 0).astype(np.uint8), 1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(1 - pad, connectivity=4)
    found: list[Circle] = []
    for c in range(1, n):
        x, y, bw, bh, area = stats[c]
        if x == 0 or y == 0 or x + bw == pad.shape[1] or y + bh == pad.shape[0]:
            continue
        r_eq = math.sqrt(area / math.pi)
        if r_eq < 0.5 * MIN_INNER_SIDE or 2 * r_eq + 2 * w > 0.3 * size:
            continue
        reg = (lab == c).astype(np.uint8)
        cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=len)[:, 0, :].astype(np.float64)
        if len(cnt) < 12:
            continue
        cx, cy, rf, rms = fit_circle(cnt)
        if rms > ENCLOSED_ROUND_RMS * rf + 0.35 * w or abs(rf - r_eq) > 0.1 * r_eq + 1.0:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt.astype(np.float32))
        if max(rw, rh) / max(min(rw, rh), 1e-6) > ENCLOSED_MAX_ELONGATION or area / max(rw * rh, 1e-6) > ENCLOSED_MAX_FILL:
            continue
        around = cv2.dilate(reg, np.ones((3, 3), np.uint8)) > reg
        ring_ink = float((np.pad(solid, 1)[around] > 0).mean())
        if ring_ink < ENCLOSED_MIN_RING:
            continue
        ys, xs = np.nonzero(reg)
        if region_is_square(np.column_stack([xs, ys]).astype(np.float64) - 1.0):
            continue
        # ring thickness: ink run along rays from the centre, over the directions where it stands free
        ccx, ccy = float(cent[c][0]) - 1.0, float(cent[c][1]) - 1.0
        runs = []
        for a in np.linspace(0, 2 * math.pi, 48, endpoint=False):
            rr = np.arange(max(r_eq - 2.0, 0.0), r_eq + 3.0 * w, 0.5)
            px = np.clip(np.rint(ccx + rr * math.cos(a)).astype(int), 0, solid.shape[1] - 1)
            py = np.clip(np.rint(ccy + rr * math.sin(a)).astype(int), 0, solid.shape[0] - 1)
            ink = solid[py, px] > 0
            if not ink.any():
                continue
            first = int(np.argmax(ink))
            rest = ~ink[first:]
            last = first + (int(np.argmax(rest)) if rest.any() else len(rest))
            if last < len(ink) - 1 and last > first:  # the run ended (it did not run on into other ink)
                runs.append((last - first) * 0.5)
        thick = float(np.median(runs)) if len(runs) >= 12 and 0.3 * w <= float(np.median(runs)) <= 2.2 * w else w
        r = r_eq + thick / 2.0
        found.append(Circle((ccx, ccy), r))
        yy, xx = np.ogrid[:solid.shape[0], :solid.shape[1]]
        d2 = (xx - ccx) ** 2 + (yy - ccy) ** 2
        band = (d2 >= max(r_eq - 1.5, 0.0) ** 2) & (d2 <= (r_eq + 1.25 * thick + 1.5) ** 2)
        solid[band] = 0
    return found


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
        slot = _try_slot(pts, w, size, comp)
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
            # (strokes that do not meet leave the ring open: close it to see the paper it surrounds)
            sealed = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1,) * 2))
            found = _try_hole(pts_c, w, size, sealed) or _try_slot(pts_c, w, size, sealed)
            if isinstance(found, Circle):
                out.holes.append(found)
            elif isinstance(found, Slot):
                out.slots.append(found)
            else:
                continue
            solid_mask[region] = 0
    out.holes += enclosed_round_holes(solid_mask, w, size)
    out.solid_mask = solid_mask
    return out


from .separate import separate_annotations  # noqa: E402,F401  (annotation / part separation)
