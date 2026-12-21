"""Classical detection of sheet-metal features in an ink mask.

Input: the binary ink mask of a rectified page (from ``preprocess``).
Output: ``Detections`` in page pixels:

* ``holes``      circles (centre, radius)
* ``slots``      obround slots (centre, length, width, angle)
* ``bend_lines`` dashed lines (two endpoints)
* ``cut_lines``  solid straight lines (two endpoints)

The page scale in mm is not known at this stage, so every threshold is
relative to two measured quantities: the stroke width and the size of the
drawing.

Method, per connected ink component:

1. A closed, round component is a **hole** (least-squares circle fit, small
   residual, stroke goes most of the way round).
2. A closed, elongated component with a stadium shape is a **slot**.
3. A short, straight component is a **dash** candidate; dashes that line up
   (same direction, same line, small gaps) are grouped into a **bend line**.
4. Everything else is solid linework. Its skeleton is split into straight
   **cut lines** by sequential RANSAC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize


@dataclass
class Segment:
    p0: tuple[float, float]
    p1: tuple[float, float]

    @property
    def length(self) -> float:
        return math.dist(self.p0, self.p1)

    @property
    def angle_deg(self) -> float:
        """Direction in [0, 180)."""
        return math.degrees(math.atan2(self.p1[1] - self.p0[1], self.p1[0] - self.p0[0])) % 180.0


@dataclass
class Circle:
    center: tuple[float, float]
    radius: float


@dataclass
class Slot:
    center: tuple[float, float]
    length: float  # end to end, including the round ends
    width: float
    angle_deg: float  # direction of the long axis, [0, 180)


@dataclass
class Detections:
    cut_lines: list[Segment] = field(default_factory=list)
    bend_lines: list[Segment] = field(default_factory=list)
    holes: list[Circle] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    stroke_width: float = 0.0
    drawing_size: float = 0.0


# --------------------------------------------------------------------------- #
# Fitting helpers
# --------------------------------------------------------------------------- #


def fit_circle(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Algebraic (Kasa) least-squares circle. Returns (cx, cy, r, rms residual)."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    (a0, a1, a2), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a0 / 2, a1 / 2
    r = math.sqrt(max(a2 + cx * cx + cy * cy, 0.0))
    resid = np.hypot(x - cx, y - cy) - r
    return cx, cy, r, float(np.sqrt(np.mean(resid**2)))


def _angular_coverage(pts: np.ndarray, cx: float, cy: float, bins: int = 36) -> float:
    """Fraction of the full turn (0..1) the points cover around (cx, cy)."""
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    hist, _ = np.histogram(ang, bins=bins, range=(-math.pi, math.pi))
    return float((hist > 0).mean())


def fit_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total least squares. Returns (point on line, unit direction)."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def _segment_from_points(pts: np.ndarray) -> Segment:
    c, d = fit_line(pts)
    t = (pts - c) @ d
    a, b = c + t.min() * d, c + t.max() * d
    return Segment((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))


def _stadium_residual(pts: np.ndarray, center, half_len, radius, direction) -> float:
    """Median distance of points from a stadium outline (segment of half-length
    ``half_len`` along ``direction``, swept by a circle of ``radius``)."""
    rel = pts - center
    t = np.clip(rel @ direction, -half_len, half_len)
    closest = np.outer(t, direction)
    d = np.linalg.norm(rel - closest, axis=1) - radius
    return float(np.median(np.abs(d)))  # median: ignores overshoot hooks at the ends


# --------------------------------------------------------------------------- #
# Component classification
# --------------------------------------------------------------------------- #


def _skeleton_points(mask: np.ndarray) -> np.ndarray:
    sk = skeletonize(mask > 0)
    ys, xs = np.nonzero(sk)
    return np.column_stack([xs, ys]).astype(np.float64)


def estimate_stroke_width(mask: np.ndarray) -> float:
    if not mask.any():
        return 1.0
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    sk = skeletonize(mask > 0)
    vals = dist[sk]
    return float(2 * np.median(vals)) if vals.size else 1.0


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
    if _angular_coverage(pts, cx, cy) < 0.75:
        return None
    return Circle((cx, cy), r)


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
    if _stadium_residual(pts, center, half, radius, direction) > 0.1 * radius + 0.3 * w:
        return None
    if _angular_coverage(pts, cx, cy) < 0.8:  # must be (nearly) closed
        return None
    return Slot((float(cx), float(cy)), float(length), float(width), math.degrees(a) % 180.0)


def _dash_segment(pts: np.ndarray, w: float, size: float) -> Segment | None:
    if len(pts) < 2:
        return None
    seg = _segment_from_points(pts)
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
        lines.append(_segment_from_points(pts))
        used.extend(members)
    return lines, used


def _ransac_segments(pts: np.ndarray, w: float, size: float, rng: np.random.Generator,
                     iterations: int = 400) -> list[Segment]:
    """Split skeleton points into straight segments, longest first."""
    tol = max(1.5, 0.75 * w)
    gap_tol = max(3 * w, 0.02 * size)
    min_len = 0.04 * size
    min_pts = max(10, int(0.5 * min_len))
    segments: list[Segment] = []
    remaining = pts.copy()
    stalls = 0
    while len(remaining) >= min_pts and stalls < 5:
        best_inliers = None
        for _ in range(iterations):
            i, j = rng.choice(len(remaining), 2, replace=False)
            d = remaining[j] - remaining[i]
            norm = np.linalg.norm(d)
            if norm < min_len * 0.25:
                continue
            d /= norm
            dist = np.abs((remaining - remaining[i]) @ np.array([-d[1], d[0]]))
            inliers = dist < tol
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is None or best_inliers.sum() < min_pts:
            break
        # Refit on inliers, then recompute inliers against the refined line.
        c, d = fit_line(remaining[best_inliers])
        dist = np.abs((remaining - c) @ np.array([-d[1], d[0]]))
        inliers = dist < tol
        idx = np.nonzero(inliers)[0]
        t = (remaining[idx] - c) @ d
        order = np.argsort(t)
        idx, t = idx[order], t[order]
        breaks = np.nonzero(np.diff(t) > gap_tol)[0]
        runs = np.split(np.arange(len(idx)), breaks + 1)
        accepted = np.zeros(len(remaining), bool)
        for run in runs:
            if len(run) and t[run[-1]] - t[run[0]] >= min_len and len(run) >= min_pts:
                accepted[idx[run]] = True
                segments.append(_segment_from_points(remaining[idx[run]]))
        if accepted.any():
            stalls = 0
            remaining = remaining[~accepted]
        else:
            stalls += 1
            remaining = remaining[~inliers]  # drop this clutter and keep looking
    return segments


def _extend_to_cut_lines(seg: Segment, cut_lines: list[Segment], max_ext: float) -> Segment:
    """Stretch a bend line along its own direction to the nearest crossing cut
    line at each end (bend lines run edge to edge), by at most ``max_ext``."""
    p0, p1 = np.array(seg.p0), np.array(seg.p1)
    d = (p1 - p0) / max(seg.length, 1e-9)
    best = {0: None, 1: None}
    for c in cut_lines:
        q0, q1 = np.array(c.p0), np.array(c.p1)
        e = q1 - q0
        m = np.array([d, -e]).T
        if abs(np.linalg.det(m)) < 1e-9:
            continue
        t, u = np.linalg.solve(m, q0 - p0)
        if not -0.05 <= u <= 1.05:  # must actually hit the cut line
            continue
        if t < 0 and -t <= max_ext and (best[0] is None or t > best[0]):
            best[0] = t
        if t > seg.length and t - seg.length <= max_ext and (best[1] is None or t < best[1]):
            best[1] = t
    a = p0 + d * best[0] if best[0] is not None else p0
    b = p0 + d * best[1] if best[1] is not None else p1
    return Segment((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))


def _near_segments(pts: np.ndarray, segments: list[Segment], tol: float) -> np.ndarray:
    """Boolean mask of points within ``tol`` of any segment."""
    near = np.zeros(len(pts), bool)
    for s in segments:
        a, b = np.array(s.p0), np.array(s.p1)
        ab = b - a
        L2 = float(ab @ ab)
        if L2 == 0:
            continue
        t = np.clip(((pts - a) @ ab) / L2, 0, 1)
        near |= np.linalg.norm(pts - (a + np.outer(t, ab)), axis=1) < tol
    return near


def merge_collinear(segments: list[Segment], w: float, size: float, gap_frac: float = 0.08,
                    offset_frac: float = 0.012, angle_tol: float = 5.0) -> list[Segment]:
    """Join pieces of the same straight edge (split by pen skips or overshoots)."""
    segs = list(segments)
    offset_tol = max(2.5 * w, offset_frac * size)  # hand-drawn edges bow
    gap_tol = gap_frac * size
    merged = True
    while merged:
        merged = False
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a, b = segs[i], segs[j]
                d_ang = abs(a.angle_deg - b.angle_deg) % 180
                if min(d_ang, 180 - d_ang) > angle_tol:
                    continue
                base = a if a.length >= b.length else b
                other = b if base is a else a
                p0 = np.array(base.p0)
                d = np.subtract(base.p1, base.p0) / max(base.length, 1e-9)
                nrm = np.array([-d[1], d[0]])
                if max(abs(float((np.array(q) - p0) @ nrm)) for q in (other.p0, other.p1)) > offset_tol:
                    continue
                t_other = sorted(float((np.array(q) - p0) @ d) for q in (other.p0, other.p1))
                gap = max(t_other[0] - base.length, -t_other[1], 0.0)
                if gap > gap_tol:
                    continue
                pts = np.array([base.p0, base.p1, other.p0, other.p1], float)
                weights = [base.length, base.length, other.length, other.length]
                c = np.average(pts, axis=0, weights=weights)
                _, _, vt = np.linalg.svd((pts - c) * np.sqrt(np.array(weights))[:, None], full_matrices=False)
                dd = vt[0]
                t = (pts - c) @ dd
                segs[i] = Segment(tuple(c + t.min() * dd), tuple(c + t.max() * dd))
                segs.pop(j)
                merged = True
                break
            if merged:
                break
    return segs


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def detect(mask: np.ndarray, seed: int = 0) -> Detections:
    """Detect holes, slots, bend lines and cut lines in an ink mask (255 = ink)."""
    binary = (mask > 0).astype(np.uint8)
    out = Detections()
    if not binary.any():
        return out
    w = estimate_stroke_width(binary)
    ys, xs = np.nonzero(binary)
    size = float(math.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    out.stroke_width, out.drawing_size = w, size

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
        pts = _skeleton_points(comp)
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
            pts_c = _skeleton_points(region)
            found = _try_hole(pts_c, w, size, region) or _try_slot(pts_c, w, size)
            if isinstance(found, Circle):
                out.holes.append(found)
            elif isinstance(found, Slot):
                out.slots.append(found)
            else:
                continue
            solid_mask[region] = 0


    pts = _skeleton_points(solid_mask)
    if len(pts) and out.bend_lines:
        # Stray dashes along a bend line (including end dashes touching the
        # outline) belong to it, not to the cut geometry. The small notch this
        # leaves where the bend meets the outline is bridged by edge merging.
        ext = 0.06 * size
        stretched = []
        for b in out.bend_lines:
            d = np.subtract(b.p1, b.p0) / max(b.length, 1e-9)
            stretched.append(Segment(tuple(np.array(b.p0) - d * ext), tuple(np.array(b.p1) + d * ext)))
        pts = pts[~_near_segments(pts, stretched, 1.5 * w + 0.005 * size)]
    if len(pts):
        segs = _ransac_segments(pts, w, size, np.random.default_rng(seed))
        out.cut_lines = merge_collinear(segs, w, size)
    # Bend lines run edge to edge: stretch each to the outline it crosses.
    out.bend_lines = [_extend_to_cut_lines(b, out.cut_lines, 0.6 * size) for b in out.bend_lines]
    return out


def draw_detections(page: np.ndarray, det: Detections) -> np.ndarray:
    """Overlay: cut lines red, bend lines green, holes blue, slots magenta."""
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
    return vis
