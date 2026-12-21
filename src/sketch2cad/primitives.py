"""Geometric primitives and the fitting code that measures them.

Everything here works in page pixels and knows nothing about what a stroke
*means* (hole, bend, cut); that routing lives in ``ink/classical.py``.

* Dataclasses: ``Segment``, ``Circle``, ``Slot``.
* Fitting: Kasa algebraic circle fit, total-least-squares line fit, angular
  coverage of a point set around a centre, stadium (obround) residual.
* Ink helpers: skeleton points of a mask, stroke-width estimate (twice the
  median distance-transform value on the skeleton).
* Line extraction: sequential RANSAC over skeleton points, merging of
  collinear pieces, stretching bend lines to the outline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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


def angular_coverage(pts: np.ndarray, cx: float, cy: float, bins: int = 36) -> float:
    """Fraction of the full turn (0..1) the points cover around (cx, cy)."""
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    hist, _ = np.histogram(ang, bins=bins, range=(-math.pi, math.pi))
    return float((hist > 0).mean())


def fit_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total least squares. Returns (point on line, unit direction)."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def segment_from_points(pts: np.ndarray) -> Segment:
    c, d = fit_line(pts)
    t = (pts - c) @ d
    a, b = c + t.min() * d, c + t.max() * d
    return Segment((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))


def stadium_residual(pts: np.ndarray, center, half_len, radius, direction) -> float:
    """Median distance of points from a stadium outline (segment of half-length
    ``half_len`` along ``direction``, swept by a circle of ``radius``)."""
    rel = pts - center
    t = np.clip(rel @ direction, -half_len, half_len)
    closest = np.outer(t, direction)
    d = np.linalg.norm(rel - closest, axis=1) - radius
    return float(np.median(np.abs(d)))  # median: ignores overshoot hooks at the ends


def skeleton_points(mask: np.ndarray) -> np.ndarray:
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


def ransac_segments(pts: np.ndarray, w: float, size: float, rng: np.random.Generator,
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
                segments.append(segment_from_points(remaining[idx[run]]))
        if accepted.any():
            stalls = 0
            remaining = remaining[~accepted]
        else:
            stalls += 1
            remaining = remaining[~inliers]  # drop this clutter and keep looking
    return segments


def extend_to_cut_lines(seg: Segment, cut_lines: list[Segment], max_ext: float) -> Segment:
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


def near_segments(pts: np.ndarray, segments: list[Segment], tol: float) -> np.ndarray:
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


