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
* Arc extraction (``find_arcs``): circle hypotheses are built from three
  *nearby* skeleton points (a seed and two points on a ring around it, at a
  ladder of scales), so a short arc is found without having to sample three
  points from the whole drawing. Each hypothesis keeps the inliers that are
  contiguous around the circle; the best one is refined (Kasa fit followed by
  Gauss-Newton on the geometric distance) and accepted only if sweep, radius,
  residual and point density are sensible AND a single straight line fits the
  same points clearly worse (hand-drawn lines bow up to about 2 % of their
  length, which is only a ~9 degree sweep, so they never qualify). Accepted
  arcs' points are removed and the search repeats. ``snap_lines_to_arcs`` then
  moves the ends of tangent lines (corner fillets) to the exact tangent points.

Arc angle convention (``ArcSegment``): page pixels, y pointing DOWN. A point on
the arc at angle ``a`` is ``(cx + r cos a, cy + r sin a)``. The angle is
therefore measured clockwise as seen on the page (the same convention as
``cv2.ellipse``). The arc runs from ``start_deg`` in the direction of
increasing angle to ``end_deg``; sweep = (end - start) mod 360, in (0, 360).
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
class ArcSegment:
    """Circular arc in page pixels (y down).

    Angle convention: the point at angle ``a`` is
    ``(cx + radius*cos(a), cy + radius*sin(a))``, so angles grow clockwise as
    seen on the page (as in ``cv2.ellipse``). The arc goes from ``start_deg``
    through increasing angles to ``end_deg``; both are in [0, 360) and the
    sweep is ``(end_deg - start_deg) mod 360``.
    """

    center: tuple[float, float]
    radius: float
    start_deg: float
    end_deg: float

    @property
    def sweep_deg(self) -> float:
        return (self.end_deg - self.start_deg) % 360.0

    @property
    def length(self) -> float:
        return math.radians(self.sweep_deg) * self.radius

    def point_at(self, deg: float) -> tuple[float, float]:
        a = math.radians(deg)
        return (self.center[0] + self.radius * math.cos(a), self.center[1] + self.radius * math.sin(a))

    @property
    def p0(self) -> tuple[float, float]:
        return self.point_at(self.start_deg)

    @property
    def p1(self) -> tuple[float, float]:
        return self.point_at(self.end_deg)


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




# --------------------------------------------------------------------------- #
# Arc fitting
# --------------------------------------------------------------------------- #


def refine_circle(pts: np.ndarray, iterations: int = 6, init: tuple[float, float, float] | None = None,
                  sigma: float | None = None) -> tuple[float, float, float, float]:
    """Circle fit by Gauss-Newton on the geometric distance.

    Starts from the Kasa fit (biased on short arcs) or from ``init``. With
    ``sigma`` the steps are iteratively reweighted (Tukey biweight, cut-off 2.5 sigma), so points
    farther than about ``2.5 sigma`` from the circle, such as straight tails of
    adjacent lines running tangent off a fillet, barely influence the result.
    Returns (cx, cy, r, plain rms residual of all points).
    """
    cx, cy, r = init if init is not None else fit_circle(pts)[:3]
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    for _ in range(iterations):
        dx, dy = x - cx, y - cy
        rho = np.hypot(dx, dy)
        if rho.min() < 1e-9 or not np.isfinite(r):
            break
        J = np.column_stack([-dx / rho, -dy / rho, -np.ones_like(rho)])
        res = rho - r
        if sigma is not None:
            sw = np.clip(1.0 - (res / (2.5 * sigma)) ** 2, 0.0, 1.0)  # Tukey biweight: far points get no say
            J, res = J * sw[:, None], res * sw
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        cx, cy, r = cx + step[0], cy + step[1], r + step[2]
        if np.abs(step).max() < 1e-4:
            break
    resid = np.hypot(x - cx, y - cy) - r
    return float(cx), float(cy), float(r), float(np.sqrt(np.mean(resid**2)))


def arc_from_points(pts: np.ndarray, center: tuple[float, float], radius: float) -> ArcSegment | None:
    """Arc of the given circle spanning ``pts``: the complement of the largest
    angular gap between the points. ``None`` if the points cover (nearly) the
    whole circle."""
    ang = np.sort(np.degrees(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])) % 360.0)
    if len(ang) < 2:
        return None
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
    k = int(np.argmax(gaps))
    sweep = 360.0 - gaps[k]
    if sweep >= 345.0 or sweep <= 0:
        return None
    start = ang[(k + 1) % len(ang)]
    return ArcSegment((float(center[0]), float(center[1])), float(radius), float(start % 360.0),
                      float((start + sweep) % 360.0))


def _circle_from_3(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> tuple[float, float, float] | None:
    ax, ay = p
    bx, by = q
    cx, cy = r
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    return ux, uy, math.hypot(ax - ux, ay - uy)


def _contiguous_run(pts: np.ndarray, cx: float, cy: float, r: float, tol: float, seed_ang: float,
                    gap_tol: float) -> np.ndarray:
    """Indices of the points within ``tol`` of the circle that form one
    angularly contiguous run containing the angle ``seed_ang`` (radians)."""
    d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    idx = np.nonzero(d < tol)[0]
    if len(idx) == 0:
        return idx
    ang = np.arctan2(pts[idx, 1] - cy, pts[idx, 0] - cx)
    phi = (ang - seed_ang + math.pi) % (2 * math.pi) - math.pi
    order = np.argsort(phi)
    phi_s = phi[order]
    gap = gap_tol / max(r, 1e-9)
    pos = int(np.argmin(np.abs(phi_s)))  # the run grows outwards from the seed
    left = right = pos
    while left > 0 and phi_s[left] - phi_s[left - 1] <= gap:
        left -= 1
    while right < len(phi_s) - 1 and phi_s[right + 1] - phi_s[right] <= gap:
        right += 1
    return idx[order[left:right + 1]]


def _validate_arc(run: np.ndarray, cx: float, cy: float, r: float, rms: float, w: float, size: float,
                  min_sweep: float) -> ArcSegment | None:
    """Return the arc if the point run is convincingly circular."""
    if not (2.5 * w <= r <= 2.0 * size):
        return None
    arc = arc_from_points(run, (cx, cy), r)
    if arc is None or arc.sweep_deg < min_sweep:
        return None
    if arc.length < max(4 * w, 0.02 * size):
        return None
    if rms > 0.35 * w + 0.03 * r:
        return None
    if len(run) < 0.8 * arc.length:  # skeleton is ~1 point per px: arcs must be densely inked
        return None
    # A single straight line must explain the same points clearly worse.
    c, d = fit_line(run)
    off = (run - c) @ np.array([-d[1], d[0]])
    line_rms = float(np.sqrt(np.mean(off**2)))
    chord = math.dist(arc.p0, arc.p1)
    sagitta = r * (1 - math.cos(math.radians(min(arc.sweep_deg, 180.0)) / 2))
    if sagitta < max(1.5 * w, 0.04 * chord) or line_rms < 2.0 * rms + 0.25 * w:
        return None
    return arc


def find_arcs(pts: np.ndarray, w: float, size: float, rng: np.random.Generator, min_sweep: float = 25.0,
              max_arcs: int = 12, n_seeds: int = 700) -> tuple[list[ArcSegment], np.ndarray]:
    """Find circular arcs among skeleton points.

    Returns (arcs, remaining points with the arcs' points removed).
    """
    arcs: list[ArcSegment] = []
    remaining = pts
    tol = max(1.0, 0.2 * w)  # tight: a tangent line leaves the circle slowly, a loose tol would adopt its tail
    gap_tol = max(1.5 * w, 3.0)  # pen skips are already bridged; a real arc has no big hole
    rmin, rmax = 2.5 * w, 2.0 * size
    scales = []
    s = 2.0 * w
    while s < 0.3 * size:
        scales.append(s)
        s *= 1.6
    failed: set[tuple[int, int, int]] = set()
    while len(arcs) < max_arcs and len(remaining) >= 12:
        n = len(remaining)
        seeds = rng.choice(n, size=min(n_seeds, n), replace=False)
        hyps: list[tuple[float, float, float, float]] = []  # cx, cy, r, seed angle
        for si in seeds:
            p = remaining[si]
            dist = np.hypot(remaining[:, 0] - p[0], remaining[:, 1] - p[1])
            for sc in scales:
                ring = np.nonzero((dist >= 0.85 * sc) & (dist <= 1.15 * sc))[0]
                if len(ring) < 2:
                    continue
                q1 = remaining[ring[0]]
                far = np.hypot(remaining[ring, 0] - q1[0], remaining[ring, 1] - q1[1])
                q2 = remaining[ring[int(np.argmax(far))]]
                if far.max() < 1.2 * sc:  # both on the same side: no curvature information
                    continue
                circ = _circle_from_3(p, q1, q2)
                if circ is None or not (rmin * 0.7 <= circ[2] <= rmax):
                    continue
                hyps.append((circ[0], circ[1], circ[2], math.atan2(p[1] - circ[1], p[0] - circ[0])))
        scored = []
        for cx, cy, r, sa in hyps:
            key = (int(cx // 4), int(cy // 4), int(r // 4))
            if key in failed:
                continue
            run = _contiguous_run(remaining, cx, cy, r, tol, sa, gap_tol)
            if len(run) < 10:
                continue
            ang = np.arctan2(remaining[run, 1] - cy, remaining[run, 0] - cx)
            span = float(np.ptp(np.unwrap(np.sort(ang))))
            if math.degrees(span) < 0.7 * min_sweep:  # near-straight runs (huge radius) carry no arc
                continue
            scored.append((len(run), cx, cy, r, sa, key))
        scored.sort(key=lambda t: -t[0])
        accepted = None
        for cnt, cx, cy, r, sa, key in scored[:60]:
            if cnt < 10:
                break
            run = _contiguous_run(remaining, cx, cy, r, tol, sa, gap_tol)
            if len(run) < 10:
                failed.add(key)
                continue
            # Robust refinement from the hypothesis circle: the straight tails of the
            # neighbouring lines, which run tangent off a fillet, must not bias it.
            ok = True
            for _ in range(2):
                cx, cy, r, rms = refine_circle(remaining[run], iterations=12, init=(cx, cy, r), sigma=tol)
                if not (np.isfinite(r) and rmin * 0.7 <= r <= rmax):
                    ok = False
                    break
                sa = math.atan2(remaining[run[len(run) // 2], 1] - cy, remaining[run[len(run) // 2], 0] - cx)
                run = _contiguous_run(remaining, cx, cy, r, tol, sa, gap_tol)
                if len(run) < 10:
                    ok = False
                    break
            if not ok:
                failed.add(key)
                continue
            # A tangent line stays within ``tol`` of the circle for sqrt(2 r tol) beyond the
            # tangent point, so the ends of the run may be straight tails. Re-estimate the
            # circle from the core of the run only; the ends still count for the extent.
            pr = remaining[run]
            phi = np.arctan2(pr[:, 1] - cy, pr[:, 0] - cx)
            mid = pr[len(pr) // 2]
            phi = (phi - math.atan2(mid[1] - cy, mid[0] - cx) + math.pi) % (2 * math.pi) - math.pi
            lo, hi = float(phi.min()), float(phi.max())
            trim = min(math.sqrt(2 * tol / r), 0.3 * (hi - lo))
            core = (phi >= lo + trim) & (phi <= hi - trim)
            if core.sum() >= 8:
                cx, cy, r, _ = refine_circle(pr[core], iterations=12, init=(cx, cy, r))
                if not (np.isfinite(r) and rmin * 0.7 <= r <= rmax):
                    failed.add(key)
                    continue
                sa = math.atan2(pr[len(pr) // 2, 1] - cy, pr[len(pr) // 2, 0] - cx)
                run = _contiguous_run(remaining, cx, cy, r, tol, sa, gap_tol)
                if len(run) < 10:
                    failed.add(key)
                    continue
            rms = float(np.sqrt(np.mean((np.hypot(remaining[run, 0] - cx, remaining[run, 1] - cy) - r) ** 2)))
            arc = _validate_arc(remaining[run], cx, cy, r, rms, w, size, min_sweep)
            if arc is None:
                failed.add(key)
                continue
            accepted = (arc, run)
            break
        if accepted is None:
            break
        arc, run = accepted
        arcs.append(arc)
        keep = np.ones(len(remaining), bool)
        keep[run] = False
        remaining = remaining[keep]
    return arcs, remaining


def snap_lines_to_arcs(lines: list[Segment], arcs: list[ArcSegment], w: float) -> tuple[list[Segment], list[ArcSegment]]:
    """Make fillets tangent: where a line is tangent to an arc near one of the
    arc's ends, move the line's near end and the arc's end to the exact
    tangent point (the foot of the perpendicular from the arc centre)."""
    lines = list(lines)
    arcs = [ArcSegment(a.center, a.radius, a.start_deg, a.end_deg) for a in arcs]
    for arc in arcs:
        cen = np.array(arc.center)
        for end in ("start_deg", "end_deg"):
            e_ang = getattr(arc, end)
            e_pt = np.array(arc.point_at(e_ang))
            best = None
            for li, ln in enumerate(lines):
                a, b = np.array(ln.p0), np.array(ln.p1)
                d = (b - a) / max(ln.length, 1e-9)
                nrm = np.array([-d[1], d[0]])
                dist_c = abs(float((cen - a) @ nrm))
                if abs(dist_c - arc.radius) > max(2.0 * w, 0.12 * arc.radius):
                    continue  # not tangent to this circle
                t = float((cen - a) @ d)
                foot = a + d * t
                ang = math.degrees(math.atan2(foot[1] - cen[1], foot[0] - cen[0]))
                dang = abs((ang - e_ang + 180.0) % 360.0 - 180.0)
                if dang > 35.0:
                    continue
                # the line must end near the tangent point (either end)
                gap = min(abs(t), abs(t - ln.length))
                if gap > max(0.8 * arc.radius, 6 * w):
                    continue
                score = gap + dang
                if best is None or score < best[0]:
                    best = (score, li, foot, ang, t, ln.length)
            if best is None:
                continue
            _, li, foot, ang, t, length = best
            ln = lines[li]
            near_first = abs(t) <= abs(t - length)
            new = (float(foot[0]), float(foot[1]))
            lines[li] = Segment(new, ln.p1) if near_first else Segment(ln.p0, new)
            setattr(arc, end, ang % 360.0)
    return lines, arcs
