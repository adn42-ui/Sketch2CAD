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
* Corner fillets (``refit_corner_arcs``): an arc that sits between two
  straight lines is re-estimated as the circle tangent to both lines whose
  centreline best follows the ink (1 parameter along the corner bisector,
  scored on the stroke's distance transform), which is not biased by thick
  strokes. A fillet whose radius is below ``DRAWABLE_RADIUS_FACTOR`` stroke
  widths cannot be told from a sharp corner and is replaced by one.
* Short edges (``recover_short_segments``): chamfers, notch and tab edges are
  shorter than the RANSAC minimum. Leftover skeleton paths that run from the
  end of one found segment to the end of another are split into straight
  pieces (Douglas-Peucker) and added as cut lines.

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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

#: A corner arc (or ground-truth arc) with a radius below this many stroke
#: widths cannot be drawn distinguishably from a sharp corner.
DRAWABLE_RADIUS_FACTOR = 2.0
#: A straight chamfer replaces a fitted fillet only if it follows the ink better by this many
#: stroke widths of mean distance-transform value (fillet and chamfer are nearly
#: indistinguishable for tight corners of thick strokes).
CHAMFER_MARGIN = 0.0
#: The free arc fit counts as evidence for a fillet over a chamfer from this radius (stroke widths) on.
ARC_WITNESS_MIN_RADIUS_W = 4.5
#: A pen skip can cut a short edge into two pieces, each touching only one of its two neighbours: pieces whose
#: nearest points are closer than this many stroke widths are tried as one edge.
SHORT_EDGE_BRIDGE_W = 5.0
#: A straight edge is extended over a pen skip of up to this many stroke widths when ink continues on its line.
EDGE_SKIP_W = 6.0
#: An arc must bulge from its chord by at least this many stroke widths (a straight line must not
#: pass as an arc).
SAGITTA_W = 1.5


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


def extend_over_pen_skips(segments: list[Segment], pts: np.ndarray, w: float, size: float) -> list[Segment]:
    """Stretch each segment's ends along its own line over a pen skip to the ink that continues beyond it.

    RANSAC only accepts pieces longer than ``0.04 size``, so when a skip of the pen cuts an edge, the
    short remainder behind the gap is left out and the edge is reported short. ``pts`` are the skeleton
    points; those within the line tolerance of a segment's line and beyond its end, reached without a
    gap wider than ``EDGE_SKIP_W`` stroke widths, move that end out to the last of them.
    """
    if not segments or len(pts) == 0:
        return list(segments)
    tol = max(1.5, 0.75 * w)
    gap = EDGE_SKIP_W * w
    min_gap = max(3.0, 0.5 * w)  # a break in the skeleton, as opposed to its 1-1.4 px point spacing
    free = pts[~near_segments(pts, segments, tol + 1.0)]  # skeleton points no segment accounts for
    if len(free) == 0:
        return list(segments)
    out = []
    for s in segments:
        p0, p1 = np.array(s.p0), np.array(s.p1)
        d = (p1 - p0) / max(s.length, 1e-9)
        n = np.array([-d[1], d[0]])
        rel = free - p0
        on_line = np.abs(rel @ n) <= tol
        t = rel @ d
        ends = []
        for sign, t_end in ((1.0, s.length), (-1.0, 0.0)):
            ahead = np.sort((t[on_line] - t_end) * sign)
            ahead = ahead[ahead > -0.5 * w]
            reach, crossed = 0.0, False
            for a in ahead:
                if a - reach > gap:
                    break
                crossed = crossed or a - reach > min_gap
                reach = max(reach, float(a))
            if not crossed:
                reach = 0.0  # ink that runs on without a gap belongs to the next edge (corner, chamfer)
            ends.append(max(reach, 0.0))
        out.append(Segment(tuple(map(float, p0 - d * ends[1])), tuple(map(float, p1 + d * ends[0]))))
    return out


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
                    offset_frac: float = 0.012, angle_tol: float = 5.0, veto=None) -> list[Segment]:
    """Join pieces of the same straight edge (split by pen skips or overshoots).

    ``veto(a, b)`` may forbid joining two pieces (e.g. when other linework
    leaves the gap between them, as at a notch)."""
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
                if veto is not None and veto(a, b):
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
    if sagitta < max(SAGITTA_W * w, 0.04 * chord) or line_rms < 2.0 * rms + 0.25 * w:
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
            if r * (1 - math.cos(min(span, math.pi) / 2)) < 0.8 * max(SAGITTA_W * w, 0.04 * r * span):
                continue  # (cannot pass the sagitta test: do not let it crowd out real arcs)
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


# --------------------------------------------------------------------------- #
# Corner fillets: tangent-constrained radius fit
# --------------------------------------------------------------------------- #


def _line_intersection(a: Segment, b: Segment) -> np.ndarray | None:
    p, q = np.array(a.p0), np.array(b.p0)
    d, e = np.subtract(a.p1, a.p0), np.subtract(b.p1, b.p0)
    m = np.array([d, -e]).T
    if abs(np.linalg.det(m)) < 1e-9 * max(np.linalg.norm(d) * np.linalg.norm(e), 1e-9):
        return None
    t, _ = np.linalg.solve(m, q - p)
    return p + t * d


def _corner_geometry(P: np.ndarray, d1: np.ndarray, d2: np.ndarray, r: float):
    """Fillet of radius ``r`` in the corner at ``P`` whose sides run along the unit
    vectors ``d1`` and ``d2`` away from the corner. Returns (centre, T1, T2, start_deg,
    end_deg) with the arc going through increasing angle from start to end."""
    cos_t = float(np.clip(d1 @ d2, -1, 1))
    theta = math.acos(cos_t)
    u = d1 + d2
    u = u / np.linalg.norm(u)
    centre = P + u * (r / math.sin(theta / 2))
    t = r / math.tan(theta / 2)
    mid = math.atan2(-u[1], -u[0])
    half = (math.pi - theta) / 2
    return centre, P + d1 * t, P + d2 * t, math.degrees(mid - half) % 360.0, math.degrees(mid + half) % 360.0


def fit_tangent_fillet(dt: np.ndarray, P: np.ndarray, d1: np.ndarray, d2: np.ndarray, r_max: float,
                       tol: float = 0.0, n_r: int = 60, return_score: bool = False):
    """Radius of the circle tangent to both sides of a corner that best follows the ink.

    The circle is tangent to the lines through ``P`` along ``d1`` and ``d2``, so its centre
    sits on the corner bisector and only the radius is free. Each candidate
    radius is scored by the mean distance-transform value ``dt`` (distance to
    the nearest paper pixel: highest on a stroke's centreline) along the
    arc's middle 80 %. A thick stroke widens the ink symmetrically around the
    centreline, so unlike a fit to the outline or the skeleton this is not
    biased by the stroke width. Among radii within ``tol`` of the best score the median is
    returned (with ``return_score`` also the best mean distance-transform value).
    ``r`` = 0 is a sharp corner.
    """
    theta = math.acos(float(np.clip(d1 @ d2, -1, 1)))
    s = (math.pi - theta)
    ks = np.linspace(-0.4, 0.4, 13) * s
    u = d1 + d2
    u = u / np.linalg.norm(u)
    mid = math.atan2(-u[1], -u[0])
    ca, sa = np.cos(mid + ks), np.sin(mid + ks)
    h, w = dt.shape
    radii = np.linspace(0.0, r_max, n_r)
    scores = np.empty(n_r)
    for i, r in enumerate(radii):
        c = P + u * (r / math.sin(theta / 2))
        x = np.clip(np.rint(c[0] + r * ca).astype(int), 0, w - 1)
        y = np.clip(np.rint(c[1] + r * sa).astype(int), 0, h - 1)
        scores[i] = float(dt[y, x].mean())
    best = scores.max()
    ok = np.nonzero(scores >= best - tol)[0]
    r_best = float(radii[ok[len(ok) // 2]])
    return (r_best, float(best)) if return_score else r_best


def arc_ink_score(dt: np.ndarray, arc: ArcSegment, margin: float = 0.1) -> float:
    """Mean distance-transform value along an arc's middle part (same score as ``fit_tangent_fillet``)."""
    h, w = dt.shape
    sweep = arc.sweep_deg
    ang = np.radians(arc.start_deg + sweep * np.linspace(margin, 1.0 - margin, 13))
    x = np.clip(np.rint(arc.center[0] + arc.radius * np.cos(ang)).astype(int), 0, w - 1)
    y = np.clip(np.rint(arc.center[1] + arc.radius * np.sin(ang)).astype(int), 0, h - 1)
    return float(dt[y, x].mean())


def fit_chamfer(dt: np.ndarray, P: np.ndarray, d1: np.ndarray, d2: np.ndarray, s_max: float,
                n: int = 40) -> tuple[float, float]:
    """Straight cut across a corner with equal legs ``s`` along ``d1`` and ``d2`` from ``P``,
    whose connecting line best follows the ink (same score as ``fit_tangent_fillet``).
    Returns (s, score). Equal legs keep the model as flexible as a fillet (one parameter),
    so the two scores can be compared."""
    h, w = dt.shape
    ks = np.linspace(0.1, 0.9, 13)
    best = (0.0, -1.0)
    for sl in np.linspace(0.0, s_max, n)[1:]:
        A, B = P + d1 * sl, P + d2 * sl
        x = np.clip(np.rint(A[0] + (B[0] - A[0]) * ks).astype(int), 0, w - 1)
        y = np.clip(np.rint(A[1] + (B[1] - A[1]) * ks).astype(int), 0, h - 1)
        sc = float(dt[y, x].mean())
        if sc > best[1]:
            best = (float(sl), sc)
    return best


def refit_corner_arcs(lines: list[Segment], arcs: list[ArcSegment], ink: np.ndarray, w: float,
                      size: float) -> tuple[list[Segment], list[ArcSegment]]:
    """Re-estimate corner arcs as circles tangent to their two neighbouring lines.

    An arc is a corner fillet if each of its ends has a line ending nearby and
    running nearly tangent, the two lines are different and not parallel, and the arc's
    sweep matches the turn between them. For those the radius is re-fitted
    (``fit_tangent_fillet``) and the arc and the two line ends are moved to the exact
    tangent construction. If the radius is below ``DRAWABLE_RADIUS_FACTOR`` stroke
    widths the arc is dropped and the lines are joined at their intersection.
    Other arcs (curved edges) are returned unchanged.
    """
    lines = list(lines)
    if not arcs or len(lines) < 2:
        return lines, list(arcs)
    dt = cv2.distanceTransform((ink > 0).astype(np.uint8), cv2.DIST_L2, 5)
    out: list[ArcSegment] = []
    for arc in arcs:
        nb = []
        for e_ang in (arc.start_deg, arc.end_deg):
            E = np.array(arc.point_at(e_ang))
            a = math.radians(e_ang)
            tang = np.array([-math.sin(a), math.cos(a)])
            best = None
            for li, ln in enumerate(lines):
                for which, q in ((0, ln.p0), (1, ln.p1)):
                    dist = math.dist(q, E)
                    if dist > arc.radius + 2.0 * w:
                        continue
                    d = np.subtract(ln.p1, ln.p0) / max(ln.length, 1e-9)
                    if abs(float(d @ tang)) < math.cos(math.radians(35.0)):
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, li, which)
            nb.append(best)
        if nb[0] is None or nb[1] is None or nb[0][1] == nb[1][1]:
            out.append(arc)
            continue
        (_, l1, w1), (_, l2, w2) = nb
        L1, L2 = lines[l1], lines[l2]
        P = _line_intersection(L1, L2)
        if P is None:
            out.append(arc)
            continue
        near1, far1 = (np.array(L1.p0), np.array(L1.p1)) if w1 == 0 else (np.array(L1.p1), np.array(L1.p0))
        near2, far2 = (np.array(L2.p0), np.array(L2.p1)) if w2 == 0 else (np.array(L2.p1), np.array(L2.p0))
        d1 = (far1 - near1) / max(np.linalg.norm(far1 - near1), 1e-9)
        d2 = (far2 - near2) / max(np.linalg.norm(far2 - near2), 1e-9)
        theta = math.degrees(math.acos(float(np.clip(d1 @ d2, -1, 1))))
        if not 25.0 <= theta <= 165.0 or abs(arc.sweep_deg - (180.0 - theta)) > 65.0:
            out.append(arc)
            continue
        if np.linalg.norm(P - near1) > 3 * arc.radius + 4 * w or np.linalg.norm(P - near2) > 3 * arc.radius + 4 * w:
            out.append(arc)
            continue
        half = math.radians(theta) / 2
        r_geom = 0.9 * min(np.linalg.norm(far1 - P), np.linalg.norm(far2 - P)) * math.tan(half)
        r_max = min(1.8 * arc.radius + 2 * w, r_geom)
        r, score = fit_tangent_fillet(dt, P, d1, d2, r_max, tol=0.06 * w, return_score=True)
        # The tangent construction inherits the wobble of the two fitted lines; the free circle that
        # ``find_arcs`` fitted to the ink itself is the better witness that a real arc is there.
        if r >= DRAWABLE_RADIUS_FACTOR * w and arc.radius >= ARC_WITNESS_MIN_RADIUS_W * w:
            # (only for arcs clear of the chamfer range: a free circle also fits the rounded join of a chamfer)
            score = max(score, arc_ink_score(dt, arc))
        # A chamfer drawn with a pen can be mistaken for a short arc: if a straight cut
        # across the corner follows the ink clearly better than the best fillet, it is one.
        far_ok = 0.9 * min(np.linalg.norm(far1 - P), np.linalg.norm(far2 - P))
        s_ch, ch_score = fit_chamfer(dt, P, d1, d2, min(far_ok, 2.0 * arc.radius + 2 * w))
        if ch_score > score + CHAMFER_MARGIN * w and s_ch * np.linalg.norm(d1 - d2) >= 2.5 * w:
            A, B = P + d1 * s_ch, P + d2 * s_ch
            lines[l1] = Segment((float(A[0]), float(A[1])), (float(far1[0]), float(far1[1])))
            lines[l2] = Segment((float(B[0]), float(B[1])), (float(far2[0]), float(far2[1])))
            lines.append(Segment((float(A[0]), float(A[1])), (float(B[0]), float(B[1]))))
            continue
        if r < DRAWABLE_RADIUS_FACTOR * w:
            lines[l1] = Segment((float(P[0]), float(P[1])), (float(far1[0]), float(far1[1])))
            lines[l2] = Segment((float(P[0]), float(P[1])), (float(far2[0]), float(far2[1])))
            continue  # a sharp corner instead of an arc
        centre, T1, T2, a0, a1 = _corner_geometry(P, d1, d2, r)
        lines[l1] = Segment((float(T1[0]), float(T1[1])), (float(far1[0]), float(far1[1])))
        lines[l2] = Segment((float(T2[0]), float(T2[1])), (float(far2[0]), float(far2[1])))
        out.append(ArcSegment((float(centre[0]), float(centre[1])), float(r), float(a0), float(a1)))
    return lines, out


#: Largest fillet radius (stroke widths) looked for among corners whose two lines stop short of each other.
CORNER_FILLET_MAX_W = 9.0
#: Smallest fillet radius / chamfer leg (stroke widths) recovered at a gap between two lines. A thick pen smears a
#: sub-drawable chamfer (leg of 1.3 to 1.8 stroke widths) into a rounded corner that the tangent fit reads as a fillet of
#: 2.1 to 2.7 stroke widths (tuning seed 1000: all 8 such features were sub-drawable chamfers or fillets); genuine ones
#: were 3.2 and above, so the recovery is limited to those.
CORNER_FILLET_MIN_W = 3.0
CORNER_CHAMFER_MIN_W = 2.5
#: Ink on the proposed corner arc must reach this fraction of the half stroke width (mean distance-transform
#: value along the arc's middle part), and the sharp corner itself must be mostly bare paper.
CORNER_FILLET_INK = 0.6
CORNER_FILLET_SHARP_MAX = 0.35


def recover_corner_fillets(lines: list[Segment], arcs: list[ArcSegment], ink: np.ndarray, w: float,
                           size: float) -> tuple[list[Segment], list[ArcSegment]]:
    """Fillets (and straight cuts) at corners where two detected lines stop short of each other.

    ``find_arcs`` wants an arc to bulge 1.5 stroke widths from its chord, so a quarter-circle fillet needs a
    radius of about 5 stroke widths to be found at all: smaller drawable fillets (2 to 5 stroke widths) leave two
    lines with a gap at the corner, which then become a sharp corner. Here the two line ends are paired, the lines
    are intersected at ``P`` and the circle tangent to both lines is fitted to the ink as in ``refit_corner_arcs``.
    A fillet is added only if the ink really follows the arc (mean distance-transform value along it of at least
    ``CORNER_FILLET_INK`` times the half stroke width), the sharp corner point ``P`` itself is paper, the radius is
    drawable (``DRAWABLE_RADIUS_FACTOR`` stroke widths) and the line ends lie near the tangent points. If a
    straight cut follows the ink clearly better than the arc, a chamfer is added instead (as in ``refit_corner_arcs``).
    Corners that already have an arc, and corners where the lines meet, are left alone.
    """
    lines = list(lines)
    arcs = list(arcs)
    if len(lines) < 2:
        return lines, arcs
    dt = cv2.distanceTransform((ink > 0).astype(np.uint8), cv2.DIST_L2, 5)
    h_, w_ = dt.shape
    arc_ends = [np.array(a.point_at(e)) for a in arcs for e in (a.start_deg, a.end_deg)]
    arc_reach = [a.radius + 2.0 * w for a in arcs for _ in (0, 1)]

    def owned(q) -> bool:
        return any(np.linalg.norm(q - e) <= r for e, r in zip(arc_ends, arc_reach))

    ends = []  # (line index, which end, end point, far point)
    for li, ln in enumerate(lines):
        if ln.length < 2.0 * w:
            continue
        for which in (0, 1):
            near = np.array(ln.p0 if which == 0 else ln.p1, float)
            far = np.array(ln.p1 if which == 0 else ln.p0, float)
            if not owned(near):
                ends.append((li, which, near, far))
    cands = []
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            la, wa, na, fa = ends[a]
            lb, wb, nb, fb = ends[b]
            if la == lb:
                continue
            P = _line_intersection(lines[la], lines[lb])
            if P is None:
                continue
            ua = (na - fa) / max(np.linalg.norm(na - fa), 1e-9)  # far -> near: points towards the corner
            ub = (nb - fb) / max(np.linalg.norm(nb - fb), 1e-9)
            sa, sb = float((P - na) @ ua), float((P - nb) @ ub)  # gap from each end to the corner (+: P is beyond)
            if sa < 0.5 * w or sb < 0.5 * w:
                continue  # the lines meet or cross: a sharp corner, not a gap
            theta = math.degrees(math.acos(float(np.clip((-ua) @ (-ub), -1, 1))))
            if not 35.0 <= theta <= 150.0:
                continue
            tan_half = math.tan(math.radians(theta) / 2)
            if max(sa, sb) > CORNER_FILLET_MAX_W * w / tan_half + 1.5 * w:
                continue
            cands.append((sa + sb, a, b, P, theta))
    cands.sort(key=lambda c: c[0])
    used: set[int] = set()
    for _, a, b, P, theta in cands:
        if a in used or b in used:
            continue
        la, wa, na, fa = ends[a]
        lb, wb, nb, fb = ends[b]
        d1 = (fa - P) / max(np.linalg.norm(fa - P), 1e-9)  # from the corner along each line
        d2 = (fb - P) / max(np.linalg.norm(fb - P), 1e-9)
        half = math.radians(theta) / 2
        r_geom = 0.9 * min(np.linalg.norm(fa - P), np.linalg.norm(fb - P)) * math.tan(half)
        r_max = min(CORNER_FILLET_MAX_W * w, r_geom)
        if r_max < CORNER_FILLET_MIN_W * w:
            continue
        r, score = fit_tangent_fillet(dt, P, d1, d2, r_max, tol=0.06 * w, return_score=True)
        x, y = int(np.clip(round(P[0]), 0, w_ - 1)), int(np.clip(round(P[1]), 0, h_ - 1))
        if dt[y, x] > CORNER_FILLET_SHARP_MAX * score:
            continue  # ink at the sharp corner: the corner is sharp (or part of something else)
        far_ok = 0.9 * min(np.linalg.norm(fa - P), np.linalg.norm(fb - P))
        s_ch, ch_score = fit_chamfer(dt, P, d1, d2, min(far_ok, CORNER_FILLET_MAX_W * w))
        chamfer = ch_score > score + CHAMFER_MARGIN * w and s_ch * np.linalg.norm(d1 - d2) >= 2.5 * w
        if chamfer:
            if s_ch < CORNER_CHAMFER_MIN_W * w or ch_score < CORNER_FILLET_INK * 0.5 * w:
                continue  # a straight cut fits best but is too small (or too faintly inked) to be a drawn chamfer
            A, B = P + d1 * s_ch, P + d2 * s_ch
            ta, tb = float(np.linalg.norm(na - A)), float(np.linalg.norm(nb - B))
            new_a, new_b = A, B
        else:
            if r < CORNER_FILLET_MIN_W * w or score < CORNER_FILLET_INK * 0.5 * w:
                continue
            centre, T1, T2, a0, a1 = _corner_geometry(P, d1, d2, r)
            ta, tb = float(np.linalg.norm(na - T1)), float(np.linalg.norm(nb - T2))
            new_a, new_b = T1, T2
        if max(ta, tb) > 2.5 * w + 0.35 * (s_ch if chamfer else r):
            continue  # the line ends are not where this corner's tangent points are
        used.update((a, b))
        for li, which, pt in ((la, wa, new_a), (lb, wb, new_b)):
            ln = lines[li]
            q = (float(pt[0]), float(pt[1]))
            lines[li] = Segment(q, ln.p1) if which == 0 else Segment(ln.p0, q)
        if chamfer:
            lines.append(Segment((float(A[0]), float(A[1])), (float(B[0]), float(B[1]))))
        else:
            arcs.append(ArcSegment((float(centre[0]), float(centre[1])), float(r), float(a0), float(a1)))
    return lines, arcs


# --------------------------------------------------------------------------- #
# Short edges: skeleton paths that bridge the ends of found segments
# --------------------------------------------------------------------------- #


def _douglas_peucker(path: np.ndarray, eps: float) -> list[int]:
    keep = [0, len(path) - 1]
    stack = [(0, len(path) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = path[i], path[j]
        ab = b - a
        n = np.linalg.norm(ab)
        seg = path[i + 1:j]
        if n < 1e-9:
            d = np.linalg.norm(seg - a, axis=1)
        else:
            d = np.abs((seg - a) @ np.array([-ab[1], ab[0]])) / n
        k = int(np.argmax(d))
        if d[k] > eps:
            m = i + 1 + k
            keep.append(m)
            stack.extend([(i, m), (m, j)])
    return sorted(keep)


def _longest_path(pts: np.ndarray, link: float) -> np.ndarray:
    """Ordered points along the longest geodesic path of a point cloud (8-connected skeleton)."""
    tree = cKDTree(pts)
    pairs = tree.query_pairs(link, output_type="ndarray")
    if len(pairs) == 0:
        return pts[:1]
    dist = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    n = len(pts)
    g = coo_matrix((dist, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    d0 = dijkstra(g, directed=False, indices=0)
    d0[~np.isfinite(d0)] = -1
    a = int(np.argmax(d0))
    da, pred = dijkstra(g, directed=False, indices=a, return_predecessors=True)
    da[~np.isfinite(da)] = -1
    b = int(np.argmax(da))
    path = [b]
    while path[-1] != a:
        path.append(int(pred[path[-1]]))
    return pts[path[::-1]]


def gap_is_occupied(a: Segment, b: Segment, short: list[Segment], w: float) -> bool:
    """True if one of the ``short`` edges leaves the gap between two collinear segments
    ``a`` and ``b`` (the nearest ends of the pair), i.e. the gap is a notch, not a pen skip."""
    ends = min(((np.array(p), np.array(q)) for p in (a.p0, a.p1) for q in (b.p0, b.p1)),
               key=lambda pq: np.linalg.norm(pq[0] - pq[1]))
    tol = 3.0 * w
    for s in short:
        for p in (s.p0, s.p1):
            for e, other in ((ends[0], a), (ends[1], b)):
                if np.linalg.norm(np.array(p) - e) < tol:
                    d_ang = abs(s.angle_deg - other.angle_deg) % 180
                    if min(d_ang, 180 - d_ang) > 15:
                        return True
    return False


def recover_short_segments(pts: np.ndarray, segments: list[Segment], arcs: list[ArcSegment], w: float,
                           size: float) -> list[Segment]:
    """Cut lines shorter than the RANSAC minimum (chamfers, notch and tab edges).

    ``pts`` are the skeleton points left after arcs were taken out. Points
    that belong to the found ``segments`` are removed; what remains is grouped
    into connected pieces. A piece is kept only if its two ends both lie next to
    the ends of two *different* found segments/arcs (so wobble beside a long edge, spurs and
    isolated noise are ignored) and its ends are at least ``2.5 w`` apart (shorter
    than that cannot be told from the rounded join of two strokes). The piece is
    simplified into straight edges (Douglas-Peucker) whose corners are
    the intersections of their fitted lines.
    """
    if len(pts) < 6 or not segments:
        return []
    tol = max(1.5, 0.75 * w)
    rest = pts[~near_segments(pts, segments, tol + 1.0)]
    if len(rest) < 5:
        return []
    nodes, owner = [], []
    for i, s in enumerate(segments):
        nodes += [s.p0, s.p1]
        owner += [i, i]
    for k, a in enumerate(arcs):
        nodes += [a.p0, a.p1]
        owner += [len(segments) + k] * 2
    nodes = np.array(nodes, float)
    owner = np.array(owner)
    node_tree = cKDTree(nodes)
    anchor = 2.5 * w + 3.0
    n_comp, lab = connected_components(_radius_graph(rest, 1.5 + 1e-6), directed=False)

    def evaluate(path: np.ndarray) -> list[Segment] | None:
        """Short edge(s) along the ordered skeleton ``path``, or None if it does not run between two edges."""
        if len(path) < 3:
            return None
        near = []
        for e in (path[0], path[-1]):
            idx = node_tree.query_ball_point(e, anchor)
            if not idx:
                return None
            near.append(idx)
        # nearest pair of anchor nodes (one per end) that belong to different segments/arcs
        best = None
        for i0 in near[0]:
            for i1 in near[1]:
                if owner[i0] == owner[i1]:
                    continue
                dd = math.dist(nodes[i0], nodes[i1])
                if best is None or dd < best[0]:
                    best = (dd, i0, i1)
        if best is None or best[0] < 2.5 * w:
            return None  # not between two different edges, or too short to tell from a stroke join
        if len(path) < 0.3 * best[0]:
            return None
        n0 = sorted({int(owner[k]) for k in near[0]})
        n1 = sorted({int(owner[k]) for k in near[1]})
        return _path_to_segments(path, w, [segments[k] for k in n0 if k < len(segments)],
                                 [segments[k] for k in n1 if k < len(segments)])

    out: list[Segment] = []
    pending: dict[int, np.ndarray] = {}  # component -> its ordered path, for pieces that stand alone as no edge
    for c in range(n_comp):
        cp = rest[lab == c]
        if len(cp) < 4:
            continue
        path = _longest_path(cp, 1.5 + 1e-6)
        res = evaluate(path)
        if res is None:
            pending[c] = path
        else:
            out += res
    # Pieces left over: a pen skip may have cut an edge in two. Join pieces that nearly touch.
    gap = SHORT_EDGE_BRIDGE_W * w
    used: set[int] = set()
    keys = list(pending)
    for ai, a in enumerate(keys):
        for b in keys[ai + 1:]:
            if a in used or b in used:
                continue
            pa, pb = pending[a], pending[b]
            # join the two nearest ends (pa runs towards the gap, pb away from it)
            d, pa, pb = min(((math.dist(x[-1], y[0]), x, y) for x in (pa, pa[::-1]) for y in (pb, pb[::-1])),
                            key=lambda t: t[0])
            if d > gap:
                continue
            res = evaluate(np.vstack([pa, pb]))
            if res is not None:
                out += res
                used.update((a, b))
    return out


def _radius_graph(pts: np.ndarray, link: float):
    tree = cKDTree(pts)
    pairs = tree.query_pairs(link, output_type="ndarray")
    n = len(pts)
    if len(pairs) == 0:
        return coo_matrix((n, n)).tocsr()
    return coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()


def _extend_to_anchor(seg: Segment, end: int, anchors: list[Segment], w: float) -> Segment:
    """Move one end of a short piece to where it meets the line of a neighbouring
    found segment (the found long segments stop a little short of the true corner)."""
    p = np.array(seg.p1 if end else seg.p0)
    best = None
    for a in anchors:
        d_ang = abs(a.angle_deg - seg.angle_deg) % 180
        if min(d_ang, 180 - d_ang) < 15:
            continue
        X = _line_intersection(seg, a)
        if X is None:
            continue
        dist = float(np.linalg.norm(X - p))
        if dist <= 3.5 * w and (best is None or dist < best[0]):
            best = (dist, X)
    if best is None:
        return seg
    X = (float(best[1][0]), float(best[1][1]))
    return Segment(seg.p0, X) if end else Segment(X, seg.p1)


def _path_to_segments(path: np.ndarray, w: float, anchors0: list[Segment] | None = None,
                      anchors1: list[Segment] | None = None) -> list[Segment]:
    keep = _douglas_peucker(path, max(1.5, 0.75 * w))
    pieces = []
    for i, j in zip(keep[:-1], keep[1:]):
        pieces.append(path[i:j + 1])
    segs = []
    for pc in pieces:
        trim = int(min(0.25 * len(pc), 0.4 * w))
        core = pc[trim:len(pc) - trim] if len(pc) - 2 * trim >= 3 else pc
        c, d = fit_line(core)
        t0, t1 = (pc[0] - c) @ d, (pc[-1] - c) @ d
        segs.append(Segment(tuple(map(float, c + t0 * d)), tuple(map(float, c + t1 * d))))
    # corners: intersect consecutive pieces
    for k in range(len(segs) - 1):
        P = _line_intersection(segs[k], segs[k + 1])
        if P is None:
            continue
        a, b = segs[k], segs[k + 1]
        if np.linalg.norm(P - np.array(a.p1)) < 2.5 * w and np.linalg.norm(P - np.array(b.p0)) < 2.5 * w:
            segs[k] = Segment(a.p0, (float(P[0]), float(P[1])))
            segs[k + 1] = Segment((float(P[0]), float(P[1])), b.p1)
    if segs:
        segs[0] = _extend_to_anchor(segs[0], 0, anchors0 or [], w)
        segs[-1] = _extend_to_anchor(segs[-1], 1, anchors1 or [], w)
    anchors = (anchors0 or []) + (anchors1 or [])
    return [s for s in segs if s.length >= 1.5 * w and not _collinear_with_any(s, anchors, w)]


def _collinear_with_any(seg: Segment, anchors: list[Segment], w: float) -> bool:
    """A piece lying on the line of a neighbouring segment is a pen skip or the stub of a
    bend line meeting the outline, not a new edge."""
    mid = (np.array(seg.p0) + np.array(seg.p1)) / 2
    for a in anchors:
        d_ang = abs(a.angle_deg - seg.angle_deg) % 180
        if min(d_ang, 180 - d_ang) > 12:
            continue
        p = np.array(a.p0)
        d = np.subtract(a.p1, a.p0) / max(a.length, 1e-9)
        if abs(float((mid - p) @ np.array([-d[1], d[0]]))) < 2.0 * w:
            return True
    return False
