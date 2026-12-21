"""Classical preprocessing: photo -> flattened page -> ink mask.

1. ``find_paper``   locate the sheet of paper (4 corners) in a photo.
2. ``rectify``      undo the perspective so the page is a flat rectangle.
3. ``ink_mask``     separate pen/pencil strokes from paper, lighting and grid lines.

``preprocess`` runs all three. Every step returns the transform it used, so
results can be mapped back to the original photo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


class PaperNotFound(RuntimeError):
    pass


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sort 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _refine_quad(contour: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Fit a straight line to the contour points along each side; corners are
    the intersections. Much more accurate than the polygon approximation."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = quad[i].astype(np.float64), quad[(i + 1) % 4].astype(np.float64)
        ab = b - a
        length = np.linalg.norm(ab)
        if length < 1:
            return quad
        u = ab / length
        rel = pts - a
        t = rel @ u
        dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        # Points near this side, away from the corners (which are rounded by blur).
        sel = (t > 0.1 * length) & (t < 0.9 * length) & (dist < 0.02 * length + 3)
        if sel.sum() < 10:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(pts[sel].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        m = np.array([d1, -d2]).T
        if abs(np.linalg.det(m)) < 1e-6:
            return quad
        t = np.linalg.solve(m, p2 - p1)
        out.append(p1 + t[0] * d1)
    return np.array(out, np.float32)


def _refine_edges_fullres(photo: np.ndarray, quad: np.ndarray, search_px: float = 8.0, samples: int = 60) -> np.ndarray:
    """Snap each side of ``quad`` to the strongest brightness step nearby, at full
    resolution and sub-pixel precision, then re-intersect the four lines."""
    gray = photo.max(axis=2).astype(np.float32) if photo.ndim == 3 else photo.astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    offsets = np.arange(-search_px, search_px + 0.25, 0.5)
    lines = []
    for i in range(4):
        a, b = quad[i].astype(np.float64), quad[(i + 1) % 4].astype(np.float64)
        length = np.linalg.norm(b - a)
        if length < 20:
            return quad
        u = (b - a) / length
        nrm = np.array([-u[1], u[0]])
        ts = np.linspace(0.1, 0.9, samples) * length
        base = a + np.outer(ts, u)  # (S, 2)
        grid = base[:, None, :] + offsets[None, :, None] * nrm  # (S, O, 2)
        prof = cv2.remap(gray, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        grad = np.abs(np.gradient(prof, axis=1))
        idx = np.clip(np.argmax(grad, axis=1), 1, len(offsets) - 2)
        rows = np.arange(samples)
        g0, g1, g2 = grad[rows, idx - 1], grad[rows, idx], grad[rows, idx + 1]
        denom = g0 - 2 * g1 + g2
        frac = np.where(np.abs(denom) > 1e-6, 0.5 * (g0 - g2) / denom, 0.0)
        pos = offsets[idx] + np.clip(frac, -0.5, 0.5) * 0.5
        pts = base + pos[:, None] * nrm
        strong = g1 > 0.3 * np.median(g1)
        if strong.sum() < 10:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(pts[strong].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        m = np.array([d1, -d2]).T
        if abs(np.linalg.det(m)) < 1e-6:
            return quad
        t = np.linalg.solve(m, p2 - p1)
        out.append(p1 + t[0] * d1)
    return np.array(out, np.float32)


def estimate_aspect(corners: np.ndarray, image_size: tuple[int, int]) -> tuple[float, float | None]:
    """Estimate the true width/height ratio of a photographed rectangle.

    Uses the method of Zhang & He (2007, "Whiteboard scanning and image
    enhancement"): from the four corners alone, solve for the camera focal
    length (principal point assumed at the image centre, square pixels), then
    measure the rectangle's sides in 3D. When the view is nearly straight-on the
    focal length is unobservable, but then perspective is negligible and the
    side lengths in the image give the ratio directly.

    Returns (aspect = width / height, focal length in px or None).
    """
    w_img, h_img = image_size
    norm = float(max(w_img, h_img))
    tl, tr, br, bl = order_corners(corners).astype(np.float64)
    c = np.array([w_img / 2, h_img / 2])

    def hom(p):
        q = (p - c) / norm
        return np.array([q[0], q[1], 1.0])

    m1, m2, m3, m4 = hom(tl), hom(tr), hom(bl), hom(br)
    d2 = np.dot(np.cross(m2, m4), m3)
    d3 = np.dot(np.cross(m3, m4), m2)
    f2 = -1.0
    if abs(d2) > 1e-12 and abs(d3) > 1e-12:
        k2 = np.dot(np.cross(m1, m4), m3) / d2
        k3 = np.dot(np.cross(m1, m4), m2) / d3
        n2 = k2 * m2 - m1
        n3 = k3 * m3 - m1
        zz = n2[2] * n3[2]
        if abs(zz) > 1e-12 and abs(k2 - 1) + abs(k3 - 1) > 1e-3:
            f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / zz
    # Accept only plausible focal lengths (0.3x to 5x the image size).
    if 0.09 < f2 < 25.0:
        A = np.diag([1 / f2, 1 / f2, 1.0])
        aspect = math.sqrt((n2 @ A @ n2) / (n3 @ A @ n3))
        return float(aspect), float(math.sqrt(f2) * norm)
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return float(width / height), None


def _quad_from_region(region: np.ndarray) -> np.ndarray | None:
    """Fit a quadrilateral to a binary page region; None if it isn't page-like."""
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < 0.05 * region.size:
        return None
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.005, 0.08, 30):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.85 * area:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    quad = order_corners(quad)
    refined = order_corners(_refine_quad(contour, quad))
    if _is_valid_quad(refined, region.shape) and cv2.contourArea(refined) > 0.85 * area:
        quad = refined
    return quad if _is_valid_quad(quad, region.shape) else None


def _is_valid_quad(quad: np.ndarray, shape: tuple[int, ...]) -> bool:
    """Convex, four distinct corners, sides not tiny."""
    q = quad.reshape(4, 2).astype(np.float64)
    if not np.isfinite(q).all():
        return False
    sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if sides.min() < 0.05 * min(shape[:2]):
        return False
    return bool(cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)))


def _edge_strength(grad: np.ndarray, quad: np.ndarray, samples: int = 200) -> float:
    """Mean gradient magnitude along the quad's outline."""
    vals = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        t = np.linspace(0, 1, samples // 4)[:, None]
        pts = a + t * (b - a)
        u = np.clip(pts[:, 0].round().astype(int), 0, grad.shape[1] - 1)
        v = np.clip(pts[:, 1].round().astype(int), 0, grad.shape[0] - 1)
        vals.append(grad[v, u])
    return float(np.concatenate(vals).mean())


def find_paper(photo: np.ndarray, work_px: int = 900) -> np.ndarray:
    """Return the paper's corners (TL, TR, BR, BL) in photo pixels.

    Watershed segmentation: "paper" floods outward from a seed on the page and
    "desk" floods inward from the image border; they meet at the strongest
    edge, the page boundary. Soft shadows and light desks have weaker edges
    than the page border, so they don't split or swallow the page. Ink is
    erased first (morphological closing) so drawn lines are not mistaken for
    the page edge.

    Several paper seeds are tried (the deepest points of the largest bright
    regions, and the image centre); the page-shaped result whose outline lies
    on the strongest edge wins. The corners are then refined on the
    full-resolution photo.
    """
    h, w = photo.shape[:2]
    scale = min(1.0, work_px / max(h, w))
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else photo
    sh, sw = small.shape[:2]

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    score = hsv[..., 2] - 0.5 * hsv[..., 1]  # paper: bright and nearly colourless
    k = max(5, int(0.012 * max(sh, sw)) | 1)
    score = cv2.morphologyEx(score, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    score = cv2.GaussianBlur(score, (0, 0), 1.5)
    score8 = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    score_bgr = cv2.cvtColor(score8, cv2.COLOR_GRAY2BGR)
    grad = cv2.magnitude(cv2.Sobel(score, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(score, cv2.CV_32F, 0, 1, ksize=3))
    grad = cv2.dilate(grad, np.ones((3, 3), np.uint8))  # tolerate 1 px misplacement

    # Candidate paper seeds: (x, y, radius).
    seeds = []
    _, bright = cv2.threshold(score8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright[:3, :], bright[-3:, :], bright[:, :3], bright[:, -3:] = 0, 0, 0, 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    for comp in (1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:3]) if n > 1 else []:
        dist = cv2.distanceTransform((labels == comp).astype(np.uint8), cv2.DIST_L2, 5)
        cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        if dist[cy, cx] >= 3:
            seeds.append((int(cx), int(cy), max(3, int(0.5 * dist[cy, cx]))))
    seeds.append((sw // 2, sh // 2, max(3, int(0.05 * min(sh, sw)))))

    best, best_score = None, -1.0
    for cx, cy, r in seeds:
        markers = np.zeros((sh, sw), np.int32)
        markers[:3, :], markers[-3:, :], markers[:, :3], markers[:, -3:] = 1, 1, 1, 1  # desk
        cv2.circle(markers, (cx, cy), r, 2, -1)  # paper
        markers = cv2.watershed(score_bgr, markers)
        quad = _quad_from_region((markers == 2).astype(np.uint8) * 255)
        if quad is None:
            continue
        strength = _edge_strength(grad, quad)
        if strength > best_score:
            best, best_score = quad, strength
    if best is None:
        raise PaperNotFound("no page-shaped region found")

    quad = best / scale
    fine = order_corners(_refine_edges_fullres(photo, quad))
    if _is_valid_quad(fine, photo.shape) and np.linalg.norm(fine - quad, axis=1).max() < 0.03 * max(h, w):
        quad = fine
    return quad


def rectify(photo: np.ndarray, corners: np.ndarray, long_side_px: int = 1600) -> tuple[np.ndarray, np.ndarray]:
    """Warp the page to a flat rectangle. Returns (page image, M photo->page).

    The page's true width/height ratio is recovered with ``estimate_aspect``.
    """
    tl, tr, br, bl = order_corners(corners)
    aspect, _ = estimate_aspect(np.array([tl, tr, br, bl]), (photo.shape[1], photo.shape[0]))
    if aspect >= 1:
        out_w, out_h = long_side_px, int(round(long_side_px / aspect))
    else:
        out_w, out_h = int(round(long_side_px * aspect)), long_side_px
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), dst)
    page = cv2.warpPerspective(photo, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return page, M


def ink_threshold(contrast: np.ndarray, valid: np.ndarray) -> float:
    """Pick the ink cut-off (in contrast units, 0 = paper) for one page.

    Dark pen gets the default 0.16. Faint pencil gets a lower cut-off: about half
    the contrast of the page's darkest strokes, but never below 0.07 or 7x the
    paper's noise level, so paper texture never turns into ink.
    """
    c = contrast[valid]
    if c.size == 0:
        return 0.16
    stroke_core = float(np.percentile(c, 99.5))  # strokes cover ~1-3% of a page
    med = float(np.median(c))
    noise = 1.4826 * float(np.median(np.abs(c - med)))
    return float(np.clip(0.55 * stroke_core, max(0.07, 7 * noise), 0.16))


def ink_mask(
    page: np.ndarray,
    threshold: float | None = None,
    background_frac: float = 0.02,
    border_frac: float = 0.015,
    min_area_frac: float = 2e-5,
) -> np.ndarray:
    """Binary mask (uint8, 255 = ink) of the strokes on a rectified page.

    * The brightest colour channel is used, so coloured graph-paper lines (which
      are bright in at least one channel) fade out while black, blue and pencil
      strokes stay dark.
    * Lighting is removed by dividing by a background estimate (a morphological
      closing wider than any stroke): contrast = 1 - pixel / background.
    * Pixels with contrast above the cut-off are ink. The cut-off adapts to the
      page (see ``ink_threshold``) unless ``threshold`` is given.
    """
    ch = page.max(axis=2).astype(np.float32) if page.ndim == 3 else page.astype(np.float32)
    h, w = ch.shape
    k = max(15, int(background_frac * max(h, w)) | 1)
    bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    contrast = 1 - ch / np.maximum(bg, 1)

    b = int(border_frac * max(h, w))
    inner = np.zeros((h, w), bool)
    inner[b:h - b, b:w - b] = True
    t = threshold if threshold is not None else ink_threshold(contrast, inner)
    mask = ((contrast > t) & inner).astype(np.uint8) * 255

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < max(4, min_area_frac * h * w)
    small[0] = False
    mask[small[labels]] = 0
    return mask


@dataclass
class PreprocessResult:
    corners: np.ndarray  # page corners in the photo (TL, TR, BR, BL)
    M: np.ndarray  # photo px -> page px
    page: np.ndarray  # rectified page (BGR)
    mask: np.ndarray  # ink mask on the page (uint8, 255 = ink)


def preprocess(photo: np.ndarray, long_side_px: int = 1600) -> PreprocessResult:
    corners = find_paper(photo)
    page, M = rectify(photo, corners, long_side_px)
    return PreprocessResult(corners, M, page, ink_mask(page))
