"""Classical separation of annotation ink (text, dimension graphics) from part ink.

Input is the rectified binary ink mask (page px). Output is an :class:`InkClasses` label image in
which every ink pixel is ``CUT`` (part: outline, holes, slots, bend dashes; bends are told apart later
by ``classify_ink``), ``DIMENSION`` or ``TEXT``, plus the word boxes of the text.

Everything is relative to the stroke width ``w`` and to a glyph height ``H`` that is measured from the
drawing itself (the page scale is unknown).

Method
------
1. **Words, first look.** Connected components (pen skips bridged) of glyph size are linked when their
   gaps are small, and a group of two or more that sits on a common baseline is a word. Rows whose
   members are long and thin along the row (a bend dash line, a row of ticks) and "words" that are
   round holes are rejected. No word: the drawing has no annotations and every pixel stays ``CUT``
   (the cheap exit for unannotated drawings). The median glyph height gives ``H``.
2. **Straight lines.** Long straight strokes (longer than ``1.5 H``, longer than any glyph stroke) are found
   by directional opening at a ladder of angles, and merged into segments. Their pixels are removed
   from the ink; what is left (glyphs, arrowheads, ticks, dots, leaders, rings of holes, fillet arcs) is
   cut into small pieces even where text touched a dimension line.
3. **Words, second look.** The same grouping on those pieces gives the final word boxes (and text pixels).
4. **Dimension lines.** A segment is a dimension line if it has text beside its middle, terminators at its
   ends (arrowhead / tick / dot pieces, a thickening, or an extension line crossing) and is not a dashed
   bend line; extension lines are the segments that end at the end of a dimension line, perpendicular to it.
   Single glyphs next to a dimension line are text too.
5. **Leaders.** Thin pieces that start next to a word and are not part of a hole are leaders; a leader
   that touches a hole ring is cut off the ring (circle fit on the skeleton).
6. Small pieces beside a dimension line or leader (arrowheads, ticks, dots) are dimension graphics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from ..primitives import angular_coverage, fit_circle
from .classes import CUT, DIMENSION, TEXT, InkClasses, TextBox

ANGLE_STEP = 6.0  # degrees between the directional openings
DEBUG: dict = {}


# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #


@dataclass
class Comp:
    pts: np.ndarray  # (N, 2) x, y (float)
    x0: int
    y0: int
    x1: int
    y1: int
    long: float = 0.0  # oriented bounding box, long side
    short: float = 0.0
    angle: float = 0.0  # long axis, degrees in [0, 180) (page, y down)
    hole: bool = False
    ring: tuple | None = None

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2])

    @property
    def n(self) -> int:
        return len(self.pts)


def components(img: np.ndarray) -> list[Comp]:
    n, lab = cv2.connectedComponents(img, connectivity=8)
    if n <= 1:
        return []
    ys, xs = np.nonzero(lab)
    ll = lab[ys, xs]
    order = np.argsort(ll, kind="stable")
    ys, xs, ll = ys[order], xs[order], ll[order]
    cuts = np.searchsorted(ll, np.arange(1, n + 1))
    out = []
    for k in range(n - 1):
        a, b = cuts[k], cuts[k + 1]
        px, py = xs[a:b], ys[a:b]
        c = Comp(np.column_stack([px, py]).astype(np.float64), int(px.min()), int(py.min()), int(px.max()), int(py.max()))
        out.append(c)
    return out


def _orient(c: Comp) -> None:
    """Oriented bounding box (long, short, long-axis angle) of the pixel set."""
    if c.n < 3:
        c.long = c.short = 1.0
        return
    pts = c.pts.astype(np.float32)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
    c.long, c.short = float(max(rw, rh)) + 1, float(min(rw, rh)) + 1
    a = ang if rw >= rh else ang + 90
    c.angle = float(a % 180.0)


def _crop_mask(c: Comp, pad: int = 1):
    x0, y0 = c.x0 - pad, c.y0 - pad
    h, wd = c.y1 - c.y0 + 1 + 2 * pad, c.x1 - c.x0 + 1 + 2 * pad
    m = np.zeros((h, wd), np.uint8)
    m[(c.pts[:, 1] - y0).astype(int), (c.pts[:, 0] - x0).astype(int)] = 1
    return m, x0, y0


def ring_test(c: Comp, w: float, size: float, H: float, rng: np.random.Generator):
    """Is there a round ring in the component (possibly with a leader attached)? Returns
    ``(cx, cy, r)`` in page px or None. The ring must be closed to 70 % and its inliers round
    (oriented aspect >= 0.82), so a handwritten 0 or O is not taken for a hole."""
    if c.short < 0.4 * H or c.n < 12:
        return None
    m, x0, y0 = _crop_mask(c)
    sk = np.nonzero(skeletonize(m > 0))
    pts = np.column_stack([sk[1], sk[0]]).astype(float)
    if len(pts) < 12:
        return None
    best = None
    tol = 0.55 * w + 1.0
    for _ in range(60):
        a, b, d = pts[rng.choice(len(pts), 3, replace=False)]
        cc = _circle3(a, b, d)
        if cc is None:
            continue
        cx, cy, r = cc
        if not (0.28 * H <= r <= 0.15 * size):
            continue
        inl = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) <= tol
        k = int(inl.sum())
        if best is None or k > best[0]:
            best = (k, cx, cy, r, inl)
    if best is None:
        return None
    k, cx, cy, r, inl = best
    if k < 0.3 * len(pts):
        return None
    ip = pts[inl]
    cx, cy, r, rms = fit_circle(ip)
    if not (0.28 * H <= r <= 0.15 * size) or rms > 0.1 * r + 0.3 * w:
        return None
    if angular_coverage(ip, cx, cy) < 0.7:
        return None
    ix, iy = int(round(cx)), int(round(cy))
    if not (0 <= iy < m.shape[0] and 0 <= ix < m.shape[1]) or m[iy, ix]:
        return None
    (_, _), (rw, rh), _ = cv2.minAreaRect(ip.astype(np.float32))
    if min(rw, rh) < 0.82 * max(rw, rh):
        return None
    return cx + x0, cy + y0, r


def _circle3(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    ux = ((ax ** 2 + ay ** 2) * (by - cy) + (bx ** 2 + by ** 2) * (cy - ay) + (cx ** 2 + cy ** 2) * (ay - by)) / d
    uy = ((ax ** 2 + ay ** 2) * (cx - bx) + (bx ** 2 + by ** 2) * (ax - cx) + (cx ** 2 + cy ** 2) * (bx - ax)) / d
    return ux, uy, math.hypot(ax - ux, ay - uy)


def classify_rings(comps: list[Comp], w: float, size: float, H: float) -> None:
    """Set ``c.hole`` and ``c.ring`` on every component that contains a round ring (cheap shape
    prefilters first: a ring is not far from round, or is round with a tail)."""
    rng = np.random.default_rng(0)
    for c in comps:
        c.ring = None
        if c.n < 12 or c.long < 0.6 * H or (c.x1 - c.x0 + c.y1 - c.y0) > 0.4 * size:
            continue
        if c.short < 0.4 * H or c.long > 8.0 * c.short:
            continue
        c.ring = ring_test(c, w, size, H, rng)
        c.hole = c.ring is not None


GLYPH_MIN, GLYPH_MAX = 0.0075, 0.045  # glyph height range, relative to the drawing size


def _chars_of(comps: list[Comp], w: float, size: float) -> list[int]:
    lo, hi = GLYPH_MIN * size, GLYPH_MAX * size
    out = []
    for i, c in enumerate(comps):
        if c.hole or c.short < 0.5 * w:
            continue
        if lo <= c.long <= 1.7 * hi / 1.6 and c.long <= hi:
            out.append(i)
        elif hi < c.long <= 3.0 * hi and c.short >= lo * 0.5 and c.long <= 4.5 * c.short + 1 and c.short <= hi:
            out.append(i)  # a blob of touching glyphs
    return out


def _group_words(comps: list[Comp], w: float, size: float):
    """Group glyph-sized components into words (rows) without knowing the glyph height: neighbours of
    similar size that sit close together link up, and a link set that forms a straight row is a word.
    Returns ``(words, leftovers)``; each word is a list of component indices."""
    cand = _chars_of(comps, w, size)
    if not cand:
        return [], []
    n = len(cand)
    bx0 = np.array([comps[i].x0 for i in cand], float)
    by0 = np.array([comps[i].y0 for i in cand], float)
    bx1 = np.array([comps[i].x1 for i in cand], float)
    by1 = np.array([comps[i].y1 for i in cand], float)
    hh = np.array([comps[i].long if comps[i].long <= GLYPH_MAX * size else comps[i].short for i in cand])
    gx = np.maximum(0, np.maximum(bx0[:, None], bx0[None]) - np.minimum(bx1[:, None], bx1[None]))
    gy = np.maximum(0, np.maximum(by0[:, None], by0[None]) - np.minimum(by1[:, None], by1[None]))
    gap = np.hypot(gx, gy)
    mx = np.maximum(hh[:, None], hh[None])
    ratio = np.minimum(hh[:, None], hh[None]) / mx
    link = (gap <= 0.85 * mx) & (ratio >= 0.55)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.nonzero(np.triu(link, 1))):
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(cand[i])
    words, in_word = [], set()
    for g in groups.values():
        if len(g) < 2:
            c = comps[g[0]]
            # a blob of touching glyphs (wider than tall) is a word on its own
            if (c.long >= 1.75 * c.short and max(2.2 * w, 0.0075 * size * 0.6) <= c.short <= GLYPH_MAX * size
                    and c.long <= 5.0 * c.short and not _is_arc(c, w) and not _has_loop(c, w)
                    and not (_solid_bar(c) and c.long >= SOLID_BLOB_LS * c.short)):
                words.append(g)
                in_word.add(g[0])
            continue
        for row in _split_rows(comps, g):
            if _valid_row(comps, row, w) or not TRIM_ROWS:
                parts = [row]
            else:
                # two tight text lines fused into one row: split with a narrow tolerance; otherwise drop strays
                parts = [r for r in _split_rows(comps, row, 0.22) if _valid_row(comps, r, w)]
                if not parts:
                    t = _trim_row(comps, row, w)
                    parts = [t] if t else []
            for r in parts:
                if _valid_row(comps, r, w):
                    words.append(r)
                    in_word.update(r)
    left = [i for i in cand if i not in in_word]
    return words, left


def _trim_row(comps: list[Comp], row: list[int], w: float) -> list[int]:
    """A row that is not valid as a whole, because a stray piece (a dash, a bit of line) joined it: drop the
    member farthest off the row's line or most different in size, at most twice, and see if the rest is a row."""
    row = list(row)
    for _ in range(2):
        if len(row) <= 2:
            return []
        d = _row_axis(comps, row)
        nrm = np.array([-d[1], d[0]])
        ctr = np.array([comps[i].center for i in row])
        off = np.abs((ctr - np.median(ctr, axis=0)) @ nrm)
        L = np.array([comps[i].long for i in row])
        score = off / max(float(np.median(L)), 1.0) + np.abs(np.log(L / np.median(L)))
        row.pop(int(np.argmax(score)))
        if _valid_row(comps, row, w):
            return row
    return []


def _clean_word(pieces: list[Comp], g: list[int], H: float, w: float) -> bool:
    """A word that can be claimed without any dimension line to vouch for it: several glyphs, none a sliver."""
    if len(g) < NOTE_MIN_GLYPHS:
        return False
    mx = max(pieces[i].short for i in g)
    if not (mx >= 0.28 * H and mx >= 1.4 * w):
        return False
    return _consistent_word(pieces, g)


def _multi_words(pieces: list[Comp], words: list[list[int]], H: float, w: float) -> list[int]:
    """No word is long enough to vouch for itself, but several short ones agree: at least NOTE_MULTI_MIN
    words of two or more glyphs, none a sliver, glyph heights within NOTE_MULTI_SPREAD of each other."""
    cand = []
    for k, g in enumerate(words):
        if len(g) < 2 or not _consistent_word(pieces, g):
            continue
        mx = max(pieces[i].short for i in g)
        if mx >= 0.28 * H and mx >= 1.4 * w and sum(_solid_bar(pieces[i]) for i in g) <= 0.5 * len(g):
            cand.append(k)  # (a row of filled convex blobs is a row of dots or dashes, not handwriting)
    if len(cand) < NOTE_MULTI_MIN:
        return []
    hs = [_glyph_h(pieces, words[k]) for k in cand]
    return cand if max(hs) <= NOTE_MULTI_SPREAD * min(hs) else []


def _consistent_word(pieces: list[Comp], g: list[int]) -> bool:
    """Glyphs of one word are of similar size (pieces of different size are fragments of part geometry),
    and equal pieces at equal spacing are the dashes of a bend line. Needs three or more pieces."""
    if len(g) < 3:
        return True
    L = np.array([pieces[i].long for i in g])
    if L.max() > 1.8 * np.median(L) or L.std() > 0.38 * L.mean():
        return False
    ctr = np.array([pieces[i].center for i in g])
    gaps = np.diff(np.sort(ctr @ _row_axis(pieces, g)))
    if np.median(gaps) > 1.5 * np.median(L):  # glyph centres spread far apart: a row of dashes, not letters
        return False
    return not (L.std() < 0.1 * L.mean() and gaps.std() < 0.1 * max(gaps.mean(), 1e-6))


def _solid_bar(c: Comp) -> bool:
    """A convex, nearly filled elongated shape (a thick dash, a slot drawn with a marker): not handwriting."""
    hull = cv2.convexHull(c.pts.astype(np.float32))
    return c.n >= 0.88 * max(cv2.contourArea(hull), 1.0)


def _has_loop(c: Comp, w: float) -> bool:
    """Does the component enclose a clear region (a cutout, a slot): something no glyph does?"""
    m, x0, y0 = _crop_mask(c, pad=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    for k in range(1, n):
        x, y, wd, ht, area = st[k]
        if x == 0 or y == 0 or x + wd >= m.shape[1] or y + ht >= m.shape[0]:
            continue  # touches the border: background, not enclosed
        if min(wd, ht) > 1.2 * w and max(wd, ht) > 0.8 * c.short and area > 0.04 * m.shape[0] * m.shape[1]:
            return True
    return False


def _outline_like(c: Comp) -> bool:
    """An enclosed clear area covering much of the bounding box: a hole or slot outline, never a digit."""
    m, x0, y0 = _crop_mask(c, pad=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    box = float((c.x1 - c.x0 + 1) * (c.y1 - c.y0 + 1))
    for k in range(1, n):
        x, y, wd, ht, area = st[k]
        if x == 0 or y == 0 or x + wd >= m.shape[1] or y + ht >= m.shape[0]:
            continue
        if area >= 0.4 * box:
            return True
    return False


def _circle_like(pieces: list[Comp], g: list[int], H: float) -> bool:
    """Do the pieces of a "word" lie on one big circle (a hole outline cut open by a line)? Glyph strokes
    never trace a circle of more than about the glyph height across."""
    pts = np.concatenate([pieces[i].pts for i in g]).astype(float)
    if len(pts) < 30:
        return False
    A = np.column_stack([2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))])
    b = (pts ** 2).sum(1)
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return False
    cx, cy = sol[0], sol[1]
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return False
    r = math.sqrt(r2)
    if r < 0.6 * H or r > 6 * H:
        return False
    d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    if float(np.abs(d - r).mean()) > 0.07 * r:
        return False
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    hist = np.histogram(ang, bins=12, range=(-math.pi, math.pi))[0]
    return int((hist > 0).sum()) >= 4


def _is_arc(c: Comp, w: float) -> bool:
    """A single smooth circular arc (a slot cap, a fillet): not a glyph blob."""
    m, x0, y0 = _crop_mask(c)
    sk = np.nonzero(skeletonize(m > 0))
    pts = np.column_stack([sk[1], sk[0]]).astype(float)
    if len(pts) < 8:
        return False
    cx, cy, r, rms = fit_circle(pts)
    return r < 4.0 * c.long and rms <= 0.08 * r + 0.3 * w and angular_coverage(pts, cx, cy) >= 0.25


def _big_arc(c: Comp, H: float, w: float) -> bool:
    """A smooth circular arc of a radius no handwritten glyph has (a fillet, a slot end, part of a hole ring)."""
    if c.n < 20:
        return False
    m, x0, y0 = _crop_mask(c)
    sk = np.nonzero(skeletonize(m > 0))
    pts = np.column_stack([sk[1], sk[0]]).astype(float)
    if len(pts) < 10:
        return False
    cx, cy, r, rms = fit_circle(pts)
    return 0.8 * H <= r <= 8.0 * H and rms <= 0.06 * r + 0.3 * w and angular_coverage(pts, cx, cy) >= 0.2


def _glyph_h(comps: list[Comp], g: list[int]) -> float:
    """Glyph height of a word: the long side of its glyphs (a blob of touching glyphs: its short side)."""
    if len(g) == 1:
        return float(comps[g[0]].short)
    return float(np.median([comps[i].long for i in g]))


def _height_from_words(comps: list[Comp], words: list[list[int]], default: float) -> float:
    """Glyph height as the mode of the member sizes of all words (letters agree, noise does not)."""
    v = np.array([comps[i].long for g in words if len(g) >= 2 for i in g] +
                 [comps[g[0]].short for g in words if len(g) == 1], float)
    if len(v) < 2:
        return float(v[0]) if len(v) == 1 else default
    grid = np.exp(np.linspace(np.log(v.min() * 0.9), np.log(v.max() * 1.1), 80))
    dens = np.exp(-0.5 * ((np.log(grid)[:, None] - np.log(v)[None]) / 0.1) ** 2).sum(axis=1)
    peak = grid[int(np.argmax(dens))]
    near = v[(v > 0.8 * peak) & (v < 1.25 * peak)]
    return float(np.median(near)) if len(near) else float(peak)


def _split_rows(comps: list[Comp], g: list[int], tol: float = 0.42) -> list[list[int]]:
    """Cut a group of linked glyphs into straight rows (several text lines can touch each other)."""
    rest = list(g)
    rows = []
    ctr = {i: comps[i].center for i in g}
    hl = {i: comps[i].long for i in g}
    while len(rest) >= 2:
        best: list[int] = []
        for a_i in range(len(rest)):
            for b_i in range(a_i + 1, len(rest)):
                ia, ib = rest[a_i], rest[b_i]
                p, q = ctr[ia], ctr[ib]
                dd = q - p
                nd = np.linalg.norm(dd)
                H = max(hl[ia], hl[ib])
                if nd < 1e-6 or nd > 2.2 * H:
                    continue
                d = dd / nd
                nrm = np.array([-d[1], d[0]])
                inl = [i for i in rest if abs((ctr[i] - p) @ nrm) <= tol * H]
                inl.sort(key=lambda i: (ctr[i] - p) @ d)
                runs, run = [], [inl[0]]
                for i in inl[1:]:
                    if np.linalg.norm(ctr[i] - ctr[run[-1]]) <= 1.8 * max(hl[i], hl[run[-1]]):
                        run.append(i)
                    else:
                        runs.append(run)
                        run = [i]
                runs.append(run)
                for r in runs:
                    if ia in r and ib in r and len(r) > len(best):
                        best = r
        if len(best) < 2:
            break
        rows.append(best)
        rest = [i for i in rest if i not in best]
    return rows


def _row_axis(comps: list[Comp], g: list[int]) -> np.ndarray:
    ctr = np.array([comps[i].center for i in g])
    if len(g) == 2:
        d = ctr[1] - ctr[0]
    else:
        c = ctr.mean(axis=0)
        d = np.linalg.svd(ctr - c)[2][0]
    nd = np.linalg.norm(d)
    d = d / nd if nd > 1e-9 else np.array([1.0, 0.0])
    # glyphs of different heights ("12") have centres off the baseline: when the oriented box of the ink is
    # clearly elongated and disagrees with the centre line, trust the box
    pts = np.vstack([comps[i].pts for i in g]).astype(np.float32)
    (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
    if max(rw, rh) >= 1.4 * min(rw, rh):
        a = math.radians(ang if rw >= rh else ang + 90.0)
        dm = np.array([math.cos(a), math.sin(a)])
        if abs(dm @ d) < math.cos(math.radians(20.0)):
            d = dm if dm @ d >= 0 else -dm
    return d


def _valid_row(comps: list[Comp], g: list[int], w: float) -> bool:
    d = _row_axis(comps, g)
    nrm = np.array([-d[1], d[0]])
    H = _glyph_h(comps, g)
    ctr = np.array([comps[i].center for i in g])
    if len(g) > 2:
        off = np.abs((ctr - ctr.mean(axis=0)) @ nrm)
        if off.max() > 0.55 * H:
            return False
    ratios = []
    for i in g:
        p = comps[i].pts
        along = np.ptp(p @ d) + 1
        perp = np.ptp(p @ nrm) + 1
        ratios.append(along / perp)
    if np.median(ratios) > 2.0:  # members lie along the row: a dash line, not letters
        return False
    pts = np.vstack([comps[i].pts for i in g])
    if np.ptp(pts @ nrm) < 0.6 * H:  # slivers, not letters
        return False
    return True


def _word_box(comps: list[Comp], g: list[int], H: float, extra: np.ndarray | None = None) -> TextBox:
    d = _row_axis(comps, g)
    if d[0] < 0 or (abs(d[0]) < 1e-9 and d[1] < 0):
        d = -d
    nrm = np.array([-d[1], d[0]])
    pts = np.vstack([comps[i].pts for i in g] + ([extra] if extra is not None and len(extra) else []))
    u, v = pts @ d, pts @ nrm
    pad = 0.12 * H
    u0, u1, v0, v1 = u.min() - pad, u.max() + pad, v.min() - pad, v.max() + pad
    poly = [u0 * d + v0 * nrm, u1 * d + v0 * nrm, u1 * d + v1 * nrm, u0 * d + v1 * nrm]
    ang = math.degrees(math.atan2(d[1], d[0]))
    if ang <= -90:
        ang += 180
    return TextBox([[float(p[0]), float(p[1])] for p in poly], float(ang), len(g), float(v1 - v0 - 2 * pad))


# --------------------------------------------------------------------------- #
# Straight lines
# --------------------------------------------------------------------------- #


class Seg:
    """A straight segment with cached direction, normal and length (recomputed when an end moves)."""

    __slots__ = ("p0", "p1", "thick", "kind", "feat", "length", "d", "n")

    def __init__(self, p0, p1, thick: float = 0.0, kind: str = "cut", feat: dict | None = None):
        self.thick, self.kind, self.feat = thick, kind, feat
        self.set(p0, p1)

    def set(self, p0, p1) -> None:
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        v = self.p1 - self.p0
        self.length = float(math.hypot(v[0], v[1]))
        self.d = v / max(self.length, 1e-9)
        self.n = np.array([-self.d[1], self.d[0]])

    def along(self, p) -> np.ndarray:
        return (np.asarray(p) - self.p0) @ self.d

    def perp(self, p) -> np.ndarray:
        return (np.asarray(p) - self.p0) @ self.n


def _line_kernel(length: int, ang_deg: float) -> np.ndarray:
    length = max(3, int(length) | 1)
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    a = math.radians(ang_deg)
    dx, dy = math.cos(a) * c, math.sin(a) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def find_segments(binary: np.ndarray, w: float, size: float, Lmin: float) -> list[Seg]:
    """Long straight strokes of the mask as merged segments (full-resolution coordinates).

    Directional openings run on a reduced copy (any ink in a cell counts), each connected piece of an
    opening is refitted by least squares at full resolution, and a piece is kept only if the fitted
    line is covered by ink along (at least) 70 % of its length.
    """
    f = int(max(1, min(4, Lmin // 9)))
    small = binary if f == 1 else (cv2.resize(binary, (binary.shape[1] // f, binary.shape[0] // f),
                                              interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    Lk = max(5, int(round(Lmin / f)))
    gapk = int(round(max(2.0, BRIDGE_W * w / f)))
    near = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    raw: list[Seg] = []
    for ang in np.arange(0.0, 180.0, ANGLE_STEP):
        bridged = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _line_kernel(gapk, ang)) if gapk > 1 else small
        op = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, _line_kernel(Lk, ang))
        if not op.any():
            continue
        n, lab = cv2.connectedComponents(op, connectivity=8)
        ys, xs = np.nonzero(lab)
        ll = lab[ys, xs]
        order = np.argsort(ll, kind="stable")
        xs, ys, ll = xs[order], ys[order], ll[order]
        cuts = np.searchsorted(ll, np.arange(1, n + 1))
        for k in range(n - 1):
            a, b = cuts[k], cuts[k + 1]
            if b - a < Lk * 0.8:
                continue
            pts = np.column_stack([xs[a:b], ys[a:b]]).astype(float) * f + f / 2
            seg = _fit_piece(pts, near, Lmin, w)
            if seg is not None:
                raw.append(seg)
    segs = _merge_segments(raw, w, size)
    return [s_ for s_ in segs if _purity(binary, s_, w) >= 0.62]


def _purity(binary: np.ndarray, s: Seg, w: float) -> float:
    """Share of the ink around the segment that lies within its own stroke width (a real line has
    nothing beside it; a fitted line through handwriting has strokes all around it)."""
    t = max(w, 2.0)
    n = max(3, int(s.length / 2))
    pos = s.p0[None] + np.linspace(0, s.length, n)[:, None] * s.d[None]
    offs = np.arange(-3 * t, 3 * t + 1, 1.0)
    pts = pos[:, None, :] + offs[None, :, None] * s.n[None, None, :]
    x = np.clip(np.round(pts[..., 0]).astype(int), 0, binary.shape[1] - 1)
    y = np.clip(np.round(pts[..., 1]).astype(int), 0, binary.shape[0] - 1)
    ink = binary[y, x].astype(float)
    core = np.abs(offs) <= 0.5 * t + 1.0
    tot = ink.sum()
    return float(ink[:, core].sum() / tot) if tot else 0.0


def _fit_piece(pts: np.ndarray, near: np.ndarray, Lmin: float, w: float) -> Seg | None:
    c = pts.mean(axis=0)
    d = np.linalg.svd(pts - c, full_matrices=False)[2][0]
    nrm = np.array([-d[1], d[0]])
    t = (pts - c) @ d
    if np.ptp(t) < 0.85 * Lmin:
        return None
    off = (pts - c) @ nrm
    if np.sqrt(np.mean(off ** 2)) > max(1.5, 0.45 * w):  # a chain that is not straight
        return None
    p0, p1 = c + t.min() * d, c + t.max() * d
    n = max(3, int(np.linalg.norm(p1 - p0) / 2))
    q = p0[None] + np.linspace(0, 1, n)[:, None] * (p1 - p0)[None]
    x = np.clip(np.round(q[:, 0]).astype(int), 0, near.shape[1] - 1)
    y = np.clip(np.round(q[:, 1]).astype(int), 0, near.shape[0] - 1)
    if near[y, x].mean() < MIN_COVER:
        return None
    return Seg(p0, p1)


def _merge_segments(segs: list[Seg], w: float, size: float) -> list[Seg]:
    segs = sorted(segs, key=lambda s: -s.length)
    nb = int(180 // 6)
    buckets: list[list[Seg]] = [[] for _ in range(nb)]
    out: list[Seg] = []
    max_gap = max(3.0 * w, 0.012 * size)
    max_off = max(1.5 * w, 3.0)
    for s in segs:
        ang = _seg_angle(s)
        b0 = int(ang // 6) % nb
        merged = False
        for bb in (b0, (b0 - 1) % nb, (b0 + 1) % nb):
            for o in buckets[bb]:
                da = abs(ang - _seg_angle(o))
                if min(da, 180 - da) > 6.0:
                    continue
                mid = (s.p0 + s.p1) / 2
                if abs(o.perp(mid)) > max_off or abs(o.perp(s.p0)) > 1.6 * max_off or abs(o.perp(s.p1)) > 1.6 * max_off:
                    continue
                ta, tb = sorted([float(o.along(s.p0)), float(o.along(s.p1))])
                gap = max(ta - o.length, -tb, 0.0) if (tb < 0 or ta > o.length) else 0.0
                if gap > max_gap:
                    continue
                lo, hi = min(0.0, ta), max(o.length, tb)
                o.set(o.p0 + o.d * lo, o.p0 + o.d * hi)
                merged = True
                break
            if merged:
                break
        if not merged:
            n_ = Seg(s.p0.copy(), s.p1.copy())
            out.append(n_)
            buckets[b0].append(n_)
    return out


def _seg_band(shape, s: Seg, half: float) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.line(m, tuple(int(round(v)) for v in s.p0), tuple(int(round(v)) for v in s.p1), 1,
             max(1, int(round(2 * half))), cv2.LINE_8)
    return m


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #


def _identity(binary: np.ndarray) -> InkClasses:
    return InkClasses(binary.astype(np.uint8) * CUT, None, [])


def _exit(tag: str, binary: np.ndarray) -> InkClasses:
    DEBUG["exit"] = tag
    return _identity(binary)


def _prepare(comps: list[Comp], H: float, w: float, size: float) -> None:
    for c in comps:
        if c.n >= 3 and (c.x1 - c.x0 + c.y1 - c.y0) <= 0.5 * size:
            _orient(c)
        else:
            c.long = c.short = float(max(c.x1 - c.x0, c.y1 - c.y0) + 1)
    classify_rings(comps, w, size, H)


def _paint(mask: np.ndarray, c: Comp) -> None:
    p = c.pts.astype(int)
    mask[p[:, 1], p[:, 0]] = 1


FIRST_CLOSE = 1.0  # closing kernel (stroke widths) of the first word look: bridges pen dropouts inside glyphs
OWN_LO, OWN_HI, OWN_P = 0.08, 0.92, 1.5  # a word is beside a line when it is within OWN_P glyph heights across and between these fractions along
BRIDGE_W, MIN_COVER = 1.2, 0.8  # line finding: bridge pen dropouts up to BRIDGE_W stroke widths; a line needs MIN_COVER ink along it
MERGE_MIN_LEN, MERGE_GAP = 1.5, 8.0  # collinear long segments with a gap of up to MERGE_GAP glyph heights are one line
CLUSTER_GAP = 0.6  # glyph-fragment clusters: link pieces whose gap is at most this many glyph heights
EXT_CORNER_RUN = 0.3  # an extension line ends where ink stands beside it for this many glyph heights
EXT_CORNER_STROKES = 0.6  # ... or this many stroke widths, whichever is less (a part edge meeting the line is only a stroke wide; round 1: 1e9)
NOTE_MULTI_MIN, NOTE_MULTI_SPREAD = 0, 1.8  # text-only acceptance by several agreeing short words (0 = off)
SOLID_BLOB_LS = 3.0  # a filled convex blob is a thick dash unless it is shorter than this many widths (0 = old rule: always)
TRIM_ROWS = False  # drop a stray member from a row that is not valid as a whole (round 3)
TRIM_WORDS = True  # cut stray pieces (line dashes, arcs) off a word instead of rejecting it (round 3)
BAND_PAD = 1.6  # half-width margin (px) of the band cut out around a straight segment before the second word look
RELOOK_H = False  # rerun with the piece-level glyph height when the first look was far off (round 3)
NOTE_MIN_WORDS, NOTE_MIN_GLYPHS = 1, 3  # text-only acceptance: at least this many clean words of at least this many glyphs


def separate_annotations(binary: np.ndarray, w: float, size: float, _h0: float | None = None) -> InkClasses:
    """Label every ink pixel of ``binary`` (uint8, 1 = ink) as part, dimension graphics or text."""
    binary = (binary > 0).astype(np.uint8)
    DEBUG.clear()
    DEBUG["exit"] = "accepted"
    if not binary.any():
        return _exit("empty", binary)
    shape = binary.shape
    k = max(3, int(round(FIRST_CLOSE * w)) | 1)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    # ---- 1. first look: words among whole components, to learn the glyph height
    comps = components(closed)
    _prepare(comps, 0.014 * size, w, size)
    words, _ = _group_words(comps, w, size)
    H = _height_from_words(comps, words, 0.016 * size)
    if _h0 is not None:
        H = _h0  # second pass: glyph height learned from the pieces of the first pass
    singles = [i for g in words for i in g if len(g) >= 2]
    DEBUG.update(H=H, comps1=comps, wordsets1=words)
    text1 = np.zeros(shape, np.uint8)
    for i in singles:
        _paint(text1, comps[i])
    text1 &= binary
    text1d = cv2.dilate(text1, np.ones((3, 3), np.uint8))

    # ---- 2. straight lines (glyphs already found are left out) and the pieces between them
    Lmin = 1.5 * H
    segs = find_segments(binary & (1 - text1d), w, size, Lmin)
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    bands = np.zeros(shape, np.uint8)
    for s_ in segs:
        s_.thick = _seg_thickness(dt, s_, w)
        bands |= _seg_band(shape, s_, 0.5 * s_.thick + BAND_PAD)
    rest = binary & ((1 - bands) | text1)
    DEBUG["bands"] = bands
    pieces = components(rest)

    # ---- 3. words on the pieces
    _prepare(pieces, H, w, size)
    # Rings (holes, with or without a leader touching them) are part ink: take their ring out of the way
    # so the leader and the text beside them separate from it.
    ring_ink = np.zeros(shape, np.uint8)
    for c in pieces:
        if c.ring is not None and (c.x1 - c.x0 + c.y1 - c.y0) <= 0.3 * size:
            cx, cy, r = c.ring
            band = np.zeros(shape, np.uint8)
            cv2.circle(band, (int(round(cx)), int(round(cy))), int(round(r)), 1, int(round(2 * (0.6 * w + 2.0))))
            comp = np.zeros(shape, np.uint8)
            _paint(comp, c)
            ring_ink |= band & comp
    if ring_ink.any():
        pieces = components(rest & (1 - ring_ink))
        for c in pieces:
            if c.n >= 3 and (c.x1 - c.x0 + c.y1 - c.y0) <= 0.5 * size:
                _orient(c)
            else:
                c.long = c.short = float(max(c.x1 - c.x0, c.y1 - c.y0) + 1)
    DEBUG["ring_ink"] = ring_ink
    words, lone = _group_words(pieces, w, size)
    if not words:
        return _exit("no_words1", binary)
    H2 = _height_from_words(pieces, words, H)
    if RELOOK_H and _h0 is None and not (0.75 <= H2 / H <= 1.33):
        # the first look (whole components, glyphs often fused with lines) got the glyph height wrong, and
        # with it the shortest line and the size filters: run again with the height the pieces agree on
        return separate_annotations(binary, w, size, _h0=H2)
    H = H2
    if TRIM_WORDS:
        # a word that picked up a stray piece (a dash of a bend line, an arc of a fillet) beside its glyphs
        # keeps its glyphs: the strays are cut off the row instead of the whole row being thrown away
        def _stray(i):
            c = pieces[i]
            if _big_arc(c, H, w):
                return True
            return any(s_.length >= 4.0 * H and 0.0 <= float(s_.along(c.center)) <= s_.length and abs(float(s_.perp(c.center))) <= 0.3 * H
                       for s_ in segs)

        trimmed = []
        for g in words:
            keep = [i for i in g if not _stray(i)]
            if len(keep) == len(g):
                trimmed.append(g)
            elif len(keep) >= 2 and _valid_row(pieces, keep, w):
                trimmed.append(keep)
        words = trimmed
    words = [g for g in words if 0.55 * H <= _glyph_h(pieces, g) <= 1.7 * H
             and not any(_outline_like(pieces[i]) for i in g) and not _circle_like(pieces, g, H)]  # one pen size per drawing; no hole outlines
    if not words:
        return _exit("no_words_after_filter", binary)
    # Fragments of a broken part edge look like glyphs, but they sit ON the line; real text sits beside it.
    def _on_line(g):
        cen = np.mean([pieces[i].center for i in g], axis=0)
        for s_ in segs:
            if s_.length >= 4.0 * H and 0.0 <= float(s_.along(cen)) <= s_.length and abs(float(s_.perp(cen))) <= 0.35 * H:
                return True
        return False

    words = [g for g in words if not _on_line(g)]
    # A piece that came out of a closed outline (a slot or cutout cut open by the line removal) is not a glyph.
    lab1 = np.zeros(shape, np.int32)
    for k_, c_ in enumerate(comps):
        lab1[c_.pts[:, 1].astype(int), c_.pts[:, 0].astype(int)] = k_ + 1

    def _from_outline(g):
        for i in g:
            q = pieces[i].pts[0].astype(int)
            k_ = int(lab1[q[1], q[0]]) - 1
            if k_ < 0:
                continue
            par = comps[k_]
            if par.ring is None and 1.8 * H < par.long <= 0.5 * size and (_has_loop(par, w) or _outline_like(par)):
                return True
        return False

    words = [g for g in words if not _from_outline(g) and not any(_big_arc(pieces[i], H, w) for i in g)]
    if not words:
        return _exit("no_words_outline", binary)
    lone = [i for i in lone if i not in {j for g in words for j in g}]
    boxes = [_word_box(pieces, g, _glyph_h(pieces, g)) for g in words]
    in_word = {i for g in words for i in g}
    DEBUG.update(segs=segs, pieces=pieces, words=words, boxes=boxes, lone=lone)

    # ---- 4. dimension lines, extension lines, single glyphs beside them
    segs = _merge_over_text(segs, boxes, H, w)
    DEBUG["segs"] = segs
    text0 = np.zeros(shape, np.uint8)
    for g in words:
        for i in g:
            _paint(text0, pieces[i])
    text0 = cv2.dilate(text0, np.ones((5, 5), np.uint8))
    _classify_segments(segs, boxes, pieces, in_word, H, w, size, dt, binary, text0)
    confirmed = any(s_.kind == "dim" and s_.feat and s_.feat.get("strong") for s_ in segs)
    if not confirmed:
        # no confirmed dimension line: only clean multi-glyph words are claimed, nothing is claimed as graphics
        keep = [k for k, g in enumerate(words) if _clean_word(pieces, g, H, w)]
        if len(keep) < NOTE_MIN_WORDS and NOTE_MULTI_MIN > 0:
            keep = _multi_words(pieces, words, H, w)
        if len(keep) < NOTE_MIN_WORDS:
            return _exit("no_clean_words", binary)
        words = [words[k] for k in keep]
        boxes = [boxes[k] for k in keep]
        in_word = {i for g in words for i in g}
        for s_ in segs:
            s_.kind = "cut"
    extra_words = _lone_glyphs(segs, pieces, lone, boxes, in_word, H)
    if CLUSTER_GAP > 0 and confirmed:
        taken = in_word | {i for g in extra_words for i in g}
        extra_words += _cluster_words(pieces, taken, segs, H, w, size, _from_outline)
    for g in extra_words:
        words.append(g)
        boxes.append(_word_box(pieces, g, _glyph_h(pieces, g)))
        in_word.update(g)

    text_mask = np.zeros(shape, np.uint8)
    dim_mask = np.zeros(shape, np.uint8)
    for g in words:
        for i in g:
            _paint(text_mask, pieces[i])
    for bx in boxes:  # specks and dots inside a word box
        poly = np.round(np.array(bx.polygon)).astype(np.int32)
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [poly], 1)
        for i, c in enumerate(pieces):
            if i not in in_word and c.long < 0.3 * H and m[int(c.center[1]), int(c.center[0])]:
                _paint(text_mask, c)
    for s_ in segs:
        if s_.kind != "cut":
            dim_mask |= _seg_band(shape, s_, 0.5 * s_.thick + 1.6)
    _graphics_pieces(pieces, in_word, segs, boxes, dim_mask, ring_ink, H, w, size)

    labels = binary * CUT
    labels[(dim_mask > 0) & (binary > 0)] = DIMENSION
    labels[(text_mask > 0) & (binary > 0)] = TEXT
    return InkClasses(labels, None, boxes)


# --------------------------------------------------------------------------- #
# Dimension lines and leaders
# --------------------------------------------------------------------------- #


def _ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _seg_angle(s: Seg) -> float:
    return math.degrees(math.atan2(s.d[1], s.d[0])) % 180.0


def _box_center(tb: TextBox) -> np.ndarray:
    return np.mean(np.array(tb.polygon), axis=0)


def _text_owners(segs: list[Seg], boxes: list[TextBox], H: float) -> set[int]:
    """Segments that own a word: for each word box the nearest parallel segment that runs past it."""
    owners = set()
    for tb in boxes:
        c = _box_center(tb)
        best, bd = None, 1e18
        for s in segs:
            if s.length < 2.0 * H or _ang_diff(tb.angle_deg % 180.0, _seg_angle(s)) > 30:
                continue
            a, p = float(s.along(c)), abs(float(s.perp(c)))
            if OWN_LO * s.length <= a <= OWN_HI * s.length and p <= 0.5 * tb.height + OWN_P * H and p < bd:
                best, bd = s, p
        if best is not None:
            owners.add(id(best))
    return owners


def _end_terminated(s: Seg, end: int, pieces: list[Comp], in_word: set[int], segs: list[Seg], H: float) -> tuple[bool, bool]:
    """(piece-type terminator present, crossing line present) at one end of a segment."""
    e = s.p1 if end else s.p0
    sign = 1.0 if end else -1.0
    piece = False
    for i, c in enumerate(pieces):
        if i in in_word or c.long > 1.3 * H or c.n < 3:
            continue
        v = c.center - e
        if np.hypot(*v) <= 1.1 * H + 0.5 * c.long:
            piece = True
            break
    cross = False
    for t in segs:
        if t is s or _ang_diff(_seg_angle(t), _seg_angle(s) + 90.0) > 15.0:
            continue
        # crossing point of t's line with s's axis
        A = np.array([t.d, -s.d]).T
        try:
            ts, ss = np.linalg.solve(A, s.p0 - t.p0)
        except np.linalg.LinAlgError:
            continue
        # t.p0 + ts*t.d == s.p0 + ss*s.d  (solve gave -(...) sign conventions; recompute explicitly)
        X = t.p0 + ts * t.d
        a = float(s.along(X))
        ea = s.length if end else 0.0
        if abs(a - ea) <= 1.0 * H and -0.35 * H <= ts <= t.length + 0.35 * H:
            cross = True
            break
    return piece, cross


def _merge_over_text(segs: list[Seg], boxes: list[TextBox], H: float, w: float) -> list[Seg]:
    """Join collinear segments whose gap holds a word (a dimension line is often broken by its text)."""
    segs = list(segs)
    max_off = max(1.5 * w, 3.0)
    changed = True
    while changed:
        changed = False
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a, b = segs[i], segs[j]
                if _ang_diff(_seg_angle(a), _seg_angle(b)) > 6.0:
                    continue
                if abs(a.perp(b.p0)) > 1.6 * max_off or abs(a.perp(b.p1)) > 1.6 * max_off:
                    continue
                ta, tb = sorted([float(a.along(b.p0)), float(a.along(b.p1))])
                if not (ta >= a.length - 1e-6 or tb <= 1e-6):
                    continue  # overlapping: already one line
                lo, hi = (a.length, ta) if ta > a.length else (tb, 0.0)
                gap_lo, gap_hi = min(lo, hi), max(lo, hi)
                hit = False
                for tb_ in boxes:
                    c = _box_center(tb_)
                    t_, p_ = float(a.along(c)), abs(float(a.perp(c)))
                    if gap_lo - 0.5 * H <= t_ <= gap_hi + 0.5 * H and p_ <= 1.6 * H:
                        hit = True
                        break
                long_pair = min(a.length, b.length) >= MERGE_MIN_LEN * H and gap_hi - gap_lo <= MERGE_GAP * H
                if not (hit or long_pair) or gap_hi - gap_lo > max(5.0, MERGE_GAP) * H:
                    continue
                lo_t, hi_t = min(0.0, ta), max(a.length, tb)
                segs[i] = Seg(a.p0 + a.d * lo_t, a.p0 + a.d * hi_t, max(a.thick, b.thick))
                del segs[j]
                changed = True
                break
            if changed:
                break
    return segs


def _coverage(binary: np.ndarray, s: Seg, w: float) -> tuple[float, int]:
    """(fraction of the axis covered by ink, number of clear gaps along it): a dashed bend line has
    several gaps of a stroke width or more."""
    n = max(3, int(s.length))
    pos = s.p0[None] + np.linspace(0, s.length, n)[:, None] * s.d[None]
    offs = np.arange(-2, 3, 1.0)
    pts = pos[:, None, :] + offs[None, :, None] * s.n[None, None, :]
    x = np.clip(np.round(pts[..., 0]).astype(int), 0, binary.shape[1] - 1)
    y = np.clip(np.round(pts[..., 1]).astype(int), 0, binary.shape[0] - 1)
    on = binary[y, x].max(axis=1) > 0
    cov = float(on.mean())
    gaps, run = 0, 0
    for v in on:
        if v:
            if run >= max(2.0 * w, 5.0):
                gaps += 1
            run = 0
        else:
            run += 1
    return cov, gaps


def _end_profile(s: Seg, end: int, ink: np.ndarray, H: float, w: float) -> str:
    """What stands at one end of a segment: 'arrow' (small ink on both sides: arrowhead, tick, dot),
    'ext' (an extension line crossing it: ink far on one side, a short overshoot on the other),
    'T' (a long line on both sides: the segment just meets a part edge) or 'none'."""
    e = s.p1 if end else s.p0
    u = -s.d if end else s.d
    step = 2.0
    a = np.arange(-0.5 * H, 1.0 * H, step)
    h, wd = ink.shape

    def count(lo, hi, sgn):
        lat = np.arange(lo, hi, step) * sgn
        pts = e[None, None] + a[:, None, None] * u[None, None] + lat[None, :, None] * s.n[None, None]
        x = np.clip(np.round(pts[..., 0]).astype(int), 0, wd - 1)
        y = np.clip(np.round(pts[..., 1]).astype(int), 0, h - 1)
        return int(ink[y, x].sum()) * step * step

    t0 = 0.5 * max(s.thick, w) + 1.5
    need = 0.8 * w * w
    ls, rs = count(t0, 0.6 * H, 1.0) > need, count(t0, 0.6 * H, -1.0) > need
    lf, rf = count(1.5 * H, 2.4 * H, 1.0) > need, count(1.5 * H, 2.4 * H, -1.0) > need
    if lf and rf:
        return "T"
    if ls and rs and not (lf or rf):
        return "arrow"
    if ls and rs and (lf != rf):
        return "ext"
    return "none"


def _classify_segments(segs, boxes, pieces, in_word, H, w, size, dt, binary=None, text_mask=None) -> None:
    side_ink = binary if text_mask is None else (binary & (1 - text_mask))
    for s in segs:
        s.kind = "cut"
    info = {}
    owners = _text_owners(segs, boxes, H)
    for s in segs:
        if s.length < 2.0 * H:
            continue
        txt = id(s) in owners
        t0 = _end_terminated(s, 0, pieces, in_word, segs, H)
        t1 = _end_terminated(s, 1, pieces, in_word, segs, H)
        npiece = int(t0[0]) + int(t1[0])
        ncross = int(t0[1]) + int(t1[1])
        info[id(s)] = (txt, npiece, ncross)
        cov, gaps = _coverage(binary, s, w) if binary is not None else (1.0, 0)
        dashed = gaps >= 2 and cov < 0.93
        s.feat = dict(txt=txt, npiece=npiece, ncross=ncross, cov=cov, gaps=gaps, dashed=dashed, thick=s.thick, len=s.length / H)
        score = 2.0 * txt + 1.0 * npiece + 0.4 * ncross
        if dashed:  # a dashed line is a bend line
            continue
        p0, p1 = _end_profile(s, 0, side_ink, H, w), _end_profile(s, 1, side_ink, H, w)
        s.feat.update(ends=(p0, p1))
        good = [p in ("arrow", "ext") for p in (p0, p1)]
        both = False and all(good) and s.length >= 3.0 * H
        s.feat["both"] = both
        s.feat["strong"] = bool((txt and any(good) and "T" not in (p0, p1)) or both)
        if score >= 3.0 or (txt and npiece + ncross >= 1 and npiece >= 1) or both or s.feat["strong"]:
            s.kind = "dim"
    dims = [s for s in segs if s.kind == "dim"]
    queue = [t for t in segs if t.kind == "cut"]
    guard = 0
    while queue and guard < 400:
        guard += 1
        t = queue.pop()
        if t.kind != "cut" or t.length < 0.6 * H:
            continue
        for d in dims:
            if _ang_diff(_seg_angle(t), _seg_angle(d) + 90.0) > 12.0:
                continue
            A = np.array([t.d, -d.d]).T
            try:
                ts, ss = np.linalg.solve(A, d.p0 - t.p0)
            except np.linalg.LinAlgError:
                continue
            X = t.p0 + ts * t.d
            a = float(d.along(X))
            near_end = min(abs(a), abs(a - d.length)) <= 1.3 * H
            ends_near = min(abs(ts), abs(ts - t.length)) <= 1.2 * H
            if near_end and ends_near and -0.4 * H <= ts <= t.length + 0.4 * H:
                t.kind = "ext"
                rest = _split_ext(t, d, ts, segs, H, w, side_ink)
                if rest is not None:
                    segs.append(rest)
                    queue.append(rest)
                break
    DEBUG["seg_info"] = info


def _split_ext(t: Seg, d: Seg, ts: float, segs: list[Seg], H: float, w: float, side_ink: np.ndarray) -> Seg | None:
    """An extension line is often the continuation of a part edge, drawn as one stroke. Walk along ``t``
    from the dimension line and cut where the part begins: where ink shows up beside the line (a corner,
    a chamfer, a fillet). ``t`` keeps the extension, the returned segment is the part edge (or None)."""
    near_far = 0 if abs(ts) < abs(ts - t.length) else 1  # which end of t sits at the dimension line
    step = max(2.0, 0.25 * w)
    n = int(t.length / step)
    off = 0.5 * max(t.thick, w) + 2.5
    lat = np.array([off, off + 3.0, off + 6.0])
    cut_at = None
    run = 0
    for k in range(n):
        a = k * step if near_far == 0 else t.length - k * step
        if a < 0 or a > t.length:
            break
        dist = k * step
        if dist < 0.8 * H:
            run = 0
            continue
        p = t.p0 + a * t.d
        hit = False
        for sgn in (-1.0, 1.0):
            q = p[None] + (sgn * lat)[:, None] * t.n[None]
            x = np.clip(np.round(q[:, 0]).astype(int), 0, side_ink.shape[1] - 1)
            y = np.clip(np.round(q[:, 1]).astype(int), 0, side_ink.shape[0] - 1)
            if side_ink[y, x].any():
                hit = True
        run = run + 1 if hit else 0
        if run * step >= min(EXT_CORNER_RUN * H, EXT_CORNER_STROKES * max(t.thick, w)):
            cut_at = a + (run - 1) * step * (1 if near_far == 0 else -1) * -1 if False else a
            break
    if cut_at is None:
        return None
    a = cut_at
    if near_far == 0:
        rest = Seg(t.p0 + t.d * a, t.p1.copy(), t.thick)
        t.set(t.p0, t.p0 + t.d * a)
    else:
        rest = Seg(t.p0.copy(), t.p0 + t.d * a, t.thick)
        t.set(t.p0 + t.d * a, t.p1)
    return rest if rest.length > 0.5 * H else None


def _lone_glyphs(segs, pieces, lone, boxes, in_word, H) -> list[list[int]]:
    out = []
    for i in lone:
        c = pieces[i]
        for s in segs:
            if s.kind != "dim":
                continue
            a, p = float(s.along(c.center)), abs(float(s.perp(c.center)))
            if 0.15 * s.length <= a <= 0.85 * s.length and p <= 1.0 * H and 0.45 * H <= c.long <= 1.6 * H and c.short >= 0.25 * H:
                out.append([i])
                break
    return out


def _cluster_words(pieces: list[Comp], taken: set[int], segs: list[Seg], H: float, w: float, size: float,
                   from_outline) -> list[list[int]]:
    """Words made of glyph fragments that the row grouping could not use (pen dropouts break a glyph into
    several small pieces): small pieces that are not arrowheads, rings or long strokes are linked when
    their gaps are short; a cluster about one text line high and a few glyphs long is a word."""
    dims = [s_ for s_ in segs if s_.kind != "cut"]
    cand = []
    for i, c in enumerate(pieces):
        if i in taken or c.hole or c.ring is not None or c.n < max(4, 0.25 * w * w) or c.long > 1.8 * H:
            continue
        if any(np.hypot(*(c.center - e)) <= 0.9 * H + 0.5 * c.long for s_ in dims for e in (s_.p0, s_.p1)):
            continue  # arrowhead, tick or dot
        cand.append(i)
    if len(cand) < 2:
        return []
    bx0 = np.array([pieces[i].x0 for i in cand], float)
    by0 = np.array([pieces[i].y0 for i in cand], float)
    bx1 = np.array([pieces[i].x1 for i in cand], float)
    by1 = np.array([pieces[i].y1 for i in cand], float)
    gx = np.maximum(0, np.maximum(bx0[:, None], bx0[None]) - np.minimum(bx1[:, None], bx1[None]))
    gy = np.maximum(0, np.maximum(by0[:, None], by0[None]) - np.minimum(by1[:, None], by1[None]))
    link = np.hypot(gx, gy) <= CLUSTER_GAP * H
    parent = list(range(len(cand)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.nonzero(np.triu(link, 1))):
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for k in range(len(cand)):
        groups.setdefault(find(k), []).append(cand[k])
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        pts = np.vstack([pieces[i].pts for i in g]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        L, S = max(rw, rh) + 1, min(rw, rh) + 1
        if not (0.5 * H <= S <= 1.9 * H and 1.0 * H <= L <= 14 * H):
            continue
        if from_outline(g) or _circle_like(pieces, g, H) or any(_big_arc(pieces[i], H, w) for i in g):
            continue
        ctr = np.mean([pieces[i].center for i in g], axis=0)
        if any(np.hypot(*(ctr - e)) <= 1.6 * H for s_ in segs if s_.kind != "cut" for e in (s_.p0, s_.p1)):
            continue
        out.append(g)
    return out


def _graphics_pieces(pieces, in_word, segs, boxes, dim_mask, ring_ink, H, w, size) -> None:
    """Arrowheads, ticks, dots next to dimension lines; leaders (thin pieces touching a hole's ring or
    standing beside a word)."""
    dims = [s for s in segs if s.kind != "cut"]
    near_ring = cv2.dilate(ring_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * (1.5 * w + 2)) | 1,) * 2)) \
        if ring_ink.any() else None
    for i, c in enumerate(pieces):
        if i in in_word or c.n < 3:
            continue
        ok = False
        if c.long <= 1.4 * H:
            for s in dims:
                for e in (s.p0, s.p1):
                    if np.hypot(*(c.center - e)) <= 0.9 * H + 0.5 * c.long:
                        ok = True
                        break
                if ok:
                    break
        if not ok and c.long <= 6.0 * H and c.long >= 0.5 * H:
            p = c.pts.astype(int)
            if near_ring is not None and near_ring[p[:, 1], p[:, 0]].any():
                ok = True  # touches a hole's ring: its leader (or arrowhead)
        if not ok and 0.5 * H <= c.long <= 6.0 * H and c.short <= 0.5 * c.long:
            # leader: a thin piece that starts beside a word
            for b in boxes:
                poly = np.array(b.polygon, np.float32)
                d = min(abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True))
                        for x, y in (c.pts[0], c.pts[-1], c.center))
                if d <= 0.9 * H:
                    ok = True
                    break
        if ok:
            _paint(dim_mask, c)


def _seg_thickness(dt: np.ndarray, s: Seg, w: float) -> float:
    n = max(2, int(s.length / 3))
    t = np.linspace(0, s.length, n)
    pts = s.p0[None] + t[:, None] * s.d[None]
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, dt.shape[1] - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), 0, dt.shape[0] - 1)
    v = dt[y, x]
    v = v[v > 0]
    return float(2 * np.median(v)) if len(v) else w
