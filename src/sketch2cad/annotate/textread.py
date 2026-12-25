"""From word boxes (WP8) to parsed text: group words into lines, cut characters, recognise, parse.

``separate_annotations`` returns one oriented box per *word*, with the text ink labelled but not
split into characters. The recogniser (WP9) needs one box per character, in reading order, in the
text's own frame. This module bridges the two:

1. **Lines.** Word boxes with nearly the same angle, on the same baseline and a word space apart
   ("2x" and "Ø6") are merged into one reading line (union-find).
2. **Characters.** The page ink inside the line (components lying mostly inside the word boxes) is split into 8-connected components, each
   measured in the line's frame (``u`` along the baseline, ``v`` across). Components whose ``u``
   intervals overlap (the two bars of "=", a detached stroke of a "5") are merged; components that
   are much wider than a glyph (touching letters) are cut at the lowest column of ink inside them.
   Each character box is the component's box in the frame plus a margin of 0.1 glyph heights, which
   is the margin of the ground-truth character boxes the recogniser was trained on.
3. **Orientation.** The separator knows the baseline only up to 180 degrees (text written upwards
   along a vertical dimension line is reported as reading downwards). Both orientations are
   recognised and parsed and the one whose best grammar-valid reading is more probable wins.
4. **Parse.** :func:`sketch2cad.annotate.parse.parse_probs` on the slot probabilities.

Everything is in page pixels, y down.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..ink.classes import TextBox
from .parse import DEFAULT, ParseParams, ParsedText, Reading, canonical_text, classify, interpret, parse_probs
from .recognise import CharRecogniser, group_crops, REJECT_INDEX

SPLIT_WIDES = (0.9,)  # glyph-width thresholds (in H) of the extra cut hypotheses
GAP_ABS, GAP_REL = 0.3, 0.2  # gap rule: wider than GAP_ABS H and GAP_REL H wider than the tightest gap
GAP_RULE = True  # doubt a number with an unexplained wide gap (round 3)
SPLIT_HYPOTHESIS = True  # also read with narrower touching glyphs cut (round 3)
OVERHANG_CHECK = False  # (tried: costs usable correct readings, prevents no wrong one) # word boxes extend beyond the cut characters: doubt (round 3)
TOUCH_RESCUE = True  # rescue glyphs fused to a line (WP8/9 round 3); False = old behaviour
MARGIN = 0.1  # of the glyph height, like the ground-truth boxes


@dataclass
class TextRead:
    """One reading line: where it is, what it says."""

    polygon: list[list[float]]  # 4 corners, page px (union box of the line, frame of the winning orientation)
    parsed: ParsedText
    probs: np.ndarray  # (n_slots, N_CLASSES) in reading order
    height: float  # glyph height, px
    direction: tuple[float, float]  # unit reading direction on the page (y down)
    box_ids: list[int] = field(default_factory=list)  # source TextBox indices


# --------------------------------------------------------------------------- #
# Lines
# --------------------------------------------------------------------------- #


def _frame(tb: TextBox):
    a = math.radians(tb.angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    return d, np.array([-d[1], d[0]])


def group_lines(boxes: list[TextBox], gap_factor: float = 1.1, offset_factor: float = 0.5) -> list[list[int]]:
    """Merge word boxes that sit on one baseline into reading lines (lists of box indices)."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    info = []
    for tb in boxes:
        d, nrm = _frame(tb)
        poly = np.asarray(tb.polygon, float)
        info.append((d, nrm, poly.mean(axis=0), max(tb.height, 1.0), poly @ d))
    for i in range(n):
        for j in range(i + 1, n):
            di, ni, ci, hi, ui = info[i]
            dj, nj, cj, hj, uj = info[j]
            da = abs(boxes[i].angle_deg - boxes[j].angle_deg)
            if min(da, 180 - da) > 10:
                continue
            H = 0.5 * (hi + hj)
            if abs(float((cj - ci) @ ni)) > offset_factor * H:
                continue
            gap = max(uj.min() - ui.max(), ui.min() - uj.max(), 0.0)
            if gap <= gap_factor * H:
                parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# --------------------------------------------------------------------------- #
# Characters
# --------------------------------------------------------------------------- #


def _split_wide(cols: np.ndarray, u0: float, H: float) -> list[float]:
    """Cut positions (in u) inside a wide component: lowest-ink columns, one per missing glyph."""
    width = cols.size
    n_cut = int(round(width / (0.62 * H))) - 1
    cuts: list[float] = []
    if n_cut <= 0:
        return cuts
    sm = np.convolve(cols.astype(float), np.ones(3) / 3, mode="same")
    for k in range(1, n_cut + 1):
        centre = int(round(k * width / (n_cut + 1)))
        lo, hi = max(1, centre - int(0.25 * H)), min(width - 1, centre + int(0.25 * H) + 1)
        if hi <= lo:
            continue
        cuts.append(u0 + lo + int(np.argmin(sm[lo:hi])))
    return cuts


def _dot_blobs(gray: np.ndarray, local: np.ndarray, mask: np.ndarray, H: float) -> list[np.ndarray]:
    """Small dark blobs inside the line that the ink mask lost (decimal points, commas): the mask is
    thresholded and cleaned for strokes, and a full stop of a thin pen is a smudge a few pixels wide.
    Found in the gray page, away from the glyph strokes already taken."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    g = gray[y0:y1, x0:x1].astype(np.float32)
    m = mask[y0:y1, x0:x1].astype(bool)
    lo, bg = float(np.percentile(g[m], 2)), float(np.percentile(g[m], 90))
    if bg - lo < 12:
        return []
    ink = (g < lo + 0.6 * (bg - lo)) & m
    r = max(2, int(round(0.07 * H)))
    glyph = cv2.dilate(local[y0:y1, x0:x1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    ink &= glyph == 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        w_, h_, a_ = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT], stats[k, cv2.CC_STAT_AREA]
        if 0.06 * H <= max(w_, h_) <= 0.4 * H and a_ >= 0.5 * w_ * h_ and a_ >= (0.04 * H) ** 2:
            yy, xx = np.nonzero(lab == k)
            out.append(np.column_stack([xx + x0, yy + y0]).astype(float))
    return out


def _add_gap_dots(gray: np.ndarray, merged: list[list], d: np.ndarray, nrm: np.ndarray, H: float,
                  min_evidence: float = 0.4) -> list[list]:
    """Full stops too faint for the ink mask: look for a dark spot in the gap between two neighbouring
    glyphs, low in the line (``v`` has an unknown 180-degree sense here, so the low and the high strip
    are both tried and the darker spot wins). Evidence is the spot's darkness as a share of the glyph
    strokes' darkness; below ``min_evidence`` no dot is added."""
    glyphs = [c for c in merged if (c[3] - c[2]) >= 0.4 * H]
    if len(glyphs) < 2:
        return merged
    gv0, gv1 = min(c[2] for c in glyphs), max(c[3] for c in glyphs)
    R = gv1 - gv0
    sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(0.7, 0.03 * H))
    allu = np.concatenate([c[4] for c in glyphs])
    allv = np.concatenate([c[5] for c in glyphs])
    pts = np.column_stack([allu, allv]) @ np.array([d, nrm])
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, gray.shape[1] - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, gray.shape[0] - 1)
    lo = float(np.percentile(sm[yi, xi], 5))
    bg = float(np.percentile(sm[yi, xi], 99))
    if bg - lo < 10:
        return merged
    out = list(merged)
    for left, right in zip(merged[:-1], merged[1:]):
        gap = right[0] - left[1]
        if gap < 0.18 * H:
            continue
        us = np.arange(left[1] + 0.03 * H, right[0] - 0.03 * H, 1.0)
        best = (0.0, None)
        for v_lo, v_hi in ((gv1 - 0.3 * R, gv1 + 0.05 * R), (gv0 - 0.05 * R, gv0 + 0.3 * R)):
            vs = np.arange(v_lo, v_hi, 1.0)
            if len(us) == 0 or len(vs) == 0:
                continue
            uu, vv = np.meshgrid(us, vs)
            xy = np.column_stack([uu.ravel(), vv.ravel()]) @ np.array([d, nrm])
            xs = np.clip(np.round(xy[:, 0]).astype(int), 0, gray.shape[1] - 1)
            ys = np.clip(np.round(xy[:, 1]).astype(int), 0, gray.shape[0] - 1)
            vals = sm[ys, xs]
            k = int(np.argmin(vals))
            ev = (bg - float(vals[k])) / (bg - lo)
            if ev > best[0]:
                best = (ev, (float(uu.ravel()[k]), float(vv.ravel()[k])))
        if best[1] is not None and best[0] >= min_evidence:
            uc, vc = best[1]
            r = 0.06 * H
            out.append([uc - r, uc + r, vc - r, vc + r, np.array([uc]), np.array([vc])])
    out.sort(key=lambda c: 0.5 * (c[0] + c[1]))
    return out


def _peel_dots(u: np.ndarray, v: np.ndarray, u0: float, u1: float, H: float, band: tuple[float, float]) -> list[tuple[float, float]]:
    """Cut points (in u) that separate a small full stop from the glyph it touched.

    Blur and thresholding often join a full stop to the next digit. Its mark is a run of leading (or
    trailing) columns whose ink is only a few pixels tall, sits at one extreme of the line's height
    band (the low end of an upright line, the other end if the line is 180 degrees turned), is
    narrower than a third of a glyph and is followed by columns of normal glyph height.
    """
    n = int(u1 - u0) + 1
    idx = np.clip((u - u0).astype(int), 0, n - 1)
    vmin = np.full(n, np.inf)
    vmax = np.full(n, -np.inf)
    np.minimum.at(vmin, idx, v)
    np.maximum.at(vmax, idx, v)
    ext = np.where(np.isfinite(vmin), vmax - vmin + 1, 0.0)
    b0, b1 = band
    R = max(b1 - b0, 1.0)

    def low_or_high(c0, c1):
        rel = ((vmin[c0:c1] + vmax[c0:c1]) / 2 - b0) / R
        r = float(np.nanmean(rel[np.isfinite(rel)])) if np.isfinite(rel).any() else 0.5
        return r > 0.8 or r < 0.2

    cuts = []
    # leading run
    k = 0
    while k < n and 0 < ext[k] <= 0.22 * H:
        k += 1
    if 0.1 * H <= k <= 0.3 * H and n - k >= 0.4 * H and ext[k:k + max(2, int(0.1 * H))].max() > 0.5 * H and low_or_high(0, k):
        cuts.append(u0 + k)
    k = 0
    while k < n and 0 < ext[n - 1 - k] <= 0.22 * H:
        k += 1
    if 0.1 * H <= k <= 0.3 * H and n - k >= 0.4 * H and ext[max(n - k - max(2, int(0.1 * H)), 0):n - k].max() > 0.5 * H and low_or_high(n - k, n):
        cuts.append(u0 + n - k)
    return cuts


def _inbox_parts(pts: np.ndarray, d: np.ndarray, nrm: np.ndarray, H: float) -> list[list]:
    """Glyph-sized pieces of the part of a component inside the word boxes, after taking out the stretch of
    line that runs along the baseline (a horizontal opening of 1.0 H in the text frame)."""
    u, v = pts @ d, pts @ nrm
    iu = np.round(u - u.min()).astype(int)
    iv = np.round(v - v.min()).astype(int)
    img = np.zeros((iv.max() + 1, iu.max() + 1), np.uint8)
    img[iv, iu] = 1
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    L = max(3, int(round(1.0 * H)))
    line = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
    line = cv2.dilate(line, np.ones((3, 3), np.uint8))
    keep = line[iv, iu] == 0
    if keep.sum() < 0.05 * H * H:
        return []
    kp = pts[keep]
    win = np.zeros((int(kp[:, 1].max() - kp[:, 1].min()) + 3, int(kp[:, 0].max() - kp[:, 0].min()) + 3), np.uint8)
    ox, oy = int(kp[:, 0].min()) - 1, int(kp[:, 1].min()) - 1
    win[(kp[:, 1] - oy).astype(int), (kp[:, 0] - ox).astype(int)] = 1
    n, lab = cv2.connectedComponents(win, connectivity=8)
    out = []
    for k in range(1, n):
        ty, tx = np.nonzero(lab == k)
        if len(tx) < 0.04 * H * H:
            continue
        q = np.column_stack([tx + ox, ty + oy]).astype(float)
        a, b = q @ d, q @ nrm
        w_, h_ = np.ptp(a) + 1, np.ptp(b) + 1
        if w_ > 1.6 * H or h_ > 1.5 * H or (w_ > 0.8 * H and h_ < 0.25 * H):
            continue
        out.append([float(a.min()), float(a.max()) + 1, float(b.min()), float(b.max()) + 1, a, b, ty + oy, tx + ox])
    return out


def segment_chars(ink: np.ndarray, boxes: list[TextBox], ids: list[int], gray: np.ndarray | None = None,
                  min_extent: float = 2.0, wide: float = 1.25) -> tuple[list[tuple[float, float, float, float]], np.ndarray, np.ndarray, float, int]:
    """Character boxes ``(u0, u1, v0, v1)`` of one reading line in its frame, left to right.

    Returns ``(boxes, d, nrm, glyph_height, unclaimed)`` where ``unclaimed`` counts glyph-sized ink pieces
    left beside the line's ends (the separator may have cut the line short). ``ink`` is the binary ink image of the page; with
    ``gray`` (the page) full stops lost in the mask are recovered from it.
    """
    tb0 = boxes[ids[0]]
    d, nrm = _frame(tb0)
    mask = np.zeros(ink.shape, np.uint8)
    for i in ids:
        cv2.fillPoly(mask, [np.round(np.asarray(boxes[i].polygon)).astype(np.int32)], 1)
    H = float(np.median([max(boxes[i].height, 1.0) for i in ids]))
    # All ink of the page, not only the pixels the separator called text: it often gives a glyph's
    # lower strokes to a neighbouring line. A component belongs to the line when most of it is inside
    # the word boxes, so a long line passing the box is not taken.
    ys, xs = np.nonzero(mask)
    pad = int(1.8 * H) + 2
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, ink.shape[1])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, ink.shape[0])
    window = (ink[y0:y1, x0:x1] > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(window, connectivity=8)
    inside = mask[y0:y1, x0:x1].astype(bool)
    local = np.zeros(ink.shape, np.uint8)
    comps, outer = [], []
    for k in range(1, n):
        sel = lab == k
        yy, xx = np.nonzero(sel)
        pts = np.column_stack([xx + x0, yy + y0]).astype(float)
        u, v = pts @ d, pts @ nrm
        if max(np.ptp(u), np.ptp(v)) + 1 < min_extent:
            continue
        item = [float(u.min()), float(u.max()) + 1, float(v.min()), float(v.max()) + 1, u, v, yy + y0, xx + x0]
        ins = inside[sel]
        # Text touching a dimension or part line fuses with it into one component that runs far outside
        # the word boxes (and may still lie mostly inside them when the line is short): take only the
        # pixels inside the boxes, minus the stretch of line among them.
        if TOUCH_RESCUE and (~ins).sum() >= 0.1 * H * H and ins.sum() >= 0.08 * H * H:
            outer.append(item)
            comps.extend(_inbox_parts(pts[ins], d, nrm, H))
            continue
        (comps if ins.mean() >= 0.6 else outer).append(item)
    # Words the separator cut short ("T" of "T=1.5" left outside its box): glyph-sized ink next to either
    # end of the line, on the same band, is part of it. Long strokes (dimension / part lines) are too big.
    if comps:
        v_lo, v_hi = min(c[2] for c in comps), max(c[3] for c in comps)
        for _ in range(2):
            u_lo, u_hi = min(c[0] for c in comps), max(c[1] for c in comps)
            grew = False
            for c in list(outer):
                w_, h_ = c[1] - c[0], c[3] - c[2]
                near = (u_lo - 1.2 * H <= c[1] and c[0] <= u_lo) or (u_hi <= c[1] and c[0] <= u_hi + 1.2 * H)
                if (near and 0.3 * H <= h_ <= 1.3 * H and w_ <= 1.1 * H and c[2] >= v_lo - 0.3 * H and c[3] <= v_hi + 0.3 * H
                        and (min(c[3], v_hi) - max(c[2], v_lo)) >= 0.6 * h_):
                    comps.append(c)
                    outer.remove(c)
                    grew = True
            if not grew:
                break
    unclaimed = 0
    if comps:  # glyph-sized ink left beside either end: the line may be cut short
        u_lo, u_hi = min(c[0] for c in comps), max(c[1] for c in comps)
        v_lo, v_hi = min(c[2] for c in comps), max(c[3] for c in comps)
        for c in outer:
            w_, h_ = c[1] - c[0], c[3] - c[2]
            near = (u_lo - 1.5 * H <= c[1] and c[0] <= u_lo) or (u_hi <= c[1] and c[0] <= u_hi + 1.5 * H)
            if near and h_ >= 0.25 * H and w_ <= 2.0 * H and h_ <= 1.5 * H and (min(c[3], v_hi) - max(c[2], v_lo)) >= 0.4 * h_:
                unclaimed += 1
    for c in comps:
        local[c[6], c[7]] = 1
    comps = [c[:6] for c in comps]
    if gray is not None and comps:
        gu0, gu1 = min(c[0] for c in comps), max(c[1] for c in comps)
        gv0, gv1 = min(c[2] for c in comps), max(c[3] for c in comps)
        for pts in _dot_blobs(gray, local, mask, H):
            u, v = pts @ d, pts @ nrm
            # a full stop sits between glyphs and low in the line (which end of ``v`` is low depends on
            # the 180-degree orientation, still unknown here, so either extreme qualifies)
            rel = (v.mean() - gv0) / max(gv1 - gv0, 1.0)
            if gu0 < u.mean() < gu1 and (rel > 0.6 or rel < 0.4):
                comps.append([float(u.min()), float(u.max()) + 1, float(v.min()), float(v.max()) + 1, u, v])
    comps.sort(key=lambda c: 0.5 * (c[0] + c[1]))
    merged: list[list] = []
    for c in comps:
        if merged:
            m = merged[-1]
            ov = min(m[1], c[1]) - max(m[0], c[0])
            if ov > 0.5 * min(m[1] - m[0], c[1] - c[0]):
                m[0], m[1], m[2], m[3] = min(m[0], c[0]), max(m[1], c[1]), min(m[2], c[2]), max(m[3], c[3])
                m[4], m[5] = np.concatenate([m[4], c[4]]), np.concatenate([m[5], c[5]])
                continue
        merged.append(c)
    if gray is not None:
        merged = _add_gap_dots(gray, merged, d, nrm, H)
    out: list[tuple[float, float, float, float]] = []
    band = (min((c[2] for c in merged if (c[3] - c[2]) >= 0.4 * H), default=0.0),
            max((c[3] for c in merged if (c[3] - c[2]) >= 0.4 * H), default=H))
    split_merged = []
    for c in merged:  # a full stop fused to its neighbour becomes a piece of its own
        u0, u1, v0, v1, u, v = c
        cuts = _peel_dots(u, v, u0, u1, H, band) if (v1 - v0) >= 0.4 * H and (u1 - u0) >= 0.8 * H else []
        edges = [u0, *sorted(cuts), u1]
        if len(edges) == 2:
            split_merged.append(c)
            continue
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (u >= a) & (u < b + (1 if b == u1 else 0))
            if sel.any():
                split_merged.append([float(u[sel].min()), float(u[sel].max()) + 1, float(v[sel].min()), float(v[sel].max()) + 1, u[sel], v[sel]])
    merged = split_merged
    for u0, u1, v0, v1, u, v in merged:
        if (u1 - u0) > wide * H and (v1 - v0) > 0.5 * H:  # touching glyphs
            cols = np.bincount(np.clip((u - u0).astype(int), 0, int(u1 - u0)), minlength=int(u1 - u0) + 1)
            cuts = _split_wide(cols, u0, H)
            edges = [u0, *cuts, u1]
            for a, b in zip(edges[:-1], edges[1:]):
                sel = (u >= a) & (u < b + (1 if b == u1 else 0))
                if sel.any():
                    out.append((float(u[sel].min()), float(u[sel].max()) + 1, float(v[sel].min()), float(v[sel].max()) + 1))
        else:
            out.append((u0, u1, v0, v1))
    return out, d, nrm, H, unclaimed


def stop_suspicion(chars, H: float) -> list[int]:
    """Slots next to which a full stop may have been lost: a glyph box much wider than its neighbours
    (a stop fused to a digit) or a gap much wider than the others. Indices into ``chars`` (left to right)."""
    tall = [c for c in chars if (c[3] - c[2]) >= 0.4 * H]
    if GAP_RULE and len(tall) >= 2:
        # a gap clearly wider than the tightest gap of the line, with no full stop piece in it, is where
        # a faint full stop may have been (66.5 read as 665): the number is doubted
        gs = np.array([b[0] - a[1] for a, b in zip(chars[:-1], chars[1:])])
        if len(gs) >= 2:
            lo = float(max(gs.min(), 0.0))
            hits = [i for i, g in enumerate(gs) if g > GAP_ABS * H and g >= lo + GAP_REL * H]
            if hits:
                return sorted({j for i in hits for j in (i, i + 1)})
    if len(tall) < 3:
        return []
    widths = np.array([c[1] - c[0] for c in tall])
    gaps = np.array([b[0] - a[1] for a, b in zip(chars[:-1], chars[1:])])
    out = []
    wmed = float(np.median(widths))
    for i, c in enumerate(chars):
        if (c[1] - c[0]) > 1.45 * wmed and (c[1] - c[0]) > 0.8 * H and (c[3] - c[2]) >= 0.4 * H:
            out.append(i)
    if len(gaps) >= 2:
        gmed = float(np.median(gaps))
        for i, g in enumerate(gaps):
            if g > max(2.2 * max(gmed, 0.05 * H), 0.45 * H):
                out += [i, i + 1]
    return sorted(set(out))


def _doubt_missing_stop(pt: ParsedText) -> ParsedText:
    """A reading without a decimal point that sits next to a suspected lost full stop is not trusted: it
    becomes ambiguous, and the readings with a point put in (at each position) are listed."""
    if pt.status != "ok" or pt.kind in ("unknown", "angle") or "." in pt.text:
        return pt
    digits = [m.start() for m in re.finditer(r"\d", pt.text)]
    alts: list[Reading] = []
    base = pt.text.replace(" ", "")
    raw_positions = [i for i, ch in enumerate(base) if ch.isdigit()]
    for k in range(len(raw_positions) - 1):
        i, j = raw_positions[k], raw_positions[k + 1]
        if j != i + 1:
            continue
        cand = base[: i + 1] + "." + base[i + 1:]
        kind = classify(cand)
        if kind is None:
            continue
        value, count, extra = interpret(cand, kind)
        if value <= 0:
            continue
        alts.append(Reading(canonical_text(cand, kind), kind, value, count, extra, 0.25 * pt.best_prob, cand))
    if not alts:
        return pt
    first = Reading(pt.text, pt.kind, pt.value, pt.count, pt.extra, pt.best_prob, base)
    return ParsedText(pt.text, pt.kind, pt.value, pt.count, pt.extra, min(pt.confidence, 0.35), "ambiguous",
                      [first] + alts[: DEFAULT.n_alternatives], pt.argmax_text, pt.context_changed, pt.grammar_mass,
                      pt.best_prob)


def _doubt_truncated(pt: ParsedText) -> ParsedText:
    """Ink that looks like more text sits right beside the line: a reading that is complete as far as the
    grammar goes ("14" of "149") is not trusted. The reading stays the best guess."""
    first = Reading(pt.text, pt.kind, pt.value, pt.count, pt.extra, pt.best_prob, "")
    return ParsedText(pt.text, pt.kind, pt.value, pt.count, pt.extra, min(pt.confidence, 0.35), "ambiguous",
                      [first, *pt.alternatives][: DEFAULT.n_alternatives], pt.argmax_text, pt.context_changed,
                      pt.grammar_mass, pt.best_prob)


def _polys(chars, d, nrm, H, flip: bool) -> list[np.ndarray]:
    """Polygons BL, BR, TR, TL in the text frame, reading order; ``flip`` reads the line the other way round."""
    pad = MARGIN * H
    res = []
    for u0, u1, v0, v1 in chars:
        u0, u1, v0, v1 = u0 - pad, u1 + pad, v0 - pad, v1 + pad
        if not flip:  # reading along d, text up = -nrm
            res.append(np.array([u0 * d + v1 * nrm, u1 * d + v1 * nrm, u1 * d + v0 * nrm, u0 * d + v0 * nrm]))
        else:  # reading along -d, text up = +nrm
            res.append(np.array([u1 * d + v0 * nrm, u0 * d + v0 * nrm, u0 * d + v1 * nrm, u1 * d + v1 * nrm]))
    return res[::-1] if flip else res


# --------------------------------------------------------------------------- #
# Whole line
# --------------------------------------------------------------------------- #


def read_slots(rec: CharRecogniser, gray: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    patches, feats = group_crops(gray, polys)
    return rec.predict_proba(patches, feats)


def _hypothesis(rec, gray, chars, d, nrm, H, params):
    """Best orientation for one segmentation: ``(key, flip, polys, probs, parsed)``."""
    best = None
    for flip in (False, True):
        polys = _polys(chars, d, nrm, H, flip)
        probs = read_slots(rec, gray, polys)
        pt = parse_probs(probs, params)
        key = (pt.status != "unreadable", pt.best_prob)
        if best is None or key > best[0]:
            best = (key, flip, polys, probs, pt)
    return best


def _per_slot(pt: ParsedText, n: int) -> float:
    return math.log(max(pt.best_prob, 1e-12)) / max(n, 1)


def read_line(rec: CharRecogniser, gray: np.ndarray, ink: np.ndarray, boxes: list[TextBox], ids: list[int],
              params: ParseParams = DEFAULT) -> TextRead | None:
    chars, d, nrm, H, unclaimed = segment_chars(ink, boxes, ids, gray)
    if not chars:
        return None
    best = _hypothesis(rec, gray, chars, d, nrm, H, params)
    rival = None
    if SPLIT_HYPOTHESIS:
        # touching glyphs narrower than the usual cut threshold ("28" in a pen that blurs): read the
        # line again with every such component cut (at each threshold of SPLIT_WIDES), keep the best
        # reading per slot, and when readings disagree about the value say so instead of picking silently
        seen = {len(chars)}
        hyps = [(best, chars)]
        for wd in SPLIT_WIDES:
            ch2 = segment_chars(ink, boxes, ids, gray, wide=wd)[0]
            if len(ch2) in seen or not ch2:
                continue
            seen.add(len(ch2))
            hyps.append((_hypothesis(rec, gray, ch2, d, nrm, H, params), ch2))
        hyps.sort(key=lambda h: (h[0][0][0], _per_slot(h[0][4], len(h[1]))), reverse=True)
        best, chars = hyps[0]
        a = best[4]
        for h, _c in hyps[1:]:
            b = h[4]
            if a.status != "unreadable" and b.status != "unreadable" and (a.kind, a.value, a.count) != (b.kind, b.value, b.count):
                rival = b
                break
    _, flip, polys, probs, pt = best
    if rival is not None and pt.status == "ok":
        first = Reading(pt.text, pt.kind, pt.value, pt.count, pt.extra, pt.best_prob, "")
        other = Reading(rival.text, rival.kind, rival.value, rival.count, rival.extra, rival.best_prob, "")
        pt = ParsedText(pt.text, pt.kind, pt.value, pt.count, pt.extra, min(pt.confidence, 0.35), "ambiguous",
                        [first, other, *pt.alternatives][: DEFAULT.n_alternatives + 1], pt.argmax_text,
                        pt.context_changed, pt.grammar_mass, pt.best_prob)
    if stop_suspicion(chars, H):
        pt = _doubt_missing_stop(pt)
    if (unclaimed or _box_overhang(chars, boxes, ids, d, H)) and pt.status == "ok":
        pt = _doubt_truncated(pt)
    allp = np.vstack(polys)
    u, v = allp @ d, allp @ nrm
    box = [[float(a), float(b)] for a, b in (np.array([u.min(), v.min()]) @ np.array([d, nrm]),
                                              np.array([u.max(), v.min()]) @ np.array([d, nrm]),
                                              np.array([u.max(), v.max()]) @ np.array([d, nrm]),
                                              np.array([u.min(), v.max()]) @ np.array([d, nrm]))]
    direction = tuple((-d if flip else d).tolist())
    return TextRead(box, pt, probs, H, direction, list(ids))


def _box_overhang(chars, boxes: list[TextBox], ids: list[int], d: np.ndarray, H: float) -> bool:
    """The separator's word boxes reach well past the characters that were cut: something in the word was
    lost (a glyph that fused with a line, a digit that was not claimed), so a complete-looking reading is
    not to be trusted."""
    if not OVERHANG_CHECK or not chars:
        return False
    pts = np.vstack([np.asarray(boxes[i].polygon, float) for i in ids]) @ d
    c0, c1 = min(c[0] for c in chars), max(c[1] for c in chars)
    return bool((c0 - pts.min()) > 0.6 * H or (pts.max() - c1) > 0.6 * H)


def read_text(rec: CharRecogniser, gray: np.ndarray, text_ink: np.ndarray, boxes: list[TextBox],
              params: ParseParams = DEFAULT) -> list[TextRead]:
    """Read every word box of a page: group into lines, segment, recognise, parse."""
    out = []
    for ids in group_lines(boxes):
        r = read_line(rec, gray, text_ink, boxes, ids, params)
        if r is not None:
            out.append(r)
    return out
