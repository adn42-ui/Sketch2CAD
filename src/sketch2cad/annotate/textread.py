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


def segment_chars(ink: np.ndarray, boxes: list[TextBox], ids: list[int], gray: np.ndarray | None = None,
                  min_extent: float = 2.0) -> tuple[list[tuple[float, float, float, float]], np.ndarray, np.ndarray, float, int]:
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
        (comps if inside[sel].mean() >= 0.6 else outer).append(item)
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
        if (u1 - u0) > 1.25 * H and (v1 - v0) > 0.5 * H:  # touching glyphs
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


def read_line(rec: CharRecogniser, gray: np.ndarray, ink: np.ndarray, boxes: list[TextBox], ids: list[int],
              params: ParseParams = DEFAULT) -> TextRead | None:
    chars, d, nrm, H, unclaimed = segment_chars(ink, boxes, ids, gray)
    if not chars:
        return None
    best = None
    for flip in (False, True):
        polys = _polys(chars, d, nrm, H, flip)
        probs = read_slots(rec, gray, polys)
        pt = parse_probs(probs, params)
        key = (pt.status != "unreadable", pt.best_prob)
        if best is None or key > best[0]:
            best = (key, flip, polys, probs, pt)
    _, flip, polys, probs, pt = best
    if stop_suspicion(chars, H):
        pt = _doubt_missing_stop(pt)
    if unclaimed and pt.status == "ok":
        pt = _doubt_truncated(pt)
    allp = np.vstack(polys)
    u, v = allp @ d, allp @ nrm
    box = [[float(a), float(b)] for a, b in (np.array([u.min(), v.min()]) @ np.array([d, nrm]),
                                              np.array([u.max(), v.min()]) @ np.array([d, nrm]),
                                              np.array([u.max(), v.max()]) @ np.array([d, nrm]),
                                              np.array([u.min(), v.max()]) @ np.array([d, nrm]))]
    direction = tuple((-d if flip else d).tolist())
    return TextRead(box, pt, probs, H, direction, list(ids))


def read_text(rec: CharRecogniser, gray: np.ndarray, text_ink: np.ndarray, boxes: list[TextBox],
              params: ParseParams = DEFAULT) -> list[TextRead]:
    """Read every word box of a page: group into lines, segment, recognise, parse."""
    out = []
    for ids in group_lines(boxes):
        r = read_line(rec, gray, text_ink, boxes, ids, params)
        if r is not None:
            out.append(r)
    return out
