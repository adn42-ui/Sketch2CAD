"""Detection fixes (WP10 detection work): rectangular cutouts, hole diameter, fillet vs chamfer.

All shapes are drawn with ``cv2`` on a blank page, so these tests need no generator or camera.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from sketch2cad.ink.classical import (
    classify_ink,
    inner_end_ratios,
    inner_region,
    opening_is_square,
    ring_radius,
)


def _page(h=400, w=500):
    return np.zeros((h, w), np.uint8)


def _stroke_ring(img, center, radius, t):
    cv2.circle(img, center, int(round(radius)), 1, t, cv2.LINE_8)


def _rect(img, x0, y0, x1, y1, t, corner=0):
    if corner <= 0:
        cv2.rectangle(img, (x0, y0), (x1, y1), 1, t)
        return
    c = corner
    cv2.line(img, (x0 + c, y0), (x1 - c, y0), 1, t)
    cv2.line(img, (x0 + c, y1), (x1 - c, y1), 1, t)
    cv2.line(img, (x0, y0 + c), (x0, y1 - c), 1, t)
    cv2.line(img, (x1, y0 + c), (x1, y1 - c), 1, t)
    for (cx, cy, a0) in ((x0 + c, y0 + c, 180), (x1 - c, y0 + c, 270), (x1 - c, y1 - c, 0), (x0 + c, y1 - c, 90)):
        cv2.ellipse(img, (cx, cy), (c, c), 0, a0, a0 + 90, 1, t)


def _stadium(img, cx, cy, length, width, t):
    """Horizontal obround: outline of the capsule of the given outer length and width."""
    r = width // 2
    half = length // 2 - r
    cv2.line(img, (cx - half, cy - r), (cx + half, cy - r), 1, t)
    cv2.line(img, (cx - half, cy + r), (cx + half, cy + r), 1, t)
    cv2.ellipse(img, (cx - half, cy), (r, r), 0, 90, 270, 1, t)
    cv2.ellipse(img, (cx + half, cy), (r, r), 0, -90, 90, 1, t)


def _route(img):
    w = 8.0
    ys, xs = np.nonzero(img)
    size = float(math.hypot(np.ptp(xs), np.ptp(ys)))
    return classify_ink(img, w, size * 8), w


@pytest.mark.parametrize("radius,t", [(20, 6), (35, 8), (60, 10)])
def test_round_ring_is_a_hole_with_unbiased_radius(radius, t):
    img = _page(300, 300)
    _stroke_ring(img, (150, 150), radius, t)
    r, _ = _route(img)
    assert len(r.holes) == 1 and not r.slots
    assert r.holes[0].radius == pytest.approx(radius, abs=0.6)


def test_ring_radius_area_model_matches_ideal_ring_for_any_stroke_width():
    for t in (4, 8, 16):
        img = _page(300, 300)
        _stroke_ring(img, (150, 150), 50, t)
        assert ring_radius(img, 49.4, float(t)) == pytest.approx(50.0, abs=0.6)


def test_ring_radius_keeps_the_fit_when_the_ring_is_not_closed():
    img = _page(300, 300)
    cv2.ellipse(img, (150, 150), (50, 50), 0, 20, 330, 1, 8)
    assert ring_radius(img, 47.0, 8.0) == 47.0


@pytest.mark.parametrize("t", [6, 8])
def test_rectangular_cutout_is_not_a_hole_or_slot(t):
    for box in ((100, 100, 200, 220), (100, 100, 180, 190), (100, 100, 220, 180)):
        img = _page()
        _rect(img, *box, t)
        r, _ = _route(img)
        assert not r.holes and not r.slots, box


def test_square_cutout_is_not_a_hole():
    img = _page()
    _rect(img, 120, 120, 220, 220, 8)
    r, _ = _route(img)
    assert not r.holes and not r.slots


def test_rounded_rectangle_with_small_corners_is_a_cutout():
    img = _page()
    _rect(img, 100, 80, 180, 220, 6, corner=12)
    r, _ = _route(img)
    assert not r.holes and not r.slots


def test_obround_slot_stays_a_slot():
    for length, width in ((140, 50), (200, 70), (110, 45)):
        img = _page()
        _stadium(img, 250, 200, length, width, 6)
        r, _ = _route(img)
        assert len(r.slots) == 1 and not r.holes, (length, width)


def test_opening_verdicts():
    sq = _page()
    _rect(sq, 100, 100, 200, 220, 8)
    ring = _page()
    _stroke_ring(ring, (150, 150), 40, 8)
    sl = _page()
    _stadium(sl, 250, 200, 160, 56, 6)
    assert opening_is_square(sq) is True
    assert opening_is_square(ring) is False
    assert opening_is_square(sl) is False
    assert opening_is_square(np.zeros((50, 50), np.uint8)) is None  # no ink, no paper enclosed


def test_inner_region_is_the_enclosed_paper():
    img = _page()
    _rect(img, 100, 100, 200, 220, 6)
    inner = inner_region(img)
    # paper inside a 100 x 120 box with 6 px strokes: 94 x 114
    assert len(inner) == pytest.approx(94 * 114, rel=0.03)
    ratios = inner_end_ratios(inner)
    assert ratios is not None and ratios[1] > 0.9 and ratios[2] > 0.9


# --------------------------------------------------------------------------- #
# Whole-pipeline checks on drawn outlines: fillet vs chamfer, chamfers cut by a pen skip
# --------------------------------------------------------------------------- #

from sketch2cad.detect import detect  # noqa: E402


def _outline(corner: str, size=(520, 360), t=6, skip=0):
    """Rectangle outline with one cut corner (top right): 'fillet' (radius 70), 'chamfer' (legs 50).

    ``skip`` px are taken out of the middle of the corner stroke (a pen skip)."""
    img = np.zeros((460, 620), np.uint8)
    x0, y0 = 50, 50
    x1, y1 = x0 + size[0], y0 + size[1]
    cv2.line(img, (x0, y0), (x1 - 70, y0), 1, t)
    cv2.line(img, (x1, y0 + 70), (x1, y1), 1, t)
    cv2.line(img, (x1, y1), (x0, y1), 1, t)
    cv2.line(img, (x0, y1), (x0, y0), 1, t)
    if corner == "fillet":
        cv2.ellipse(img, (x1 - 70, y0 + 70), (70, 70), 0, 270, 360, 1, t)
    else:
        a, b = np.array([x1 - 70, y0]), np.array([x1, y0 + 70])
        if skip:
            m = (a + b) / 2
            d = (b - a) / np.linalg.norm(b - a)
            cv2.line(img, tuple(a.astype(int)), tuple((m - d * skip / 2).astype(int)), 1, t)
            cv2.line(img, tuple((m + d * skip / 2).astype(int)), tuple(b.astype(int)), 1, t)
        else:
            cv2.line(img, tuple(a), tuple(b), 1, t)
    return img * 255


def test_large_fillet_stays_a_fillet():
    det = detect(_outline("fillet"))
    assert len(det.arcs) == 1
    assert det.arcs[0].radius == pytest.approx(70, abs=6)
    assert not any(40 < s.angle_deg < 50 or 130 < s.angle_deg < 140 for s in det.cut_lines)


def test_chamfer_is_a_cut_line_not_an_arc():
    det = detect(_outline("chamfer"))
    assert not det.arcs
    diag = [s for s in det.cut_lines if 35 < s.angle_deg < 55 or 125 < s.angle_deg < 145]
    assert len(diag) == 1 and 70 <= diag[0].length <= 110


def test_chamfer_cut_in_two_by_a_pen_skip_is_still_found():
    det = detect(_outline("chamfer", skip=22))
    diag = [s for s in det.cut_lines if 35 < s.angle_deg < 55 or 125 < s.angle_deg < 145]
    assert len(diag) == 1 and 70 <= diag[0].length <= 110


def test_edge_cut_by_a_pen_skip_is_extended_over_the_gap():
    img = np.zeros((460, 620), np.uint8)
    t = 6
    cv2.line(img, (50, 50), (570, 50), 1, t)
    cv2.line(img, (570, 50), (570, 410), 1, t)
    cv2.line(img, (570, 410), (50, 410), 1, t)
    cv2.line(img, (50, 410), (50, 395), 1, t)  # left edge: a 15 px remainder, a gap of 30 px, then the rest
    cv2.line(img, (50, 365), (50, 50), 1, t)
    det = detect(img * 255)
    left = [s for s in det.cut_lines if abs(s.p0[0] - 50) < 5 and abs(s.p1[0] - 50) < 5]
    assert left and max(s.length for s in left) > 335  # the whole 360 px edge (gap included), not just 315 px
