"""Fillet radius fit, slot-vs-rectangle decision and short-edge recovery on hand-made masks."""

import math

import cv2
import numpy as np
import pytest

from sketch2cad.detect import ArcSegment, Segment, detect
from sketch2cad.ink.classical import classify_ink
from sketch2cad.primitives import (
    DRAWABLE_RADIUS_FACTOR,
    estimate_stroke_width,
    fit_tangent_fillet,
    refit_corner_arcs,
)

T = 6  # stroke width in px for the hand-made masks


def _poly(m, pts, closed=True, t=T):
    cv2.polylines(m, [np.array(pts, np.int32)], closed, 255, t, cv2.LINE_8)


def _corner_mask(r, t=T, size=400):
    """Two lines meeting at a right angle at (100, 300), corner rounded with radius r."""
    m = np.zeros((size, size), np.uint8)
    cv2.line(m, (100, 100), (100, 300 - r), 255, t)
    cv2.line(m, (100 + r, 300), (300, 300), 255, t)
    if r > 0:
        cv2.ellipse(m, (100 + r, 300 - r), (r, r), 0, 90, 180, 255, t)
    else:
        cv2.line(m, (100, 300 - 1), (100, 300), 255, t)
    return m


def _dt(m):
    return cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)


P_CORNER = np.array([100.0, 300.0])
D1 = np.array([0.0, -1.0])  # up the vertical line
D2 = np.array([1.0, 0.0])  # along the horizontal line


@pytest.mark.parametrize("r", [20, 35, 60])
def test_tangent_fillet_recovers_radius_with_thick_stroke(r):
    for t in (6, 12):
        got = fit_tangent_fillet(_dt(_corner_mask(r, t)), P_CORNER, D1, D2, r_max=2.5 * r, tol=0.06 * t)
        assert got == pytest.approx(r, rel=0.15, abs=2.5)


def test_tangent_fillet_sharp_corner_is_small():
    t = 8
    got = fit_tangent_fillet(_dt(_corner_mask(0, t)), P_CORNER, D1, D2, r_max=60, tol=0.06 * t)
    assert got < DRAWABLE_RADIUS_FACTOR * t


def test_refit_corner_arcs_corrects_overestimated_radius_and_snaps_lines():
    r, t = 30, 10
    m = _corner_mask(r, t)
    lines = [Segment((100, 100), (100, 285)), Segment((140, 300), (300, 300))]
    # radius over-estimated by 60 %, as thick strokes at tight corners do
    arc = ArcSegment((100 + 48, 300 - 48), 48, 90.0, 180.0)
    new_lines, new_arcs = refit_corner_arcs(lines, [arc], m, t, 300.0)
    assert len(new_arcs) == 1
    assert new_arcs[0].radius == pytest.approx(r, rel=0.15)
    assert new_arcs[0].center == pytest.approx((100 + r, 300 - r), abs=4)
    # the lines now end at the tangent points
    v = sorted(new_lines[0].p0 + new_lines[0].p1)
    assert v == pytest.approx(sorted((100, 100, 100, 300 - r)), abs=4)
    h = sorted(new_lines[1].p0 + new_lines[1].p1)
    assert h == pytest.approx(sorted((100 + r, 300, 300, 300)), abs=4)


def test_refit_corner_arcs_drops_undrawable_fillet_and_joins_lines():
    t = 10
    m = _corner_mask(0, t)
    lines = [Segment((100, 100), (100, 270)), Segment((130, 300), (300, 300))]
    arc = ArcSegment((130, 270), 30, 90.0, 180.0)  # spurious 30 px arc on a sharp corner (> 2 widths of 10)
    new_lines, new_arcs = refit_corner_arcs(lines, [arc], m, t, 300.0)
    assert new_arcs == []
    ends = {tuple(np.round(p)) for s in new_lines for p in (s.p0, s.p1)}
    assert (100.0, 300.0) in ends


def _rounded_rect(m, x0, y0, x1, y1, r, t=T):
    cv2.line(m, (x0 + r, y0), (x1 - r, y0), 255, t)
    cv2.line(m, (x0 + r, y1), (x1 - r, y1), 255, t)
    cv2.line(m, (x0, y0 + r), (x0, y1 - r), 255, t)
    cv2.line(m, (x1, y0 + r), (x1, y1 - r), 255, t)
    for cx, cy, a in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        cv2.ellipse(m, (cx, cy), (r, r), 0, a, a + 90, 255, t)


def _obround(m, cx, cy, length, width, t=T):
    r = width // 2
    h = length // 2 - r
    cv2.line(m, (cx - h, cy - r), (cx + h, cy - r), 255, t)
    cv2.line(m, (cx - h, cy + r), (cx + h, cy + r), 255, t)
    cv2.ellipse(m, (cx - h, cy), (r, r), 0, 90, 270, 255, t)
    cv2.ellipse(m, (cx + h, cy), (r, r), 0, -90, 90, 255, t)


def _cutout_page():
    m = np.zeros((900, 1200, 2 - 1), np.uint8)[:, :, 0]
    cv2.rectangle(m, (60, 60), (1140, 840), 255, T)  # outline: sets the drawing size
    _rounded_rect(m, 200, 200, 440, 340, 24)  # rectangular cutout, 3 mm corners at 8 px/mm
    _obround(m, 800, 300, 240, 64)  # obround slot of the same size order
    return m


def test_rectangular_cutout_with_small_corners_is_not_a_slot():
    m = _cutout_page()
    w = estimate_stroke_width((m > 0).astype(np.uint8))
    routing = classify_ink((m > 0).astype(np.uint8), w, math.hypot(1080, 780))
    assert len(routing.slots) == 1
    s = routing.slots[0]
    assert s.center == pytest.approx((800, 300), abs=6) and s.length == pytest.approx(240, rel=0.1)


def test_sharp_rectangle_is_not_a_slot():
    m = np.zeros((900, 1200), np.uint8)
    cv2.rectangle(m, (60, 60), (1140, 840), 255, T)
    cv2.rectangle(m, (300, 300), (540, 380), 255, T)  # 240 x 80: aspect ratio 3
    w = estimate_stroke_width((m > 0).astype(np.uint8))
    assert classify_ink((m > 0).astype(np.uint8), w, math.hypot(1080, 780)).slots == []


def test_rectangle_edges_become_cut_lines_and_corners_arcs():
    det = detect(_cutout_page())
    assert len(det.slots) == 1
    # four straight edges of the rectangular cutout, found as cut lines
    def near(seg, p0, p1, tol=14):
        a, b = np.array(seg.p0), np.array(seg.p1)
        return (np.linalg.norm(a - p0) < tol and np.linalg.norm(b - p1) < tol) or (
            np.linalg.norm(a - p1) < tol and np.linalg.norm(b - p0) < tol)

    top = [s for s in det.cut_lines if abs(s.p0[1] - 200) < 8 and abs(s.p1[1] - 200) < 8 and 100 < s.p0[0] < 500]
    assert top and max(s.length for s in top) == pytest.approx(240 - 48, rel=0.2)
    assert any(near(s, np.array([200, 224]), np.array([200, 316]), 22) for s in det.cut_lines)
    # the 24 px corner radius is 3 stroke widths: drawable, so arcs are reported
    corner_arcs = [a for a in det.arcs if 190 < a.center[0] < 460 and 190 < a.center[1] < 350]
    assert len(corner_arcs) >= 3
    assert all(a.radius == pytest.approx(24, abs=8) for a in corner_arcs)


def _plate(chamfers=(), notches=()):
    """Rectangle (100,100)-(900,600); chamfer legs on the four corners; notches on the top edge."""
    x0, y0, x1, y1 = 100, 100, 900, 600
    c = list(chamfers) + [0] * (4 - len(chamfers))
    pts = []
    pts += [(x0 + c[0], y0)]
    for nx, nw, nd in notches:  # notch: (x start, width, depth) on the top edge
        pts += [(nx, y0), (nx, y0 + nd), (nx + nw, y0 + nd), (nx + nw, y0)]
    pts += [(x1 - c[1], y0), (x1, y0 + c[1]), (x1, y1 - c[2]), (x1 - c[2], y1),
            (x0 + c[3], y1), (x0, y1 - c[3]), (x0, y0 + c[0])]
    # drop duplicate points (zero-length chamfers)
    out = [pts[0]]
    for p in pts[1:]:
        if p != out[-1]:
            out.append(p)
    return out


def _short_chamfer_found(det, corner, leg, sx, sy, tol=10):
    """A segment at 45 degrees whose ends are next to the two chamfer corner points."""
    a = np.array([corner[0] + sx * leg, corner[1]], float)
    b = np.array([corner[0], corner[1] + sy * leg], float)
    for s in det.cut_lines:
        p, q = np.array(s.p0), np.array(s.p1)
        if (np.linalg.norm(p - a) < tol and np.linalg.norm(q - b) < tol) or (
                np.linalg.norm(p - b) < tol and np.linalg.norm(q - a) < tol):
            return True
    return False


def test_chamfers_of_three_widths_are_recovered():
    legs = (14, 20, 26)  # chamfer lengths 20, 28, 37 px (stroke 4-5 px); the RANSAC minimum here is ~37 px
    m = np.zeros((800, 1000), np.uint8)
    _poly(m, _plate(chamfers=(legs[0], legs[1], legs[2], 0)), t=4)
    det = detect(m)
    assert _short_chamfer_found(det, (100, 100), legs[0], 1, 1)
    assert _short_chamfer_found(det, (900, 100), legs[1], -1, 1)
    assert _short_chamfer_found(det, (900, 600), legs[2], -1, -1)
    # no spurious short pieces at the sharp corner or along the straight edges, no arcs
    assert len(det.cut_lines) == 7
    assert det.arcs == []


def test_notch_edges_are_recovered_and_nothing_else_is_invented():
    m = np.zeros((800, 1000), np.uint8)
    _poly(m, _plate(notches=[(250, 70, 30), (600, 90, 40)]))  # notch depths 4 and 5 stroke widths
    det = detect(m)
    # the four short notch sides (vertical, 30-40 px long)
    sides = sorted(round((s.p0[0] + s.p1[0]) / 2) for s in det.cut_lines
                   if abs(s.p0[0] - s.p1[0]) < 8 and 20 < s.length < 60)
    assert len(sides) == 4
    assert all(abs(x - e) < 10 for x, e in zip(sides, (250, 320, 600, 690)))
    # the top edge is not allowed to run across the notch mouths
    tops = [s for s in det.cut_lines if abs(s.p0[1] - 100) < 8 and abs(s.p1[1] - 100) < 8]
    assert len(tops) == 3
    assert all(not (min(s.p0[0], s.p1[0]) < 270 and max(s.p0[0], s.p1[0]) > 300) for s in tops)
    # 4 outline sides (bottom, left, right; top is the 3 pieces counted above), notch floors, notch sides
    floors = [s for s in det.cut_lines if abs(s.p0[1] - s.p1[1]) < 6 and 120 < s.p0[1] < 150]
    assert len(floors) == 2
    assert len(det.cut_lines) == 3 + 3 + 2 + 4  # top pieces, bottom/left/right, floors, notch sides
    assert det.arcs == [] and det.holes == [] and det.slots == []
