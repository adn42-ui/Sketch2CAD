"""Regression tests for small corner features (fillets / chamfers of 2 to 5 stroke widths) and holes.

Synthetic images only: a clean pen-drawn rectangle on a blank page, drawn with cv2.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from sketch2cad.detect import detect

STROKE = 6  # pen width in px


def _rectangle(fillet_tl: float = 0.0, chamfer_tl: float = 0.0, size=(700, 560)) -> np.ndarray:
    """A 400 x 300 px rectangle outline; the top-left corner has a fillet or a chamfer of the given size."""
    m = np.zeros((size[1], size[0]), np.uint8)
    x0, y0, x1, y1 = 100, 100, 500, 400
    if fillet_tl > 0:
        r = fillet_tl
        pts = [[(x0 + r, y0), (x1, y0)], [(x1, y0), (x1, y1)], [(x1, y1), (x0, y1)], [(x0, y1), (x0, y0 + r)]]
        cv2.ellipse(m, (int(x0 + r), int(y0 + r)), (int(r), int(r)), 0, 180, 270, 255, STROKE, cv2.LINE_AA)
    elif chamfer_tl > 0:
        c = chamfer_tl
        pts = [[(x0 + c, y0), (x1, y0)], [(x1, y0), (x1, y1)], [(x1, y1), (x0, y1)], [(x0, y1), (x0, y0 + c)],
               [(x0, y0 + c), (x0 + c, y0)]]
    else:
        pts = [[(x0, y0), (x1, y0)], [(x1, y0), (x1, y1)], [(x1, y1), (x0, y1)], [(x0, y1), (x0, y0)]]
    for a, b in pts:
        cv2.line(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 255, STROKE, cv2.LINE_AA)
    return (m > 127).astype(np.uint8) * 255


def test_small_fillet_is_found_at_the_gap_between_two_lines():
    """With the opt-in corner recovery a clean small fillet (3.4 stroke widths) is found once, at the right radius.
    (The free arc search already finds it on a noise-free drawing; the recovery matters on photographed ink.)"""
    r = 3.4 * STROKE
    det = detect(_rectangle(fillet_tl=r), corner_fillets=True)
    near = [a for a in det.arcs if math.dist(a.center, (100 + r, 100 + r)) < 0.35 * r + STROKE]
    assert len(near) == 1
    assert abs(near[0].radius - r) <= 0.3 * r


def test_sharp_corner_gets_no_fillet():
    det = detect(_rectangle(), corner_fillets=True)
    assert det.arcs == []


def test_small_chamfer_stays_a_line_not_an_arc():
    det = detect(_rectangle(chamfer_tl=4 * STROKE), corner_fillets=True)
    assert det.arcs == []
    assert any(20 < s.length < 50 and 30 < s.angle_deg < 60 or 120 < s.angle_deg < 150 and 20 < s.length < 50
               for s in det.cut_lines)


def test_fillet_below_drawable_size_is_not_invented():
    """A radius of about one stroke width is below what a pen can draw: it stays a sharp corner."""
    det = detect(_rectangle(fillet_tl=STROKE), corner_fillets=True)
    assert det.arcs == []


def test_hole_ring_touching_the_outline_is_still_a_hole():
    """A ring that merges with the outline fails the single-component hole test; its enclosed paper gives it away."""
    m = _rectangle()
    cv2.circle(m, (300, 100 + 34 - 2), 34, 255, STROKE, cv2.LINE_AA)  # tangent to (overlapping) the top edge
    det = detect((m > 127).astype(np.uint8) * 255)
    near = [h for h in det.holes if math.dist(h.center, (300, 132)) < 6]
    assert len(near) == 1
    assert abs(near[0].radius - 34) <= 3


def test_no_hole_invented_in_a_square_cutout_or_plain_plate():
    det = detect(_rectangle())
    assert det.holes == []
    m = _rectangle()
    cv2.rectangle(m, (250, 200), (330, 280), 255, STROKE, cv2.LINE_AA)
    assert detect(m).holes == []
