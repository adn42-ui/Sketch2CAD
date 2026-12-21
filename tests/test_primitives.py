import math

import numpy as np
import pytest

from sketch2cad.primitives import (
    ArcSegment,
    Segment,
    arc_from_points,
    find_arcs,
    refine_circle,
    snap_lines_to_arcs,
)


def _arc_points(cx, cy, r, a0, a1, step=1.0, noise=0.0, seed=0):
    n = max(int(math.radians(a1 - a0) * r / step), 3)
    t = np.radians(np.linspace(a0, a1, n))
    pts = np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
    if noise:
        pts = pts + np.random.default_rng(seed).normal(0, noise, pts.shape)
    return pts


def test_arc_segment_convention_page_y_down():
    arc = ArcSegment((100.0, 100.0), 50.0, 0.0, 90.0)
    assert arc.sweep_deg == pytest.approx(90.0)
    # angle 0 is +x, angle 90 is +y, which is *down* on the page
    assert arc.p0 == pytest.approx((150.0, 100.0))
    assert arc.p1 == pytest.approx((100.0, 150.0))
    wrap = ArcSegment((0.0, 0.0), 10.0, 350.0, 10.0)
    assert wrap.sweep_deg == pytest.approx(20.0)
    assert wrap.length == pytest.approx(math.radians(20) * 10)


def test_arc_from_points_uses_complement_of_largest_gap():
    pts = _arc_points(0, 0, 40, 300, 420)  # wraps through 0 degrees
    arc = arc_from_points(pts, (0.0, 0.0), 40.0)
    assert arc.sweep_deg == pytest.approx(120.0, abs=2.0)
    assert arc.start_deg == pytest.approx(300.0, abs=2.0)
    assert arc_from_points(_arc_points(0, 0, 40, 0, 359), (0.0, 0.0), 40.0) is None


def test_fillet_radius_is_not_biased_by_tangent_tails():
    # quarter circle (r = 30, centre (130, 130)) with its two tangent lines attached
    arc = _arc_points(130, 130, 30, 180, 270)
    top = np.array([[x, 100.0] for x in np.arange(130, 400)])
    left = np.array([[100.0, y] for y in np.arange(130, 400)])
    pts = np.vstack([arc, top, left])
    arcs, rest = find_arcs(pts, w=4.0, size=1000.0, rng=np.random.default_rng(0))
    assert len(arcs) == 1
    assert arcs[0].radius == pytest.approx(30, rel=0.06)
    assert arcs[0].center == pytest.approx((130, 130), abs=3.0)
    assert len(rest) > 400  # the straight parts are left for line extraction


def test_refine_circle_exact_and_robust_weights_run():
    pts = _arc_points(10, 20, 25, 30, 120)
    cx, cy, r, rms = refine_circle(pts)
    assert (cx, cy, r) == pytest.approx((10, 20, 25), abs=1e-3)
    cx, cy, r, rms = refine_circle(pts, init=(11.0, 19.0, 26.0), sigma=1.0, iterations=20)
    assert r == pytest.approx(25, abs=0.05)


def test_find_arc_exact():
    pts = _arc_points(300, 400, 80, 200, 290)
    arcs, rest = find_arcs(pts, w=4.0, size=1000.0, rng=np.random.default_rng(0))
    assert len(arcs) == 1
    a = arcs[0]
    assert a.radius == pytest.approx(80, rel=0.02)
    assert a.center == pytest.approx((300, 400), abs=2.0)
    assert a.sweep_deg == pytest.approx(90, abs=8)
    assert len(rest) < 0.15 * len(pts)


def test_find_arc_noisy():
    pts = _arc_points(300, 400, 120, 20, 140, noise=0.5, seed=3)
    arcs, _ = find_arcs(pts, w=4.0, size=1000.0, rng=np.random.default_rng(0))
    assert len(arcs) == 1
    assert arcs[0].radius == pytest.approx(120, rel=0.05)
    assert arcs[0].sweep_deg == pytest.approx(120, abs=15)


@pytest.mark.parametrize("bow", [0.0, 0.01, 0.02, 0.03])
def test_bowed_straight_line_is_not_an_arc(bow):
    length = 500.0
    x = np.arange(0, length, 1.0)
    y = 4 * bow * length * (x / length) * (1 - x / length)  # parabola, sagitta = bow * length
    pts = np.column_stack([x + 100, y + 200])
    pts = pts + np.random.default_rng(1).normal(0, 0.3, pts.shape)
    arcs, rest = find_arcs(pts, w=4.0, size=1000.0, rng=np.random.default_rng(0))
    assert arcs == []
    assert len(rest) == len(pts)


def test_too_short_sweep_is_rejected():
    pts = _arc_points(0, 0, 200, 0, 12)  # about 12 degrees
    arcs, _ = find_arcs(pts + 300, w=4.0, size=1000.0, rng=np.random.default_rng(0))
    assert arcs == []


def test_snap_lines_to_arcs_makes_fillet_tangent():
    arc = ArcSegment((140.0, 140.0), 40.0, 183.0, 262.0)  # ends slightly off the tangent points
    top = Segment((150.0, 100.0), (800.0, 100.0))  # tangent to the circle at (140, 100)
    left = Segment((100.0, 150.0), (100.0, 600.0))  # tangent at (100, 140)
    lines, arcs = snap_lines_to_arcs([top, left], [arc], w=4.0)
    assert lines[0].p0 == pytest.approx((140.0, 100.0), abs=1e-6)
    assert lines[1].p0 == pytest.approx((100.0, 140.0), abs=1e-6)
    assert arcs[0].start_deg == pytest.approx(180.0, abs=1e-6)
    assert arcs[0].end_deg == pytest.approx(270.0, abs=1e-6)
