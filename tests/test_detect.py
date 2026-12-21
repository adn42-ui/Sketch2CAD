import math

import cv2
import numpy as np
import pytest

from sketch2cad.bench_detect import score_sample
from sketch2cad.detect import Segment, detect, fit_circle, merge_collinear


def _blank(h=800, w=1000):
    return np.zeros((h, w), np.uint8)


def test_fit_circle_exact():
    t = np.linspace(0, 2 * math.pi, 50, endpoint=False)
    pts = np.column_stack([30 + 12 * np.cos(t), -5 + 12 * np.sin(t)])
    cx, cy, r, rms = fit_circle(pts)
    assert (cx, cy, r) == pytest.approx((30, -5, 12), abs=1e-9)
    assert rms < 1e-9


def test_detects_clean_drawing():
    m = _blank()
    cv2.rectangle(m, (100, 100), (900, 700), 255, 4)  # outline: 4 cut lines
    cv2.circle(m, (300, 300), 25, 255, 4)  # hole
    cv2.circle(m, (700, 500), 15, 255, 4)  # small hole
    for x in range(110, 890, 30):  # dashed bend line at y = 600
        cv2.line(m, (x, 600), (x + 18, 600), 255, 4)
    # slot: two lines and two half circles
    cv2.ellipse(m, (450, 250), (20, 20), 0, 90, 270, 255, 4)
    cv2.ellipse(m, (600, 250), (20, 20), 0, -90, 90, 255, 4)
    cv2.line(m, (450, 230), (600, 230), 255, 4)
    cv2.line(m, (450, 270), (600, 270), 255, 4)

    det = detect(m)
    assert len(det.holes) == 2
    radii = sorted(round(c.radius) for c in det.holes)
    assert radii[0] == pytest.approx(15, abs=2) and radii[1] == pytest.approx(25, abs=2)
    assert len(det.slots) == 1
    assert det.slots[0].length == pytest.approx(190, rel=0.1)
    assert det.slots[0].width == pytest.approx(40, rel=0.15)
    assert len(det.bend_lines) == 1
    b = det.bend_lines[0]
    assert abs(b.p0[1] - 600) < 3 and abs(b.p1[1] - 600) < 3
    # Bend line is stretched to the outline it crosses.
    assert min(b.p0[0], b.p1[0]) < 110 and max(b.p0[0], b.p1[0]) > 890
    assert len(det.cut_lines) == 4


def test_empty_mask():
    det = detect(_blank())
    assert not (det.cut_lines or det.bend_lines or det.holes or det.slots)


def test_merge_collinear_joins_pieces_but_not_parallels():
    pieces = [Segment((0, 0), (100, 0)), Segment((110, 1), (300, 0)), Segment((0, 80), (300, 80))]
    merged = merge_collinear(pieces, w=3, size=400)
    assert len(merged) == 2
    longest = max(merged, key=lambda s: s.length)
    assert longest.length == pytest.approx(300, abs=2)


@pytest.mark.parametrize("i", range(8))
def test_detection_on_synthetic_photos(i):
    row = score_sample(seed=4242, i=i)
    assert row["ok"]
    total_tp = sum(row[k]["tp"] for k in ("hole", "slot", "bend_line", "cut_line"))
    total_gt = sum(row[k]["gt"] for k in ("hole", "slot", "bend_line", "cut_line"))
    total_pred = sum(row[k]["pred"] for k in ("hole", "slot", "bend_line", "cut_line"))
    assert total_tp / total_gt > 0.7
    assert total_tp / max(total_pred, 1) > 0.7


def _rounded_rect(r, x0=100, y0=100, x1=900, y1=700, t=4):
    m = _blank()
    cv2.line(m, (x0 + r, y0), (x1 - r, y0), 255, t)
    cv2.line(m, (x0 + r, y1), (x1 - r, y1), 255, t)
    cv2.line(m, (x0, y0 + r), (x0, y1 - r), 255, t)
    cv2.line(m, (x1, y0 + r), (x1, y1 - r), 255, t)
    cv2.ellipse(m, (x0 + r, y0 + r), (r, r), 0, 180, 270, 255, t)
    cv2.ellipse(m, (x1 - r, y0 + r), (r, r), 0, 270, 360, 255, t)
    cv2.ellipse(m, (x1 - r, y1 - r), (r, r), 0, 0, 90, 255, t)
    cv2.ellipse(m, (x0 + r, y1 - r), (r, r), 0, 90, 180, 255, t)
    return m


@pytest.mark.parametrize("r", [40, 60])
def test_rectangle_with_filleted_corners(r):
    det = detect(_rounded_rect(r))
    assert len(det.cut_lines) == 4
    assert len(det.arcs) == 4
    for a in det.arcs:
        assert a.radius == pytest.approx(r, rel=0.15)
        assert a.sweep_deg == pytest.approx(90, abs=12)
    centres = sorted((round(a.center[0] / 100), round(a.center[1] / 100)) for a in det.arcs)
    assert centres == sorted([(round((100 + r) / 100), round((100 + r) / 100)), (round((900 - r) / 100), round((100 + r) / 100)),
                              (round((100 + r) / 100), round((700 - r) / 100)), (round((900 - r) / 100), round((700 - r) / 100))])
    # the cut lines end near the arcs' tangent points, they do not swallow the fillets
    tangent_pts = [p for a in det.arcs for p in (a.p0, a.p1)]
    for ln in det.cut_lines:
        for end in (ln.p0, ln.p1):
            assert min(math.dist(end, t) for t in tangent_pts) < 0.25 * r


def test_plate_with_one_large_arc_edge():
    m = _blank()
    cv2.line(m, (100, 700), (900, 700), 255, 4)
    cv2.line(m, (100, 700), (100, 400), 255, 4)
    cv2.line(m, (900, 700), (900, 400), 255, 4)
    cv2.ellipse(m, (500, 1150), (850, 850), 0, 242, 298, 255, 4)  # bulges up, sagitta 100
    det = detect(m)
    assert len(det.arcs) == 1
    a = det.arcs[0]
    assert a.radius == pytest.approx(850, rel=0.1)
    assert a.center[0] == pytest.approx(500, abs=30)
    assert a.sweep_deg == pytest.approx(56, abs=8)
    assert len(det.cut_lines) == 3


def test_straight_outline_has_no_arcs():
    m = _blank()
    cv2.rectangle(m, (100, 100), (900, 700), 255, 4)
    assert detect(m).arcs == []
