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
