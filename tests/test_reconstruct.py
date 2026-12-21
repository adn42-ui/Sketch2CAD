import math

import cv2
import ezdxf
import numpy as np
import pytest

from sketch2cad.bench_reconstruct import score_sample
from sketch2cad.convert import convert
from sketch2cad.detect import Circle, Detections, Segment
from sketch2cad.reconstruct import ReconstructOptions, build_outline, reconstruct


def _rect_lines(x0, y0, x1, y1):
    return [Segment((x0, y0), (x1, y0)), Segment((x1, y0), (x1, y1)),
            Segment((x1, y1), (x0, y1)), Segment((x0, y1), (x0, y0))]


def test_outline_closes_gaps_and_overshoots():
    # Hand-drawn corners: lines stop short or run past each other.
    lines = [Segment((95, 100), (905, 102)), Segment((900, 90), (898, 710)),
             Segment((910, 700), (110, 699)), Segment((101, 690), (100, 120))]
    poly, unused = build_outline(lines, size=1000)
    assert poly is not None and len(poly) == 4 and not unused
    xs, ys = sorted(poly[:, 0]), sorted(poly[:, 1])
    assert xs[0] == pytest.approx(100, abs=2) and xs[-1] == pytest.approx(899, abs=2)
    assert ys[0] == pytest.approx(101, abs=2) and ys[-1] == pytest.approx(700, abs=2)


def test_outline_joins_split_edge():
    lines = _rect_lines(100, 100, 900, 700)
    lines.pop(0)
    lines += [Segment((100, 100), (450, 100)), Segment((520, 101), (900, 100))]
    poly, _ = build_outline(lines, size=1000)
    assert poly is not None and len(poly) == 4


def test_reconstruct_scale_and_flip():
    # 800 x 600 px rectangle, one hole 100 px from the left and bottom edges.
    det = Detections(cut_lines=_rect_lines(100, 100, 900, 700), bend_lines=[Segment((150, 400), (850, 400))],
                     holes=[Circle((200, 600), 20)], slots=[], stroke_width=3, drawing_size=1000)
    rec = reconstruct(det, (800, 1000), ReconstructOptions(width_mm=200))
    p = rec.pattern
    assert p is not None and p.validate() == []
    assert rec.px_per_mm == pytest.approx(4.0)
    xs = [s.start.x for s in p.boundary.segments]
    ys = [s.start.y for s in p.boundary.segments]
    assert (max(xs) - min(xs), max(ys) - min(ys)) == pytest.approx((200, 150))
    h = p.holes[0]
    assert (h.center.x, h.center.y, h.diameter) == pytest.approx((25, 25, 10))  # y flipped: CAD y up
    b = p.bends[0]
    assert b.start.y == pytest.approx(75) and {b.start.x, b.end.x} == {0, 200}  # stretched to the outline


def test_width_and_height_scale_independently():
    det = Detections(cut_lines=_rect_lines(100, 100, 900, 700), bend_lines=[], holes=[], slots=[],
                     stroke_width=3, drawing_size=1000)
    p = reconstruct(det, (800, 1000), ReconstructOptions(width_mm=200, height_mm=120)).pattern
    ys = [s.start.y for s in p.boundary.segments]
    assert max(ys) - min(ys) == pytest.approx(120)


def test_rotated_drawing_is_straightened():
    c = np.array([500, 400])
    def rot(p):
        a = math.radians(3)
        v = np.subtract(p, c)
        return tuple(c + [v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])
    lines = [Segment(rot(s.p0), rot(s.p1)) for s in _rect_lines(100, 100, 900, 700)]
    det = Detections(cut_lines=lines, bend_lines=[], holes=[], slots=[], stroke_width=3, drawing_size=1000)
    rec = reconstruct(det, (800, 1000), ReconstructOptions(width_mm=200))
    assert abs(rec.rotation_deg) == pytest.approx(3, abs=0.1)
    ys = [s.start.y for s in rec.pattern.boundary.segments]
    assert max(ys) - min(ys) == pytest.approx(150, abs=0.5)


def test_no_outline_gives_no_pattern():
    det = Detections(cut_lines=[Segment((0, 0), (100, 0))], bend_lines=[], holes=[], slots=[],
                     stroke_width=3, drawing_size=500)
    rec = reconstruct(det, (500, 500))
    assert rec.pattern is None and rec.warnings


def test_missing_dimension_warns():
    det = Detections(cut_lines=_rect_lines(100, 100, 900, 700), bend_lines=[], holes=[], slots=[],
                     stroke_width=3, drawing_size=1000)
    rec = reconstruct(det, (800, 1000))
    assert rec.pattern is not None and any("A4" in w for w in rec.warnings)


def test_convert_writes_dxf(tmp_path):
    page = np.full((900, 700, 3), 235, np.uint8)
    cv2.rectangle(page, (150, 200), (550, 700), (40, 40, 40), 4)
    cv2.circle(page, (250, 300), 20, (40, 40, 40), 4)
    photo = np.full((1100, 900, 3), 60, np.uint8)
    photo[100:1000, 100:800] = page
    path = tmp_path / "sketch.png"
    cv2.imwrite(str(path), photo)
    out, warnings = convert(path, ReconstructOptions(width_mm=100), tmp_path)
    doc = ezdxf.readfile(out / "part.dxf")
    kinds = sorted(e.dxftype() for e in doc.modelspace() if e.dxf.layer == "CUT")
    assert kinds == ["CIRCLE", "LINE", "LINE", "LINE", "LINE"]
    assert (out / "part.json").exists() and (out / "comparison.jpg").exists()


@pytest.mark.parametrize("i", range(6))
def test_end_to_end_on_synthetic_photos(i):
    row = score_sample(seed=4343, i=i, both=True)
    assert row["ok"]
    assert row["height_err"] < 1e-6  # given exactly
    errs = row["hole_center_err"] + row["slot_center_err"] + row["bend_err"]
    assert not errs or np.median(errs) <= 1.5
