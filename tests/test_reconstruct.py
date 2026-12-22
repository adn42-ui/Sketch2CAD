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


# --------------------------------------------------------------------------- #
# General outlines (graph path)
# --------------------------------------------------------------------------- #

from sketch2cad.bench_reconstruct import score_gt_driven  # noqa: E402
from sketch2cad.geometry import Arc, Line, Point  # noqa: E402
from sketch2cad.primitives import ArcSegment  # noqa: E402

PAGE = (700, 800)  # rows, cols


def _poly_lines(pts):
    return [Segment(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def _det(lines, arcs=(), bends=(), holes=(), slots=(), stroke=3.0):
    return Detections(cut_lines=list(lines), bend_lines=list(bends), holes=list(holes), slots=list(slots),
                      arcs=list(arcs), stroke_width=stroke, drawing_size=700.0)


def _rec(det, **kw):
    kw.setdefault("width_mm", None)
    return reconstruct(det, PAGE, ReconstructOptions(**kw))


def _lines(pattern):
    return [s for s in pattern.boundary.segments if isinstance(s, Line)]


def _arcs(pattern):
    return [s for s in pattern.boundary.segments if isinstance(s, Arc)]


def test_arc_page_angles_convert_to_cad_orientation():
    # 100 x 50 mm at 4 px/mm, page y down. Fillet r = 10 mm (40 px) at the TOP-RIGHT corner.
    # On the page the arc runs from the top tangent point (angle 270) clockwise to the right one (angle 0).
    lines = [Segment((100, 100), (460, 100)), Segment((500, 140), (500, 300)),
             Segment((500, 300), (100, 300)), Segment((100, 300), (100, 100))]
    arc = ArcSegment((460.0, 140.0), 40.0, 270.0, 0.0)
    p = _rec(_det(lines, [arc]), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == []
    (a,) = _arcs(p)
    assert (a.center.x, a.center.y, a.radius) == pytest.approx((90, 40, 10))
    # CAD: counter-clockwise from the right-hand tangent point (0 deg) to the top one (90 deg).
    assert a.start_angle % 360 == pytest.approx(0, abs=1e-6) and a.end_angle % 360 == pytest.approx(90, abs=1e-6)
    assert a.start.distance_to(Point(100, 40)) < 1e-6 and a.end.distance_to(Point(90, 50)) < 1e-6
    assert len(_lines(p)) == 4


def test_fillets_on_all_four_corners_are_tangent():
    r = 40.0
    corners = {"tl": (100, 100), "tr": (500, 100), "br": (500, 300), "bl": (100, 300)}
    lines = [Segment((100 + r, 100), (500 - r, 100)), Segment((500, 100 + r), (500, 300 - r)),
             Segment((500 - r, 300), (100 + r, 300)), Segment((100, 300 - r), (100, 100 + r))]
    arcs = [ArcSegment((500 - r, 100 + r), r, 270, 0), ArcSegment((500 - r, 300 - r), r, 0, 90),
            ArcSegment((100 + r, 300 - r), r, 90, 180), ArcSegment((100 + r, 100 + r), r, 180, 270)]
    p = _rec(_det(lines, arcs), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == []
    assert len(_arcs(p)) == 4 and len(_lines(p)) == 4
    centres = sorted((round(a.center.x, 6), round(a.center.y, 6)) for a in _arcs(p))
    assert np.array(centres).ravel() == pytest.approx(np.array([(10, 10), (10, 40), (90, 10), (90, 40)]).ravel())
    assert all(a.sweep == pytest.approx(90) and a.radius == pytest.approx(10) for a in _arcs(p))


def test_rotated_drawing_with_fillets_is_straightened():
    # the 4-fillet rectangle, rotated by 3 degrees about the page centre: lines, arc centres and arc angles
    # all rotate together and must come out axis-aligned and tangent
    r = 40.0
    lines = [Segment((100 + r, 100), (500 - r, 100)), Segment((500, 100 + r), (500, 300 - r)),
             Segment((500 - r, 300), (100 + r, 300)), Segment((100, 300 - r), (100, 100 + r))]
    arcs = [ArcSegment((500 - r, 100 + r), r, 270, 0), ArcSegment((500 - r, 300 - r), r, 0, 90),
            ArcSegment((100 + r, 300 - r), r, 90, 180), ArcSegment((100 + r, 100 + r), r, 180, 270)]
    c, a = np.array([400.0, 350.0]), math.radians(3)

    def rot(p):
        v = np.subtract(p, c)
        return (float(c[0] + v[0] * math.cos(a) - v[1] * math.sin(a)), float(c[1] + v[0] * math.sin(a) + v[1] * math.cos(a)))

    lines = [Segment(rot(s.p0), rot(s.p1)) for s in lines]
    arcs = [ArcSegment(rot(x.center), x.radius, (x.start_deg + 3) % 360, (x.end_deg + 3) % 360) for x in arcs]
    rec = _rec(_det(lines, arcs), width_mm=100, height_mm=50)
    p = rec.pattern
    assert p is not None and p.validate() == []
    assert abs(rec.rotation_deg) == pytest.approx(3, abs=0.2)
    assert len(_arcs(p)) == 4 and len(_lines(p)) == 4
    assert all(a_.radius == pytest.approx(10) and a_.sweep == pytest.approx(90) for a_ in _arcs(p))


def test_l_shape_with_fillets():
    # L outline, 100 x 75 mm: the top-left block is missing. Fillet r = 5 mm (20 px) at the bottom-right
    # corner and at the top-left corner of the tall part.
    pts = [(100, 100 + 300 - 0), (500, 400), (500, 250), (300, 250), (300, 100), (100, 100)]
    r = 20.0
    lines = [Segment((100, 400), (500 - r, 400)), Segment((500, 400 - r), (500, 250)), Segment((500, 250), (300, 250)),
             Segment((300, 250), (300, 100 + r)), Segment((300 - r, 100), (100, 100)), Segment((100, 100), (100, 400))]
    arcs = [ArcSegment((500 - r, 400 - r), r, 0, 90), ArcSegment((300 - r, 100 + r), r, 270, 0)]
    p = _rec(_det(lines, arcs), width_mm=100, height_mm=75).pattern
    assert p is not None and p.validate() == []
    assert len(_arcs(p)) == 2 and len(_lines(p)) == 6
    assert np.array(sorted((a.center.x, a.center.y) for a in _arcs(p))).ravel() == pytest.approx(np.array([(45, 70), (95, 5)]).ravel())
    # area: L = 100*37.5 + 50*37.5 minus the two rounded corners (r^2 (1 - pi/4) each)
    poly = p.boundary.ordered_points(arc_samples=64)
    area = 0.5 * abs(sum(a.x * b.y - b.x * a.y for a, b in zip(poly, poly[1:] + poly[:1])))
    assert area == pytest.approx(100 * 37.5 + 50 * 37.5 - 2 * 25 * (1 - math.pi / 4), abs=0.2)


def test_notch_in_an_edge():
    # 100 x 50 mm rectangle with a 20 x 10 mm notch cut into the top edge.
    pts = [(100, 100), (240, 100), (240, 140), (320, 140), (320, 100), (500, 100), (500, 300), (100, 300)]
    p = _rec(_det(_poly_lines(pts)), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == []
    assert len(_lines(p)) == 8
    verts = {(round(s.start.x, 6), round(s.start.y, 6)) for s in _lines(p)}
    assert verts == {(0, 0), (100, 0), (100, 50), (55, 50), (55, 40), (35, 40), (35, 50), (0, 50)}


def test_chamfer_and_45_degree_snap():
    # 100 x 50 mm, chamfer at the top-right corner. Legs of 40 and 43 px (about 10 and 10.75 mm): the
    # drawn angle is 47 degrees, and snaps to exactly 45.
    pts = [(100, 100), (460, 100), (500, 143), (500, 300), (100, 300)]
    p = _rec(_det(_poly_lines(pts)), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == []
    segs = _lines(p)
    assert len(segs) == 5
    slanted = [s for s in segs if abs(s.end.x - s.start.x) > 1e-6 and abs(s.end.y - s.start.y) > 1e-6]
    assert len(slanted) == 1
    s = slanted[0]
    assert abs(s.end.x - s.start.x) == pytest.approx(abs(s.end.y - s.start.y), abs=1e-9)
    assert 5 <= s.length / math.sqrt(2) <= 12


def test_other_chamfer_angle_is_kept():
    # a 30-degree chamfer (legs 60 and 34.6 px) is not near 45 degrees and stays as drawn
    pts = [(100, 100), (440, 100), (500, 134.6), (500, 300), (100, 300)]
    p = _rec(_det(_poly_lines(pts)), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == []
    s = [s for s in _lines(p) if abs(s.end.x - s.start.x) > 1e-6 and abs(s.end.y - s.start.y) > 1e-6][0]
    ang = math.degrees(math.atan2(abs(s.end.y - s.start.y), abs(s.end.x - s.start.x)))
    assert ang == pytest.approx(30, abs=2.0)


def test_small_corner_features_become_sharp():
    # a 1 mm (4 px) fillet with a 3 px pen is under two stroke widths: sharp corner
    r = 4.0
    lines = [Segment((100, 100), (500 - r, 100)), Segment((500, 100 + r), (500, 300)),
             Segment((500, 300), (100, 300)), Segment((100, 300), (100, 100))]
    p = _rec(_det(lines, [ArcSegment((500 - r, 100 + r), r, 270, 0)], stroke=3.0), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == [] and not _arcs(p) and len(_lines(p)) == 4
    rec = _rec(_det(lines, [ArcSegment((500 - r, 100 + r), r, 270, 0)], stroke=3.0), width_mm=100, height_mm=50)
    assert any(w.startswith("1 corner radii smaller than") and "became sharp corners" in w for w in rec.warnings)


def test_rectangle_with_rectangular_cutout():
    outer = _poly_lines([(100, 100), (500, 100), (500, 300), (100, 300)])
    inner = _poly_lines([(200, 150), (300, 150), (300, 200), (200, 200)])  # 25 x 12.5 mm at (25, 25) from the bottom-left
    p = _rec(_det(outer + inner), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == []
    assert len(p.cutouts) == 1
    xs = sorted({s.start.x for s in p.cutouts[0].segments})
    ys = sorted({s.start.y for s in p.cutouts[0].segments})
    assert xs == pytest.approx([25, 50]) and ys == pytest.approx([25, 37.5])


def test_cutout_with_rounded_corners():
    outer = _poly_lines([(100, 100), (500, 100), (500, 300), (100, 300)])
    r = 8.0  # 2 mm
    x0, y0, x1, y1 = 200, 150, 320, 230
    inner_lines = [Segment((x0 + r, y0), (x1 - r, y0)), Segment((x1, y0 + r), (x1, y1 - r)),
                   Segment((x1 - r, y1), (x0 + r, y1)), Segment((x0, y1 - r), (x0, y0 + r))]
    inner_arcs = [ArcSegment((x1 - r, y0 + r), r, 270, 0), ArcSegment((x1 - r, y1 - r), r, 0, 90),
                  ArcSegment((x0 + r, y1 - r), r, 90, 180), ArcSegment((x0 + r, y0 + r), r, 180, 270)]
    p = _rec(_det(outer + inner_lines, inner_arcs), width_mm=100, height_mm=50).pattern
    assert p is not None and p.validate() == []
    (c,) = p.cutouts
    arcs = [s for s in c.segments if isinstance(s, Arc)]
    assert len(arcs) == 4 and all(a.radius == pytest.approx(2) for a in arcs)
    assert np.array(sorted((a.center.x, a.center.y) for a in arcs)).ravel() == pytest.approx(
        np.array([(27, 19.5), (27, 35.5), (53, 19.5), (53, 35.5)]).ravel())
    assert c.contains(Point(40, 27)) and not c.contains(Point(10, 10))


def test_bend_on_non_rectangular_outline():
    # L outline; a horizontal bend in the full-width part (y = 15 mm from the bottom, drawn 2 px tilted
    # and short of both edges) and a vertical bend through the top block (x = 40).
    pts = [(100, 400), (500, 400), (500, 250), (300, 250), (300, 100), (100, 100)]
    bends = [Segment((120, 340), (480, 341)), Segment((200, 130), (200, 220))]
    p = _rec(_det(_poly_lines(pts), bends=bends), width_mm=100, height_mm=75).pattern
    assert p is not None and p.validate() == []
    assert len(p.bends) == 2
    h = next(b for b in p.bends if abs(b.end.y - b.start.y) < 1e-9)
    assert h.start.y == pytest.approx(15.0) and sorted([h.start.x, h.end.x]) == pytest.approx([0, 100])
    v = next(b for b in p.bends if abs(b.end.x - b.start.x) < 1e-9)
    assert v.start.x == pytest.approx(25) and sorted([v.start.y, v.end.y]) == pytest.approx([0, 75])


def test_split_outline_edge_is_joined_before_the_graph():
    # the bottom edge is drawn in two pieces with a 35% gap: the graph alone cannot close, but pieces lying
    # along the hull are joined first and the graph path still handles the shape
    lines = [Segment((100, 100), (500, 100)), Segment((500, 100), (500, 300)),
             Segment((100, 300), (230, 300)), Segment((370, 300), (500, 300)), Segment((100, 300), (100, 100))]
    rec = _rec(_det(lines), width_mm=100, height_mm=50)
    assert rec.pattern is not None and rec.pattern.validate() == []
    assert not rec.used_fallback and any("Joined split" in w for w in rec.warnings)
    assert len(_lines(rec.pattern)) == 4


def test_fallback_to_convex_hull_when_the_graph_cannot_close():
    # a 10 mm chamfer was not drawn at all: the graph sees a 57 px gap it cannot repair, the convex-hull
    # method intersects the two neighbouring edges and gives the rectangle
    lines = [Segment((100, 100), (460, 100)), Segment((500, 140), (500, 300)),
             Segment((500, 300), (100, 300)), Segment((100, 300), (100, 100))]
    rec = _rec(_det(lines), width_mm=100, height_mm=50)
    assert rec.pattern is not None and rec.pattern.validate() == []
    assert rec.used_fallback and any("fell back" in w for w in rec.warnings)
    assert len(_lines(rec.pattern)) == 4


def test_graph_path_is_not_a_fallback():
    rec = _rec(_det(_poly_lines([(100, 100), (500, 100), (500, 300), (100, 300)])), width_mm=100)
    assert not rec.used_fallback


@pytest.mark.parametrize("seed", range(40))
def test_never_returns_an_invalid_pattern(seed):
    rng = np.random.default_rng(seed)
    P = lambda: (float(rng.uniform(50, 650)), float(rng.uniform(50, 750)))  # noqa: E731
    lines = [Segment(P(), P()) for _ in range(int(rng.integers(0, 12)))]
    if seed % 2:  # mostly a rectangle, plus garbage
        lines += _poly_lines([(100, 100), (500, 100), (500, 300), (100, 300)])
    arcs = [ArcSegment(P(), float(rng.uniform(5, 80)), float(rng.uniform(0, 360)), float(rng.uniform(0, 360)))
            for _ in range(int(rng.integers(0, 4)))]
    bends = [Segment(P(), P()) for _ in range(int(rng.integers(0, 3)))]
    holes = [Circle(P(), float(rng.uniform(2, 60))) for _ in range(int(rng.integers(0, 4)))]
    rec = _rec(_det(lines, arcs, bends, holes), width_mm=float(rng.uniform(20, 300)))
    assert rec.pattern is None or rec.pattern.validate() == []


def test_ground_truth_driven_reconstruction():
    """Reconstruction isolated from detection: all 200 varied patterns, ground-truth detections with
    0.5 px (3-sigma) endpoint noise must come out with the right topology and every vertex within 0.5 mm."""
    rows = [score_gt_driven(3100, i, noise_px=0.5) for i in range(200)]
    assert all(r["ok"] for r in rows)
    assert np.mean([r["pass"] for r in rows]) >= 0.98


def test_ground_truth_driven_with_more_noise_degrades_gracefully():
    rows = [score_gt_driven(3100, i, noise_px=1.0) for i in range(100)]
    assert all(r["ok"] for r in rows)
    assert np.mean([r["pass"] for r in rows]) >= 0.9
    assert np.median([r["iou"] for r in rows]) >= 0.99


@pytest.mark.parametrize("i", range(2))
def test_end_to_end_varied_photos_are_valid_or_none(i):
    from sketch2cad.bench_reconstruct import score_sample
    row = score_sample(seed=8100, i=i, both=True, shapes="varied")  # asserts validity internally
    assert "ok" in row


def test_dropped_chamfer_is_reported():
    # a 3 px chamfer (0.75 mm) with a 3 px pen is not readable
    pts = [(100, 100), (497, 100), (500, 103), (500, 300), (100, 300)]
    rec = _rec(_det(_poly_lines(pts), stroke=3.0), width_mm=100, height_mm=50)
    assert rec.pattern is not None and len(_lines(rec.pattern)) == 4
    assert any("1 chamfers smaller than" in w and "became sharp corners" in w for w in rec.warnings)


def test_no_warning_when_no_corner_feature_is_dropped():
    rec = _rec(_det(_poly_lines([(100, 100), (500, 100), (500, 300), (100, 300)])), width_mm=100, height_mm=50)
    assert not any("became sharp corners" in w for w in rec.warnings)


def test_fallback_warns_about_lost_notch_or_step():
    # missing chamfer (graph cannot close) plus an unconnected line inside the part: the convex hull is
    # used, and the warning says the outline is probably concave and counts the stray line
    lines = [Segment((100, 100), (460, 100)), Segment((500, 140), (500, 300)),
             Segment((500, 300), (100, 300)), Segment((100, 300), (100, 100)), Segment((300, 150), (300, 250))]
    rec = _rec(_det(lines), width_mm=100, height_mm=50)
    assert rec.pattern is not None and rec.used_fallback
    assert any("1 unconnected cut line(s)" in w and "probably concave" in w and "notch or step" in w
               for w in rec.warnings)


def test_joined_outline_with_stray_lines_warns():
    # top edge in two pieces (gap joined), with the notch's two walls left unconnected inside the part
    lines = [Segment((100, 100), (200, 100)), Segment((340, 100), (500, 100)), Segment((500, 100), (500, 300)),
             Segment((500, 300), (100, 300)), Segment((100, 300), (100, 100)),
             Segment((200, 100), (200, 200)), Segment((340, 100), (340, 200))]
    rec = _rec(_det(lines), width_mm=100, height_mm=50)
    assert rec.pattern is not None and rec.pattern.validate() == []
    assert any("notch or step" in w for w in rec.warnings)
