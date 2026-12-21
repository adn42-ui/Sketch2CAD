import json
import math
from pathlib import Path

import ezdxf
import numpy as np
import pytest

from sketch2cad.dxf_export import save_dxf
from sketch2cad.dxf_import import DxfImportError, from_dxf, load_dxf, main, parse_bend_note
from sketch2cad.geometry import Arc, BendLine, FlatPattern, Hole, Line, Loop, Point, rectangle
from sketch2cad.synthetic import generate_pattern

EPS = 1e-6
ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Canonical comparison
# --------------------------------------------------------------------------- #


def _seg_key(seg):
    """A direction-independent description: (kind, numbers...)."""
    if isinstance(seg, Line):
        a, b = sorted([(seg.start.x, seg.start.y), (seg.end.x, seg.end.y)])
        return ("line", a[0], a[1], b[0], b[1])
    s, e = seg.start, seg.end
    return ("arc", seg.center.x, seg.center.y, seg.radius, s.x, s.y, e.x, e.y)


def _close(a, b, eps=EPS):
    return a[0] == b[0] and len(a) == len(b) and all(abs(x - y) <= eps for x, y in zip(a[1:], b[1:]))


def _same_multiset(a, b, eps=EPS):
    if len(a) != len(b):
        return False
    b = list(b)
    for x in a:
        for i, y in enumerate(b):
            if _close(x, y, eps):
                del b[i]
                break
        else:
            return False
    return True


def _loop_keys(loop: Loop):
    return [_seg_key(s) for s in loop.segments]


def assert_patterns_equal(a: FlatPattern, b: FlatPattern, eps=EPS):
    assert abs(a.thickness - b.thickness) <= eps
    assert _same_multiset(_loop_keys(a.boundary), _loop_keys(b.boundary), eps), "boundary differs"
    assert len(a.cutouts) == len(b.cutouts)
    unmatched = [_loop_keys(c) for c in b.cutouts]
    for c in a.cutouts:
        keys = _loop_keys(c)
        for i, other in enumerate(unmatched):
            if _same_multiset(keys, other, eps):
                del unmatched[i]
                break
        else:
            raise AssertionError("cutout differs")
    hole_keys = lambda p: [("h", h.center.x, h.center.y, h.diameter) for h in p.holes]  # noqa: E731
    assert _same_multiset(hole_keys(a), hole_keys(b), eps), "holes differ"
    def bend_keys(p):
        out = []
        for x in p.bends:
            e0, e1 = sorted([(x.start.x, x.start.y), (x.end.x, x.end.y)])
            out.append(("b" + x.direction, *e0, *e1, x.angle, x.inner_radius))
        return out

    ka, kb = bend_keys(a), bend_keys(b)
    assert len(ka) == len(kb)
    assert _same_multiset(ka, kb, eps), "bends differ"


# --------------------------------------------------------------------------- #
# Round trips
# --------------------------------------------------------------------------- #


def test_round_trip_300_generated_patterns(tmp_path):
    for i in range(300):
        p = generate_pattern(np.random.default_rng([2024, i]))
        path = tmp_path / "p.dxf"
        save_dxf(p, path)
        res = load_dxf(path)
        assert res.warnings == [], f"pattern {i}: {res.warnings}"
        assert_patterns_equal(p, res.pattern)


def test_round_trip_bracket_example(tmp_path):
    p = FlatPattern.from_json(ROOT / "docs" / "examples" / "bracket_example.json")
    save_dxf(p, tmp_path / "b.dxf")
    res = load_dxf(tmp_path / "b.dxf")
    assert res.warnings == []
    assert_patterns_equal(p, res.pattern)


def test_l_shape_with_fillets_round_trips(tmp_path):
    r = 5.0
    # Concave (inside) corner at (20,20): its fillet centre sits in the empty notch.
    segs = [
        Line(Point(r, 0), Point(60 - r, 0)),
        Arc(Point(60 - r, r), r, 270, 0),
        Line(Point(60, r), Point(60, 20 - r)),
        Arc(Point(60 - r, 20 - r), r, 0, 90),
        Line(Point(60 - r, 20), Point(20 + r, 20)),
        Arc(Point(20 + r, 20 + r), r, 180, 270),
        Line(Point(20, 20 + r), Point(20, 40 - r)),
        Arc(Point(20 - r, 40 - r), r, 0, 90),
        Line(Point(20 - r, 40), Point(r, 40)),
        Arc(Point(r, 40 - r), r, 90, 180),
        Line(Point(0, 40 - r), Point(0, r)),
        Arc(Point(r, r), r, 180, 270),
    ]
    p = FlatPattern(
        Loop(segs),
        thickness=2.0,
        holes=[Hole(Point(10, 10), 4.0)],
        cutouts=[rectangle(6, 3, Point(40, 7))],
        bends=[BendLine(Point(30, 0), Point(30, 20), "down", 90, 2.0)],  # clear of the cutout
    )
    assert p.validate() == []
    save_dxf(p, tmp_path / "l.dxf")
    res = load_dxf(tmp_path / "l.dxf")
    assert res.warnings == []
    assert_patterns_equal(p, res.pattern)


# --------------------------------------------------------------------------- #
# Third-party style DXFs
# --------------------------------------------------------------------------- #


def new_doc(version="R2010", units=4):
    doc = ezdxf.new(version, setup=True)
    doc.units = units
    for name in ("CUT", "BEND_UP", "BEND_DOWN", "BEND_NOTES"):
        doc.layers.add(name)
    return doc


def rounded_rect_vertices(w, h, r, ccw=True):
    k = math.tan(math.radians(90) / 4)
    pts = [
        (r, 0, 0), (w - r, 0, k), (w, r, 0), (w, h - r, k),
        (w - r, h, 0), (r, h, k), (0, h - r, 0), (0, r, k),
    ]  # fmt: skip
    if ccw:
        return pts
    # Reverse: walk the same corners backwards, bulge sign flips and moves to the previous vertex.
    n = len(pts)
    rev = []
    for i in range(n):
        j = (n - 1 - i) % n
        prev_bulge = pts[(j - 1) % n][2]
        rev.append((pts[j][0], pts[j][1], -prev_bulge))
    return rev


def rounded_rect_arcs_ok(pattern, w, h, r):
    arcs = [s for s in pattern.boundary.segments if isinstance(s, Arc)]
    lines = [s for s in pattern.boundary.segments if isinstance(s, Line)]
    assert len(arcs) == 4 and len(lines) == 4
    centres = {(round(a.center.x, 6), round(a.center.y, 6)) for a in arcs}
    assert centres == {(r, r), (w - r, r), (w - r, h - r), (r, h - r)}
    assert all(abs(a.radius - r) < EPS and abs(a.sweep - 90) < 1e-6 for a in arcs)


@pytest.mark.parametrize("ccw", [True, False])
def test_closed_lwpolyline_with_bulge_corners(ccw):
    doc = new_doc()
    doc.modelspace().add_lwpolyline(
        rounded_rect_vertices(100, 60, 8, ccw), format="xyb", close=True, dxfattribs={"layer": "CUT"}
    )
    res = from_dxf(doc, thickness=1.5)
    assert [w for w in res.warnings if "unitless" not in w] == []
    rounded_rect_arcs_ok(res.pattern, 100, 60, 8)
    assert res.pattern.thickness == 1.5
    assert res.pattern.validate() == []


def test_mirrored_lwpolyline_extrusion():
    doc = new_doc()
    # Drawn in a mirrored OCS (extrusion 0,0,-1): world x = -ocs x.
    pl = doc.modelspace().add_lwpolyline(
        [(-x, y, -b) for x, y, b in rounded_rect_vertices(100, 60, 8)],
        format="xyb",
        close=True,
        dxfattribs={"layer": "CUT", "extrusion": (0, 0, -1)},
    )
    assert pl.dxf.extrusion[2] == -1
    res = from_dxf(doc, thickness=1.5)
    rounded_rect_arcs_ok(res.pattern, 100, 60, 8)


def _rect_lines(msp, w, h, gap=0.0, layer="CUT", reverse=(1, 2), origin=(0, 0)):
    ox, oy = origin
    c = [(ox, oy), (ox + w, oy), (ox + w, oy + h), (ox, oy + h)]
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        a = (a[0] + gap * (i % 2), a[1] - gap * ((i + 1) % 2))  # perturb start points slightly
        if i in reverse:
            a, b = b, a
        msp.add_line(a, b, dxfattribs={"layer": layer})


def test_mixed_direction_lines_with_gaps():
    doc = new_doc()
    _rect_lines(doc.modelspace(), 80, 50, gap=0.005)
    res = from_dxf(doc, thickness=2)
    assert [w for w in res.warnings if "unitless" not in w] == []
    p = res.pattern
    assert len(p.boundary.segments) == 4
    xs = sorted({round(s.start.x) for s in p.boundary.segments} | {round(s.end.x) for s in p.boundary.segments})
    assert xs == [0, 80]
    # Snapped: the loop is closed to 1e-6.
    p.boundary.ordered_points(tol=1e-6)


def test_inch_units():
    doc = new_doc(units=1)
    msp = doc.modelspace()
    _rect_lines(msp, 4, 2)
    msp.add_circle((2, 1), 0.25, dxfattribs={"layer": "CUT"})
    res = from_dxf(doc, thickness=1.5)
    p = res.pattern
    xs = [pt.x for pt in p.boundary.ordered_points()]
    assert max(xs) == pytest.approx(101.6)
    assert p.holes[0].center.x == pytest.approx(50.8)
    assert p.holes[0].diameter == pytest.approx(12.7)


def test_unitless_warns_and_assumes_mm():
    doc = new_doc(units=0)
    _rect_lines(doc.modelspace(), 80, 50)
    res = from_dxf(doc, thickness=1)
    assert any("unitless" in w for w in res.warnings)
    assert max(pt.x for pt in res.pattern.boundary.ordered_points()) == 80


def test_geometry_inside_block_insert():
    doc = new_doc()
    blk = doc.blocks.new("PART")
    _rect_lines(blk, 60, 30)
    blk.add_circle((30, 15), 4, dxfattribs={"layer": "CUT"})
    doc.modelspace().add_blockref("PART", (100, 200))
    res = from_dxf(doc, thickness=1.2)
    p = res.pattern
    pts = p.boundary.ordered_points()
    assert min(q.x for q in pts) == pytest.approx(100) and max(q.y for q in pts) == pytest.approx(230)
    assert len(p.holes) == 1 and p.holes[0].center.distance_to(Point(130, 215)) < EPS


def test_bend_note_in_mtext_with_percent_percent_d():
    doc = new_doc()
    msp = doc.modelspace()
    _rect_lines(msp, 100, 50, reverse=())
    msp.add_line((40, 0), (40, 50), dxfattribs={"layer": "BEND_UP"})
    msp.add_line((70, 0), (70, 50), dxfattribs={"layer": "BEND_DOWN"})
    msp.add_mtext("DN 45%%d R3", dxfattribs={"layer": "BEND_NOTES", "insert": (72, 25)})
    msp.add_text("UP 90 R1.5", dxfattribs={"layer": "BEND_NOTES", "insert": (38, 25)})
    res = from_dxf(doc, thickness=1.5)
    by_dir = {b.direction: b for b in res.pattern.bends}
    assert (by_dir["up"].angle, by_dir["up"].inner_radius) == (90, 1.5)
    assert (by_dir["down"].angle, by_dir["down"].inner_radius) == (45, 3)
    assert not any("BEND_NOTES" in w or "assumed" in w for w in res.warnings)


def test_missing_bend_note_uses_defaults_with_warning():
    doc = new_doc()
    msp = doc.modelspace()
    _rect_lines(msp, 100, 50)
    msp.add_line((40, 0), (40, 50), dxfattribs={"layer": "BEND_UP"})
    res = from_dxf(doc, thickness=1.5)
    b = res.pattern.bends[0]
    assert (b.angle, b.inner_radius) == (90.0, 1.5)
    assert any("no BEND_NOTES" in w for w in res.warnings)


def test_other_layers_ignored_with_single_warning():
    doc = new_doc()
    msp = doc.modelspace()
    _rect_lines(msp, 100, 50)
    for i in range(5):
        msp.add_line((0, -10 - i), (100, -10 - i), dxfattribs={"layer": "DIMS"})
    msp.add_text("hello", dxfattribs={"layer": "0"})
    res = from_dxf(doc, thickness=1.5)
    msgs = [w for w in res.warnings if "ignored entities" in w]
    assert len(msgs) == 1 and "DIMS" in msgs[0]
    assert len(res.pattern.boundary.segments) == 4


def test_unclosed_outline_warns_and_does_not_crash():
    doc = new_doc()
    msp = doc.modelspace()
    _rect_lines(msp, 100, 50, reverse=())
    # Remove the closing side by moving its end well away.
    last = [e for e in msp if e.dxftype() == "LINE"][-1]
    last.dxf.end = (0, 20)
    with pytest.raises(DxfImportError) as info:
        from_dxf(doc, thickness=1.5)
    assert any("do not form a closed loop" in w for w in info.value.warnings)


def test_unclosed_cutout_warns_but_import_succeeds():
    doc = new_doc()
    msp = doc.modelspace()
    _rect_lines(msp, 100, 50)
    msp.add_line((20, 20), (30, 20), dxfattribs={"layer": "CUT"})
    msp.add_line((30, 20), (30, 30), dxfattribs={"layer": "CUT"})
    res = from_dxf(doc, thickness=1.5)
    assert any("do not form a closed loop" in w for w in res.warnings)
    assert res.pattern.cutouts == []


def test_circle_outside_boundary_warns():
    doc = new_doc()
    msp = doc.modelspace()
    _rect_lines(msp, 100, 50)
    msp.add_circle((300, 300), 5, dxfattribs={"layer": "CUT"})
    res = from_dxf(doc, thickness=1.5)
    assert res.pattern.holes == []
    assert any("outside the boundary" in w for w in res.warnings)


def test_spline_on_cut_layer_is_skipped_with_warning():
    doc = new_doc()
    msp = doc.modelspace()
    _rect_lines(msp, 100, 50)
    msp.add_spline([(10, 10), (20, 15), (30, 10)], dxfattribs={"layer": "CUT"})
    res = from_dxf(doc, thickness=1.5)
    assert any("SPLINE" in w for w in res.warnings)


def test_missing_thickness_is_a_clear_error():
    doc = new_doc()
    _rect_lines(doc.modelspace(), 100, 50)
    with pytest.raises(ValueError, match="thickness"):
        from_dxf(doc)


@pytest.mark.parametrize("version", ["R12", "R2018"])
def test_dxf_versions(tmp_path, version):
    doc = new_doc(version)
    msp = doc.modelspace()
    if version == "R12":
        msp.add_polyline2d(rounded_rect_vertices(100, 60, 8), format="xyb", close=True, dxfattribs={"layer": "CUT"})
    else:
        msp.add_lwpolyline(rounded_rect_vertices(100, 60, 8), format="xyb", close=True, dxfattribs={"layer": "CUT"})
    msp.add_line((50, 0), (50, 60), dxfattribs={"layer": "BEND_UP"})
    msp.add_text("UP 90 R2", dxfattribs={"layer": "BEND_NOTES", "insert": (50, 30)})
    path = tmp_path / f"v_{version}.dxf"
    doc.saveas(path)
    res = load_dxf(path, thickness=2)
    rounded_rect_arcs_ok(res.pattern, 100, 60, 8)
    assert res.pattern.bends[0].inner_radius == 2
    assert res.pattern.validate() == []


def test_thickness_argument_overrides_header(tmp_path):
    p = FlatPattern(rectangle(50, 30), thickness=1.5)
    save_dxf(p, tmp_path / "t.dxf")
    assert load_dxf(tmp_path / "t.dxf").pattern.thickness == 1.5
    res = load_dxf(tmp_path / "t.dxf", thickness=3.0)
    assert res.pattern.thickness == 3.0 and any("overrides" in w for w in res.warnings)


def test_parse_bend_note_variants():
    assert parse_bend_note("UP 90° R1.5") == ("up", 90.0, 1.5)
    assert parse_bend_note("DOWN 30%%dR2") == ("down", 30.0, 2.0)
    assert parse_bend_note("dn 120 deg R 0.5") == ("down", 120.0, 0.5)
    assert parse_bend_note("90° R1") == (None, 90.0, 1.0)
    assert parse_bend_note("hello") is None


def test_cli_writes_ground_truth_json(tmp_path, capsys):
    p = generate_pattern(np.random.default_rng([9, 9]))
    save_dxf(p, tmp_path / "a.dxf")
    out = tmp_path / "label.json"
    assert main([str(tmp_path / "a.dxf"), "--out", str(out)]) == 0
    loaded = FlatPattern.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert_patterns_equal(p, loaded)
    # No thickness anywhere -> clear error and non-zero exit.
    doc = new_doc()
    _rect_lines(doc.modelspace(), 50, 30)
    doc.saveas(tmp_path / "b.dxf")
    assert main([str(tmp_path / "b.dxf")]) == 1
    assert main([str(tmp_path / "b.dxf"), "--thickness", "1.5"]) == 0


# --------------------------------------------------------------------------- #
# Review fixes: exact joins, note distance cap, inch radii, text alignment
# --------------------------------------------------------------------------- #


def _assert_default_tol_ok(pattern):
    pattern.boundary.ordered_points()  # default tol 1e-3
    for c in pattern.cutouts:
        c.ordered_points()
    assert pattern.validate() == []


def test_line_to_arc_gap_is_snapped_exactly():
    doc = new_doc()
    msp = doc.modelspace()
    r = 8
    # Rounded rect from separate pieces; every line start is 0.008 mm off its arc end.
    g = 0.008
    msp.add_line((r + g, 0), (100 - r, 0), dxfattribs={"layer": "CUT"})
    msp.add_arc((100 - r, r), r, 270, 360, dxfattribs={"layer": "CUT"})
    msp.add_line((100, r + g), (100, 60 - r), dxfattribs={"layer": "CUT"})
    msp.add_arc((100 - r, 60 - r), r, 0, 90, dxfattribs={"layer": "CUT"})
    msp.add_line((100 - r, 60 + g), (r, 60), dxfattribs={"layer": "CUT"})
    msp.add_arc((r, 60 - r), r, 90, 180, dxfattribs={"layer": "CUT"})
    msp.add_line((0, 60 - r), (0, r), dxfattribs={"layer": "CUT"})
    msp.add_arc((r, r), r, 180, 270, dxfattribs={"layer": "CUT"})
    res = from_dxf(doc, thickness=1.5)
    assert [w for w in res.warnings if "unitless" not in w] == []
    _assert_default_tol_ok(res.pattern)
    pts = res.pattern.boundary.ordered_points(tol=1e-6)  # exact
    assert len(pts) > 8


def test_arc_to_arc_gap_between_tangent_arcs():
    doc = new_doc()
    msp = doc.modelspace()
    # Stadium: two semicircle-ish arcs (r=10) joined to two lines; one arc end
    # is moved 0.008 mm along the tangent so the two arcs of a split semicircle
    # do not meet.
    msp.add_line((0, 0), (50, 0), dxfattribs={"layer": "CUT"})
    msp.add_arc((50, 10), 10, 270, 0, dxfattribs={"layer": "CUT"})  # ends (60,10)
    # Second quarter starts 0.008 above (60,10): same circle, so it is tangent-continuous.
    a_start = math.degrees(math.asin(0.008 / 10))
    msp.add_arc((50, 10), 10, a_start, 90, dxfattribs={"layer": "CUT"})
    msp.add_line((50, 20), (0, 20), dxfattribs={"layer": "CUT"})
    msp.add_arc((0, 10), 10, 90, 270, dxfattribs={"layer": "CUT"})
    res = from_dxf(doc, thickness=1.5)
    assert [w for w in res.warnings if "unitless" not in w] == []
    _assert_default_tol_ok(res.pattern)
    res.pattern.boundary.ordered_points(tol=1e-6)


def test_closed_lwpolyline_closing_vertex_off_by_5_microns():
    doc = new_doc()
    verts = rounded_rect_vertices(100, 60, 8)
    verts.append((8 + 0.005, 0, 0))  # extra closing vertex, not quite on the first
    doc.modelspace().add_lwpolyline(verts, format="xyb", close=True, dxfattribs={"layer": "CUT"})
    res = from_dxf(doc, thickness=1.5)
    assert [w for w in res.warnings if "unitless" not in w] == []
    _assert_default_tol_ok(res.pattern)
    res.pattern.boundary.ordered_points(tol=1e-6)


def _bend_doc(note_pos, units=4, note="UP 45 R3", width=100, height=50):
    doc = new_doc(units=units)
    msp = doc.modelspace()
    _rect_lines(msp, width, height)
    msp.add_line((40, 0), (40, height), dxfattribs={"layer": "BEND_UP"})
    return doc, msp


def test_note_far_away_is_not_matched():
    doc, msp = _bend_doc(None)
    msp.add_text("UP 45 R3", dxfattribs={"layer": "BEND_NOTES", "insert": (900, 900)})
    res = from_dxf(doc, thickness=1.5)
    b = res.pattern.bends[0]
    assert (b.angle, b.inner_radius) == (90.0, 1.5)
    assert any("not matched" in w for w in res.warnings)


def test_note_distance_cap_both_sides():
    # Bend length 50 -> cap = max(15, 25) = 25 mm from the bend line (x = 40).
    for x, matched in ((40 + 24, True), (40 + 26, False)):
        doc, msp = _bend_doc(None)
        msp.add_text("UP 45 R3", dxfattribs={"layer": "BEND_NOTES", "insert": (x, 25)})
        b = from_dxf(doc, thickness=1.5).pattern.bends[0]
        assert (b.angle == 45) is matched
    # Short bend (length 20 -> cap 15 mm).
    for x, matched in ((40 + 14, True), (40 + 16, False)):
        doc, msp = _bend_doc(None, height=20)
        msp.add_text("UP 45 R3", dxfattribs={"layer": "BEND_NOTES", "insert": (x, 10)})
        b = from_dxf(doc, thickness=1.5).pattern.bends[0]
        assert (b.angle == 45) is matched


def test_note_radius_is_scaled_with_drawing_units():
    doc = new_doc(units=1)  # inches
    msp = doc.modelspace()
    _rect_lines(msp, 4, 2)
    msp.add_line((1.5, 0), (1.5, 2), dxfattribs={"layer": "BEND_UP"})
    msp.add_text("UP 90 R0.0625", dxfattribs={"layer": "BEND_NOTES", "insert": (1.5, 1)})
    res = from_dxf(doc, thickness=1.5)
    assert res.pattern.bends[0].inner_radius == pytest.approx(1.5875)
    assert res.pattern.bends[0].start.x == pytest.approx(38.1)


def test_centred_text_note_uses_alignment_point():
    doc, msp = _bend_doc(None)
    msp.add_line((70, 0), (70, 50), dxfattribs={"layer": "BEND_DOWN"})
    # Centred text: `insert` is stale (0,0) far from both bends, align_point carries the position.
    t = msp.add_text("DN 30 R2", dxfattribs={"layer": "BEND_NOTES", "height": 2.5})
    t.set_placement((72, 25), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
    t.dxf.insert = (0, 0)
    t2 = msp.add_text("UP 60 R1", dxfattribs={"layer": "BEND_NOTES", "height": 2.5})
    t2.set_placement((38, 25), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
    t2.dxf.insert = (0, 0)
    by_dir = {b.direction: b for b in from_dxf(doc, thickness=1.5).pattern.bends}
    assert by_dir["down"].angle == 30 and by_dir["up"].angle == 60
