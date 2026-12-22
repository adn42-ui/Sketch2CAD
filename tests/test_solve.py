"""WP11: constraint inference, solve, diagnostics and the reliability rules, on small hand-made shapes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sketch2cad.dimensions import DimensionInput
from sketch2cad.geometry import Arc, BendLine, FlatPattern, Hole, Line, Loop, Point
from sketch2cad.solve import Alignment, Model, PixelFrame, SolveOptions, solve_pattern


def rect(w, h, holes=(), bends=(), thickness=2.0, scale=1.0, tilt_deg=0.0):
    pts = [(0, 0), (w, 0), (w, h), (0, h)]
    if tilt_deg:
        t = math.radians(tilt_deg)
        pts = [(x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)) for x, y in pts]
        pts = [(x - min(p[0] for p in pts), y - min(p[1] for p in pts)) for x, y in pts]
    pts = [(x * scale, y * scale) for x, y in pts]
    segs = [Line(Point(*pts[i]), Point(*pts[(i + 1) % 4])) for i in range(4)]
    return FlatPattern(boundary=Loop(segs), thickness=thickness,
                       holes=[Hole(Point(x * scale, y * scale), d * scale) for x, y, d in holes],
                       bends=[BendLine(Point(*(a * scale for a in p0)), Point(*(a * scale for a in p1)), "up", 90.0, 2.0)
                              for p0, p1 in bends])


def dist_x(id_, value, seg_a, seg_b, anchors_a, anchors_b, reliability="hard", **kw):
    return DimensionInput(id_, "length", value, {"type": "distance", "a": seg_a, "b": seg_b, "axis": "x"}, reliability,
                          1.0 if reliability == "hard" else 0.5, "ground_truth", "pattern_mm",
                          {"a": anchors_a, "b": anchors_b}, **kw)


def width_dim(w, h, value=None, reliability="hard", id_="w", **kw):
    return dist_x(id_, w if value is None else value, {"boundary_segment": 3}, {"boundary_segment": 1},
                  [[0, 0], [0, h]], [[w, 0], [w, h]], reliability, **kw)


def hole_x(id_, hole_idx, x, h, value, reliability="hard"):
    return dist_x(id_, value, {"boundary_segment": 3}, {"hole": hole_idx}, [[0, 0], [0, h]], [[x, 25]], reliability)


def hole_dia(id_, idx, x, y, value, reliability="hard", **kw):
    return DimensionInput(id_, "diameter", value, {"type": "hole", "index": idx}, reliability, 1.0, "ground_truth",
                          "pattern_mm", {"feature": [[x, y]]}, **kw)


def seg_x(p, i):
    s = p.boundary.segments[i]
    return s.start.x, s.start.y, s.end.x, s.end.y


# --------------------------------------------------------------------------- #
# Constraint inference (each kind)
# --------------------------------------------------------------------------- #


def kinds(model):
    return {c.kind for c in model.cons}


def test_horizontal_vertical_are_exact_after_solve():
    res = solve_pattern(rect(100, 50, tilt_deg=1.5), [], SolveOptions(tidy_grid_mm=None))
    assert res.report.solved
    for s in res.pattern.boundary.segments:
        assert abs(s.start.x - s.end.x) < 1e-9 or abs(s.start.y - s.end.y) < 1e-9
    assert {"horizontal", "vertical"} <= kinds(Model(rect(100, 50, tilt_deg=1.5), SolveOptions()))


def test_parallel_perpendicular_equal_legs_for_a_slanted_shape():
    # a parallelogram with 45 degree sides: parallel pairs, perpendicular none, 45 degree legs
    pts = [(0, 0), (60, 0), (90, 30), (30, 30)]
    p = FlatPattern(Loop([Line(Point(*pts[i]), Point(*pts[(i + 1) % 4])) for i in range(4)]), 1.0)
    ks = kinds(Model(p, SolveOptions()))
    assert {"parallel", "equal_legs"} <= ks and "equal_length" not in ks  # equal length is opt-in (tuned off)
    assert "equal_length" in kinds(Model(p, SolveOptions(equal_length=True)))
    # perpendicular: a rotated rectangle (rotated 30 degrees, so no edge is axis-aligned)
    t = math.radians(30)
    rp = [(x * math.cos(t) - y * math.sin(t) + 50, x * math.sin(t) + y * math.cos(t)) for x, y in [(0, 0), (80, 0), (80, 30), (0, 30)]]
    q = FlatPattern(Loop([Line(Point(*rp[i]), Point(*rp[(i + 1) % 4])) for i in range(4)]), 1.0)
    assert {"parallel", "perpendicular"} <= kinds(Model(q, SolveOptions()))


def fillet_rect():
    # 100 x 50 with a R10 fillet in the top-right corner
    segs = [Line(Point(0, 0), Point(100, 0)), Line(Point(100, 0), Point(100, 40)),
            Arc(Point(90, 40), 10, 0, 90), Line(Point(90, 50), Point(0, 50)), Line(Point(0, 50), Point(0, 0))]
    return FlatPattern(Loop(segs), 1.0)


def test_tangent_and_on_circle_at_a_fillet():
    m = Model(fillet_rect(), SolveOptions())
    assert {"tangent", "on_circle"} <= kinds(m)
    res = solve_pattern(fillet_rect(), [], SolveOptions(tidy_grid_mm=None))
    assert res.report.solved
    arc = [s for s in res.pattern.boundary.segments if isinstance(s, Arc)][0]
    assert arc.radius == pytest.approx(10, abs=1e-3)
    assert res.pattern.validate() == []


def test_collinear_bends_merge():
    p = rect(100, 50, bends=[((0, 25), (30, 25)), ((60, 25.4), (100, 25.4))])
    m = Model(p, SolveOptions())
    assert "collinear" in kinds(m)
    res = solve_pattern(p, [], SolveOptions(tidy_grid_mm=None))
    ys = {round(b.start.y, 6) for b in res.pattern.bends} | {round(b.end.y, 6) for b in res.pattern.bends}
    assert len(ys) == 1


def test_bend_end_on_outline_is_valid_after_solve():
    p = rect(100, 50, bends=[((0, 25), (100, 25))])
    res = solve_pattern(p, [width_dim(100, 50)], SolveOptions())
    assert res.pattern.validate() == []


def test_diameter_radius_and_distance_dimensions():
    p = rect(100, 50, holes=[(30, 25, 6), (70, 25, 8)])
    dims = [width_dim(100, 50), hole_dia("d0", 0, 30, 25, 6.5),
            DimensionInput("al", "length", 40.0, {"type": "distance", "a": {"hole": 0}, "b": {"hole": 1}, "axis": "aligned"},
                           "hard", 1.0, "ground_truth", "pattern_mm", {"a": [[30, 25]], "b": [[70, 25]]})]
    res = solve_pattern(p, dims, SolveOptions(tidy_grid_mm=None))
    assert [d.status for d in res.report.dims] == ["applied"] * 3
    h0, h1 = res.pattern.holes
    assert h0.diameter == 6.5
    assert h0.center.distance_to(h1.center) == pytest.approx(40.0, abs=1e-6)
    fr = fillet_rect()
    rdim = DimensionInput("r", "radius", 12.0, {"type": "boundary_arc", "index": 2}, "hard", 1.0, "ground_truth",
                          "pattern_mm", {"feature": [[90, 40]]})
    out = solve_pattern(fr, [rdim], SolveOptions(tidy_grid_mm=None))
    assert out.report.dims[0].status == "applied"
    arc = [s for s in out.pattern.boundary.segments if isinstance(s, Arc)][0]
    assert arc.radius == pytest.approx(12.0)
    assert out.pattern.validate() == []


# --------------------------------------------------------------------------- #
# Scale
# --------------------------------------------------------------------------- #


def test_scale_comes_from_the_dimensions():
    # drawn at 0.4x (e.g. A4 fallback scale), dimensions in true mm; frame alignment 0.4
    p = rect(100, 50, holes=[(30, 25, 6)], scale=0.4)
    dims = [width_dim(100, 50), hole_x("hx", 0, 30, 50, 30.0)]
    res = solve_pattern(p, dims, SolveOptions(tidy_grid_mm=None), align=Alignment(scale=0.4))
    assert res.scale == pytest.approx(2.5, rel=1e-6)
    xs = [s.start.x for s in res.pattern.boundary.segments]
    assert max(xs) == pytest.approx(100.0, abs=1e-6)
    assert res.pattern.holes[0].center.x == pytest.approx(30.0, abs=1e-6)
    assert res.report.scale["source"] == "dimensions" and res.report.scale["verified"]


def test_no_dimension_no_scale_is_reported_insufficient():
    res = solve_pattern(rect(100, 50, holes=[(30, 25, 6)]), [], SolveOptions())
    assert res.report.scale["determined"] is False
    assert "insufficient" in res.report.classification()
    assert res.report.insufficient["free_parameters"] > 0
    assert any("scale" in w for w in res.report.warnings)


def test_given_scale_only_checks():
    p = rect(100, 50)
    res = solve_pattern(p, [width_dim(100, 50, value=130)], SolveOptions(), scale_given=True)
    assert res.report.dims[0].status == "rejected_disagrees"
    assert res.scale == 1.0


# --------------------------------------------------------------------------- #
# Reliability rules
# --------------------------------------------------------------------------- #


def test_x10_value_is_reported_not_applied():
    p = rect(100, 50, holes=[(30, 25, 6), (70, 25, 8)])
    good = [width_dim(100, 50), hole_x("hx", 0, 30, 50, 30.0), hole_dia("d1", 1, 70, 25, 8.0)]
    wrong = [width_dim(100, 50), hole_x("hx", 0, 30, 50, 300.0), hole_dia("d1", 1, 70, 25, 8.0)]
    ref = solve_pattern(p, [good[0], good[2]], SolveOptions())
    res = solve_pattern(p, wrong, SolveOptions())
    st = {d.id: d for d in res.report.dims}
    assert st["hx"].status == "rejected_disagrees"
    assert res.report.flagged("hx")
    assert st["w"].status == "applied"
    # the wrong value did not move anything: same geometry as solving without it
    assert res.pattern.holes[0].center.x == pytest.approx(ref.pattern.holes[0].center.x, abs=1e-9)


def test_x10_on_the_only_dimension_with_known_scale_is_rejected():
    res = solve_pattern(rect(100, 50), [width_dim(100, 50, value=1000)], SolveOptions(), scale_given=True)
    assert res.report.dims[0].status == "rejected_disagrees"


def test_single_dimension_scale_that_makes_the_page_implausible_is_not_applied():
    p = rect(100, 50)  # page long side 300 mm in drawn units
    res = solve_pattern(p, [width_dim(100, 50, value=1000)], SolveOptions(), page_long_mm=300.0)
    assert res.scale == 1.0
    assert res.report.scale["determined"] is False
    assert any("implausible" in w or "page" in w for w in res.report.warnings)


def test_candidate_never_becomes_a_hard_constraint():
    p = rect(100, 50, holes=[(30, 25, 6)])
    cand = hole_dia("c", 0, 30, 25, 6.0, reliability="candidate", alternatives=[10.0])
    base = solve_pattern(p, [width_dim(100, 50)], SolveOptions(tidy_grid_mm=None))
    res = solve_pattern(p, [width_dim(100, 50), cand], SolveOptions(tidy_grid_mm=None))
    assert res.report.status("c") == "checked"
    assert "not applied" in res.report.dims[1].candidate_use
    assert res.pattern.holes[0].diameter == pytest.approx(base.pattern.holes[0].diameter)
    assert all(c.source != "dimension" or c.id != "c" for c in res.constraints)
    # a candidate whose written value is wrong but whose alternative is right is ranked, never applied
    wrong = hole_dia("c", 0, 30, 25, 60.0, reliability="candidate", alternatives=[6.0])
    res2 = solve_pattern(p, [width_dim(100, 50), wrong], SolveOptions(tidy_grid_mm=None))
    assert "ranked" in res2.report.dims[1].candidate_use
    assert res2.pattern.holes[0].diameter == pytest.approx(base.pattern.holes[0].diameter)


def test_candidate_bend_note_is_not_written():
    p = rect(100, 50, bends=[((0, 25), (100, 25))])
    note = DimensionInput("b", "bend_note", 90.0, {"type": "bend", "index": 0}, "candidate", 0.4, "wp10", "pattern_mm",
                          {"feature": [[0, 25], [100, 25]]}, extra={"direction": "down", "angle": 45.0})
    res = solve_pattern(p, [width_dim(100, 50), note], SolveOptions())
    assert res.pattern.bends[0].direction == "up" and res.pattern.bends[0].angle == 90.0
    hard = DimensionInput("b", "bend_note", 45.0, {"type": "bend", "index": 0}, "hard", 1.0, "ground_truth", "pattern_mm",
                          {"feature": [[0, 25], [100, 25]]}, extra={"direction": "down", "angle": 45.0, "inner_radius": 3.0})
    res = solve_pattern(p, [width_dim(100, 50), hard], SolveOptions())
    b = res.pattern.bends[0]
    assert (b.direction, b.angle, b.inner_radius) == ("down", 45.0, 3.0)


def test_thickness_note():
    t = DimensionInput("t", "thickness", 1.5, {"type": "part"}, "hard", 1.0, "ground_truth", "pattern_mm")
    res = solve_pattern(rect(100, 50), [width_dim(100, 50), t], SolveOptions())
    assert res.pattern.thickness == 1.5


# --------------------------------------------------------------------------- #
# Diagnostics: contradictory, redundant, insufficient
# --------------------------------------------------------------------------- #


def two_holes():
    return rect(100, 50, holes=[(20, 25, 6), (50, 25, 6)])


def between(id_, value):
    return DimensionInput(id_, "length", value, {"type": "distance", "a": {"hole": 0}, "b": {"hole": 1}, "axis": "x"},
                          "hard", 1.0, "ground_truth", "pattern_mm", {"a": [[20, 25]], "b": [[50, 25]]})


def test_contradictory_dimensions_are_named_and_the_odd_one_is_dropped():
    dims = [width_dim(100, 50), hole_x("h0", 0, 20, 50, 20.0), hole_x("h1", 1, 50, 50, 50.0), between("gap", 33.0)]
    res = solve_pattern(two_holes(), dims, SolveOptions(tidy_grid_mm=None))
    assert res.report.contradictory
    c = res.report.contradictory[0]
    assert {"h0", "h1", "gap"} <= set(c["culprits"])
    assert "contradictory" in res.report.classification()
    st = {d.id: d for d in res.report.dims}
    assert st["gap"].status == "rejected_conflict"
    assert st["h0"].status == "applied" and st["h1"].status == "applied"
    assert res.pattern.holes[1].center.x - res.pattern.holes[0].center.x == pytest.approx(30.0, abs=1e-6)  # drawn kept


def test_contradiction_with_no_decisive_culprit_drops_all_members():
    # all three disagree with the drawing equally: nothing says which one is wrong
    p = rect(100, 50, holes=[(20, 25, 6), (50, 25, 6)])
    dims = [width_dim(100, 50), hole_x("h0", 0, 20, 50, 22.0), hole_x("h1", 1, 50, 50, 52.0), between("gap", 33.0)]
    res = solve_pattern(p, dims, SolveOptions(tidy_grid_mm=None))
    assert res.report.contradictory  # 22/52/33 are mutually inconsistent (30 vs 33)
    dropped = set(res.report.contradictory[0]["dropped"])
    assert dropped == {"h0", "h1", "gap"}  # nothing is decisive: none is applied, never silently fitted
    for d in res.report.dims:
        if d.id in dropped:
            assert d.status == "rejected_conflict"
    assert res.pattern.holes[0].center.x == pytest.approx(20.0, abs=1e-6)  # drawn geometry kept


def test_redundant_consistent_dimension_is_reported_with_its_implied_value():
    dims = [width_dim(100, 50), hole_x("h0", 0, 20, 50, 20.0), hole_x("h1", 1, 50, 50, 50.0), between("gap", 30.0)]
    res = solve_pattern(two_holes(), dims, SolveOptions(tidy_grid_mm=None))
    assert not res.report.contradictory
    assert res.report.redundant
    assert all(r["consistent"] for r in res.report.redundant)
    assert "redundant" in res.report.classification()
    assert any(r["implied"] == pytest.approx(30.0, abs=1e-6) or r["implied"] in (20.0, 50.0) for r in res.report.redundant)


def test_insufficient_names_the_free_parameters():
    p = two_holes()
    res = solve_pattern(p, [width_dim(100, 50), hole_x("h0", 0, 20, 50, 20.0)], SolveOptions(tidy_grid_mm=None))
    ins = res.report.insufficient
    assert ins["free_parameters"] > 0
    assert "hole centre" in ins["by_kind"] and "hole diameter" in ins["by_kind"]
    assert any("hole 1" in f for f in ins["features"])
    # the free parameters keep the drawn geometry
    assert res.pattern.holes[1].center.x == pytest.approx(50.0, abs=1e-6)


def test_unmatched_when_nothing_is_near_the_anchor():
    d = hole_dia("far", 0, 90, 5, 6.0)
    res = solve_pattern(two_holes(), [width_dim(100, 50), d], SolveOptions())
    assert res.report.status("far") == "unmatched"


def test_ambiguous_match_is_unmatched_not_guessed():
    p = rect(100, 50, holes=[(30, 25, 6), (33, 25, 6)])
    res = solve_pattern(p, [width_dim(100, 50), hole_dia("amb", 0, 31.5, 25, 6.0)], SolveOptions())
    assert res.report.status("amb") == "unmatched"


def test_dimension_that_cannot_be_applied_leaves_geometry_valid():
    res = solve_pattern(two_holes(), [width_dim(100, 50), hole_x("h0", 0, 20, 50, 20.0)], SolveOptions())
    assert res.pattern.validate() == []


# --------------------------------------------------------------------------- #
# Frames and opt-in integration
# --------------------------------------------------------------------------- #


def test_pixel_frame_maps_page_px_to_model_mm():
    f = PixelFrame(centre=(100.0, 100.0), rot_deg=0.0, x0=10.0, y0=-90.0, ppm_x=2.0, ppm_y=2.0)
    # page px (30, 50), y down -> y-up px (30, -50) -> ((30-10)/2, (-50+90)/2)
    assert np.allclose(f.apply((30.0, 50.0)), [10.0, 20.0])
    g = PixelFrame(centre=(0.0, 0.0), rot_deg=90.0, x0=0.0, y0=0.0, ppm_x=1.0, ppm_y=1.0)
    assert np.allclose(g.apply((1.0, 0.0)), [0.0, 1.0], atol=1e-9) or np.allclose(g.apply((1.0, 0.0)), [0.0, -1.0], atol=1e-9)


def test_page_px_input_matches_by_anchors():
    p = rect(100, 50, holes=[(30, 25, 6)])
    f = PixelFrame(centre=(0.0, 0.0), rot_deg=0.0, x0=0.0, y0=-50.0, ppm_x=1.0, ppm_y=1.0)
    # model (30, 25) -> y-up px (30, 25 + (-50)) = (30, -25) -> page px (30, 25)
    d = DimensionInput("px", "diameter", 7.0, {"type": "hole", "index": 99}, "hard", 0.9, "wp10", "page_px",
                       {"feature": [[30.0, 25.0]]})
    res = solve_pattern(p, [d], SolveOptions(), frame=f, scale_given=True)
    assert res.report.status("px") == "applied"
    assert res.pattern.holes[0].diameter == 7.0


def test_malformed_input_never_crashes():
    bad = DimensionInput("bad", "length", 5.0, {"type": "distance", "a": {"nonsense": 1}, "b": {"hole": 0}, "axis": "x"},
                         "hard", 1.0, "user", "pattern_mm", {"a": [[0, 0]], "b": [[1, 1]]})
    res = solve_pattern(two_holes(), [bad], SolveOptions())
    assert res.report.status("bad") in ("unmatched", "unsupported")


def test_origin_is_the_outline_corner_after_solve():  # regression: solved geometry used to drift off the origin
    p = rect(100, 50, holes=[(30, 25, 6)])
    dims = [width_dim(100, 50), hole_x("hx", 0, 30, 50, 30.0)]
    res = solve_pattern(p, dims, SolveOptions())
    pts = [(s.start.x, s.start.y) for s in res.pattern.boundary.segments]
    assert min(x for x, _ in pts) == pytest.approx(0.0, abs=1e-9) and min(y for _, y in pts) == pytest.approx(0.0, abs=1e-9)


def test_dropped_conflict_dimensions_do_not_bias_the_scale():  # regression: scale was fitted before the conflict drop
    p = rect(100, 50, holes=[(20, 25, 6), (50, 25, 6)])
    dims = [width_dim(100, 50), hole_x("h0", 0, 20, 50, 22.0), hole_x("h1", 1, 50, 50, 52.0), between("gap", 33.0)]
    res = solve_pattern(p, dims, SolveOptions(tidy_grid_mm=None))
    assert res.scale == pytest.approx(1.0, abs=1e-9)


def test_tidy_rounds_free_parameters_to_the_grid_but_never_dimensioned_ones():
    p = rect(100.02, 50.03, holes=[(30.2, 24.9, 5.9)])
    res = solve_pattern(p, [hole_x("hx", 0, 30.2, 50, 30.2)], SolveOptions(tidy_grid_mm=0.5))
    h = res.pattern.holes[0]
    assert h.diameter == 6.0 and (h.center.y * 2) == pytest.approx(round(h.center.y * 2))
    assert res.pattern.holes[0].center.x == pytest.approx(30.2 + res.pattern.boundary.segments[3].start.x, abs=1e-6)  # exact
