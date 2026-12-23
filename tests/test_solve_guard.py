"""WP11 reading guard: hard WP10 readings that look like a lost decimal point or a dropped / extra digit are not applied."""

from __future__ import annotations

import dataclasses

from sketch2cad.solve import SolveOptions, _variants, solve_pattern
from test_solve import rect, width_dim

STROKE = 0.875  # mm: 3.5 px at 4 px/mm, as the benchmark's ground-truth front


def opts(**kw):
    return SolveOptions(stroke_mm=STROKE, **kw)


def wp10(dim, text, value=None, **kw):
    return dataclasses.replace(dim, source="wp10", text=text, confidence=0.9,
                               value=dim.value if value is None else value, **kw)


def width_of(res):
    xs = [p.x for s in res.pattern.boundary.segments for p in (s.start, s.end)]
    return max(xs) - min(xs)


def solve(drawn_w, dim, **kw):
    return solve_pattern(rect(drawn_w, 50), [dim], opts(**kw), scale_given=True)


def test_variants_cover_the_typical_misreads():
    v = _variants("146", 146.0, [])
    assert 146.5 in v and 14.6 in v and 1.46 in v  # lost .5; point between digits
    assert 14.0 in v and 46.0 in v and 16.0 in v  # extra digit
    assert 1460.0 in v or 1146.0 in v  # dropped digit
    assert 146.0 not in v
    v = _variants("14", 14.0, [])
    assert 149.0 in v and 114.0 in v and 140.0 in v
    assert _variants("12", 12.0, [31.0])[31.0] == ("WP10 alternative", True)
    assert all(w > 0 for w in _variants("0", 0.0, []))


def test_lost_half_on_a_wp10_integer_is_not_applied_but_suggested():
    res = solve(146.4, wp10(width_dim(146.5, 50), "146", 146.0))
    d = res.report.dims[0]
    assert d.status == "suspect" and d.suggestion == 146.5
    assert "suggestion only" in d.detail and "not applied" in d.detail
    assert res.report.flagged("w")
    assert abs(width_of(res) - 146.5) <= 0.5  # drawn geometry (grid tidied), not 146


def test_same_reading_from_ground_truth_is_applied_exactly_as_before():
    res = solve(146.4, width_dim(146.0, 50))
    assert res.report.dims[0].status == "applied" and abs(width_of(res) - 146.0) < 1e-6


def test_user_source_is_trusted():
    res = solve(146.4, dataclasses.replace(width_dim(146.0, 50), source="user"))
    assert res.report.dims[0].status == "applied" and abs(width_of(res) - 146.0) < 1e-6


def test_a_correct_integer_that_agrees_with_the_drawing_is_applied():
    res = solve(146.1, wp10(width_dim(146.0, 50), "146"))
    assert res.report.dims[0].status == "applied" and abs(width_of(res) - 146.0) < 1e-6
    assert not res.report.dims[0].suggestion


def test_a_decimal_reading_is_not_subject_to_the_half_step_rule():
    res = solve(146.4, wp10(width_dim(146.5, 50), "146.5"))
    assert res.report.dims[0].status == "applied" and abs(width_of(res) - 146.5) < 1e-6


def test_dropped_digit_is_rejected_with_the_single_fitting_variant_as_suggestion():
    res = solve(148.9, wp10(width_dim(149.0, 50), "19", 19.0))
    d = res.report.dims[0]
    assert d.status == "rejected_disagrees" and d.suggestion == 149.0
    assert abs(width_of(res) - 148.9) <= 0.5  # nothing applied


def test_dropped_digit_without_a_unique_variant_gives_no_suggestion():
    res = solve(148.6, wp10(width_dim(149.0, 50), "14", 14.0))  # 148 and 149 both fit
    d = res.report.dims[0]
    assert d.status == "rejected_disagrees" and d.suggestion is None


def test_lost_decimal_point_x10_is_rejected_and_ambiguous_variants_give_no_suggestion():
    res = solve(146.4, wp10(width_dim(146.5, 50), "1465", 1465.0))
    d = res.report.dims[0]
    # 146.5 (point lost) and 146 (extra digit) both fit the drawing: nothing is suggested
    assert d.status == "rejected_disagrees" and d.suggestion is None
    assert abs(width_of(res) - 146.5) <= 0.5


def test_wp10_alternative_needs_no_extra_margin():
    dim = wp10(width_dim(31.0, 50), "30", 30.0)
    # 30 vs 30.7 drawn: the integer is only 0.7 off, the alternative 0.3: better by less than 1 sigma
    assert solve(30.7, dim, half_step_guard=False).report.dims[0].status == "applied"
    alt = dataclasses.replace(dim, alternatives=[31.0])
    r = solve(30.7, alt, half_step_guard=False).report.dims[0]
    assert r.status == "suspect" and r.suggestion is None  # 31 and 30.5 both fit: no single suggestion


def test_guard_off_is_the_old_behaviour():
    res = solve(146.4, wp10(width_dim(146.5, 50), "146", 146.0), reading_guard=False)
    assert res.report.dims[0].status == "applied" and abs(width_of(res) - 146.0) < 1e-6


def test_a_good_wp10_reading_may_set_the_scale():
    good = wp10(width_dim(100.0, 50), "100")
    res = solve_pattern(rect(100.1, 50), [good], opts(), scale_given=False)
    assert res.report.dims[0].status == "applied"


def test_applied_dimension_that_moves_the_drawing_is_reported_by_measurement_uncertainty():
    dim = width_dim(100.0, 50)  # ground truth: still applied, but now reported
    res = solve_pattern(rect(100.8, 50), [dim], opts(), scale_given=True)
    d = res.report.dims[0]
    assert d.status == "applied" and d.notice and res.report.flagged("w")
    assert abs(width_of(res) - 100.0) < 1e-6  # geometry unchanged by the reporting rule
    quiet = solve_pattern(rect(100.3, 50), [dim], opts(), scale_given=True).report.dims[0]
    assert quiet.status == "applied" and not quiet.notice  # within one sigma (0.62 mm)
    # without a stroke width the old rule (1 mm) applies
    old = solve_pattern(rect(100.8, 50), [dim], SolveOptions(), scale_given=True).report.dims[0]
    assert not old.notice
