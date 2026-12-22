"""WP10 round 2: rim association, size rule, decimal-point plausibility (hand-built geometry, page px)."""

from types import SimpleNamespace

import numpy as np

import importlib

assoc_mod = importlib.import_module("sketch2cad.annotate.associate")
from sketch2cad.annotate.associate import ReadAnnotation, associate
from sketch2cad.annotate.parse import parse_string
from sketch2cad.detect import Detections
from sketch2cad.primitives import Circle, Segment

H = 20.0


def text(s, cx, cy, w=None):
    w = w if w is not None else 0.6 * H * len(s)
    poly = [[cx - w / 2, cy - H / 2], [cx + w / 2, cy - H / 2], [cx + w / 2, cy + H / 2], [cx - w / 2, cy + H / 2]]
    return SimpleNamespace(parsed=parse_string(s), polygon=poly, height=H, direction=(1.0, 0.0))


def two_holes():
    d = Detections()
    d.cut_lines = [Segment((0, 0), (600, 0)), Segment((600, 0), (600, 400)), Segment((600, 400), (0, 400)), Segment((0, 400), (0, 0))]
    d.holes = [Circle((200, 200), 15), Circle((400, 200), 30)]
    return d


def test_rim_links_a_callout_next_to_one_hole():
    ink = np.zeros((400, 600), bool)
    ink[200:204, 215:262] = True  # a short leader from the rim to the text (no graphics segment given)
    [r] = associate([text("\u00d830", 290, 202, 50)], two_holes(), [], ink)
    assert r.status == "ok" and r.target == {"type": "hole", "index": 0}
    assert r.extra["via"] == "rim" and r.assoc_confidence < 0.8  # weaker than a followed leader


def test_rim_between_two_holes_is_ambiguous():
    d = two_holes()
    d.holes = [Circle((200, 200), 15), Circle((260, 200), 15)]
    [r] = associate([text("\u00d830", 230, 140, 50)], d, [], None)
    assert r.status == "ambiguous" and r.target is None and not r.usable
    assert {c["target"]["index"] for c in r.candidates} == {0, 1}


def test_round1_behaviour_is_unchanged_when_switched_off():
    ink = np.zeros((400, 600), bool)
    [r] = associate([text("\u00d830", 290, 202, 50)], two_holes(), [], ink, round2=False)
    assert r.status == "unassigned"


def test_size_rule_picks_the_hole_that_matches_the_written_size():
    d = two_holes()
    d.holes = [Circle((200, 200), 15), Circle((260, 200), 30)]  # 30 px and 60 px across
    out = [ReadAnnotation("100", 100.0, "length", (0, 0, 1, 1), {"type": "distance"}, 1, "ok", measured_px=200.0),
           ReadAnnotation("50", 50.0, "length", (0, 0, 1, 1), {"type": "distance"}, 1, "ok", measured_px=100.0),
           ReadAnnotation("\u00d830", 30.0, "diameter", (0, 0, 1, 1), None, 0.5, "ambiguous", extra={"via": "rim"},
                          candidates=[{"target": {"type": "hole", "index": 0}, "score": 1.0},
                                      {"target": {"type": "hole", "index": 1}, "score": 1.2}])]
    ratios = [(0, 2.0, True), (1, 2.0, True)]  # 2 px per mm
    assoc_mod._scale_checks(out, d, ratios, [])
    # 30 mm = 60 px = hole 1
    assert out[2].status == "ok" and out[2].target == {"type": "hole", "index": 1}
    assert out[2].extra["via"] == "rim+size"


def test_size_rule_never_picks_when_two_match():
    d = two_holes()
    d.holes = [Circle((200, 200), 30), Circle((260, 200), 30)]
    out = [ReadAnnotation("100", 100.0, "length", (0, 0, 1, 1), {"type": "distance"}, 1, "ok", measured_px=200.0),
           ReadAnnotation("50", 50.0, "length", (0, 0, 1, 1), {"type": "distance"}, 1, "ok", measured_px=100.0),
           ReadAnnotation("\u00d830", 30.0, "diameter", (0, 0, 1, 1), None, 0.5, "ambiguous", extra={"via": "rim"},
                          candidates=[{"target": {"type": "hole", "index": 0}, "score": 1.0},
                                      {"target": {"type": "hole", "index": 1}, "score": 1.2}])]
    assoc_mod._scale_checks(out, d, [(0, 2.0, True), (1, 2.0, True)], [])
    assert out[2].status == "ambiguous" and out[2].target is None


def _lengths(value_text, measured):
    mk = lambda t, v, m: ReadAnnotation(t, v, "length", (0, 0, 1, 1), {"type": "distance"}, 0.8, "ok", parse_status="ok",
                                        parse_confidence=0.9, assoc_confidence=0.9, measured_px=m)
    out = [mk("100", 100.0, 200.0), mk("50", 50.0, 100.0), mk(value_text, float(value_text), measured)]
    return out, [(0, 2.0, True), (1, 2.0, True)]


def test_lost_decimal_point_makes_the_reading_ambiguous_not_corrected():
    out, ratios = _lengths("2935", 587.0)  # drawn 293.5 mm at 2 px/mm, read without the point
    assoc_mod._scale_checks(out, Detections(), ratios, [])
    r = out[2]
    assert r.parse_status == "ambiguous" and r.value is None and not r.usable
    vals = [a["value"] for a in r.alternatives]
    assert 2935.0 in vals and 293.5 in vals  # both listed, nothing replaced silently
    assert r.extra["decimal_suspect"] == "293.5"


def test_a_true_four_digit_value_that_fits_the_scale_stays_ok():
    out, ratios = _lengths("2935", 5870.0)
    assoc_mod._scale_checks(out, Detections(), ratios, [])
    assert out[2].parse_status == "ok" and out[2].value == 2935.0


def test_a_reading_that_fits_no_decimal_variant_is_only_flagged_by_the_conflict_check():
    out, ratios = _lengths("77", 500.0)  # nothing with a moved point matches 250 mm
    assoc_mod._scale_checks(out, Detections(), ratios, [])
    assert out[2].parse_status == "ok" and out[2].value == 77.0
