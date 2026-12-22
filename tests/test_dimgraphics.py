"""Dimension-graphics repair and text-outward recovery (page px)."""

from types import SimpleNamespace

from sketch2cad.annotate.dimgraphics import extend_to_crossings, merge_collinear, recover_from_text, repair_graphics
from sketch2cad.annotate.parse import parse_string
from sketch2cad.primitives import Segment

H = 20.0


def _ends(segs):
    return sorted((round(s.p0[0]), round(s.p0[1]), round(s.p1[0]), round(s.p1[1])) for s in segs)


def test_collinear_fragments_split_by_an_arrowhead_are_joined():
    segs = [Segment((100, 50), (300, 50)), Segment((330, 51), (600, 51))]  # 30 px gap (an arrowhead)
    out = merge_collinear(segs, H)
    assert len(out) == 1 and abs(out[0].p0[0] - 100) < 1 and abs(out[0].p1[0] - 600) < 1


def test_a_far_collinear_segment_is_not_joined():
    out = merge_collinear([Segment((100, 50), (200, 50)), Segment((600, 50), (700, 50))], H)
    assert len(out) == 2


def test_a_dimension_line_is_extended_to_its_extension_line():
    # the arrowhead hid the last 28 px of the line; the extension line stands at x = 600
    segs = [Segment((100, 50), (572, 50)), Segment((600, 20), (600, 90)), Segment((100, 20), (100, 90))]
    out = extend_to_crossings(segs, H)
    assert abs(out[0].p1[0] - 600) < 1 and abs(out[0].p0[0] - 100) < 1


def test_extension_stops_at_a_reasonable_reach():
    segs = [Segment((100, 50), (300, 50)), Segment((900, 20), (900, 90))]  # 600 px away: not meant
    assert abs(extend_to_crossings(segs, H)[0].p1[0] - 300) < 1


def test_recovery_finds_the_stroke_beside_the_text_and_its_end_strokes():
    txt = SimpleNamespace(parsed=parse_string("120"), polygon=[[330, 30], [390, 30], [390, 50], [330, 50]], height=H,
                          direction=(1.0, 0.0))
    strokes = [Segment((100, 60), (600, 60)),  # dimension line under the text
               Segment((100, 60), (100, 180)), Segment((600, 60), (600, 180)),  # strokes at its ends
               Segment((100, 400), (600, 400))]  # a part edge far away
    out = recover_from_text([txt], strokes, [])
    assert len(out) == 3 and all(s.p0[1] < 300 or s.p1[1] < 300 for s in out)
    assert not any(abs(s.p0[1] - 400) < 1 and abs(s.p1[1] - 400) < 1 for s in out)


def test_recovery_leaves_a_text_alone_that_already_has_its_line():
    txt = SimpleNamespace(parsed=parse_string("120"), polygon=[[330, 30], [390, 30], [390, 50], [330, 50]], height=H,
                          direction=(1.0, 0.0))
    have = [Segment((100, 60), (600, 60))]
    out = recover_from_text([txt], [Segment((100, 62), (600, 62)), Segment((0, 5), (700, 5))], have)
    assert len(out) == 1


def test_recovery_does_not_guess_between_two_crossing_lines():
    txt = SimpleNamespace(parsed=parse_string("120"), polygon=[[330, 30], [390, 30], [390, 50], [330, 50]], height=H,
                          direction=(1.0, 0.0))
    strokes = [Segment((100, 60), (600, 60)), Segment((400, 0), (400, 200))]
    assert recover_from_text([txt], strokes, []) == []


def test_repair_graphics_is_idempotent():
    segs = [Segment((100, 50), (300, 50)), Segment((330, 50), (572, 50)), Segment((600, 20), (600, 90))]
    once = repair_graphics(segs, H)
    assert _ends(repair_graphics(once, H)) == _ends(once)
