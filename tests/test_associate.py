"""Association of parsed annotations with hand-built geometry (page px, y down)."""

from types import SimpleNamespace

import numpy as np

from sketch2cad.annotate.associate import ReadAnnotation, associate
from sketch2cad.annotate.parse import parse_string
from sketch2cad.detect import Detections
from sketch2cad.primitives import ArcSegment, Circle, Segment

H = 20.0


def text(s: str, cx: float, cy: float, w: float | None = None, direction=(1.0, 0.0)):
    w = w if w is not None else 0.6 * H * len(s)
    poly = [[cx - w / 2, cy - H / 2], [cx + w / 2, cy - H / 2], [cx + w / 2, cy + H / 2], [cx - w / 2, cy + H / 2]]
    return SimpleNamespace(parsed=parse_string(s), polygon=poly, height=H, direction=direction)


def plate() -> Detections:
    """300 x 200 plate at (100, 100); a hole at (200, 200) r 15; one bend at y = 150."""
    d = Detections()
    d.cut_lines = [Segment((100, 100), (400, 100)), Segment((400, 100), (400, 300)), Segment((400, 300), (100, 300)),
                   Segment((100, 300), (100, 100))]
    d.holes = [Circle((200, 200), 15)]
    d.bend_lines = [Segment((100, 150), (400, 150))]
    return d


def test_overall_width_with_extension_lines():
    # dimension line above the part, extension lines down to the vertical edges
    g = [Segment((100, 60), (400, 60)), Segment((100, 95), (100, 50)), Segment((400, 95), (400, 50))]
    # the vertical extension lines are collinear with the vertical edges (which start at y = 100)
    [r] = associate([text("300", 250, 45)], plate(), g)
    assert r.status == "ok" and r.target["type"] == "distance" and r.target["axis"] == "x"
    refs = {tuple(r.target["a"].items()), tuple(r.target["b"].items())}
    assert refs == {(("boundary_segment", 3),), (("boundary_segment", 1),)}
    assert r.usable and r.value == 300.0 and r.measured_px == 300.0


def test_edge_to_hole():
    g = [Segment((100, 235), (200, 235)), Segment((100, 305), (100, 230)), Segment((200, 222), (200, 240))]
    [r] = associate([text("40", 150, 248, 40)], plate(), g)
    assert r.status == "ok"
    kinds = {next(iter(r.target["a"])), next(iter(r.target["b"]))}
    assert kinds == {"boundary_segment", "hole"}


def test_unassigned_without_dimension_line():
    [r] = associate([text("120", 250, 45)], plate(), [])
    assert r.status == "unassigned" and r.target is None and r.value == 120.0 and not r.usable


def test_diameter_by_leader():
    g = [Segment((260, 140), (212, 190))]  # leader from the text to the hole rim (tip ~ on the rim)
    # tip at (212, 190): distance from centre = sqrt(144 + 100) = 15.6 ~ rim
    [r] = associate([text("\u00d830", 290, 130, 50)], plate(), g)
    assert r.status == "ok" and r.target == {"type": "hole", "index": 0}


def test_diameter_without_leader_is_not_guessed():
    [r] = associate([text("\u00d830", 290, 130, 50)], plate(), [])
    assert r.status == "unassigned" and r.target is None
    assert r.candidates and r.candidates[0]["target"] == {"type": "hole", "index": 0}


def test_radius_to_arc():
    d = plate()
    d.arcs = [ArcSegment((120, 120), 20, 180.0, 270.0)]
    tip = (120 + 20 * np.cos(np.radians(225)), 120 + 20 * np.sin(np.radians(225)))
    g = [Segment((60, 60), tip)]
    [r] = associate([text("R20", 40, 55, 40)], d, g)
    assert r.status == "ok" and r.target == {"type": "boundary_arc", "index": 0}


def test_bend_note_nearest_bend():
    [r] = associate([text("UP 90\u00b0", 250, 175, 90)], plate(), [])
    assert r.status == "ok" and r.target == {"type": "bend", "index": 0}
    assert r.extra["direction"] == "up"


def test_bend_note_ambiguous_between_two_bends():
    d = plate()
    d.bend_lines.append(Segment((100, 190), (400, 190)))
    [r] = associate([text("UP 90\u00b0", 250, 170, 90)], d, [])
    assert r.status == "ambiguous" and r.target is None and len(r.candidates) == 2


def test_thickness_is_the_part():
    [r] = associate([text("T=1.5", 50, 20, 60)], plate(), [])
    assert r.target == {"type": "part"} and r.value == 1.5


def test_ambiguous_reading_hides_value():
    from sketch2cad.annotate.parse import parse_probs
    from sketch2cad.annotate.recognise import CHARSET, N_CLASSES
    P = np.full((2, N_CLASSES), 1e-5)
    P[0, CHARSET.index("1")] = 1
    P[1, CHARSET.index("2")] = 0.5
    P[1, CHARSET.index("7")] = 0.49
    pt = parse_probs(P / P.sum(axis=1, keepdims=True))
    t = SimpleNamespace(parsed=pt, polygon=[[0, 0], [10, 0], [10, 10], [0, 10]], height=H, direction=(1.0, 0.0))
    [r] = associate([t], plate(), [])
    assert r.parse_status == "ambiguous" and r.value is None and not r.usable and r.alternatives


def test_conflict_flagged_against_other_dimensions():
    d = plate()
    g = [Segment((100, 60), (400, 60)), Segment((100, 95), (100, 50)), Segment((400, 95), (400, 50))]
    # five overall-width dimensions of the same 300 px span; four say 300, one says 100 (3x off)
    texts = [text("300", 250, 45)] * 4 + [text("100", 250, 45)]
    rs = associate(texts, d, g)
    assert [r.conflict is not None for r in rs] == [False, False, False, False, True]


def test_roundtrip():
    [r] = associate([text("T=1.5", 50, 20, 60)], plate(), [])
    q = ReadAnnotation.from_dict(r.to_dict())
    assert (q.text, q.value, q.kind, q.target, q.status) == (r.text, r.value, r.kind, r.target, r.status)
