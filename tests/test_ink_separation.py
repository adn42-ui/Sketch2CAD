"""Classical annotation / part separation (WP8)."""

import math

import cv2
import numpy as np

from sketch2cad.ink import BEND, CUT, DIMENSION, TEXT, InkClasses, TextBox
from sketch2cad.ink.classical import separate_annotations
from sketch2cad.primitives import estimate_stroke_width

W, H_IMG = 1100, 800
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _blank():
    return np.zeros((H_IMG, W), np.uint8)


def _stats(binary):
    w = estimate_stroke_width(binary)
    ys, xs = np.nonzero(binary)
    return w, float(math.hypot(np.ptp(xs), np.ptp(ys)))


def _run(binary):
    w, size = _stats(binary)
    return separate_annotations(binary, w, size)


def _frac(labels, region, cls):
    """Share of the ink of ``region`` (bool mask) that carries class ``cls``."""
    ink = region & (labels > 0)
    return float((labels[ink] == cls).sum()) / max(int(ink.sum()), 1)


def _text(img, s, org, scale=1.0, thick=2):
    m = np.zeros_like(img)
    cv2.putText(m, s, org, FONT, scale, 1, thick, cv2.LINE_8)
    img |= m
    return m > 0


def _rect_part(img):
    part = np.zeros_like(img)
    cv2.rectangle(part, (200, 150), (800, 550), 1, 5)
    img |= part
    return part > 0


def test_dimension_with_arrows_and_text():
    img = _blank()
    part = _rect_part(img)
    dim = np.zeros_like(img)
    y = 640
    cv2.arrowedLine(dim, (500, y), (200, y), 1, 3, tipLength=0.08)
    cv2.arrowedLine(dim, (500, y), (800, y), 1, 3, tipLength=0.08)
    cv2.line(dim, (200, 555), (200, y + 20), 1, 3)  # extension lines
    cv2.line(dim, (800, 555), (800, y + 20), 1, 3)
    img |= dim
    txt = _text(img, "120", (455, y - 14))
    cl = _run(img)
    assert isinstance(cl, InkClasses)
    assert _frac(cl.labels, part, CUT) > 0.95
    assert _frac(cl.labels, txt, TEXT) > 0.8
    assert _frac(cl.labels, (dim > 0) & ~txt, DIMENSION) > 0.7
    assert len(cl.text_boxes) >= 1
    tb = cl.text_boxes[0]
    assert abs(tb.angle_deg) < 15 and 3 <= tb.char_count_estimate <= 4
    centre = np.mean(tb.polygon, axis=0)
    assert abs(centre[0] - 500) < 40 and abs(centre[1] - (y - 14)) < 40


def test_hole_with_diameter_callout():
    img = _blank()
    part = _rect_part(img)
    hole = np.zeros_like(img)
    cv2.circle(hole, (400, 350), 30, 1, 4)
    img |= hole
    lead = np.zeros_like(img)
    cv2.line(lead, (425, 330), (500, 270), 1, 3)
    img |= lead
    txt = _text(img, "D8", (505, 285))
    cv2.circle(img, (650, 450), 22, 1, 4)  # a second hole with its own callout
    cv2.line(img, (668, 438), (730, 400), 1, 3)
    txt2 = _text(img, "2X D6", (735, 415))
    cl = _run(img)
    txt3 = _text(img, "T=2", (230, 520))
    dim = np.zeros_like(img)  # an overall dimension confirms that the drawing is annotated
    cv2.arrowedLine(dim, (500, 640), (200, 640), 1, 3, tipLength=0.08)
    cv2.arrowedLine(dim, (500, 640), (800, 640), 1, 3, tipLength=0.08)
    cv2.line(dim, (200, 555), (200, 660), 1, 3)
    cv2.line(dim, (800, 555), (800, 660), 1, 3)
    img |= dim
    _text(img, "120", (455, 626))
    cl = _run(img)
    assert _frac(cl.labels, txt2, TEXT) > 0.7
    assert _frac(cl.labels, hole > 0, CUT) > 0.95  # the hole stays part ink
    assert _frac(cl.labels, part, CUT) > 0.95
    assert _frac(cl.labels, txt, TEXT) > 0.7


def test_dashed_bend_with_note_stays_part():
    img = _blank()
    part = _rect_part(img)
    dash = np.zeros_like(img)
    for x in range(210, 790, 40):
        cv2.line(dash, (x, 350), (x + 26, 350), 1, 4)
    img |= dash
    _text(img, "UP 90", (440, 395))
    _text(img, "T=2", (230, 520))
    cl = _run(img)
    d = dash > 0
    assert _frac(cl.labels, d, TEXT) < 0.1 and _frac(cl.labels, d, DIMENSION) < 0.1  # not text, not dimension
    assert _frac(cl.labels, part, CUT) > 0.95


def test_clean_note_without_dimension_line_is_claimed():
    img = _blank()
    part = _rect_part(img)
    note = _text(img, "T=1.5", (230, 520), scale=1.2)
    cl = _run(img)
    assert _frac(cl.labels, note, TEXT) > 0.6
    assert _frac(cl.labels, part, CUT) > 0.95
    assert len(cl.text_boxes) == 1


def test_no_annotations_is_identity():
    img = _blank()
    _rect_part(img)
    cv2.circle(img, (400, 350), 30, 1, 4)
    cv2.circle(img, (600, 300), 20, 1, 4)
    for x in range(210, 790, 40):
        cv2.line(img, (x, 450), (x + 26, 450), 1, 4)
    cl = _run(img)
    assert np.array_equal(cl.labels, img * CUT)
    assert cl.text_boxes == []
    assert np.array_equal(cl.part_ink(), img)


def test_ink_classes_round_trip():
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 6, (37, 53)).astype(np.uint8)
    boxes = [TextBox([[1.0, 2.0], [30.0, 2.0], [30.0, 14.0], [1.0, 14.0]], 0.0, 3, 12.0),
             TextBox([[5.5, 5.5], [9.5, 25.5], [3.5, 26.5], [-0.5, 6.5]], 79.0, 2, 20.0)]
    a = InkClasses(lab, None, boxes)
    b = InkClasses.from_dict(a.to_dict())
    assert np.array_equal(a.labels, b.labels) and b.labels.dtype == np.uint8
    assert b.confidence is None and b.text_boxes == boxes
    conf = rng.random((37, 53)).astype(np.float32)
    c = InkClasses.from_dict(InkClasses(lab, conf).to_dict())
    assert np.allclose(c.confidence, conf)
    assert {BEND, CUT, DIMENSION, TEXT} == {2, 1, 3, 4}  # WP7 numbering


def test_annotated_synthetic_smoke():
    from sketch2cad.bench_ink import fill_halo, make_sample

    for i in range(3):
        s = make_sample(9100, i)
        if s is None:
            continue
        _, pre, gt, _, _ = s
        binary = (pre.mask > 0).astype(np.uint8)
        w, size = _stats(binary)
        cl = separate_annotations(binary, w, size)
        gtf = fill_halo(gt, binary, w)
        ink = binary > 0
        text_tp = ((cl.labels == TEXT) & (gtf == 4) & ink).sum()
        if cl.text_boxes and (gtf == 4)[ink].sum() > 200:  # separation accepted for this drawing
            assert text_tp / max(int((gtf == 4)[ink].sum()), 1) > 0.2  # finds part of the text (thin pens are hard)
            assert text_tp / max(int((cl.labels == TEXT).sum()), 1) > 0.5  # and little else
        # the part is left mostly alone
        part = (gtf == 1) & ink
        assert ((cl.labels == CUT) & part).sum() / max(int(part.sum()), 1) > 0.8


def _unannotated_masks(shapes: str, seed: int, n: int):
    """Ink masks of simulated photos of drawings WITHOUT annotations (tuning seeds)."""
    from sketch2cad import bench_detect as bd
    from sketch2cad.camera import photograph
    from sketch2cad.preprocess import PaperNotFound, preprocess
    from sketch2cad.render import make_render_info
    from sketch2cad.sketchify import sketchify
    from sketch2cad.synthetic import generate_pattern

    out = []
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        pattern = generate_pattern(rng, bd.config_for(shapes))
        info = make_render_info(pattern, 4.0, margin_mm=float(rng.uniform(15, 40)))
        sketch, _ = sketchify(pattern, info, rng)
        photo, _, _ = photograph(sketch, rng)
        try:
            out.append(preprocess(photo).mask)
        except PaperNotFound:
            continue
    return out


def test_no_annotations_changes_nothing_on_synthetic_drawings():
    """Without annotations the separator takes nothing out (checked on 12 classic + 12 varied tuning
    drawings) and detect() gives the same result with and without it (checked on a few)."""
    from sketch2cad.detect import detect

    masks = _unannotated_masks("classic", 1000, 12) + _unannotated_masks("varied", 1000, 12)
    for m in masks:
        b = (m > 0).astype(np.uint8)
        cl = _run(b)
        assert np.array_equal(cl.labels, b * CUT)
    for m in masks[:2] + masks[12:14]:
        a, b = detect(m, separate=True), detect(m, separate=False)
        for f in ("holes", "slots", "bend_lines", "cut_lines", "arcs"):
            assert getattr(a, f) == getattr(b, f), f


def test_extension_line_ends_at_a_corner_only_a_stroke_wide():
    """An extension line that goes on as a part edge is cut where the part's corner is, even when the edge that
    meets it is only a thin stroke (a few pixels), far less than 0.3 glyph heights."""
    from sketch2cad.ink import separate as sep

    side = np.zeros((600, 900), np.uint8)
    cv2.line(side, (200, 250), (700, 250), 1, 3)  # the part's top edge meets the line at y = 250
    t = sep.Seg(np.array([200.0, 100.0]), np.array([200.0, 500.0]), 3.0)
    d = sep.Seg(np.array([200.0, 110.0]), np.array([700.0, 110.0]), 3.0)
    ts = float(np.dot(np.array([200.0, 110.0]) - t.p0, t.d))
    rest = sep._split_ext(t, d, ts, [t, d], 37.0, 4.0, side)
    assert rest is not None and abs(rest.p0[1] - 250) < 6 and rest.length > 200  # the part edge below the corner
    assert abs(t.p1[1] - 250) < 6  # the extension line keeps only the part above it


def test_two_short_notes_without_a_dimension_line_are_claimed_when_enabled(monkeypatch):
    """Round 3 (opt-in, NOTE_MULTI_MIN off by default because it changed unannotated drawings): no single
    word is long enough to vouch for itself, but two agreeing two-glyph words are."""
    from sketch2cad.ink import separate as sep

    monkeypatch.setattr(sep, "NOTE_MULTI_MIN", 2)
    img = _blank()
    part = _rect_part(img)
    a = _text(img, "12", (230, 520), scale=1.2)
    b = _text(img, "45", (500, 520), scale=1.2)
    cl = _run(img)
    assert _frac(cl.labels, part, CUT) > 0.95
    assert _frac(cl.labels, a, TEXT) > 0.6 and _frac(cl.labels, b, TEXT) > 0.6
    assert len(cl.text_boxes) == 2


def test_a_lone_short_word_still_changes_nothing():
    img = _blank()
    part = _rect_part(img)
    _text(img, "12", (230, 520), scale=1.2)
    cl = _run(img)
    assert not (cl.labels > CUT).any()
