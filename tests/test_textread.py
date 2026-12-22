"""Word boxes -> characters (no model needed) and the whole text path with the shipped recogniser."""

import cv2
import numpy as np
import pytest

from sketch2cad.annotate.recognise import DEFAULT_MODEL
from sketch2cad.annotate.textread import group_lines, read_text, segment_chars
from sketch2cad.handwriting import layout_text, sample_hand
from sketch2cad.ink.classes import TextBox

PPM = 12.0


def render(text: str, rotation: float = 0.0, seed: int = 1):
    """Gray page with one handwritten text, and its TextBox (what the separator would give)."""
    hand = sample_hand(np.random.default_rng(seed))
    lay = layout_text(text, (0.0, 0.0), 4.0, rotation, hand)
    img = np.full((260, 520), 255, np.uint8)
    off = np.array([260.0, 130.0])

    def px(p):
        return (np.asarray(p) * [1, -1] * PPM + off)

    for ch in lay.chars:
        for s in ch.strokes:
            cv2.polylines(img, [np.round(px(s)).astype(np.int32)], False, 0, 3, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    r = px(lay.rect)  # BL, BR, TR, TL (text frame), y down on the page
    poly = [r[3], r[2], r[1], r[0]] if rotation == 0.0 else list(r)
    ang = 0.0 if rotation == 0.0 else 90.0
    return img, TextBox([p.tolist() for p in poly], ang, len(text), 4.0 * PPM), lay


def ink_of(img):
    return (img < 140).astype(np.uint8)


def test_group_lines_merges_a_word_space_but_not_distant_boxes():
    a = TextBox([[0, 0], [40, 0], [40, 20], [0, 20]], 0.0, 2, 20.0)
    b = TextBox([[50, 0], [90, 0], [90, 20], [50, 20]], 0.0, 2, 20.0)
    c = TextBox([[0, 100], [40, 100], [40, 120], [0, 120]], 0.0, 2, 20.0)
    d = TextBox([[300, 0], [340, 0], [340, 20], [300, 20]], 0.0, 2, 20.0)
    groups = sorted(sorted(g) for g in group_lines([a, b, c, d]))
    assert groups == [[0, 1], [2], [3]]


@pytest.mark.parametrize("text,n", [("120", 3), ("81.5", 4), ("T=1.5", 5), ("R12", 3)])
def test_segmentation_finds_every_character(text, n):
    img, tb, _ = render(text)
    chars, d, nrm, H, unclaimed = segment_chars(ink_of(img), [tb], [0], img)
    assert len(chars) == n and unclaimed == 0


@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="character model not available")
@pytest.mark.parametrize("text", ["120", "81.5", "R12", "T=1.5"])
def test_read_text_end_to_end(text):
    from sketch2cad.annotate.recognise import CharRecogniser

    img, tb, _ = render(text)
    [r] = read_text(CharRecogniser.load(), img, ink_of(img), [tb])
    assert r.parsed.status in ("ok", "ambiguous")
    assert r.parsed.text == text or any(a.text == text for a in r.parsed.alternatives)
