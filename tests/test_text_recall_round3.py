"""WP8/WP9 round 3 (text recall, dropped digits and points). Synthetic renderings only."""

import cv2
import numpy as np

from sketch2cad.annotate.textread import segment_chars, stop_suspicion
from sketch2cad.ink.classes import TextBox
from tests.test_textread import ink_of, render


def test_digits_fused_to_a_line_are_still_cut():
    """Text sitting on a dimension line forms one component with it; its glyphs must not be dropped."""
    img, tb, _ = render("125")
    ink = ink_of(img)
    ys, xs = np.nonzero(ink)
    y = int(ys.max()) + 1  # a long line right under the baseline, touching the glyphs
    img2 = img.copy()
    cv2.line(img2, (5, y), (515, y), 0, 4)
    ink2 = ink_of(img2)
    chars, *_ = segment_chars(ink2, [tb], [0], img2)
    assert len(chars) == 3


def test_stop_suspicion_flags_a_wide_gap_without_a_dot():
    H = 40.0
    chars = [(0, 20, 0, 40), (22, 42, 0, 40), (80, 100, 0, 40)]  # "66 5": a gap where a point may be
    assert stop_suspicion(chars, H)
    even = [(0, 20, 0, 40), (24, 44, 0, 40), (48, 68, 0, 40)]
    assert not stop_suspicion(even, H)
