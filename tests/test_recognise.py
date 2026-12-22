"""WP9: character recogniser (patch cropping, splits, shipped model, EMNIST hook)."""

from __future__ import annotations

import numpy as np
import pytest

from sketch2cad.annotate import recognise as R
from sketch2cad.annotate.dataset import SPLIT_END, SPLIT_START, glyph_page, split_indices, split_of
from sketch2cad.handwriting import GLYPHS, layout_text, sample_hand


def _page_with(text: str, seed: int = 0, height: float = 28.0):
    import cv2

    rng = np.random.default_rng(seed)
    hand = sample_hand(rng)
    lay = layout_text(text, (200.0, -60.0), height, 0.0, hand)
    img = np.full((120, 400), 230, np.uint8)
    for ch in lay.chars:
        for s in ch.strokes:
            cv2.polylines(img, [np.round(s * [1, -1] * 16).astype(np.int32)], False, 40, 2, cv2.LINE_AA, shift=4)
    return img, [c.polygon * [1, -1] for c in lay.chars]


def test_charset_matches_handwriting():
    assert set(R.CHARSET) == {c for c in GLYPHS if c != " "}
    assert len(set(R.CHARSET)) == len(R.CHARSET)
    assert R.N_CLASSES == len(R.CHARSET) + 1


def test_patch_shapes_and_orientation():
    img, polys = _page_with("37.5")
    patches, feats = R.group_crops(img, polys)
    assert patches.shape == (4, R.PATCH, R.PATCH) and patches.dtype == np.uint8
    assert feats.shape == (4, R.N_FEATS)
    assert patches.max() > 150  # ink is bright
    # the same text rotated by 90 degrees gives an (almost) identical upright crop
    rot = np.rot90(img, 1)
    h, w = img.shape
    rp = [np.column_stack([q[:, 1], w - q[:, 0]]) for q in polys]  # rot90 counter-clockwise, in image coords
    patches2, _ = R.group_crops(rot, [p[[0, 1, 2, 3]] for p in rp])
    assert np.abs(patches.astype(int) - patches2.astype(int)).mean() < 25
    assert R.group_crops(img, [])[0].shape == (0, R.PATCH, R.PATCH)


def test_jitter_stays_close():
    _, polys = _page_with("8")
    rng = np.random.default_rng(1)
    c0, _, _, w, h = R.box_frame(polys[0])
    for _ in range(20):
        c, _, _, w2, h2 = R.box_frame(R.jitter_polygon(polys[0], rng, 0.15))
        assert abs(w2 / w - 1) < 0.4 and abs(h2 / h - 1) < 0.4
        assert np.hypot(*(c - c0)) < 0.5 * max(w, h) + 1


def test_split_ranges_disjoint():
    names = list(SPLIT_START)
    for i, a in enumerate(names):
        assert SPLIT_START[a] < SPLIT_END[a]
        for b in names[i + 1:]:
            assert SPLIT_END[a] <= SPLIT_START[b] or SPLIT_END[b] <= SPLIT_START[a]
    seen = {s: set(split_indices(s, 50)) for s in names}
    assert not (seen["train"] & seen["val"] | seen["train"] & seen["test"] | seen["val"] & seen["test"])
    assert all(split_of(i) == s for s in names for i in seen[s])
    with pytest.raises(ValueError):
        split_of(10**7)


def test_glyph_page_samples():
    d = glyph_page(SPLIT_START["test"] + 1, copies=2)
    n = len(d["labels"])
    assert n > 0 and d["patches"].shape == (n, R.PATCH, R.PATCH)
    assert (d["labels"] == R.REJECT_INDEX).any() and (d["labels"] < R.REJECT_INDEX).any()
    assert set(d["drawing"]) == {SPLIT_START["test"] + 1}


def test_shipped_model_reads_rendered_glyphs():
    rec = R.CharRecogniser.load()
    assert rec.meta["parameters"] <= 1_000_000
    text, hits, total = "0123456789.,\u00b0x\u00d7=-\u00d8RUPDNOWTm", 0, 0
    for seed in range(4):
        img, polys = _page_with(text[:14] if seed % 2 == 0 else text[14:], seed)
        want = text[:14] if seed % 2 == 0 else text[14:]
        got = rec.predict_boxes(img, polys)
        hits += sum(g[0] == w for g, w in zip(got, want))
        total += len(want)
    assert hits / total >= 0.9, (hits, total)
    # junk: a long dash line far from text is rejected
    junk = np.full((100, 300), 230, np.uint8)
    import cv2
    cv2.line(junk, (20, 50), (280, 52), 40, 2, cv2.LINE_AA)
    box = R.make_polygon(np.array([150.0, 51.0]), np.array([1.0, 0]), np.array([0, -1.0]), 40, 30)
    assert rec.predict_boxes(junk, [box])[0][0] == R.REJECT


def test_emnist_hook_skips_without_data(tmp_path):
    from sketch2cad.annotate.bench_chars import eval_emnist, load_emnist_digits

    assert load_emnist_digits(tmp_path) is None
    assert load_emnist_digits(tmp_path / "nope") is None
    if not R.DEFAULT_MODEL.exists():
        pytest.skip("no model")
    assert eval_emnist(R.CharRecogniser.load(), tmp_path) is None


def test_emnist_crops_and_augment():
    import torch

    from sketch2cad.annotate.bench_chars import emnist_to_crops
    from sketch2cad.annotate.train import _augment

    x = np.zeros((3, 28, 28), np.uint8)
    x[:, 4:24, 10:18] = 255
    p, f = emnist_to_crops(x, np.random.default_rng(0), 0.15)
    assert p.shape == (3, R.PATCH, R.PATCH) and f.shape == (3, R.N_FEATS)
    p0, f0 = emnist_to_crops(x)
    assert np.allclose(f0[:, 1:3], [1.0, 0.0])  # a lone digit is a one-box group
    g = torch.Generator().manual_seed(0)
    xb = torch.from_numpy(p0).float().div(255).unsqueeze(1)
    y, ff = _augment(xb, torch.from_numpy(f0), torch.ones(3, dtype=torch.bool), g)
    assert y.shape == xb.shape and float(y.min()) >= 0 and float(y.max()) <= 1 and torch.isfinite(ff).all()
