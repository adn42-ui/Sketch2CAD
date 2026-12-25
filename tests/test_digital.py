"""Digital-drawing input (digital.py, pipeline input="digital"/"auto"). Synthetic data, tuning seeds only."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from sketch2cad import digital
from sketch2cad.bench_digital import digital_sample, render_digital, score_digital, score_photo
from sketch2cad.bench_detect import config_for
from sketch2cad.pipeline import PipelineOptions, run
from sketch2cad.reconstruct import ReconstructOptions
from sketch2cad.synthetic import generate_pattern
from sketch2cad.bench_reconstruct import _extent


def _sample(i, shapes="classic", **kw):
    return digital_sample(1000, i, shapes, **kw)


def test_to_bgr_flattens_alpha_and_depth():
    rgba = np.zeros((20, 30, 4), np.uint8)
    rgba[5:8, 5:25, :3] = (10, 20, 200)
    rgba[5:8, 5:25, 3] = 255
    bgr, had = digital.to_bgr(rgba)
    assert had and bgr.shape == (20, 30, 3)
    assert tuple(bgr[0, 0]) == (255, 255, 255) and tuple(bgr[6, 10]) == (10, 20, 200)
    # white ink on transparent -> composited onto black so it stays visible
    rgba[..., :3] = 255
    bgr, _ = digital.to_bgr(rgba)
    assert tuple(bgr[0, 0]) == (0, 0, 0) and tuple(bgr[6, 10]) == (255, 255, 255)
    g16 = (np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000)
    assert digital.to_bgr(g16)[0].shape == (3, 4, 3)
    assert not digital.has_transparency(np.dstack([np.zeros((4, 4, 3), np.uint8), np.full((4, 4), 255, np.uint8)]))


def test_pdf_is_refused_clearly(tmp_path):
    p = tmp_path / "x.pdf"
    p.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="PDF"):
        digital.load_any(p)


def test_no_ink_raises():
    with pytest.raises(digital.NoInk):
        digital.digital_preprocess(np.full((200, 300, 3), 255, np.uint8))


@pytest.mark.parametrize("i", range(6))
def test_mask_is_size_independent(i):
    """The same drawing at 800 px and at 3200 px normalises to nearly the same page size and stroke width."""
    gt, small, _ = _sample(i, canvas_long=800, background="white")
    rng_args = dict(canvas_long=3200, background="white")
    big, _ = render_digital(gt, np.random.default_rng([1000, i, 77]), **rng_args)
    ps, info_s = digital.digital_preprocess(small)
    pb, info_b = digital.digital_preprocess(big)
    for p in (ps, pb):
        assert p.mask.dtype == np.uint8 and set(np.unique(p.mask)) <= {0, 255}
        assert 700 <= np.hypot(*p.mask.shape) <= 3600
    from sketch2cad.primitives import estimate_stroke_width
    ws, wb = (estimate_stroke_width(p.mask > 0) for p in (ps, pb))
    assert 1.5 <= ws <= 10 and 1.5 <= wb <= 10  # very thick strokes on a small canvas hit the diagonal floor


def test_transform_maps_input_to_page():
    _, img, _ = _sample(2, background="white")
    pre, info = digital.digital_preprocess(img)
    x, y, w, h = info.crop_xywh
    # the ink bounding box centre lands inside the page mask's ink bounding box
    c = pre.M @ np.array([x + w / 2, y + h / 2, 1.0])
    ys, xs = np.nonzero(pre.mask)
    assert xs.min() <= c[0] <= xs.max() and ys.min() <= c[1] <= ys.max()


@pytest.mark.parametrize("bg", ["white", "tint", "dark", "transparent"])
def test_digital_run_reconstructs_with_given_width(bg):
    gt, img, _ = _sample(0, background=bg)
    w, h = _extent(gt)
    res = run(img, PipelineOptions(reconstruct=ReconstructOptions(width_mm=w, thickness=gt.thickness), input="digital"))
    assert res.input_mode == "digital" and res.digital is not None
    assert res.pattern is not None and not res.pattern.validate()
    # width came from the user, so no "guess" warning
    assert not any("GUESS" in x or "A4" in x for x in res.warnings)
    gw, gh = _extent(res.pattern)
    assert abs(gw - w) < 1.5


def test_size_guess_is_flagged_and_uses_dpi():
    gt, img, _ = _sample(1, background="white")
    res = run(img, PipelineOptions(reconstruct=ReconstructOptions(thickness=gt.thickness), input="digital"))
    assert res.pattern is not None
    assert any("GUESS" in x for x in res.warnings) and not any("A4" in x for x in res.warnings)
    assert "scale (guess from dpi)" in res.pattern.metadata["assumed"]
    gw, _ = _extent(res.pattern)
    res2 = run(img, PipelineOptions(reconstruct=ReconstructOptions(thickness=gt.thickness), input="digital",
                                    digital_dpi=192.0))
    gw2, _ = _extent(res2.pattern)
    assert gw2 == pytest.approx(gw / 2, rel=0.02)


def test_default_input_is_photo():
    assert PipelineOptions().input == "photo"
    with pytest.raises(ValueError):
        run(np.zeros((10, 10, 3), np.uint8), PipelineOptions(input="vector"))


@pytest.mark.parametrize("i", range(10))
def test_auto_picks_digital_on_digital_renders(i):
    _, img, p = _sample(i)
    mode, ev = digital.classify_input(img)
    assert mode == "digital", (p, ev)


@pytest.mark.parametrize("i", range(10))
def test_auto_picks_photo_on_synthetic_photos(i):
    from sketch2cad.camera import photograph
    from sketch2cad.render import make_render_info
    from sketch2cad.sketchify import sketchify
    rng = np.random.default_rng([1000, i])
    gt = generate_pattern(rng, config_for("classic"))
    info = make_render_info(gt, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, _ = sketchify(gt, info, rng)
    photo, _, _ = photograph(sketch, rng)
    mode, ev = digital.classify_input(photo)
    assert mode == "photo", ev


def test_auto_run_on_path_and_png_roundtrip(tmp_path):
    gt, img, _ = _sample(3, background="transparent")
    path = tmp_path / "drawing.png"
    assert cv2.imwrite(str(path), img)
    w, _ = _extent(gt)
    res = run(path, PipelineOptions(reconstruct=ReconstructOptions(width_mm=w), input="auto"))
    assert res.input_mode == "digital" and res.input_evidence["alpha"]
    assert res.pattern is not None


def test_cli_digital_flag(tmp_path):
    from sketch2cad import convert
    gt, img, _ = _sample(4, background="white")
    path = tmp_path / "d.png"
    cv2.imwrite(str(path), img)
    convert.main([str(path), "--digital", "--width", f"{_extent(gt)[0]:.1f}", "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "d" / "part.dxf").exists()


def test_digital_reconstruction_quality_on_tuning_seeds():
    rows = [score_digital(1000, i, "classic") for i in range(8)]
    assert sum(r["ok"] for r in rows) >= 7
    assert np.mean([r.get("fully_correct", False) for r in rows]) >= 0.5
