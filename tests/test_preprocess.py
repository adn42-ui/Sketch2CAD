import cv2
import numpy as np
import pytest

from sketch2cad.bench_preprocess import score_sample
from sketch2cad.camera import CameraParams, _paper_quad, photograph, project
from sketch2cad.preprocess import (
    PaperNotFound,
    estimate_aspect,
    find_paper,
    ink_mask,
    order_corners,
    preprocess,
    rectify,
)


def test_order_corners():
    pts = np.array([[100, 90], [10, 10], [12, 95], [98, 8]], float)
    tl, tr, br, bl = order_corners(pts)
    assert tl.tolist() == [10, 10] and tr.tolist() == [98, 8]
    assert br.tolist() == [100, 90] and bl.tolist() == [12, 95]


@pytest.mark.parametrize("i", range(20))
def test_estimate_aspect_exact_for_pinhole_views(i):
    """With perfect corners from a real pinhole projection, the true ratio comes back."""
    rng = np.random.default_rng([50, i])
    w, h = int(rng.integers(300, 1200)), int(rng.integers(300, 1200))
    p = CameraParams.sample(rng)
    out_w, out_h = (1600, 1200) if w >= h else (1200, 1600)
    quad = _paper_quad(rng, w, h, out_w, out_h, p)
    aspect, _ = estimate_aspect(quad, (out_w, out_h))
    assert aspect == pytest.approx(w / h, rel=1e-3)


def test_estimate_aspect_straight_on():
    quad = np.array([[100, 100], [700, 100], [700, 400], [100, 400]], float)
    aspect, focal = estimate_aspect(quad, (800, 600))
    assert aspect == pytest.approx(2.0, rel=1e-6)
    assert focal is None


@pytest.mark.parametrize("i", range(12))
def test_preprocess_on_synthetic_photos(i):
    row = score_sample(seed=777, i=i)
    assert row["ok"]
    assert row["corner_err_px"] < 3.0
    assert row["point_err_mm"] < 0.6
    # Thick marker in a small, blurry photo widens after upscaling; centre lines are still right.
    assert row["ink_precision"] > 0.7
    assert row["ink_recall"] > 0.9


def test_rectify_recovers_known_page():
    page = np.full((400, 600, 3), 235, np.uint8)
    cv2.rectangle(page, (100, 100), (500, 300), (20, 20, 20), 3)
    rng = np.random.default_rng(3)
    photo, H, _ = photograph(page, rng)
    true_corners = project(H, np.array([[0, 0], [600, 0], [600, 400], [0, 400]], float))
    flat, M = rectify(photo, true_corners.astype(np.float32), long_side_px=600)
    assert flat.shape[:2] == pytest.approx((400, 600), abs=2)
    # The drawn rectangle's corner comes back near (100, 100).
    back = project(M, project(H, np.array([[100, 100]], float)))[0]
    assert np.linalg.norm(back - [100, 100]) < 1.0


def test_ink_mask_ignores_lighting_and_grid():
    h, w = 600, 800
    yy, xx = np.mgrid[0:h, 0:w]
    paper = (200 + 50 * xx / w).astype(np.float32)  # strong lighting gradient
    img = np.dstack([paper, paper, paper])
    for x in range(0, w, 20):  # light-blue grid lines
        img[:, x] = img[:, x] * np.array([1.0, 0.85, 0.7])
    cv2.line(img, (100, 300), (700, 300), (30, 30, 30), 3)  # one ink stroke
    mask = ink_mask(np.clip(img, 0, 255).astype(np.uint8))
    assert mask[300, 400] == 255
    assert mask[100, 400] == 0  # paper
    assert mask[150, 200] == 0  # grid line, not ink
    assert (mask > 0).sum() < 6 * 600  # only the stroke


def test_no_paper_raises():
    noise = np.random.default_rng(0).integers(0, 60, (480, 640, 3), dtype=np.uint8)
    with pytest.raises(PaperNotFound):
        find_paper(noise)


def test_preprocess_result_shapes():
    page = np.full((500, 700, 3), 240, np.uint8)
    cv2.circle(page, (350, 250), 60, (0, 0, 0), 3)
    photo, _, _ = photograph(page, np.random.default_rng(9))
    r = preprocess(photo, long_side_px=1000)
    assert max(r.page.shape[:2]) == 1000
    assert r.mask.shape == r.page.shape[:2]
    assert r.M.shape == (3, 3)
