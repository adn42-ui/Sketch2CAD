import cv2
import numpy as np
import pytest

from sketch2cad.augment import SampleLabels, build_dataset
from sketch2cad.camera import photograph, project
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import SketchStyle, sketchify
from sketch2cad.synthetic import generate_dataset, generate_pattern


def _ink_near(gray: np.ndarray, u: float, v: float, radius: int, paper: float) -> bool:
    h, w = gray.shape
    u0, u1 = max(0, int(u) - radius), min(w, int(u) + radius + 1)
    v0, v1 = max(0, int(v) - radius), min(h, int(v) + radius + 1)
    return gray[v0:v1, u0:u1].min() < paper - 40


@pytest.mark.parametrize("i", range(15))
def test_sketch_ink_follows_ground_truth(i):
    pattern = generate_pattern(np.random.default_rng([21, i]))
    rng = np.random.default_rng([22, i])
    info = make_render_info(pattern, 4.0, 20.0)
    sketch, style = sketchify(pattern, info, rng)
    gray = cv2.cvtColor(sketch, cv2.COLOR_BGR2GRAY).astype(float)
    paper = float(np.median(gray))
    # Midpoints of every boundary edge carry ink (within the wobble).
    for seg in pattern.boundary.segments:
        mid = ((seg.start.x + seg.end.x) / 2, (seg.start.y + seg.end.y) / 2)
        u, v = info.to_px(type(seg.start)(*mid))
        assert _ink_near(gray, u, v, 8, paper), f"no ink at edge midpoint, style={style.ink}"
    # Hole centres are blank paper; the rim has ink somewhere close by.
    for hole in pattern.holes:
        u, v = info.to_px(hole.center)
        if hole.radius * 4 > 10:
            assert gray[int(v), int(u)] > paper - 40
        ru, rv = info.to_px(type(hole.center)(hole.center.x, hole.center.y + hole.radius))
        assert _ink_near(gray, ru, rv, 10, paper)


def test_sketch_is_reproducible():
    pattern = generate_pattern(np.random.default_rng([1, 1]))
    info = make_render_info(pattern)
    a, _ = sketchify(pattern, info, np.random.default_rng(5))
    b, _ = sketchify(pattern, info, np.random.default_rng(5))
    assert np.array_equal(a, b)


def test_style_sampling_covers_all_inks():
    inks = {SketchStyle.sample(np.random.default_rng([3, i])).ink for i in range(100)}
    assert inks == {"pencil", "pen", "marker"}


@pytest.mark.parametrize("i", range(10))
def test_photo_homography_moves_points_correctly(i):
    """Draw dots at known sketch pixels; they must appear where H says."""
    h, w = 600, 800
    img = np.full((h, w, 3), 240, np.uint8)
    dots = np.array([[100, 100], [700, 120], [650, 500], [150, 480], [400, 300]], float)
    for u, v in dots:
        cv2.circle(img, (int(u), int(v)), 8, (0, 0, 0), -1)
    photo, H, _ = photograph(img, np.random.default_rng([31, i]))
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    for (pu, pv) in project(H, dots):
        r = 4
        window = gray[int(pv) - r:int(pv) + r + 1, int(pu) - r:int(pu) + r + 1]
        assert window.size and window.min() < 110, "dot not found where the homography put it"


def test_paper_always_inside_frame():
    img = np.full((300, 900, 3), 240, np.uint8)
    for i in range(30):
        photo, H, _ = photograph(img, np.random.default_rng([41, i]))
        corners = project(H, np.array([[0, 0], [900, 0], [900, 300], [0, 300]], float))
        assert (corners >= 0).all()
        assert (corners[:, 0] <= photo.shape[1]).all() and (corners[:, 1] <= photo.shape[0]).all()


def test_build_dataset_writes_consistent_files(tmp_path):
    clean, out = tmp_path / "clean", tmp_path / "sketch"
    generate_dataset(3, clean, seed=2)
    assert build_dataset(clean, out, variants=2, seed=0) == 6
    for labels_path in sorted(out.glob("*.labels.json")):
        labels = SampleLabels.load(labels_path)
        stem = labels_path.name.removesuffix(".labels.json")
        sketch = cv2.imread(str(out / f"{stem}.sketch.png"))
        photo = cv2.imread(str(out / f"{stem}.photo.jpg"))
        assert sketch.shape[:2] == (labels.sketch.height_px, labels.sketch.width_px)
        assert photo.shape[:2] == (labels.photo_height, labels.photo_width)
        assert (out / labels.pattern_file).exists()
        # Round trip of the label file.
        labels.save(tmp_path / "again.json")
        assert SampleLabels.load(tmp_path / "again.json") == labels
