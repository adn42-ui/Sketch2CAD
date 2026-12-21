import csv
import json

import cv2
import ezdxf
import numpy as np
import pytest

from sketch2cad.dxf_export import BEND_LAYERS, CUT_LAYER
from sketch2cad.geometry import Arc, FlatPattern, Line, Point
from sketch2cad.render import RenderInfo, render
from sketch2cad.synthetic import generate_dataset, generate_pattern, obround_slot


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    generate_dataset(25, out, seed=7)
    return out


def test_many_random_patterns_are_valid():
    for i in range(300):
        p = generate_pattern(np.random.default_rng([123, i]))
        assert p.validate() == [], f"pattern {i}: {p.validate()}"


def test_generator_produces_variety():
    patterns = [generate_pattern(np.random.default_rng([5, i])) for i in range(200)]
    assert any(p.holes for p in patterns)
    assert any(p.cutouts for p in patterns)
    assert any(len(p.bends) == 2 for p in patterns)
    assert any(not p.bends for p in patterns)


def test_same_seed_same_pattern():
    a = generate_pattern(np.random.default_rng([1, 2]))
    b = generate_pattern(np.random.default_rng([1, 2]))
    assert a.to_dict() == b.to_dict()


def test_features_respect_bend_clearance():
    for i in range(200):
        p = generate_pattern(np.random.default_rng([9, i]))
        clear = 2.5 * p.thickness + (p.bends[0].inner_radius if p.bends else 0)
        for hole in p.holes:
            for bend in p.bends:
                assert bend.line.distance_to_point(hole.center) >= hole.radius + clear - 1e-9


@pytest.mark.parametrize("vertical", [False, True])
def test_obround_slot_is_closed_and_contains_center(vertical):
    slot = obround_slot(Point(50, 50), length=30, width=8, vertical=vertical)
    slot.ordered_points()  # raises if not closed
    assert slot.contains(Point(50, 50))
    far = Point(50, 64) if not vertical else Point(64, 50)
    assert not slot.contains(far)


def test_dataset_files_exist_and_match(dataset):
    rows = list(csv.DictReader((dataset / "index.csv").open(encoding="utf-8")))
    assert len(rows) == 25
    for row in rows:
        name = row["name"]
        for suffix in (".png", ".dxf", ".json", ".render.json"):
            assert (dataset / f"{name}{suffix}").exists()
        p = FlatPattern.from_json(dataset / f"{name}.json")
        assert len(p.holes) == int(row["holes"])
        assert p.metadata["seed"] == 7


def test_dxf_matches_ground_truth(dataset):
    for json_path in sorted(dataset.glob("flat_*[0-9].json"))[:10]:
        p = FlatPattern.from_json(json_path)
        msp = ezdxf.readfile(json_path.with_suffix(".dxf")).modelspace()
        cut = [e for e in msp if e.dxf.layer == CUT_LAYER]
        assert sum(e.dxftype() == "CIRCLE" for e in cut) == len(p.holes)
        assert sum(e.dxftype() == "ARC" for e in cut) == 2 * len(p.cutouts)
        assert sum(e.dxftype() == "LINE" for e in cut) == 4 + 2 * len(p.cutouts)
        bends = [e for e in msp if e.dxf.layer in BEND_LAYERS.values()]
        assert len(bends) == len(p.bends)
        for hole in p.holes:
            assert any(
                e.dxftype() == "CIRCLE"
                and abs(e.dxf.radius - hole.radius) < 1e-9
                and Point(e.dxf.center.x, e.dxf.center.y).distance_to(hole.center) < 1e-9
                for e in cut
            )


def test_png_size_matches_render_info(dataset):
    for png in sorted(dataset.glob("*.png"))[:5]:
        img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
        info = RenderInfo.load(png.with_suffix(".render.json"))
        assert img.shape == (info.height_px, info.width_px)


def test_render_puts_ink_where_geometry_is():
    p = generate_pattern(np.random.default_rng([3, 3]))
    img, info = render(p, px_per_mm=4)
    # Every boundary corner is drawn in ink.
    for seg in p.boundary.segments:
        u, v = info.to_px(seg.start)
        assert img[round(v), round(u)] < 128
    # Every hole has ink on its rim and paper at its centre.
    for hole in p.holes:
        u, v = info.to_px(hole.center)
        assert img[round(v), round(u)] > 200
        ru, rv = info.to_px(Point(hole.center.x + hole.radius, hole.center.y))
        assert img[round(rv), round(ru)] < 128


def test_px_mm_round_trip():
    info = RenderInfo(px_per_mm=4, margin_mm=10, pattern_min_x=0, pattern_max_y=80, width_px=560, height_px=400)
    p = Point(12.5, 33.0)
    q = info.to_mm(*info.to_px(p))
    assert p.distance_to(q) < 1e-9
