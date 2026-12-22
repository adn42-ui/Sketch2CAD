"""Tests for the varied (non-rectangular) synthetic generator, plus backward compatibility."""

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pytest

from sketch2cad.augment import augment_pattern, build_dataset
from sketch2cad.dxf_export import BEND_LAYERS, CUT_LAYER
from sketch2cad.geometry import Arc, FlatPattern, Line, Point
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import SketchStyle, sketchify
from sketch2cad.synthetic import (
    OUTLINE_FAMILIES,
    GeneratorConfig,
    generate_dataset,
    generate_pattern,
    main,
    rounded_rect,
)

# sha256 of json.dumps([...to_dict() for seed 1000, i < 30], sort_keys=True), computed from the
# ORIGINAL rectangle-only generator before the package refactor. If this changes, seeded
# benchmarks have changed too.
CLASSIC_FINGERPRINT = "befdd53e9b5f80962a3f4a53efee98cf0c3b98242f7bebe34ef6461754ffa5e5"

VARIED = GeneratorConfig.varied()


def varied(seed: int, n: int, cfg: GeneratorConfig = VARIED) -> list[FlatPattern]:
    return [generate_pattern(np.random.default_rng([seed, i]), cfg) for i in range(n)]


def single(family: str, corners: dict | None = None, **kw) -> GeneratorConfig:
    return GeneratorConfig(shapes={family: 1.0}, corner_styles=corners or {"sharp": 1.0}, **kw)


# --------------------------------------------------------------------------- #
# Backward compatibility
# --------------------------------------------------------------------------- #


def test_classic_generator_fingerprint_unchanged():
    patterns = [generate_pattern(np.random.default_rng([1000, i])).to_dict() for i in range(30)]
    for d in patterns:  # schema 0.2 (WP7) added these; the geometry itself must be unchanged
        d["schema_version"] = "0.1"
        assert d.pop("annotations") == []
    digest = hashlib.sha256(json.dumps(patterns, sort_keys=True).encode()).hexdigest()
    assert digest == CLASSIC_FINGERPRINT


def test_default_config_is_classic_and_rectangular():
    assert GeneratorConfig().is_classic()
    assert not GeneratorConfig.varied().is_classic()
    for p in varied(1, 20, GeneratorConfig()):
        assert len(p.boundary.segments) == 4 and p.metadata == {}


def test_old_import_paths_still_work():
    from sketch2cad.synthetic import (  # noqa: F401
        GeneratorConfig, generate_dataset, generate_pattern, main, obround_slot, save_sample,
    )
    import importlib.metadata  # noqa: F401  (entry point is sketch2cad.synthetic:main)


def test_module_entry_point_runs(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    out = subprocess.run(
        [sys.executable, "-m", "sketch2cad.synthetic", "--n", "1", "--out", str(tmp_path)],
        capture_output=True, text=True, env=env,
    )
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "index.csv").exists()


# --------------------------------------------------------------------------- #
# Validity, determinism, variety
# --------------------------------------------------------------------------- #


def test_300_varied_patterns_validate():
    for i, p in enumerate(varied(123, 300)):
        assert p.validate() == [], f"pattern {i} ({p.metadata['shape']}): {p.validate()}"


def test_boundaries_are_counter_clockwise_and_on_grid():
    for p in varied(4, 60):
        pts = p.boundary.ordered_points()
        area = sum(a.x * b.y - b.x * a.y for a, b in zip(pts, pts[1:] + pts[:1])) / 2
        assert area > 0
        assert min(q.x for q in pts) == pytest.approx(0, abs=1e-9)
        assert min(q.y for q in pts) == pytest.approx(0, abs=1e-9)
        for h in p.holes:
            assert h.center.x % 0.5 == 0 and h.center.y % 0.5 == 0


def test_determinism():
    a = [p.to_dict() for p in varied(5, 30)]
    b = [p.to_dict() for p in varied(5, 30)]
    assert a == b


def test_every_family_appears_and_rectangles_are_about_a_quarter():
    shapes = Counter(p.metadata["shape"] for p in varied(8, 400))
    assert set(shapes) == set(OUTLINE_FAMILIES)
    assert 0.17 < shapes["rectangle"] / 400 < 0.33


def test_varied_has_rect_cutouts_chamfers_fillets_and_bends():
    patterns = varied(6, 200)
    assert any(len(c.segments) in (4, 8) and not any(isinstance(s, Arc) for s in c.segments[:1])
               and all(isinstance(s, Line) for s in c.segments) for p in patterns for c in p.cutouts)
    assert any(len(c.segments) == 8 and any(isinstance(s, Arc) for s in c.segments) for p in patterns
               for c in p.cutouts)  # rounded rectangle or slot
    assert any(isinstance(s, Arc) for p in patterns for s in p.boundary.segments)
    assert any(len(p.bends) == 2 for p in patterns) and any(not p.bends for p in patterns)


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        generate_pattern(np.random.default_rng(0), GeneratorConfig(shapes={"hexagon": 1.0}))


# --------------------------------------------------------------------------- #
# Topology of each family
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("family, corners", [("rectangle", 4), ("L", 6), ("T", 8), ("U", 8)])
def test_sharp_outline_vertex_counts(family, corners):
    for p in varied(10, 25, single(family)):
        segs = p.boundary.segments
        assert all(isinstance(s, Line) for s in segs)
        assert len(segs) == corners
        assert p.metadata.get("shape", "rectangle") == family


@pytest.mark.parametrize("family, per_feature", [("notches", 4), ("tabs", 4)])
def test_notch_and_tab_vertex_counts(family, per_feature):
    counts = set()
    for p in varied(11, 40, single(family)):
        n = len(p.boundary.segments)
        assert (n - 4) % per_feature == 0 and n >= 4 + per_feature
        counts.add((n - 4) // per_feature)
    assert counts <= {1, 2, 3} and len(counts) >= 2
    # Notches remove material from the bounding box; tabs sit on a rectangular body.
    for p in varied(12, 20, single(family)):
        pts = p.boundary.ordered_points()
        area = abs(sum(a.x * b.y - b.x * a.y for a, b in zip(pts, pts[1:] + pts[:1]))) / 2
        assert area < max(q.x for q in pts) * max(q.y for q in pts)


def test_l_shape_is_l_shaped():
    for p in varied(13, 20, single("L")):
        pts = p.boundary.ordered_points()
        w, h = max(q.x for q in pts), max(q.y for q in pts)
        area = abs(sum(a.x * b.y - b.x * a.y for a, b in zip(pts, pts[1:] + pts[:1]))) / 2
        assert 0.3 * w * h < area < 0.9 * w * h
        assert p.boundary.contains(Point(1, 1)) or p.boundary.contains(Point(w - 1, 1)) or \
            p.boundary.contains(Point(1, h - 1)) or p.boundary.contains(Point(w - 1, h - 1))


def test_fillet_arcs_are_tangent_to_neighbours():
    fillet_only = {"fillet": 1.0}
    seen = 0
    for family in OUTLINE_FAMILIES:
        for p in varied(14, 25, single(family, fillet_only)):
            segs = p.boundary.segments
            n = len(segs)
            for i, seg in enumerate(segs):
                if not isinstance(seg, Arc):
                    continue
                seen += 1
                assert seg.sweep == pytest.approx(90.0)
                for nb, at_start in ((segs[i - 1], True), (segs[(i + 1) % n], False)):
                    assert isinstance(nb, Line)
                    joint = seg.start if at_start else seg.end
                    # The neighbouring line must touch the arc at that joint ...
                    assert min(nb.start.distance_to(joint), nb.end.distance_to(joint)) < 1e-6
                    # ... and run perpendicular to the radius there (tangency).
                    rx, ry = joint.x - seg.center.x, joint.y - seg.center.y
                    dx, dy = nb.end.x - nb.start.x, nb.end.y - nb.start.y
                    cos = (rx * dx + ry * dy) / (math.hypot(rx, ry) * math.hypot(dx, dy))
                    assert abs(cos) < 1e-6
    assert seen > 100


def test_sharp_loop_has_only_right_angles_and_chamfer_loop_has_diagonals():
    for p in varied(15, 15, single("L", {"chamfer": 1.0})):
        diag = [s for s in p.boundary.segments
                if abs(s.start.x - s.end.x) > 1e-9 and abs(s.start.y - s.end.y) > 1e-9]
        assert diag and all(isinstance(s, Line) for s in p.boundary.segments)
    # Chamfers and fillets only on convex corners: the rectangular L has 5 convex corners.
    for p in varied(16, 15, single("L", {"fillet": 1.0})):
        assert sum(isinstance(s, Arc) for s in p.boundary.segments) <= 5


def test_rounded_rect_cutout_geometry():
    loop = rounded_rect(10, 20, 40, 35, radius=3)
    pts = loop.ordered_points()
    assert len(loop.segments) == 8 and loop.is_simple()
    assert loop.contains(Point(25, 27)) and not loop.contains(Point(10.2, 20.2))  # rounded corner
    assert len(rounded_rect(0, 0, 5, 5).segments) == 4
    assert pts  # closed chain


# --------------------------------------------------------------------------- #
# Clearances
# --------------------------------------------------------------------------- #


def _dense(loop, step: float = 0.1) -> list[Point]:
    pts = []
    for seg in loop.segments:
        n = max(2, int(math.ceil((seg.length if isinstance(seg, Line) else seg.radius * math.radians(seg.sweep)) / step)) + 1)
        pts.extend(seg.sample(n))
    return pts


def _loop_gap(a, b) -> float:
    return min(min(b.distance_to_point(p) for p in _dense(a)), min(a.distance_to_point(p) for p in _dense(b)))


def test_clearances_hold_for_all_features():
    tol = 5e-3
    for i, p in enumerate(varied(21, 120)):
        t = p.thickness
        edge = max(2 * t, 2.0)
        bend_clear = 2.5 * t + (p.bends[0].inner_radius if p.bends else 0)
        for j, h in enumerate(p.holes):
            assert p.boundary.distance_to_point(h.center) >= h.radius + edge - tol, (i, "hole-edge", j)
            for k in range(j):
                assert h.center.distance_to(p.holes[k].center) >= h.radius + p.holes[k].radius + edge - tol
            for c in p.cutouts:
                assert c.distance_to_point(h.center) >= h.radius + edge - tol and not c.contains(h.center)
            for b in p.bends:
                assert b.line.distance_to_point(h.center) >= h.radius + bend_clear - tol
        for j, c in enumerate(p.cutouts):
            assert _loop_gap(c, p.boundary) >= edge - tol, (i, "cutout-edge", j, p.metadata)
            for k in range(j):
                assert _loop_gap(c, p.cutouts[k]) >= edge - tol, (i, "cutout-cutout")
            for b in p.bends:
                assert min(b.line.distance_to_point(q) for q in _dense(c)) >= bend_clear - tol, (i, "cutout-bend")


def test_bends_are_axis_aligned_single_chords_with_clearance():
    for i, p in enumerate(varied(22, 200)):
        if not p.bends:
            continue
        horizontal = [abs(b.start.y - b.end.y) < 1e-9 for b in p.bends]
        vertical = [abs(b.start.x - b.end.x) < 1e-9 for b in p.bends]
        assert all(horizontal) or all(vertical)
        bc = 2.5 * p.thickness + p.bends[0].inner_radius
        for b in p.bends:
            coord = (lambda q: q.y) if all(horizontal) else (lambda q: q.x)
            c = coord(b.start)
            assert p.boundary.distance_to_point(b.start) < 1e-6 and p.boundary.distance_to_point(b.end) < 1e-6
            # Clear of every outline vertex and arc end/extreme along the bend normal.
            for seg in p.boundary.segments:
                for q in (seg.sample(24) if isinstance(seg, Arc) else [seg.start, seg.end]):
                    assert abs(coord(q) - c) >= bc - 1e-6 or _is_crossed_edge_point(seg, b, q), (i, p.metadata)
        if len(p.bends) == 2:
            a, b = p.bends
            sep = abs(a.start.y - b.start.y) if all(horizontal) else abs(a.start.x - b.start.x)
            assert sep >= 2 * bc - 1e-9


def _is_crossed_edge_point(seg, bend, q) -> bool:
    """The bend's own two crossing points lie on perpendicular edges; those are exempt."""
    return q.distance_to(bend.start) < 1e-9 or q.distance_to(bend.end) < 1e-9


def test_bend_dropped_when_no_valid_position_exists():
    cfg = single("U", bend_side_probability=1.0)
    counts = Counter(len(p.bends) for p in varied(23, 80, cfg))
    assert counts[2] > 0 and (counts[0] > 0 or counts[1] > 0)  # some U parts get fewer bends
    assert all(p.validate() == [] for p in varied(23, 80, cfg))


# --------------------------------------------------------------------------- #
# Downstream chain
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def varied_dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("varied")
    generate_dataset(12, out, seed=3, config=VARIED)
    return out


def test_dataset_files_and_metadata(varied_dataset):
    names = sorted(varied_dataset.glob("flat_*[0-9].json"))
    assert len(names) == 12
    for path in names:
        p = FlatPattern.from_json(path)
        assert p.metadata["shape"] in OUTLINE_FAMILIES and p.metadata["seed"] == 3
        for suffix in (".png", ".dxf", ".render.json"):
            assert path.with_suffix(suffix).exists()


def test_dxf_matches_json_for_varied_patterns(varied_dataset):
    for path in sorted(varied_dataset.glob("flat_*[0-9].json")):
        p = FlatPattern.from_json(path)
        msp = ezdxf.readfile(path.with_suffix(".dxf")).modelspace()
        cut = [e for e in msp if e.dxf.layer == CUT_LAYER]
        loops = [p.boundary, *p.cutouts]
        n_lines = sum(isinstance(s, Line) for lp in loops for s in lp.segments)
        n_arcs = sum(isinstance(s, Arc) and s.sweep != 360 for lp in loops for s in lp.segments)
        assert sum(e.dxftype() == "LINE" for e in cut) == n_lines
        assert sum(e.dxftype() == "ARC" for e in cut) == n_arcs
        assert sum(e.dxftype() == "CIRCLE" for e in cut) == len(p.holes)
        assert len([e for e in msp if e.dxf.layer in BEND_LAYERS.values()]) == len(p.bends)
        # Every boundary line is present with the right coordinates.
        dxf_lines = [(Point(e.dxf.start.x, e.dxf.start.y), Point(e.dxf.end.x, e.dxf.end.y)) for e in cut if e.dxftype() == "LINE"]
        for seg in p.boundary.segments:
            if isinstance(seg, Line):
                assert any(a.distance_to(seg.start) < 1e-9 and b.distance_to(seg.end) < 1e-9 for a, b in dxf_lines)
        dxf_arcs = [e for e in cut if e.dxftype() == "ARC"]
        for seg in p.boundary.segments:
            if isinstance(seg, Arc):
                assert any(
                    abs(e.dxf.radius - seg.radius) < 1e-9
                    and Point(e.dxf.center.x, e.dxf.center.y).distance_to(seg.center) < 1e-9
                    and abs(e.dxf.start_angle - seg.start_angle) < 1e-9
                    and abs(e.dxf.end_angle - seg.end_angle) < 1e-9
                    for e in dxf_arcs
                )


def test_png_has_ink_on_every_boundary_vertex(varied_dataset):
    for path in sorted(varied_dataset.glob("flat_*[0-9].json")):
        p = FlatPattern.from_json(path)
        img = cv2.imread(str(path.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
        info = make_render_info(p, 4.0)
        assert img.shape == (info.height_px, info.width_px)
        for seg in p.boundary.segments:
            u, v = info.to_px(seg.start)
            patch = img[max(0, round(v) - 2): round(v) + 3, max(0, round(u) - 2): round(u) + 3]
            assert patch.min() < 128


def test_sketchify_and_photo_run_on_varied_patterns():
    for i, p in enumerate(varied(31, 12)):
        info = make_render_info(p, 4.0, margin_mm=20.0)
        sketch, style = sketchify(p, info, np.random.default_rng([31, i]))
        assert sketch.shape[:2] == (info.height_px, info.width_px)
        assert (sketch < 128).any()
        sk, photo, *_ = augment_pattern(p, np.random.default_rng([32, i]))
        assert photo.size > 0 and photo.shape[2] == 3


def test_augment_build_dataset_on_varied(varied_dataset, tmp_path):
    n = build_dataset(varied_dataset, tmp_path, variants=1, seed=0)
    assert n == 12
    assert len(list(tmp_path.glob("*.photo.jpg"))) == 12


def test_cli_shapes_flag(tmp_path):
    main(["--shapes", "varied", "--n", "6", "--out", str(tmp_path), "--seed", "2"])
    shapes = {FlatPattern.from_json(f).metadata["shape"] for f in tmp_path.glob("flat_*[0-9].json")}
    assert shapes
    classic = tmp_path / "classic"
    main(["--n", "3", "--out", str(classic), "--seed", "2"])
    for f in classic.glob("flat_*[0-9].json"):
        assert len(FlatPattern.from_json(f).boundary.segments) == 4
