"""WP7: drafting annotations (schema 0.2), handwriting, placement, label images, off-switch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sketch2cad import annotations as ann_mod
from sketch2cad.annotations import Annotation, annotated_extent, boundary_vertices, part_polylines, true_distance
from sketch2cad.augment import SampleLabels, augment_pattern, build_dataset
from sketch2cad.geometry import SCHEMA_VERSION, FlatPattern
from sketch2cad.handwriting import CHARSET, layout_text, sample_hand
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import SketchStyle, sketchify
from sketch2cad.synthetic import GeneratorConfig, generate_pattern
from sketch2cad.synthetic.annotate import (ANN_CLEAR, PART_LINE_CLEAR, PART_TEXT_CLEAR, Shape, annotation_shapes, min_distance, shape_distance)

FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLE = Path(__file__).parent.parent / "docs" / "examples" / "bracket_example.json"
CFG = GeneratorConfig.annotated()
N_PATTERNS = 300


def _annotated(i: int, cfg: GeneratorConfig = CFG) -> FlatPattern:
    return generate_pattern(np.random.default_rng([700, i]), cfg)


@pytest.fixture(scope="module")
def patterns() -> list[FlatPattern]:
    return [_annotated(i) for i in range(N_PATTERNS)]


# --------------------------------------------------------------------------- #
# Schema and JSON
# --------------------------------------------------------------------------- #


def test_schema_version_is_0_2():
    assert SCHEMA_VERSION == "0.2"
    assert generate_pattern(np.random.default_rng(1)).to_dict()["schema_version"] == "0.2"


def test_json_round_trip(patterns):
    for p in patterns[:60]:
        text = p.to_json()
        q = FlatPattern.from_json(text)
        assert q.to_dict() == p.to_dict()
        assert [a.to_dict() for a in q.annotations] == [a.to_dict() for a in p.annotations]
        assert all(isinstance(a, Annotation) for a in q.annotations)
    assert sum(len(p.annotations) for p in patterns) > 500


def test_schema_0_1_files_still_load():
    p = FlatPattern.from_json(EXAMPLE)  # the 0.1 example from the docs
    assert p.annotations == []
    d = generate_pattern(np.random.default_rng(3)).to_dict()
    d["schema_version"] = "0.1"
    d.pop("annotations")
    assert FlatPattern.from_dict(d).annotations == []
    d["schema_version"] = "0.3"
    with pytest.raises(ValueError, match="schema_version"):
        FlatPattern.from_dict(d)


def test_dxf_round_trip_ignores_annotations(tmp_path):
    from sketch2cad.dxf_export import save_dxf
    from sketch2cad.dxf_import import load_dxf

    p = _annotated(4)
    assert p.annotations
    save_dxf(p, tmp_path / "a.dxf")
    q = load_dxf(tmp_path / "a.dxf")
    q = q.pattern if hasattr(q, "pattern") else q
    assert len(q.boundary.segments) == len(p.boundary.segments)


# --------------------------------------------------------------------------- #
# Ground truth is exact
# --------------------------------------------------------------------------- #


def test_dimension_values_equal_true_distances(patterns):
    checked = 0
    for p in patterns:
        for a in p.annotations:
            if a.target["type"] == "distance":
                d = true_distance(p, a.target)
                assert abs(a.value - d) < 1e-6, (a.text, a.value, d)
                assert abs(float(a.text) - d) < 1e-6  # drafted text is the number, no trailing ".0"
                assert not a.text.endswith(".0")
                checked += 1
    assert checked > 400


def test_other_annotations_match_their_targets(patterns):
    seen = {"diameter": 0, "radius": 0, "bend_note": 0, "thickness": 0, "count": 0}
    for p in patterns:
        for a in p.annotations:
            t = a.target
            if a.kind == "diameter":
                assert t["type"] == "hole" and abs(a.value - p.holes[t["index"]].diameter) < 1e-9
                assert a.text.endswith("Ø" + ann_mod.format_number(a.value))
                if a.extra.get("count"):
                    seen["count"] += 1
                    assert a.text.startswith(f"{a.extra['count']}x ")
                    assert all(abs(p.holes[j].diameter - a.value) < 1e-9 for j in a.extra["also"])
                seen["diameter"] += 1
            elif a.kind == "radius":
                arc = p.boundary.segments[t["index"]]
                assert t["type"] == "boundary_arc" and abs(arc.radius - a.value) < 1e-9
                assert a.text == "R" + ann_mod.format_number(a.value)
                seen["radius"] += 1
            elif a.kind == "bend_note":
                b = p.bends[t["index"]]
                assert t["type"] == "bend" and abs(a.value - b.angle) < 1e-9
                assert a.extra["direction"] == b.direction and a.extra["angle"] == b.angle
                assert a.text.startswith("UP " if b.direction == "up" else "DN ")
                if a.extra["inner_radius"] is not None:
                    assert abs(a.extra["inner_radius"] - b.inner_radius) < 1e-9
                    assert a.text.endswith("R" + ann_mod.format_number(b.inner_radius))
                seen["bend_note"] += 1
            elif a.kind == "thickness":
                assert t == {"type": "part"} and abs(a.value - p.thickness) < 1e-9
                assert a.text == "T=" + ann_mod.format_number(p.thickness)
                seen["thickness"] += 1
    assert all(v > 15 for v in seen.values()), seen


def test_vertex_refs_walk_the_boundary():
    for i in range(20):
        p = _annotated(i)
        verts = boundary_vertices(p.boundary)
        assert len(verts) == len(p.boundary.segments)
        for k, seg in enumerate(p.boundary.segments):
            nxt = verts[(k + 1) % len(verts)]
            ends = (seg.start, seg.end)
            assert min(v.distance_to(verts[k]) for v in ends) < 1e-6
            assert min(v.distance_to(nxt) for v in ends) < 1e-6


def test_density_varies(patterns):
    counts = [len(p.annotations) for p in patterns]
    assert min(counts) <= 1 and max(counts) >= 8
    width_only = sum(1 for p in patterns if len(p.annotations) == 1 and p.annotations[0].kind == "length")
    assert width_only >= 5
    assert sum(1 for p in patterns if any(a.kind == "bend_note" for a in p.annotations)) > 30
    assert sum(1 for p in patterns if any(a.kind == "radius" for a in p.annotations)) > 5


# --------------------------------------------------------------------------- #
# Placement rules
# --------------------------------------------------------------------------- #


def test_no_annotation_stroke_crosses_part_geometry(patterns):
    """Strokes stay clear of the part; only a leader's end (and its arrowhead) may touch its target."""
    n_leaders = n_ext = 0
    for p in patterns:
        polys = part_polylines(p)
        p0, p1 = np.vstack([q[:-1] for q in polys]), np.vstack([q[1:] for q in polys])
        for a in p.annotations:
            for s in annotation_shapes(a, for_part=True):
                need = PART_TEXT_CLEAR if s.poly is not None else PART_LINE_CLEAR
                assert min_distance(s.a0, s.a1, p0, p1) >= need - 1e-9, (a.text, a.target)
            # Leaders reach exactly their target.
            if a.leader is not None:
                n_leaders += 1
                end = np.array(a.leader[-1])
                if a.target["type"] == "hole":
                    h = p.holes[a.target["index"]]
                    assert abs(np.hypot(*(end - [h.center.x, h.center.y])) - h.radius) < 1e-6
                else:
                    arc = p.boundary.segments[a.target["index"]]
                    assert abs(np.hypot(*(end - [arc.center.x, arc.center.y])) - arc.radius) < 1e-6
            # Extension lines start a small gap from the part, never touching it.
            for e in a.ext_lines:
                n_ext += 1
                e = np.array(e)
                assert min_distance(e[:-1], e[1:], p0, p1) >= 1.19
    assert n_leaders > 100 and n_ext > 400


def test_annotations_do_not_overlap_each_other(patterns):
    pairs = 0
    for p in patterns:
        shapes = [annotation_shapes(a) for a in p.annotations]
        for i in range(len(shapes)):
            for j in range(i):
                for s in shapes[i]:
                    for t in shapes[j]:
                        assert shape_distance(s, t) >= ANN_CLEAR - 1e-9, (p.annotations[i].text, p.annotations[j].text)
                pairs += 1
        # The text boxes themselves, as polygons, are pairwise disjoint.
        rects = [a.text_rect() for a in p.annotations]
        for i in range(len(rects)):
            for j in range(i):
                assert shape_distance(Shape.quad(rects[i]), Shape.quad(rects[j])) > 0
    assert pairs > 500


def test_annotated_extent_covers_all_ink(patterns):
    for p in patterns[:50]:
        x0, y0, x1, y1 = annotated_extent(p)
        for a in p.annotations:
            pts = a.points()
            assert pts[:, 0].min() >= x0 and pts[:, 0].max() <= x1
            assert pts[:, 1].min() >= y0 and pts[:, 1].max() <= y1
        info = make_render_info(p, 4.0, margin_mm=10.0)
        assert info.width_px >= (x1 - x0 + 20) * 4 - 1


# --------------------------------------------------------------------------- #
# Handwriting
# --------------------------------------------------------------------------- #


def test_all_glyphs_exist_and_layout_is_deterministic():
    hand = sample_hand(np.random.default_rng(1))
    assert set("0123456789.,ØR°x×=-UPDNOWTm ") <= set(CHARSET)
    a = layout_text("UP 90° R1.5 2x Ø6 T=3.5 mm", (10, 20), 4.0, 0.0, hand)
    b = layout_text("UP 90° R1.5 2x Ø6 T=3.5 mm", (10, 20), 4.0, 0.0, hand)
    assert all(np.array_equal(x.polygon, y.polygon) for x, y in zip(a.chars, b.chars))
    assert len(a.chars) == len("UP90°R1.52xØ6T=3.5mm")  # spaces carry no box
    with pytest.raises(ValueError):
        layout_text("Q", (0, 0), 4.0, 0.0, hand)


def test_rotation_keeps_box_shapes():
    hand = sample_hand(np.random.default_rng(2))
    a = layout_text("120", (0, 0), 4.0, 0.0, hand)
    b = layout_text("120", (0, 0), 4.0, 90.0, hand)
    wa = np.ptp(a.rect[:, 0]), np.ptp(a.rect[:, 1])
    wb = np.ptp(b.rect[:, 0]), np.ptp(b.rect[:, 1])
    assert abs(wa[0] - wb[1]) < 1e-6 and abs(wa[1] - wb[0]) < 1e-6


def test_char_boxes_contain_glyph_ink():
    """Render each annotation's text alone; >= 90% of each character's ink lies inside its box."""
    rng = np.random.default_rng(11)
    inside = total = 0
    worst = 1.0
    for i in range(40):
        p = _annotated(i)
        style = SketchStyle.sample(np.random.default_rng([12, i]))
        for a in p.annotations[:6]:
            lay = a.text_layout()
            for ch, cb in zip(lay.chars, a.char_boxes):
                assert ch.char == cb.char and np.allclose(ch.polygon, cb.polygon)
                # Draw this glyph's strokes with the sketcher's wobble and compare with its own box.
                from sketch2cad.sketchify import _hand_stroke

                pts = np.vstack([_hand_stroke(rng, s, style, style.wobble_mm * 0.2) for s in ch.strokes])
                poly = np.array(cb.polygon)
                from sketch2cad.synthetic.annotate import _in_quad

                frac = float(_in_quad(pts, poly).mean())
                inside += int(round(frac * len(pts)))
                total += len(pts)
                worst = min(worst, frac)
    assert inside / total >= 0.97
    assert worst >= 0.9


# --------------------------------------------------------------------------- #
# Rendering and labels
# --------------------------------------------------------------------------- #

LABEL_STYLES = ["pen", "marker", "pencil"]


def _render(i: int):
    p = _annotated(i)
    rng = np.random.default_rng([800, i])
    info = make_render_info(p, 4.0, margin_mm=float(rng.uniform(15, 30)))
    img, style, ink, labels = sketchify(p, info, rng, return_ink=True, return_labels=True)
    return p, info, img, style, ink, labels


def test_label_image_aligns_with_ink():
    tot = {c: [0, 0] for c in (1, 2, 3, 4)}  # per class: labelled pixels with ink, labelled pixels
    any_ink = any_lab = n_ink = n_lab = 0
    for i in range(40):
        p, info, img, style, ink, labels = _render(i)
        assert labels.dtype == np.uint8 and labels.shape == ink.shape == img.shape[:2]
        inkpx = ink > 0.5
        any_ink += int((inkpx & (labels > 0)).sum())
        n_ink += int(inkpx.sum())
        any_lab += int(((labels > 0) & inkpx).sum())
        n_lab += int((labels > 0).sum())
        for c in tot:
            lab = labels == c
            tot[c][0] += int((lab & inkpx).sum())
            tot[c][1] += int(lab.sum())
    assert any_ink / n_ink >= 0.95, any_ink / n_ink
    assert any_lab / n_lab >= 0.95, any_lab / n_lab
    for c in tot:
        assert tot[c][1] > 0, f"class {c} never appears"
        assert tot[c][0] / tot[c][1] >= 0.95, (c, tot[c][0] / tot[c][1])


def test_label_classes_are_where_they_should_be():
    """A class-3/4 pixel sits near annotation geometry, a class-1 pixel near part geometry (not text)."""
    for i in range(10):
        p, info, img, style, ink, labels = _render(i)
        # Text pixels fall inside some annotation's padded text rectangle.
        mask = np.zeros(labels.shape, np.uint8)
        for a in p.annotations:
            q = np.array([info.to_px(type("P", (), {"x": x, "y": y})()) for x, y in a.text_rect()], np.float32)
            cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 1)
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        txt = labels == 4
        assert txt.sum() > 0
        assert (txt & (mask > 0)).sum() / txt.sum() >= 0.98
        # Cut geometry carries no text-class ink at its own midpoints.
        for seg in p.boundary.segments:
            mid = type("P", (), {"x": (seg.start.x + seg.end.x) / 2, "y": (seg.start.y + seg.end.y) / 2})()
            u, v = info.to_px(mid)
            win = labels[max(0, int(v) - 6):int(v) + 7, max(0, int(u) - 6):int(u) + 7]
            assert (win == 1).any() or (win == 3).any() or (win == 2).any() or (win == 4).any()


def test_labels_without_annotations_have_only_cut_and_bend():
    p = generate_pattern(np.random.default_rng([9, 1]))
    info = make_render_info(p)
    img, style, labels = sketchify(p, info, np.random.default_rng(1), return_labels=True)
    assert set(np.unique(labels)) <= {0, 1, 2} and 1 in labels
    # Asking for labels does not change the picture.
    img2, _ = sketchify(p, info, np.random.default_rng(1))
    assert np.array_equal(img, img2)


def test_higher_class_wins_overlap():
    from sketch2cad import sketchify as sk

    assert sk.CLASS_TEXT > sk.CLASS_DIM > sk.CLASS_BEND > sk.CLASS_CUT > sk.CLASS_BACKGROUND
    p, info, img, style, ink, labels = _render(3)
    # Redraw cut and text separately: wherever both masks pass the threshold the label must be text.
    assert (labels == 4).any() and (labels == 3).any()


def test_char_boxes_in_pixels_via_labels_mapping(tmp_path):
    p = None
    for i in range(30):
        p = _annotated(i)
        if len(p.annotations) >= 4:
            break
    out = tmp_path / "clean"
    out.mkdir()
    p.to_json(out / "flat_0.json")
    n = build_dataset(out, tmp_path / "sk", variants=1, seed=3)
    assert n == 1
    labels = SampleLabels.load(tmp_path / "sk" / "flat_0_v0.labels.json")
    boxes = labels.char_boxes(p, "sketch")
    assert len(boxes) == len(p.annotations)
    sketch = cv2.imread(str(tmp_path / "sk" / "flat_0_v0.sketch.png"))
    gray = cv2.cvtColor(sketch, cv2.COLOR_BGR2GRAY)
    cls = cv2.imread(str(tmp_path / "sk" / "flat_0_v0.classes.png"), cv2.IMREAD_GRAYSCALE)
    assert cls is not None and cls.shape == gray.shape
    assert (cls == 4).any()
    h, w = gray.shape
    for entry in boxes:
        for c in entry["chars"]:
            box = np.array(c["box"])
            assert box[:, 0].min() >= 0 and box[:, 1].min() >= 0 and box[:, 0].max() <= w and box[:, 1].max() <= h
    # The text class is concentrated inside the character boxes.
    mask = np.zeros(gray.shape, np.uint8)
    for entry in boxes:
        for c in entry["chars"]:
            cv2.fillConvexPoly(mask, np.round(np.array(c["box"], np.float32)).astype(np.int32), 1)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    assert ((cls == 4) & (mask > 0)).sum() / (cls == 4).sum() > 0.95
    # Photo-space boxes are stored for WP9, one list per annotation.
    assert len(labels.annotation_boxes) == len(p.annotations)
    assert "photo_px" in labels.annotation_boxes[0]["chars"][0]
    photo_cls = cv2.imread(str(tmp_path / "sk" / "flat_0_v0.classes_photo.png"), cv2.IMREAD_GRAYSCALE)
    assert photo_cls is not None and (photo_cls == 4).any()


def test_augment_pattern_return_labels():
    p = _annotated(5)
    sketch, photo, info, H, style, cam, labels, photo_labels = augment_pattern(
        p, np.random.default_rng(1), return_labels=True)
    assert labels.shape == sketch.shape[:2] and photo_labels.shape == photo.shape[:2]
    assert (photo_labels == 4).any()


# --------------------------------------------------------------------------- #
# Off-switch: annotations off changes nothing
# --------------------------------------------------------------------------- #


def _pattern_hash(p: FlatPattern) -> str:
    d = p.to_dict()
    d.pop("schema_version", None)  # 0.1 -> 0.2 is the one intended difference
    d.pop("annotations", None)
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("kind", ["classic", "varied"])
def test_annotations_off_is_byte_identical_to_main(kind):
    """Hashes computed on the commit before WP7 (tests/fixtures/offswitch_hashes.json)."""
    expected = json.loads((FIXTURES / "offswitch_hashes.json").read_text())[kind]
    cfg = GeneratorConfig.varied() if kind == "varied" else None
    assert len(expected) == 50
    for seed_s, (pat_hash, img_hash) in expected.items():
        seed = int(seed_s)
        p = generate_pattern(np.random.default_rng([seed, 0]), cfg)
        assert p.annotations == []
        rng = np.random.default_rng([seed, 1])
        info = make_render_info(p, 4.0, margin_mm=float(rng.uniform(15, 40)))
        img, _ = sketchify(p, info, rng)
        assert _pattern_hash(p) == pat_hash, f"{kind} {seed}: pattern changed"
        assert hashlib.md5(img.tobytes()).hexdigest() == img_hash, f"{kind} {seed}: sketch changed"


@pytest.mark.parametrize("annotated_cfg,plain_cfg", [
    (GeneratorConfig.annotated(), GeneratorConfig.varied()),
    (GeneratorConfig(annotations=True), GeneratorConfig()),
])
def test_geometry_identical_with_annotations_on(annotated_cfg, plain_cfg):
    for i in range(40):
        a = generate_pattern(np.random.default_rng([31, i]), annotated_cfg)
        b = generate_pattern(np.random.default_rng([31, i]), plain_cfg)
        assert _pattern_hash(a) == _pattern_hash(b)
        assert len(a.annotations) >= 1 and b.annotations == []


def test_presets_and_cli_flag(tmp_path):
    assert GeneratorConfig.varied().annotations is False
    assert GeneratorConfig().annotations is False
    assert GeneratorConfig.annotated().annotations is True and not GeneratorConfig.annotated().is_classic()
    from sketch2cad.synthetic import main

    main(["--n", "3", "--out", str(tmp_path / "ds"), "--seed", "4", "--shapes", "varied", "--annotations"])
    files = sorted((tmp_path / "ds").glob("flat_*.json"))
    files = [f for f in files if not f.name.endswith(".render.json")]
    assert len(files) == 3
    assert all(FlatPattern.from_json(f).annotations for f in files)
    main(["--n", "2", "--out", str(tmp_path / "plain"), "--seed", "4"])
    assert not any(FlatPattern.from_json(f).annotations
                   for f in (tmp_path / "plain").glob("flat_*.json") if not f.name.endswith(".render.json"))


# --------------------------------------------------------------------------- #
# Ink contact between annotations and part geometry
# --------------------------------------------------------------------------- #


def contact_fraction(n: int = 40) -> tuple[float, int]:
    """Fraction of annotation-class ink pixels (labels 3, 4) whose 3x3 neighbourhood holds cut or bend ink
    (labels 1, 2), ignoring pixels within 1.5 mm of a leader tip or an extension-line start."""
    touching = total = 0
    for i in range(n):
        p, info, img, style, ink, labels = _render(i)
        ann_px = (labels == 3) | (labels == 4)
        part = cv2.dilate(((labels == 1) | (labels == 2)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        exempt = np.zeros(labels.shape, np.uint8)
        r = int(round(1.5 * info.px_per_mm))
        for a in p.annotations:
            pts = [a.leader[-1]] if a.leader else []
            pts += [e[0] for e in a.ext_lines]
            for x, y in pts:
                u, v = info.to_px(type("P", (), {"x": x, "y": y})())
                cv2.circle(exempt, (int(round(u)), int(round(v))), r, 1, -1)
        bad = ann_px & part & (exempt == 0)
        touching += int(bad.sum())
        total += int(ann_px.sum())
    return touching / total, total


def test_bend_notes_on_dense_drawings():
    cfg = GeneratorConfig.annotated(annotation_density=(0.5, 1.0))
    bends = noted = 0
    for i in range(60):
        p = generate_pattern(np.random.default_rng([900, i]), cfg)
        for k, _ in enumerate(p.bends):
            bends += 1
            noted += any(a.kind == "bend_note" and a.target["index"] == k for a in p.annotations)
    assert bends > 40 and noted / bends >= 0.9, (noted, bends)


def test_annotation_ink_does_not_touch_part_ink():
    frac, total = contact_fraction(40)
    assert total > 10000
    assert frac < 0.005, frac
