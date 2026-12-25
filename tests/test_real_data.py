"""WP15: real-data index, labelling CLI and overlay. Synthetic photos stand in for real ones."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from sketch2cad import real_data as rd
from sketch2cad.camera import photograph
from sketch2cad.convert import convert, convert_detailed
from sketch2cad.dxf_import import load_dxf
from sketch2cad.reconstruct import ReconstructOptions
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import sketchify
from sketch2cad.synthetic import GeneratorConfig, generate_pattern


def make_photo(path: Path, seed: int = 3, shapes: str = "varied"):
    """Write one simulated phone photo of a generated sketch; returns the ground-truth pattern."""
    rng = np.random.default_rng([seed, 1])
    gt = generate_pattern(rng, GeneratorConfig.varied() if shapes == "varied" else None)
    info = make_render_info(gt, 4.0, margin_mm=25.0)
    sketch, _ = sketchify(gt, info, rng)
    photo, _, _ = photograph(sketch, rng)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), photo)
    return gt


@pytest.fixture()
def root(tmp_path):
    return tmp_path / "real"


@pytest.fixture()
def added(root, tmp_path):
    """A root with one added sketch 's001' (two photos, the second a different seed)."""
    gt = make_photo(tmp_path / "in" / "a.jpg", seed=3)
    make_photo(tmp_path / "in" / "b.jpg", seed=3)
    ext = rd.describe(gt)
    entry = rd.add_sketch(root, [tmp_path / "in" / "a.jpg", tmp_path / "in" / "b.jpg"], "s001",
                          width_mm=ext["width_mm"], height_mm=ext["height_mm"], thickness=1.5, pen="pencil",
                          paper="graph", notes="test", log=lambda m: None)
    return root, entry, gt


def test_add_makes_draft_and_index(added):
    root, entry, _ = added
    d = root / "s001"
    assert (d / "photo_1.jpg").is_file() and (d / "photo_2.jpg").is_file()
    assert (d / "draft.dxf").is_file() and (d / "draft_check.jpg").is_file()
    idx = json.loads((root / "index.json").read_text(encoding="utf-8"))
    assert len(idx) == 1 and idx[0]["status"] == "draft" and idx[0]["thickness"] == 1.5
    assert idx[0]["photos"] == ["s001/photo_1.jpg", "s001/photo_2.jpg"]
    loaded = rd.load_index(root, check_files=True)
    assert loaded[0].pen == "pencil" and loaded[0].paper == "graph" and loaded[0].has_dimensions


def test_add_duplicate_id_and_bad_args(added, tmp_path):
    root, _, _ = added
    with pytest.raises(rd.RealDataError, match="already in the index"):
        rd.add_sketch(root, [tmp_path / "in" / "a.jpg"], "s001", log=lambda m: None)
    with pytest.raises(rd.RealDataError, match="photo not found"):
        rd.add_sketch(root, [tmp_path / "nope.jpg"], "s002", log=lambda m: None)
    with pytest.raises(rd.RealDataError, match="id must be"):
        rd.add_sketch(root, [tmp_path / "in" / "a.jpg"], "bad id!", log=lambda m: None)
    assert not (root / "s002").exists() and len(rd.load_index(root)) == 1


def test_add_without_readable_page_keeps_photos(root, tmp_path):
    blank = tmp_path / "blank.jpg"
    cv2.imwrite(str(blank), np.full((400, 600, 3), 120, np.uint8))
    msgs = []
    rd.add_sketch(root, [blank], "s009", log=msgs.append)
    assert (root / "s009" / "photo_1.jpg").is_file() and not (root / "s009" / "draft.dxf").exists()
    assert any("No draft DXF" in m for m in msgs)
    assert rd.load_index(root)[0].status == "draft"


def test_validate_copied_draft_is_labelled_and_writes_overlay(added):
    root, _, gt = added
    shutil.copyfile(root / "s001" / "draft.dxf", root / "s001" / "truth.dxf")
    (reps,) = rd.validate_ids(root, ["s001"])
    assert reps.ok, reps.errors
    assert reps.info["bends"] >= 0 and reps.info["width_mm"] > 10
    assert rd.load_index(root)[0].status == "labelled"
    assert (root / "s001" / "truth_overlay.jpg").is_file()
    assert reps.alignment is not None and reps.alignment.inlier_frac > 0.6
    img = cv2.imdecode(np.fromfile(str(root / "s001" / "truth_overlay.jpg"), np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[0] > 100
    assert (root / "s001" / "draft_check.jpg").is_file()


def test_overlay_alignment_ignores_dxf_origin_and_units(added):
    """The fit is a similarity: moving the DXF away from the origin must not change how well it lines up."""
    import ezdxf
    from ezdxf.math import Matrix44

    root, _, _ = added
    doc = ezdxf.readfile(str(root / "s001" / "draft.dxf"))
    for e in doc.modelspace():
        if e.dxftype() != "TEXT":
            e.transform(Matrix44.translate(500.0, -300.0, 0))
        else:
            e.dxf.insert = (e.dxf.insert.x + 500.0, e.dxf.insert.y - 300.0, 0)
            if e.dxf.hasattr("align_point"):
                e.dxf.align_point = (e.dxf.align_point.x + 500.0, e.dxf.align_point.y - 300.0, 0)
    doc.saveas(str(root / "s001" / "truth.dxf"))
    (rep,) = rd.validate_ids(root, ["s001"])
    assert rep.ok, rep.errors
    assert rep.alignment.inlier_frac > 0.6 and rep.alignment.residual_mm < 3.0


def test_fit_on_unrelated_drawing_is_finite_and_overlay_still_written(added):
    """A very different truth still gets an overlay (for the eyes) and never crashes the fit."""
    from sketch2cad.dxf_export import save_dxf
    from sketch2cad.geometry import FlatPattern, rectangle

    root, _, _ = added
    save_dxf(FlatPattern(boundary=rectangle(40, 300), thickness=1.5), root / "s001" / "truth.dxf")
    (rep,) = rd.validate_ids(root, ["s001"])
    assert rep.ok and np.isfinite(rep.alignment.residual_px) and 0 <= rep.alignment.inlier_frac <= 1
    assert (root / "s001" / "truth_overlay.jpg").is_file()


def test_broken_truth_gives_clear_error(added):
    root, _, _ = added
    (root / "s001" / "truth.dxf").write_text("this is not a dxf file\n", encoding="utf-8")
    (rep,) = rd.validate_ids(root, ["s001"])
    assert not rep.ok and "truth.dxf" in rep.errors[0] and "cannot be read" in rep.errors[0]
    assert rd.load_index(root)[0].status == "draft"


def test_open_outline_truth_is_an_error(added):
    import ezdxf

    root, _, _ = added
    doc = ezdxf.new("R2010")
    doc.layers.add("CUT")
    msp = doc.modelspace()
    for a, b in [((0, 0), (50, 0)), ((50, 0), (50, 30)), ((50, 30), (0, 30))]:  # fourth side missing
        msp.add_line(a, b, dxfattribs={"layer": "CUT"})
    doc.saveas(str(root / "s001" / "truth.dxf"))
    (rep,) = rd.validate_ids(root, ["s001"])
    assert not rep.ok and rep.errors


def test_missing_truth_is_reported_not_crashed(added):
    root, entry, _ = added
    rep = rd.validate_entry(root, entry)
    assert not rep.ok and "does not exist yet" in rep.errors[0]
    assert rd.validate_ids(root) == []  # no id: entries without truth are skipped


def test_thickness_falls_back_to_index_when_dxf_lost_it(added):
    import ezdxf

    root, _, _ = added
    doc = ezdxf.readfile(str(root / "s001" / "draft.dxf"))
    doc.header.custom_vars.clear()  # what a CAD program re-save may do
    doc.saveas(str(root / "s001" / "truth.dxf"))
    (rep,) = rd.validate_ids(root, ["s001"])
    assert rep.ok, rep.errors
    assert any("no thickness stored" in w for w in rep.warnings) and rep.info["thickness"] == 1.5


def test_index_schema_validation(root):
    root.mkdir()
    good = {"id": "a1", "photos": ["a1/photo_1.jpg"], "truth": "a1/truth.dxf", "thickness": 1.0, "pen": "pen",
            "paper": "plain", "has_dimensions": True, "notes": "", "status": "draft"}
    assert rd.validate_entry_dict(good) == []
    for key in ("id", "photos", "truth", "thickness", "pen", "paper", "has_dimensions", "notes", "status"):
        bad = {k: v for k, v in good.items() if k != key}
        probs = rd.validate_entry_dict(bad)
        assert any(f"missing field '{key}'" in p for p in probs), (key, probs)
    assert any("pen must be" in p for p in rd.validate_entry_dict({**good, "pen": "crayon"}))
    assert any("status must be" in p for p in rd.validate_entry_dict({**good, "status": "done"}))
    assert any("thickness" in p for p in rd.validate_entry_dict({**good, "thickness": True}))
    assert any("thickness must be > 0" in p for p in rd.validate_entry_dict({**good, "thickness": 0}))
    assert any("unknown field" in p for p in rd.validate_entry_dict({**good, "color": "red"}))
    assert rd.validate_entry_dict({**good, "drawn_by": "Ann"}) == []

    (root / "index.json").write_text(json.dumps([good, {k: v for k, v in good.items() if k != "pen"}]),
                                     encoding="utf-8")
    with pytest.raises(rd.RealDataError, match="missing field 'pen'"):
        rd.load_index(root)
    (root / "index.json").write_text(json.dumps([good, good]), encoding="utf-8")
    with pytest.raises(rd.RealDataError, match="duplicate id"):
        rd.load_index(root)
    (root / "index.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(rd.RealDataError, match="not valid JSON"):
        rd.load_index(root)
    (root / "index.json").write_text(json.dumps([good]), encoding="utf-8")
    assert rd.load_index(root)[0].id == "a1"
    with pytest.raises(rd.RealDataError, match="missing"):
        rd.load_index(root, check_files=True)


def test_verified_is_not_downgraded_and_mark_verified(added):
    root, _, _ = added
    shutil.copyfile(root / "s001" / "draft.dxf", root / "s001" / "truth.dxf")
    rd.validate_ids(root, ["s001"], mark_verified=True)
    assert rd.load_index(root)[0].status == "verified"
    rd.validate_ids(root, ["s001"])
    assert rd.load_index(root)[0].status == "verified"


def test_cli_list_stats_validate(added, capsys):
    root, _, _ = added
    shutil.copyfile(root / "s001" / "draft.dxf", root / "s001" / "truth.dxf")
    assert rd.main(["--root", str(root), "list"]) == 0
    out = capsys.readouterr().out
    assert "s001" in out and "draft" in out and "pencil" in out
    assert rd.main(["--root", str(root), "validate", "s001"]) == 0
    assert "OK" in capsys.readouterr().out
    assert rd.main(["--root", str(root), "stats"]) == 0
    out = capsys.readouterr().out
    assert "labelled" in out and "pencil" in out and "graph" in out
    assert rd.main(["--root", str(root), "validate", "nope"]) == 1


def test_shape_family():
    from sketch2cad.geometry import FlatPattern, Loop, Line, Point, rectangle

    assert rd.shape_family(FlatPattern(rectangle(50, 30), 1.0)) == "rectangle"
    pts = [(0, 0), (60, 0), (60, 20), (20, 20), (20, 50), (0, 50)]
    segs = [Line(Point(*pts[i]), Point(*pts[(i + 1) % 6])) for i in range(6)]
    assert rd.shape_family(FlatPattern(Loop(segs), 1.0)) == "L-shape"


def test_convert_detailed_is_backward_compatible(tmp_path):
    make_photo(tmp_path / "p.jpg", seed=5)
    opts = ReconstructOptions(width_mm=200)
    out, warns = convert(tmp_path / "p.jpg", opts, tmp_path / "o1")
    r = convert_detailed(tmp_path / "p.jpg", opts, tmp_path / "o2")
    assert isinstance(warns, list) and (out / "part.dxf").exists()
    assert r.warnings == warns and r.pre.M.shape == (3, 3) and r.pre.page.ndim == 3
    assert r.rec.px_per_mm > 0
    a, b = load_dxf(r.out / "part.dxf").pattern, load_dxf(out / "part.dxf").pattern
    assert a.to_dict()["boundary"] == b.to_dict()["boundary"]


@pytest.mark.parametrize("seed", [10, 12, 13, 18, 21])
def test_fit_alignment_finds_the_true_pose(tmp_path, seed):
    """With the exact generated pattern as truth the overlay fit must land on the drawn lines."""
    from sketch2cad.convert import _read_image
    from sketch2cad.preprocess import preprocess

    gt = make_photo(tmp_path / "p.jpg", seed=seed)
    pre = preprocess(_read_image(tmp_path / "p.jpg"))
    a = rd.fit_alignment(gt, pre.mask)
    assert a.inlier_frac > 0.8 and a.residual_mm < 1.5
    # hints from a bad draft must not break it
    b = rd.fit_alignment(gt, pre.mask, px_per_mm=a.scale / 8, rotation_deg=37.0)
    assert b.inlier_frac > 0.8


# --------------------------------------------------------------------------- #
# Briefs (printable cards), `add --brief`, and the fixed dev/test split
# --------------------------------------------------------------------------- #


def _entry_dict(**kw):
    d = {"id": "s1", "photos": ["s1/photo_1.jpg"], "truth": "s1/truth.dxf", "thickness": 1.0, "pen": "pen",
         "paper": "plain", "has_dimensions": True, "notes": "", "status": "draft"}
    d.update(kw)
    return d


def test_entry_dict_new_fields_and_old_entries_still_load(root):
    assert rd.validate_entry_dict(_entry_dict()) == []  # an old entry: no split, no brief
    assert rd.validate_entry_dict(_entry_dict(split="dev", brief="b007", status="mismatch")) == []
    assert any("split" in p for p in rd.validate_entry_dict(_entry_dict(split="train")))
    assert any("brief" in p for p in rd.validate_entry_dict(_entry_dict(brief=7)))
    assert any("status" in p for p in rd.validate_entry_dict(_entry_dict(status="bogus")))
    assert any("unknown" in p for p in rd.validate_entry_dict(_entry_dict(zzz=1)))
    root.mkdir()
    (root / "index.json").write_text(json.dumps([_entry_dict()]), encoding="utf-8")
    (e,) = rd.load_index(root)
    assert e.brief is None and e.split == rd.assign_split("s1")
    rd.save_index([e], root)
    assert json.loads((root / "index.json").read_text(encoding="utf-8"))[0]["split"] == e.split  # now stored


def test_assign_split_is_deterministic_and_about_one_in_three():
    ids = [f"s{i:03d}" for i in range(300)]
    splits = [rd.assign_split(i) for i in ids]
    assert splits == [rd.assign_split(i) for i in ids]
    assert set(splits) == {"dev", "test"}
    assert 70 <= splits.count("test") <= 130


def test_load_index_split_and_final_test_guard(root):
    root.mkdir()
    ids = [f"s{i:03d}" for i in range(12)]
    (root / "index.json").write_text(json.dumps([_entry_dict(id=i, photos=[f"{i}/p.jpg"], truth=f"{i}/t.dxf") for i in ids]),
                                     encoding="utf-8")
    dev = rd.load_index(root, split="dev")
    assert dev and all(e.split == "dev" for e in dev)
    with pytest.raises(rd.RealDataError, match="final test"):
        rd.load_index(root, split="test")
    test = rd.load_index(root, split="test", final_test=True)
    assert test and {e.id for e in test} | {e.id for e in dev} == set(ids)
    with pytest.raises(rd.RealDataError):
        rd.load_index(root, split="train")
    with pytest.raises(rd.RealDataError):
        rd.load_index(root, split="dev", final_test=True)
    from sketch2cad import evalset

    with pytest.raises(SystemExit):
        evalset.check_real_split("test", final_test=False)
    evalset.check_real_split("dev", final_test=False)
    evalset.check_real_split("test", final_test=True)


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    out = tmp_path_factory.mktemp("briefs")
    ids = rd.make_briefs(out, 2, start=3, log=lambda m: None)  # b003 (shape only), b004 (with dimensions)
    return out, ids


def _card_photo(number: int, path: Path) -> None:
    """A simulated phone photo of a drawing of card ``number``."""
    pattern, _ = rd.brief_pattern(number)
    rng = np.random.default_rng([number, 5])
    info = make_render_info(pattern, 4.0, margin_mm=25.0)
    sketch, _ = sketchify(pattern, info, rng)
    photo, _, _ = photograph(sketch, rng)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), photo)


def test_make_briefs_files_seeds_and_roundtrip(cards):
    out, ids = cards
    assert ids == ["b003", "b004"]
    assert (out / "briefs_b003-b004.pdf").stat().st_size > 1000
    for bid in ids:
        d = out / bid
        assert (d / "card.png").is_file() and (d / "truth.dxf").is_file()
        b = json.loads((d / "brief.json").read_text(encoding="utf-8"))
        assert b["id"] == bid and 50000 <= b["seed"] <= 50999 and b["seed"] == 50000 + b["number"]
        assert b["thickness"] in (0.8, 1.0, 1.5, 2.0) and 40 <= b["width_mm"] <= 420
        res = load_dxf(d / "truth.dxf")
        assert res.pattern.validate() == []
        assert abs(res.pattern.thickness - b["thickness"]) < 1e-9
        img = cv2.imdecode(np.fromfile(str(d / "card.png"), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[0] > 1500  # A4 at 150 dpi
    b3 = json.loads((out / "b003" / "brief.json").read_text(encoding="utf-8"))
    b4 = json.loads((out / "b004" / "brief.json").read_text(encoding="utf-8"))
    assert not b3["has_dimensions"] and b3["dimensions"] == []  # card 3 of every 4 is shape only
    assert b4["has_dimensions"] and b4["dimensions"]


def test_make_briefs_never_overwrites_and_continues_numbering(cards):
    out, _ = cards
    before = (out / "b003" / "brief.json").read_text(encoding="utf-8")
    with pytest.raises(rd.RealDataError, match="never overwritten"):
        rd.make_briefs(out, 2, start=4, log=lambda m: None)
    assert (out / "b003" / "brief.json").read_text(encoding="utf-8") == before and not (out / "b005").exists()
    assert rd.brief_seed(0) == 50000 and rd.brief_seed(999) == 50999
    with pytest.raises(rd.RealDataError):
        rd.brief_seed(1000)


def test_brief_pattern_is_deterministic():
    a, ba = rd.brief_pattern(11)
    b, bb = rd.brief_pattern(11)
    assert a.to_dict() == b.to_dict() and ba == bb


def test_add_brief_labels_from_card(cards, root, tmp_path):
    out, _ = cards
    _card_photo(4, tmp_path / "in" / "p.jpg")
    msgs = []
    e = rd.add_sketch(root, [tmp_path / "in" / "p.jpg"], "s001", pen="pencil", brief="b004", briefs_dir=out,
                      log=msgs.append)
    b = json.loads((out / "b004" / "brief.json").read_text(encoding="utf-8"))
    assert e.brief == "b004" and e.thickness == b["thickness"] and e.has_dimensions
    assert e.split == rd.assign_split("s001") and e.status == "labelled", msgs
    assert (root / "s001" / "truth.dxf").read_bytes() == (out / "b004" / "truth.dxf").read_bytes()
    assert (root / "s001" / "truth_overlay.jpg").is_file() and (root / "s001" / "draft_check.jpg").is_file()
    stored = json.loads((root / "index.json").read_text(encoding="utf-8"))[0]
    assert stored["brief"] == "b004" and stored["split"] == e.split
    assert rd.load_index(root, check_files=True)[0].status == "labelled"


def test_add_brief_mismatch_when_drawn_differently(cards, root, tmp_path):
    out, _ = cards
    _card_photo(4, tmp_path / "in" / "q.jpg")  # a photo of card 4's part ...
    msgs = []
    e = rd.add_sketch(root, [tmp_path / "in" / "q.jpg"], "s002", brief="b003", briefs_dir=out, log=msgs.append)
    assert e.status == "mismatch", msgs  # ... registered against card 3: does not line up
    assert any("differs" in m or "does not line up" in m for m in msgs)
    (rep,) = rd.validate_ids(root, ["s002"])
    assert rd.load_index(root)[0].status == "mismatch"  # still mismatch until truth.dxf is corrected
    shutil.copyfile(out / "b004" / "truth.dxf", root / "s002" / "truth.dxf")  # the user fixes the truth
    (rep,) = rd.validate_ids(root, ["s002"])
    assert rd.load_index(root)[0].status == "labelled"


def test_add_brief_unknown_card(root, tmp_path):
    _card_photo(4, tmp_path / "in" / "p.jpg")
    with pytest.raises(rd.RealDataError, match="not found"):
        rd.add_sketch(root, [tmp_path / "in" / "p.jpg"], "s003", brief="b999", briefs_dir=tmp_path / "nowhere")
    assert not (root / "s003").exists()


def test_clean_ink_drops_border_components_and_solid_blobs():
    m = np.zeros((400, 500), np.uint8)
    m[:, 0:20] = 255  # spiral binding along the left border
    cv2.circle(m, (60, 200), 12, 255, -1)  # punched hole
    cv2.rectangle(m, (150, 100), (400, 300), 255, 2)  # the drawing
    out = rd.clean_ink(m)
    assert out[200, 5] == 0 and out[200, 60] == 0 and out[100, 200] == 255


def test_search_alignment_survives_wrong_draft_guess_and_binding(tmp_path):
    """With a card the fit must not rely on the draft: 90 degrees off and a scale 30 % off still aligns."""
    pattern, _ = rd.brief_pattern(4)
    rng = np.random.default_rng([4, 9])
    info = make_render_info(pattern, 4.0, margin_mm=25.0)
    sketch, _ = sketchify(pattern, info, rng)
    photo, _, _ = photograph(sketch, rng)
    cv2.imwrite(str(tmp_path / "p.jpg"), photo)
    from sketch2cad.preprocess import preprocess

    pre = preprocess(photo)
    mask = pre.mask.copy()
    mask[:, :25] = 255  # a spiral-binding strip on the left edge
    good = rd.fit_alignment(pattern, pre.mask, search=True)
    ppm = good.scale
    bad = rd.fit_alignment(pattern, mask, px_per_mm=ppm * 1.3, rotation_deg=90.0, search=True)
    for a in (good, bad):
        assert a.inlier_frac >= 0.8 and a.residual_mm < 2.0, (a.inlier_frac, a.residual_mm)
    assert abs(bad.scale / ppm - 1) < 0.08


def _card_mask(number: int):
    from sketch2cad.preprocess import preprocess

    pattern, _ = rd.brief_pattern(number)
    rng = np.random.default_rng([number, 9])
    sketch, _ = sketchify(pattern, make_render_info(pattern, 4.0, margin_mm=25.0), rng)
    photo, _, _ = photograph(sketch, rng)
    return pattern, preprocess(photo).mask


def _fits(pattern, mask) -> tuple[bool, rd.Alignment]:
    a = rd.fit_alignment(pattern, mask, search=True)
    rep = rd.ValidationReport("x", True, info=rd.describe(pattern), alignment=a)
    return rd._brief_fit_ok(rep), a


def test_card_fit_accepts_a_stretched_drawing_but_not_a_different_part():
    p4, m4 = _card_mask(4)
    ok, a = _fits(p4, m4)
    assert ok and abs(a.aspect - 1) < 0.08
    stretched = cv2.resize(m4, (m4.shape[1], int(m4.shape[0] * 1.12)), interpolation=cv2.INTER_NEAREST)
    ok, a = _fits(p4, stretched)  # same part, drawn 12 % too tall
    assert ok, (a.inlier_frac, a.residual_mm, a.aspect)
    assert rd.ASPECT_LIMITS[0] <= a.aspect <= rd.ASPECT_LIMITS[1] and abs(a.shear) <= rd.MAX_SHEAR
    p3, m3 = _card_mask(3)
    ok, a = _fits(p4, m3)  # a different part must still fail
    assert not ok, (a.inlier_frac, a.residual_mm, a.aspect)


def test_accept_card_requires_a_brief(root, tmp_path):
    _card_photo(4, tmp_path / "in" / "a.jpg")
    with pytest.raises(rd.RealDataError, match="--accept-card"):
        rd.add_sketch(root, [tmp_path / "in" / "a.jpg"], "s001", accept_card=True, log=lambda m: None)
    assert not (root / "s001").exists()
    root.mkdir(exist_ok=True)
    (root / "index.json").write_text(json.dumps([_entry_dict()]), encoding="utf-8")  # an entry without a brief
    with pytest.raises(rd.RealDataError, match="only applies to sketches drawn from a card"):
        rd.validate_ids(root, ["s1"], accept_card=True)
    with pytest.raises(rd.RealDataError, match="explicit sketch id"):
        rd.validate_ids(root, None, accept_card=True)


def test_accept_card_sets_labelled_records_fit_and_roundtrips(cards, root, tmp_path):
    out, _ = cards
    _card_photo(4, tmp_path / "in" / "q.jpg")
    e = rd.add_sketch(root, [tmp_path / "in" / "q.jpg"], "s002", brief="b003", briefs_dir=out, log=lambda m: None)
    assert e.status == "mismatch" and not e.accepted_by_user  # without the flag nothing changes
    (rep,) = rd.validate_ids(root, ["s002"], accept_card=True)
    e = rd.load_index(root, check_files=True)[0]
    assert e.status == "labelled" and e.accepted_by_user
    assert e.accept_reason.startswith("same part as card b003, drawn freely; automatic fit gap ")
    assert f"on-ink {rep.alignment.inlier_frac:.2f}" in e.accept_reason
    raw = json.loads((root / "index.json").read_text(encoding="utf-8"))[0]
    assert raw["accepted_by_user"] is True and raw["accept_reason"] == e.accept_reason and raw["brief"] == "b003"
    assert rd._table([e]).splitlines()[1].split()[1] == "labelled*"
    rd.validate_ids(root, ["s002"])  # a plain re-validate keeps the accepted status
    assert rd.load_index(root)[0].status == "labelled"
    assert rd.validate_entry_dict(raw) == []
    assert any("accepted_by_user" in p for p in rd.validate_entry_dict({**raw, "accepted_by_user": "yes"}))
