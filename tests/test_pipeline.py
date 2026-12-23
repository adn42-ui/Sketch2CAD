"""WP12: pipeline.run, convert/demo built on it, bench dispatcher. Synthetic photos from tuning seeds only."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from sketch2cad import bench, convert, demo
from sketch2cad.augment import augment_pattern  # noqa: F401  (keeps the synthetic tools import path honest)
from sketch2cad.bench_detect import config_for
from sketch2cad.pipeline import STAGES, PipelineOptions, run
from sketch2cad.reconstruct import ReconstructOptions
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import sketchify
from sketch2cad.camera import photograph
from sketch2cad.synthetic import generate_pattern

from _legacy_convert import convert_detailed as legacy_convert


def make_photo(seed: int, i: int, shapes: str = "classic") -> np.ndarray:
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, config_for(shapes))
    info = make_render_info(gt, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, _ = sketchify(gt, info, rng)
    photo, _, _ = photograph(sketch, rng)
    return photo


def write(tmp_path, name, photo) -> str:
    p = tmp_path / f"{name}.jpg"
    assert cv2.imwrite(str(p), photo)
    return str(p)


def entities(path):
    import ezdxf
    doc = ezdxf.readfile(str(path))
    return sorted((e.dxftype(), e.dxf.layer, repr(e.dxf.all_existing_dxf_attribs())) for e in doc.modelspace())


@pytest.mark.parametrize("i,shapes,kw", [(1000, "classic", {}), (1001, "classic", {"width_mm": 180.0}),
                                         (1002, "varied", {"width_mm": 150.0, "height_mm": 90.0}),
                                         (1003, "varied", {"thickness": 2.0, "grid": 1.0}),
                                         (1004, "annotated", {}), (1005, "classic", {"width_mm": 120.0})])
def test_convert_identical_to_legacy(tmp_path, i, shapes, kw):
    path = write(tmp_path, f"p{i}", make_photo(1000, i - 1000, shapes))
    opts = dict(kw)
    grid = opts.pop("grid", 0.5)
    ro = ReconstructOptions(grid_mm=grid, **opts)
    old = legacy_convert(path, ro, tmp_path / "old")
    new = convert.convert_detailed(path, ro, tmp_path / "new")
    assert new.warnings == old.warnings
    for name in ("part.dxf", "part.json", "part.png", "comparison.jpg"):
        a, b = old.out / name, new.out / name
        assert a.exists() == b.exists()
        if a.exists():
            if name == "part.dxf":
                assert entities(a) == entities(b)
            elif name.endswith(".json") or name.endswith(".png") or name.endswith(".jpg"):
                assert a.read_bytes() == b.read_bytes(), name


def test_timings_present_for_each_stage(tmp_path):
    photo = make_photo(1000, 7)
    res = run(photo, PipelineOptions(out_dir=tmp_path / "o"))
    assert set(res.timings_ms) == set(STAGES) - {"read", "annotate"}
    assert all(v >= 0 for v in res.timings_ms.values())
    assert res.dxf_path.exists() and res.dxf_bytes == res.dxf_path.read_bytes()
    res2 = run(write(tmp_path, "q", photo))
    assert "read" in res2.timings_ms and res2.dxf_path is None and res2.dxf_bytes
    assert res2.annotations is None and res2.solve_report is None


def test_defaults_are_experiment_free():
    o = PipelineOptions()
    assert not (o.separate_text or o.read_annotations or o.solve or o.detect_only)
    res = run(make_photo(1000, 3))
    assert res.detections.ink_classes is None and res.dimensions is None


def test_experimental_flags_run_on_annotated_drawing(tmp_path):
    photo = make_photo(1000, 4, "annotated")
    sep = run(photo, PipelineOptions(separate_text=True))
    assert sep.detections.ink_classes is not None and "annotate" not in sep.timings_ms
    ann = run(photo, PipelineOptions(read_annotations=True))
    assert ann.annotations is not None and ann.dimensions is not None and "annotate" in ann.timings_ms
    sol = run(photo, PipelineOptions(solve=True))
    assert sol.dimensions is not None and "annotate" in sol.timings_ms
    if sol.pattern is not None:
        assert sol.pattern.validate() == []


def test_demo_runs_on_pipeline(tmp_path):
    path = write(tmp_path, "d", make_photo(1000, 2))
    out = demo.run(path, tmp_path / "demo")
    assert (out / "overview.jpg").exists() and (out / "4_detections.png").exists()


def test_bench_dispatch_passes_args(monkeypatch):
    seen = {}
    import sketch2cad.bench_preprocess as bp
    monkeypatch.setattr(bp, "main", lambda argv=None: seen.setdefault("argv", argv))
    bench.main(["preprocess", "--n", "3", "--seed", "1000"])
    assert seen["argv"] == ["--n", "3", "--seed", "1000"]


def test_bench_refuses_final_test_seed(monkeypatch):
    import sketch2cad.bench_preprocess as bp
    monkeypatch.setattr(bp, "main", lambda argv=None: pytest.fail("benchmark must not run"))
    with pytest.raises(SystemExit):
        bench.main(["preprocess", "--seed", "900000"])
    with pytest.raises(SystemExit):
        bench.main(["detect", "--seed=900100", "--n", "1"])


def test_bench_unknown_and_list(capsys):
    bench.main([])
    assert "detect" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        bench.main(["nope"])
