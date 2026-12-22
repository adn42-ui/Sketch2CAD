"""WP11 integration: the opt-in hook in reconstruct(); solver-off behaviour is unchanged."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sketch2cad.bench_detect import config_for
from sketch2cad.bench_reconstruct import _extent, gt_detections
from sketch2cad.dimensions import from_ground_truth
from sketch2cad.reconstruct import ReconstructOptions, _reconstruct_core, reconstruct
from sketch2cad.solve import align_by_bbox
from sketch2cad.synthetic import generate_pattern


def sample(i):
    rng = np.random.default_rng([1000, i])
    gt = generate_pattern(rng, config_for("annotated"))
    det, shape = gt_detections(gt, rng)
    return gt, det, shape


def dump(rec):
    return json.dumps(rec.pattern.to_dict(), sort_keys=True) if rec.pattern else None


def test_solver_off_is_the_old_path_and_ignores_dimensions():
    for i in range(4):
        gt, det, shape = sample(i)
        w, _ = _extent(gt)
        base = reconstruct(det, shape, ReconstructOptions(width_mm=w, thickness=gt.thickness))
        core = _reconstruct_core(det, shape, ReconstructOptions(width_mm=w, thickness=gt.thickness))
        given = reconstruct(det, shape, ReconstructOptions(width_mm=w, thickness=gt.thickness, solve=False,
                                                           dimensions=from_ground_truth(gt)))
        assert dump(base) == dump(core) == dump(given)
        assert base.warnings == given.warnings and base.solve_report is None and given.solve_report is None


def test_solver_on_gives_a_valid_pattern_and_a_report():
    done = 0
    for i in range(6):
        gt, det, shape = sample(i)
        r0 = reconstruct(det, shape, ReconstructOptions(thickness=gt.thickness))
        if r0.pattern is None or r0.used_fallback:
            continue
        rec = reconstruct(det, shape, ReconstructOptions(solve=True, dimensions=from_ground_truth(gt),
                                                         alignment=align_by_bbox(gt, r0.pattern), thickness=gt.thickness))
        assert rec.pattern is not None and rec.pattern.validate() == []
        assert rec.solve_report is not None and rec.solve_report.solved
        assert rec.solve_report.scale["determined"]
        w, h = _extent(gt)
        gw, gh = _extent(rec.pattern)
        assert abs(gw - w) / w < 0.05 and abs(gh - h) / h < 0.05  # scale recovered from the dimensions
        done += 1
    assert done >= 3


def test_solver_on_without_dimensions_still_returns_a_valid_pattern():
    gt, det, shape = sample(0)
    rec = reconstruct(det, shape, ReconstructOptions(solve=True, width_mm=_extent(gt)[0], thickness=gt.thickness))
    assert rec.pattern is not None and rec.pattern.validate() == []
