"""Combined check: WP10 end-to-end readings -> DimensionInput -> WP11 solver. SYNTHETIC only, dev seeds."""
import sys
from collections import Counter

import numpy as np

from sketch2cad.annotate import bench_annotate as BA
from sketch2cad.annotate.associate import associate
from sketch2cad.annotate.recognise import CharRecogniser
from sketch2cad.annotate.textread import read_text
from sketch2cad.bench_solve import _extent, _score
from sketch2cad.detect import detect
from sketch2cad.dimensions import from_read_annotations
from sketch2cad.evalset import check_seed
from sketch2cad.reconstruct import ReconstructOptions, reconstruct

seed, n = int(sys.argv[1]), int(sys.argv[2])
check_seed(seed, False)
rec = CharRecogniser.load()
fc = Counter()
tot = Counter()
statuses = Counter()
regress = improve = 0
inputs_hard = inputs_cand = rejected_n = 0
for i in range(n):
    s = BA.make_sample(seed, i)
    if s is None:
        continue
    det = detect(s.mask, separate=True)
    reads = read_text(rec, s.gray, (s.mask > 0).astype(np.uint8), det.text_boxes, BA.DEFAULT) if det.text_boxes else []
    Hm = float(np.median([r.height for r in reads])) if reads else 0.016 * det.drawing_size
    gr = BA.build_graphics(s, det, reads, BA.detected_graphics(det, det.stroke_width, det.drawing_size, Hm))
    ras = associate(reads, det, gr, s.mask > 0, True)
    dims, rej = from_read_annotations(ras, det)
    inputs_hard += sum(d.reliability == "hard" for d in dims)
    inputs_cand += sum(d.reliability == "candidate" for d in dims)
    rejected_n += len(rej)
    gt = s.pattern
    width, _ = _extent(gt)
    shape = s.mask.shape
    base = dict(thickness=gt.thickness)
    variants = {
        "a  off, width": ReconstructOptions(width_mm=width, **base),
        "a0 off, no scale": ReconstructOptions(**base),
        "d  solve WP10, no scale": ReconstructOptions(solve=True, dimensions=dims, **base),
        "dw solve WP10, width": ReconstructOptions(width_mm=width, solve=True, dimensions=dims, **base),
    }
    res = {}
    for k, o in variants.items():
        r = reconstruct(det, shape, o)
        tot[k] += 1
        ok = bool(r.pattern is not None and _score(gt, r, det.stroke_width).get("fully_correct"))
        res[k] = ok
        fc[k] += ok
        if k.startswith("dw") and r.solve_report is not None:
            statuses.update(d.status for d in r.solve_report.dims)
    if res["a  off, width"] and not res["dw solve WP10, width"]:
        print("REGRESS", i, [(d.kind, d.value, d.reliability, d.target, d.text) for d in dims]); r2 = reconstruct(det, shape, variants["dw solve WP10, width"]); print([ (x.id, x.status, getattr(x, "note", "")) for x in r2.solve_report.dims]); print(_score(gt, r2, det.stroke_width)); print(_score(gt, reconstruct(det, shape, variants["a  off, width"]), det.stroke_width))
        regress += 1
    if res["dw solve WP10, width"] and not res["a  off, width"]:
        improve += 1
print(f"SYNTHETIC combined WP10->WP11 check, seed {seed}, n={n} (drawings with a page: {tot['a  off, width']})")
for k in variants:
    print(f"  fully correct {k:<26} {fc[k]}/{tot[k]}")
print(f"  dw vs a: improved {improve}, regressed {regress}")
print(f"  WP10 inputs: hard {inputs_hard}, candidate {inputs_cand}, rejected {rejected_n}")
print(f"  solver statuses (dw): {dict(statuses)}")
