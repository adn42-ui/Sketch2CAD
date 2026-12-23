"""WP13 benchmark: the ink U-Net against the classical separator (all synthetic).

Uses the same drawings and the same pixel metric as ``bench_ink`` (``bench_ink.make_sample``,
``bench_ink.score_sample``: ink pixels only, halo-filled ground truth, cut / dimension / text, bend
counted as part where noted). Adds per-class IoU and mIoU, and the unannotated-drawings check (how many
part pixels are re-labelled as annotation).

mIoU here is over three classes: part (cut + bend ground truth vs predicted ``CUT``), dimension, text.
"Text P/R" and "dimension P/R/F1" use ``bench_ink`` definitions (class 1 = cut only for the cut row).

    python -m sketch2cad.bench_unet --seed 7400 --n 100
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from .bench_ink import make_sample, score_sample
from .evalset import check_seed
from .ink.classes import CUT, InkClasses
from .ink.classical import separate_annotations
from .ink.unet import _unannotated_sample, classify_ink_unet
from .primitives import estimate_stroke_width


def unet_separator(model_path=None):
    def sep(binary, w, size):
        return classify_ink_unet(binary, model_path, stroke_width=w)
    return sep


def _iou_row(conf: np.ndarray):
    """Per class (part, dimension, text): (P, R, IoU, gt px, pred px)."""
    out = []
    for name, gts, pc in (("part", (1, 2), 1), ("dimension", (3,), 3), ("text", (4,), 4)):
        tp = conf[list(gts), pc].sum()
        gt = conf[list(gts), :].sum()
        pred = conf[1:5, pc].sum()
        out.append((name, tp / max(pred, 1), tp / max(gt, 1), tp / max(gt + pred - tp, 1), int(gt), int(pred)))
    return out


def run_annotated(seed: int, n: int, model_path=None) -> dict:
    sep_u = unet_separator(model_path)
    rows_c, rows_u = [], []
    for i in range(n):
        s = make_sample(seed, i)
        if s is None:
            continue
        rc = score_sample(seed, i, separate_annotations, sample=s)
        ru = score_sample(seed, i, sep_u, sample=s)
        if rc and ru:
            rows_c.append(rc)
            rows_u.append(ru)
    return {"classical": rows_c, "unet": rows_u}


def table(res: dict) -> str:
    lines = []
    for name, rows in (("classical", res["classical"]), ("U-Net", res["unet"])):
        conf = sum(r["conf"] for r in rows)
        ms = 1000 * np.mean([r["time"] for r in rows])
        lines.append(f"{name}: {len(rows)} drawings, mean time {ms:.0f} ms per drawing (separation only)")
        lines.append(f"  {'class':<10} {'gt px':>9} {'pred px':>9} {'P':>6} {'R':>6} {'IoU':>6}")
        ious = []
        for cname, p, r, iou, gt, pred in _iou_row(conf):
            ious.append(iou)
            lines.append(f"  {cname:<10} {gt:>9} {pred:>9} {p:>6.3f} {r:>6.3f} {iou:>6.3f}")
        lines.append(f"  mIoU (part, dimension, text) = {np.mean(ious):.3f}; mean of dimension and text IoU = {np.mean(ious[1:]):.3f}")
        # bench_ink definitions: cut row excludes bend ground truth
        out = {}
        for c, nm in ((1, "cut"), (3, "dimension"), (4, "text")):
            tp = conf[c, c]
            p, r = tp / max(conf[:, c].sum(), 1), tp / max(conf[c, :].sum(), 1)
            out[nm] = (p, r, 2 * p * r / (p + r) if p + r else 0.0)
        lines.append("  bench_ink metric  " + "   ".join(f"{k} P/R/F1 {v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f}" for k, v in out.items()))
    return "\n".join(lines)


def run_unannotated(blocks, model_path=None) -> str:
    """Re-labelled part pixels on drawings that have no annotations at all (everything should stay CUT)."""
    lines = []
    tot = {"c": [0, 0, 0], "u": [0, 0, 0]}  # drawings, changed drawings, changed px
    ink_total = 0
    for seed, kind, n in blocks:
        cnt = {"c": [0, 0, 0], "u": [0, 0, 0]}
        ink_b = 0
        for i in range(n):
            binary = _unannotated_sample(seed, i, kind)
            if binary is None or not binary.any():
                continue
            w = estimate_stroke_width(binary)
            ys, xs = np.nonzero(binary)
            size = float(math.hypot(np.ptp(xs), np.ptp(ys)))
            ink_b += int(binary.sum())
            for key, cl in (("c", separate_annotations(binary, w, size)),
                            ("u", classify_ink_unet(binary, model_path, stroke_width=w))):
                bad = int(((binary > 0) & (cl.labels != CUT)).sum())
                cnt[key][0] += 1
                cnt[key][1] += bad > 0
                cnt[key][2] += bad
        for k in "cu":
            for j in range(3):
                tot[k][j] += cnt[k][j]
        ink_total += ink_b
        lines.append(f"  seed {seed} {kind:<8} n={cnt['c'][0]:>3}  classical changed {cnt['c'][1]} drawings ({cnt['c'][2]} px)"
                     f"   U-Net changed {cnt['u'][1]} drawings ({cnt['u'][2]} px)   ink px {ink_b}")
    lines.append(f"  total {tot['c'][0]} drawings: classical changed {tot['c'][1]} ({tot['c'][2]} px, "
                 f"{100 * tot['c'][2] / max(ink_total, 1):.4f}% of ink); U-Net changed {tot['u'][1]} "
                 f"({tot['u'][2]} px, {100 * tot['u'][2] / max(ink_total, 1):.4f}% of ink)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark the ink U-Net against the classical separator (synthetic).")
    ap.add_argument("--seed", type=int, default=7400)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default=None)
    ap.add_argument("--unannotated", type=int, default=100, help="drawings per unannotated block (0 = skip)")
    args = ap.parse_args(argv)
    check_seed(args.seed, False)
    t0 = time.time()
    print(f"annotated drawings, seed {args.seed}, n={args.n} (SYNTHETIC)")
    print(table(run_annotated(args.seed, args.n, args.model)))
    if args.unannotated:
        print("\nunannotated drawings (SYNTHETIC; every ink pixel should stay CUT)")
        blocks = [(7000, "classic", args.unannotated), (7100, "varied", args.unannotated), (7300, "varied", args.unannotated)]
        print(run_unannotated(blocks, args.model))
    print(f"\nbenchmark wall time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
