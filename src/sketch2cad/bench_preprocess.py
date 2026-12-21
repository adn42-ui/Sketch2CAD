"""Score the preprocessing stage on freshly generated synthetic photos.

Metrics (per sample, then summarised):

* ``corner_err_px``   mean distance between found and true paper corners, in
                      photo pixels.
* ``point_err_mm``    after rectification, how far ground-truth features
                      (boundary corners, hole centres) land from where a perfect
                      rectification would put them, in mm on the drawing.
* ``ink_precision``   fraction of predicted ink pixels within 2 px of true ink.
* ``ink_recall``      fraction of true ink pixels within 2 px of predicted ink.

Command line::

    python -m sketch2cad.bench_preprocess --n 200 --seed 0
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np

from .camera import photograph, project
from .preprocess import PaperNotFound, preprocess
from .render import make_render_info
from .sketchify import sketchify
from .synthetic import generate_pattern

TOLERANCE_PX = 2


def _feature_points_mm(pattern) -> np.ndarray:
    pts = [seg.start.to_list() for seg in pattern.boundary.segments]
    pts += [h.center.to_list() for h in pattern.holes]
    return np.array(pts, dtype=np.float64)


def score_sample(seed: int, i: int, long_side_px: int = 1600) -> dict:
    rng = np.random.default_rng([seed, i])
    pattern = generate_pattern(rng)
    info = make_render_info(pattern, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, style, ink = sketchify(pattern, info, rng, return_ink=True)
    photo, H, cam = photograph(sketch, rng)

    sh, sw = sketch.shape[:2]
    true_corners = project(H, np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], float))
    row = {"ink": style.ink, "graph": style.graph_paper, "ok": False}
    try:
        result = preprocess(photo, long_side_px)
    except PaperNotFound:
        return row
    row["ok"] = True
    row["corner_err_px"] = float(np.linalg.norm(result.corners - true_corners, axis=1).mean())

    ph, pw = result.page.shape[:2]
    sx, sy = pw / sw, ph / sh  # perfect rectification is this pure scale from sketch px
    pts_sketch = np.column_stack([
        (_feature_points_mm(pattern)[:, 0] - info.pattern_min_x + info.margin_mm) * info.px_per_mm,
        (info.pattern_max_y - _feature_points_mm(pattern)[:, 1] + info.margin_mm) * info.px_per_mm,
    ])
    found = project(result.M, project(H, pts_sketch))
    ideal = pts_sketch * [sx, sy]
    px_per_mm_page = info.px_per_mm * (sx + sy) / 2
    row["point_err_mm"] = float(np.linalg.norm(found - ideal, axis=1).mean() / px_per_mm_page)

    true_mask = cv2.resize(ink, (pw, ph), interpolation=cv2.INTER_LINEAR) > 0.3
    pred_mask = result.mask > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOLERANCE_PX + 1,) * 2)
    true_near = cv2.dilate(true_mask.astype(np.uint8), kernel) > 0
    pred_near = cv2.dilate(pred_mask.astype(np.uint8), kernel) > 0
    row["ink_precision"] = float((pred_mask & true_near).sum() / max(pred_mask.sum(), 1))
    row["ink_recall"] = float((true_mask & pred_near).sum() / max(true_mask.sum(), 1))
    return row


def summarise(rows: list[dict]) -> str:
    ok = [r for r in rows if r["ok"]]
    lines = [f"samples: {len(rows)}   paper found: {len(ok)} ({100 * len(ok) / max(len(rows), 1):.1f}%)"]
    for key in ("corner_err_px", "point_err_mm", "ink_precision", "ink_recall"):
        v = np.array([r[key] for r in ok])
        if len(v):
            lines.append(f"{key:>14}: mean {v.mean():.3f}   median {np.median(v):.3f}   "
                         f"p10 {np.percentile(v, 10):.3f}   p90 {np.percentile(v, 90):.3f}")
    groups = defaultdict(list)
    for r in ok:
        groups[f"{r['ink']}{' + graph paper' if r['graph'] else ''}"].append(r)
    lines.append("by style:")
    for name, rs in sorted(groups.items()):
        p = np.mean([r["ink_precision"] for r in rs])
        rc = np.mean([r["ink_recall"] for r in rs])
        lines.append(f"  {name:<24} n={len(rs):<4} ink precision {p:.3f}  recall {rc:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark preprocessing on synthetic photos.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args(argv)
    rows = [score_sample(args.seed, i) for i in range(args.n)]
    print(summarise(rows))


if __name__ == "__main__":
    main()
