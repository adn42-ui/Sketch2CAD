"""Annotated example images for the failure analysis (called by ``failure_analysis.py examples``).

Each image is the rectified page of one synthetic photo with
  green  = the true outline, holes, slots and bends (ground truth mapped to the page),
  red    = detected cut lines,  orange = detected arcs,  blue = holes,  magenta = slots,  cyan = bend lines,
  yellow numbered rings = the places where the detections differ from the truth (listed under the picture).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

CAPTION = {
    "missed outline edge": "An outline edge was not detected at all, so the outline cannot close on that side.",
    "outline edge partly detected": "An outline edge was only partly detected (a gap), so the outline cannot close.",
    "rectangular cutout read as hole": "A rectangular cutout was detected as a round hole; its four edges are missing.",
    "rectangular cutout read as slot": "A rectangular cutout was detected as an obround slot; its four edges are missing.",
    "missed cutout edge": "Some edges of a rectangular cutout were not detected.",
    "hole size wrong": "A hole was found but measured too small, so its diameter rounds to the wrong 0.5 mm step.",
    "arc reported as chamfer": "A rounded corner (fillet) was detected as a straight chamfer line.",
    "chamfer reported as arc": "A straight chamfer was detected as a rounded corner.",
    "spurious line": "A line that is not on the drawing was detected, which breaks the outline.",
    "dashed bend read as cut": "A dashed bend line was detected as a solid cut line.",
    "missed arc": "A rounded corner was not detected.",
    "missed hole": "A hole was not detected.",
    "metric": "Detection is perfect here. The pipeline drops a corner chamfer/radius thinner than two pen widths on purpose; "
              "the 1 mm outline test still counts it, so the drawing is marked wrong.",
    "preprocess": "The true outline (green) does not lie on the ink on one side: rectification error or extreme hand wobble (not separable).",
    "uncategorised": "Everything is detected with the right type, but line positions or sizes are not exact enough.",
}


def _I(p):
    return (int(round(float(p[0]))), int(round(float(p[1]))))


def render(seed: int, i: int, row: dict, out_path: Path, max_w: int = 900):
    from sketch2cad.bench_detect import PageFrame, ground_truth_in_page
    from sketch2cad.detect import detect
    import failure_analysis as fa

    gt, info, style, sketch, photo, pre = fa.build_sample(seed, i)
    frame = PageFrame(info, pre.page.shape[1] / sketch.shape[1], pre.page.shape[0] / sketch.shape[0])
    det = detect(pre.mask)
    g = ground_truth_in_page(gt, frame)
    page = pre.page.copy()
    page = cv2.addWeighted(page, 0.55, np.full_like(page, 255), 0.45, 0)  # fade the page so overlays stand out
    t = max(2, int(round(det.stroke_width / 3)))

    for s in g.cut_lines + g.bend_lines:
        cv2.line(page, _I(s.p0), _I(s.p1), (0, 170, 0), t, cv2.LINE_AA)
    for a in g.arcs:
        cv2.ellipse(page, _I(a.center), (int(a.radius),) * 2, 0, a.start_deg, a.start_deg + a.sweep_deg, (0, 170, 0), t, cv2.LINE_AA)
    for c in g.holes:
        cv2.circle(page, _I(c.center), int(c.radius), (0, 170, 0), t, cv2.LINE_AA)
    for sl in g.slots:
        cv2.polylines(page, [cv2.boxPoints((sl.center, (sl.length, sl.width), sl.angle_deg)).astype(np.int32)], True, (0, 170, 0), t, cv2.LINE_AA)
    for s in det.cut_lines:
        cv2.line(page, _I(s.p0), _I(s.p1), (0, 0, 230), t, cv2.LINE_AA)
    for s in det.bend_lines:
        cv2.line(page, _I(s.p0), _I(s.p1), (230, 200, 0), t, cv2.LINE_AA)
    for a in det.arcs:
        cv2.ellipse(page, _I(a.center), (int(a.radius),) * 2, 0, a.start_deg, a.start_deg + a.sweep_deg, (0, 140, 255), t, cv2.LINE_AA)
    for c in det.holes:
        cv2.circle(page, _I(c.center), int(c.radius), (230, 90, 0), t, cv2.LINE_AA)
    for sl in det.slots:
        cv2.polylines(page, [cv2.boxPoints((sl.center, (sl.length, sl.width), sl.angle_deg)).astype(np.int32)], True, (200, 0, 200), t, cv2.LINE_AA)

    notes = []
    for k, (cat, detail, size, where) in enumerate(row["diffs"], 1):
        if where is None:
            continue
        cv2.circle(page, _I(where), int(max(14, 2.5 * det.stroke_width)), (0, 215, 255), max(2, t), cv2.LINE_AA)
        cv2.putText(page, str(k), (_I(where)[0] + 16, _I(where)[1] - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 100, 200), 3, cv2.LINE_AA)
        notes.append(f"{k}: {cat}" + (f" ({detail})" if detail else ""))
        if len(notes) >= 6:
            break

    h, w = page.shape[:2]
    # crop to the ink with a margin, then scale
    ys, xs = np.nonzero(pre.mask)
    m = int(0.04 * max(h, w))
    x0, x1, y0, y1 = max(xs.min() - m, 0), min(xs.max() + m, w), max(ys.min() - m, 0), min(ys.max() + m, h)
    page = page[y0:y1, x0:x1]
    scale = min(1.0, max_w / page.shape[1])
    page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    key = "metric" if row["primary"].startswith("metric") else "preprocess" if row["primary"].startswith("preprocess") \
        else "uncategorised" if row["primary"].startswith("uncategorised") else row["primary"]
    lines = [f"seed {seed} drawing {i}: {row['family']}, {row['ink']}, pen {row['stroke_mm_det']:.1f} mm, "
             f"{'FULLY CORRECT' if row['fc'] else 'NOT fully correct'}",
             "First failing cause: " + row["primary"].split(":")[0] if not row["primary"].startswith(("metric", "uncat")) else
             "First failing cause: " + row["primary"].split(" (")[0],
             CAPTION.get(key, "")]
    lines += notes
    lines.append("green=truth red=cut orange=arc blue=hole magenta=slot cyan=bend")
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.5
    wrapped = []
    for ln in lines:
        words, cur = ln.split(), ""
        for wd in words:
            if cv2.getTextSize(cur + " " + wd, font, fs, 1)[0][0] > page.shape[1] - 16:
                wrapped.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        wrapped.append(cur)
    band = np.full((18 * len(wrapped) + 12, page.shape[1], 3), 255, np.uint8)
    for r_, ln in enumerate(wrapped):
        cv2.putText(band, ln, (8, 18 * (r_ + 1)), font, fs, (30, 30, 30), 1, cv2.LINE_AA)
    img = np.vstack([page, band])
    _save_small(img, out_path)


def _save_small(img: np.ndarray, path: Path, limit: int = 150_000):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = 1.0
    for _ in range(8):
        im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if scale < 1:
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        im = im.quantize(colors=32, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        im.save(path, optimize=True)
        if path.stat().st_size <= limit:
            return
        scale *= 0.85
    print(f"warning: {path} is {path.stat().st_size} bytes", file=sys.stderr)


TARGETS = ["missed outline edge", "rectangular cutout read as hole", "rectangular cutout read as slot", "hole size wrong",
           "arc reported as chamfer", "spurious line", "metric", "uncategorised", "dashed bend read as cut",
           "missed cutout edge", "preprocess", "chamfer reported as arc", "outline edge partly detected"]


def make_examples(rows: list[dict], out_dir: str, max_n: int = 9):
    sys.path.insert(0, str(Path(__file__).parent))
    chosen = []
    for tgt in TARGETS:
        cands = [r for r in rows if not r["fc"] and (r["primary"].startswith(tgt))]
        if not cands:
            continue
        # prefer a sole cause with few other differences, and a moderately sized drawing
        cands.sort(key=lambda r: (r.get("compound", False), len(r["diffs"]), r["seed"], r["i"]))
        chosen.append((tgt, cands[0]))
        if len(chosen) >= max_n:
            break
    for n, (tgt, r) in enumerate(chosen, 1):
        name = f"{n:02d}_{tgt.replace(' ', '_')}_{r['seed']}_{r['i']}.png"
        render(r["seed"], r["i"], r, Path(out_dir) / name)
        print("wrote", name)
