"""Score the classical annotation separation against the synthetic class labels.

Pipeline per sample: annotated pattern -> ``augment_pattern(..., return_labels=True)`` (sketch, photo
and the class image in sketch px) -> ``preprocess`` (rectified page and binary ink mask) ->
``separate_annotations``.

The ground-truth label image lives in sketch px; it is mapped into the rectified page by warping with
``preprocess.M @ H`` (``H`` = sketch -> photo homography, ``M`` = photo -> page), nearest neighbour.
The ink mask is a little fatter than the true strokes (blur, threshold), so ink pixels that fall on
label-0 pixels take the class of the nearest labelled pixel when it is within ``HALO`` stroke widths;
ink farther than that from every labelled pixel is ignored. Only pixels that are ink in the predicted
mask are scored. Predicted class 0 (never on ink) and 5 ("other") count as a miss for recall and are
not a false positive for any class.

Reports, for classes cut / bend / dimension / text: pixel precision, recall, F1 (cut and bend are scored
on the part ink as ``detect`` labels it; the separation alone calls all part ink "cut", so bend is only
meaningful with ``--with-bends``) and *word recall*: a ground-truth annotation counts as found when
>= 80 % of the area of its character boxes lies inside one predicted word box. Also word-box
precision (share of predicted boxes whose ink is >= 50 % ground-truth text).

Command line::

    python -m sketch2cad.bench_ink --n 100 --seed 7400
"""

from __future__ import annotations

import argparse
import math
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .augment import augment_pattern
from .ink.classes import CLASS_NAMES
from .ink.classical import separate_annotations
from .preprocess import PaperNotFound, preprocess
from .primitives import estimate_stroke_width
from .synthetic import GeneratorConfig, generate_pattern
from .evalset import check_seed

HALO = 2.0  # stroke widths
SCORED = (1, 3, 4)  # cut(+bend), dimension, text


def make_sample(seed: int, i: int):
    """One annotated sample: ``(pattern, preprocess result, ground-truth labels on the page, page px/mm,
    ground-truth char boxes in page px)`` or ``None`` when the paper is not found."""
    rng = np.random.default_rng([seed, i])
    pattern = generate_pattern(rng, GeneratorConfig.annotated())
    ppm = float(rng.uniform(4.0, 10.0))
    sketch, photo, info, H, style, cam, labels, _ = augment_pattern(pattern, rng, ppm, return_labels=True)
    try:
        pre = preprocess(photo)
    except PaperNotFound:
        return None
    Mt = pre.M @ H
    h, w = pre.page.shape[:2]
    gt = cv2.warpPerspective(labels, Mt, (w, h), flags=cv2.INTER_NEAREST)

    def to_page(pts_mm):
        pts = np.asarray(pts_mm, float).reshape(-1, 2)
        u = (pts[:, 0] - info.pattern_min_x + info.margin_mm) * info.px_per_mm
        v = (info.pattern_max_y - pts[:, 1] + info.margin_mm) * info.px_per_mm
        return cv2.perspectiveTransform(np.column_stack([u, v]).reshape(-1, 1, 2).astype(np.float32), Mt).reshape(-1, 2)

    p = to_page([[0, 0], [100, 0]])
    page_ppm = float(np.hypot(*(p[1] - p[0]))) / 100
    words = [[to_page(c.polygon) for c in a.char_boxes] for a in pattern.annotations]
    return pattern, pre, gt, page_ppm, words


def fill_halo(gt: np.ndarray, ink: np.ndarray, w: float) -> np.ndarray:
    """Give ink pixels without a label the class of the nearest labelled pixel (within HALO widths)."""
    out = gt.copy()
    if not (gt > 0).any():
        return out
    dist, (iy, ix) = distance_transform_edt(gt == 0, return_indices=True)
    fill = (gt == 0) & (ink > 0) & (dist <= HALO * w)
    out[fill] = gt[iy[fill], ix[fill]]
    return out


def score_sample(seed: int, i: int, separate=separate_annotations, sample=None) -> dict | None:
    """Score one sample; ``sample`` (a ``make_sample`` result) lets a caller reuse a cached sample."""
    s = sample if sample is not None else make_sample(seed, i)
    if s is None:
        return None
    pattern, pre, gt, ppm, words = s
    binary = (pre.mask > 0).astype(np.uint8)
    if not binary.any():
        return None
    w = estimate_stroke_width(binary)
    ys, xs = np.nonzero(binary)
    size = float(math.hypot(np.ptp(xs), np.ptp(ys)))
    t0 = time.perf_counter()
    classes = separate(binary, w, size)
    dt = time.perf_counter() - t0
    gtf = fill_halo(gt, binary, w)
    ink = (binary > 0) & ((gt > 0) | (gtf > 0))
    pred = classes.labels
    row = {"time": dt, "ppm": ppm, "w": w}
    conf = np.zeros((6, 6), np.int64)  # [gt, pred]
    np.add.at(conf, (gtf[ink], pred[ink]), 1)
    row["conf"] = conf
    # word recall / box precision
    found = 0
    boxes = classes.text_boxes
    box_masks = []
    for tb in boxes:
        m = np.zeros(binary.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.array(tb.polygon)).astype(np.int32)], 1)
        box_masks.append(m.astype(bool))
    nwords = 0
    for chars in words:
        if not chars:
            continue
        nwords += 1
        gm = np.zeros(binary.shape, np.uint8)
        for c in chars:
            cv2.fillPoly(gm, [np.round(c).astype(np.int32)], 1)
        area = gm.sum()
        best = max((float((gm.astype(bool) & bm).sum()) / max(area, 1) for bm in box_masks), default=0.0)
        found += best >= 0.8
    row["words"], row["words_found"] = nwords, found
    good = 0
    for bm in box_masks:
        inside = bm & (binary > 0)
        good += float(((gtf == 4) & inside).sum()) >= 0.5 * max(int(inside.sum()), 1)
    row["boxes"], row["boxes_good"] = len(boxes), good
    return row


def summarise(rows: list[dict]) -> str:
    rows = [r for r in rows if r]
    conf = sum(r["conf"] for r in rows)
    lines = [f"samples: {len(rows)}   mean separation time: {1000 * np.mean([r['time'] for r in rows]):.0f} ms"]
    lines.append(f"{'class':<12} {'gt px':>9} {'pred px':>9} {'precision':>10} {'recall':>8} {'F1':>6}")
    for c in SCORED:
        tp = conf[c, c]
        pred = conf[:, c].sum()
        gt = conf[c, :].sum()
        p, r = tp / max(pred, 1), tp / max(gt, 1)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        name = {1: "cut+bend", 3: "dimension", 4: "text"}[c]
        lines.append(f"{name:<12} {gt:>9} {pred:>9} {p:>10.3f} {r:>8.3f} {f1:>6.3f}")
    lines.append("confusion (rows ground truth, columns predicted; px):")
    lines.append(" " * 12 + "".join(f"{n:>11}" for n in CLASS_NAMES))
    for g in (1, 2, 3, 4):
        lines.append(f"{CLASS_NAMES[g]:<12}" + "".join(f"{conf[g, p]:>11}" for p in range(6)))
    nw = sum(r["words"] for r in rows)
    fw = sum(r["words_found"] for r in rows)
    nb = sum(r["boxes"] for r in rows)
    gb = sum(r["boxes_good"] for r in rows)
    lines.append(f"word recall (>= 80 % of the char boxes inside one predicted box): {fw}/{nw} = {fw / max(nw, 1):.3f}")
    lines.append(f"word box precision (>= 50 % of the box is ground-truth text ink): {gb}/{nb} = {gb / max(nb, 1):.3f}")
    return "\n".join(lines)


CLASS_COLOURS = np.array([[255, 255, 255], [200, 0, 0], [0, 160, 0], [0, 100, 220], [200, 0, 200], [128, 128, 128]], np.uint8)


def contact_sheet(seed: int, count: int, path: str) -> None:
    """Rows of: page photo | ground-truth classes | predicted classes (+ word boxes). Colours: cut red,
    bend green, dimension blue, text magenta, other grey (BGR-order arrays below are converted for cv2)."""
    rows = []
    i = 0
    while len(rows) < count and i < 4 * count + 10:
        s = make_sample(seed, i)
        i += 1
        if s is None:
            continue
        _, pre, gt, _, _ = s
        binary = (pre.mask > 0).astype(np.uint8)
        if not binary.any():
            continue
        w = estimate_stroke_width(binary)
        ys, xs = np.nonzero(binary)
        cl = separate_annotations(binary, w, float(math.hypot(np.ptp(xs), np.ptp(ys))))
        gtf = fill_halo(gt, binary, w)

        def paint(lab):
            v = CLASS_COLOURS[lab][..., ::-1].copy()
            v[binary == 0] = 255
            return v

        pv = paint(cl.labels)
        for tb in cl.text_boxes:
            cv2.polylines(pv, [np.round(np.array(tb.polygon)).astype(np.int32)], True, (0, 0, 0), 2)
        page = cv2.cvtColor(pre.page, cv2.COLOR_GRAY2BGR) if pre.page.ndim == 2 else pre.page.copy()
        trio = np.hstack([page, paint(gtf), pv])
        rows.append(cv2.resize(trio, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    hmax = max(r.shape[0] for r in rows)
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, hmax - r.shape[0], 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    cv2.imwrite(path, np.vstack(rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark the classical annotation separation.")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--final-test", action="store_true", help="run a frozen final-test block (milestones only; see docs/EVALUATION_LOG.md)")
    ap.add_argument("--sheet", help="write a contact sheet (6 rows: photo | GT | predicted) to this png instead")
    args = ap.parse_args(argv)
    check_seed(args.seed, args.final_test)
    if args.sheet:
        contact_sheet(args.seed, 6, args.sheet)
        return
    print(summarise([score_sample(args.seed, i) for i in range(args.n)]))


if __name__ == "__main__":
    main()
