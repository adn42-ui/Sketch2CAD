"""Digital-drawing input vs the same patterns as photos (all numbers SYNTHETIC).

Renders the generator's patterns as clean digital drawings (no camera: no page, no perspective, no paper
texture) and runs the normal reconstruction scoring (``bench_reconstruct.score_detections``, unchanged) on
them, next to the same patterns as simulated phone photos.

Digital rendering (``render_digital``): the pattern is drawn by ``sketchify`` (so the geometry and any
annotations are the generator's), with a random canvas of 800-4000 px on the long side, stroke width
1.5-8 px, stroke colour (black, dark blue, red, green, orange, grey, or white on dark), anti-aliasing,
slight hand jitter (a fraction of the hand-drawn wobble, no skipped strokes), and a background that is
white, a light tint, dark, or transparent (RGBA); about 15% of the opaque images are JPEG-compressed.

    python -m sketch2cad.bench_digital --n 100 --seed 7000 --shapes classic
    python -m sketch2cad.bench_digital --n 100 --seed 7100 --shapes varied --both
    python -m sketch2cad.bench_digital --n 100 --seed 7400 --shapes annotated --auto

``--auto`` also reports whether ``input="auto"`` picks the right kind on every digital drawing and photo.
Seeds >= 900000 (frozen final test) are refused. Tune only on seeds 1000-1099.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

from .bench_detect import config_for
from .bench_reconstruct import _extent, make_sample, score_detections, summarise
from .camera import photograph
from .digital import classify_input
from .evalset import check_seed
from .geometry import FlatPattern
from .pipeline import PipelineOptions, run
from .preprocess import PaperNotFound
from .reconstruct import ReconstructOptions
from .render import make_render_info
from .sketchify import SketchStyle, sketchify
from .synthetic import generate_pattern

_DARK_INKS = [(20, 20, 20), (110, 50, 20), (40, 40, 200), (40, 140, 40), (30, 120, 230), (90, 90, 90)]
_LIGHT_INKS = [(255, 255, 255), (60, 220, 255), (230, 230, 120)]
_LIGHT_BGS = [(255, 255, 255), (255, 255, 255), (250, 247, 242), (245, 245, 245), (235, 245, 250)]
_DARK_BGS = [(30, 30, 30), (50, 40, 35), (20, 25, 40)]


def render_digital(gt: FlatPattern, rng: np.random.Generator, canvas_long: int | None = None,
                   background: str | None = None) -> tuple[np.ndarray, dict]:
    """Render ``gt`` as a clean digital drawing. Returns ``(BGR or BGRA uint8, parameters used)``.

    ``background``: "white" | "tint" | "dark" | "transparent" (random if None).
    """
    canvas_long = canvas_long or int(np.exp(rng.uniform(np.log(800), np.log(4000))))
    background = background or str(rng.choice(["white", "tint", "dark", "transparent"], p=[0.35, 0.25, 0.15, 0.25]))
    margin_mm = float(rng.uniform(8, 30))
    w, h = _extent(gt)
    ppm = canvas_long / (max(w, h) + 2 * margin_mm)
    info = make_render_info(gt, ppm, margin_mm=margin_mm)
    style = SketchStyle.sample(rng, ppm)
    stroke_px = float(rng.uniform(1.5, 8.0))
    jitter = float(rng.choice([0.0, 0.15, 0.3]))
    style = replace(style, stroke_px=stroke_px, ink="pen", ink_alpha=1.0, graph_paper=False, skip_probability=0.0,
                    pressure_variation=0.05 + 0.1 * rng.random(), wobble_mm=style.wobble_mm * jitter,
                    tremor_mm=style.tremor_mm * jitter, bow_mm_per_100mm=style.bow_mm_per_100mm * jitter)
    _, _, ink = sketchify(gt, info, rng, style, return_ink=True)
    ink = ink[..., None].astype(np.float32)
    if background == "dark":
        ink_c = _LIGHT_INKS[int(rng.integers(len(_LIGHT_INKS)))]
        bg = _DARK_BGS[int(rng.integers(len(_DARK_BGS)))]
    else:
        ink_c = _DARK_INKS[int(rng.integers(len(_DARK_INKS)))]
        bg = _LIGHT_BGS[int(rng.integers(len(_LIGHT_BGS)))] if background != "transparent" else (255, 255, 255)
    p = {"canvas": (info.width_px, info.height_px), "stroke_px": stroke_px, "ink_bgr": ink_c, "background": background,
         "bg_bgr": bg, "jitter": jitter, "jpeg": None}
    if background == "transparent":
        img = np.empty((info.height_px, info.width_px, 4), np.uint8)
        img[..., :3] = ink_c
        img[..., 3] = np.round(ink[..., 0] * 255).astype(np.uint8)
        return img, p
    img = np.clip(np.array(bg, np.float32) * (1 - ink) + np.array(ink_c, np.float32) * ink + 0.5, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        q = int(rng.integers(80, 96))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        p["jpeg"] = q
    return img, p


def digital_sample(seed: int, i: int, shapes: str = "classic", **kw) -> tuple[FlatPattern, np.ndarray, dict]:
    """Ground truth (the same pattern as the photo benchmarks' ``(seed, i)``) and its digital rendering."""
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, config_for(shapes))
    img, p = render_digital(gt, np.random.default_rng([seed, i, 77]), **kw)
    return gt, img, p


def score_digital(seed: int, i: int, shapes: str = "classic", both: bool = False, mode: str = "digital") -> dict:
    gt, img, p = digital_sample(seed, i, shapes)
    width, height = _extent(gt)
    opts = ReconstructOptions(width_mm=width, height_mm=height if both else None, thickness=gt.thickness)
    res = run(img, PipelineOptions(reconstruct=opts, input=mode, detect_only=True))
    row = score_detections(gt, res.detections, res.preprocess.page.shape, p["background"], both)
    row["background"] = p["background"]
    row["mode"] = res.input_mode
    return row


def score_photo(seed: int, i: int, shapes: str = "classic", both: bool = False) -> dict:
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, config_for(shapes))
    info = make_render_info(gt, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, style = sketchify(gt, info, rng)
    photo, _, _ = photograph(sketch, rng)
    from .detect import detect
    from .preprocess import preprocess
    try:
        pre = preprocess(photo)
    except PaperNotFound:
        return {"ok": False, "ink": "?", "mode": "photo", "picked": classify_input(photo)[0]}
    row = score_detections(gt, detect(pre.mask), pre.page.shape, style.ink, both)
    row["mode"] = "photo"
    row["picked"] = classify_input(photo)[0]
    return row


def _digital_job(a):
    seed, i, shapes, both, check = a
    r = score_digital(seed, i, shapes, both)
    if check:
        r["picked"] = classify_input(digital_sample(seed, i, shapes)[1])[0]
    return r


def _photo_job(a):
    return score_photo(*a)


def _map(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs, chunksize=4))


def compact(name: str, rows: list[dict]) -> str:
    ok = [r for r in rows if r["ok"]]
    pct = lambda k: 100 * np.mean([r[k] for r in ok]) if ok else float("nan")
    fc = 100 * np.sum([r.get("fully_correct", False) for r in rows]) / max(len(rows), 1)
    return (f"{name:<10} n={len(rows):<4} reconstructed {100 * len(ok) / max(len(rows), 1):5.1f}%   "
            f"fully correct {fc:5.1f}% (of all)  {pct('fully_correct'):5.1f}% (of reconstructed)   "
            f"topology {pct('topology_ok'):5.1f}%   counts {pct('counts_ok'):5.1f}%   cutouts {pct('cutouts_ok'):5.1f}%")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Digital-drawing input vs photos on synthetic patterns.")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--shapes", choices=("classic", "varied", "annotated"), default="classic")
    ap.add_argument("--both", action="store_true", help="give width and height (default: width only)")
    ap.add_argument("--front", choices=("digital", "photo", "both"), default="both")
    ap.add_argument("--auto", action="store_true", help="also check input='auto' picks the right kind")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (at most 3)")
    ap.add_argument("--detail", action="store_true", help="print the full per-metric summary")
    args = ap.parse_args(argv)
    check_seed(args.seed, args.final_test)
    workers = max(1, min(args.jobs, 3))
    print(f"SYNTHETIC drawings, seed {args.seed}, n={args.n}, shapes={args.shapes}, "
          f"{'width+height' if args.both else 'width'} given")
    out = {}
    if args.front in ("digital", "both"):
        rows = _map(_digital_job, [(args.seed, i, args.shapes, args.both, args.auto) for i in range(args.n)], workers)
        out["digital"] = rows
    if args.front in ("photo", "both"):
        out["photo"] = _map(_photo_job, [(args.seed, i, args.shapes, args.both) for i in range(args.n)], workers)
    for k, rows in out.items():
        print(compact(k, rows))
    if "digital" in out:
        by_bg: dict[str, list[dict]] = {}
        for r in out["digital"]:
            by_bg.setdefault(r.get("background", "?"), []).append(r)
        for k, rows in sorted(by_bg.items()):
            print("  " + compact(f"dig/{k[:5]}", rows))
    if args.auto:
        if "digital" in out:
            print(f"auto picks digital on {sum(r.get('picked') == 'digital' for r in out['digital'])}/{len(out['digital'])} digital drawings")
        if "photo" in out:
            print(f"auto picks photo on {sum(r.get('picked') == 'photo' for r in out['photo'])}/{len(out['photo'])} photos")
    if args.detail:
        for k, rows in out.items():
            print(f"\n--- {k} ---\n{summarise(rows)}")


if __name__ == "__main__":
    main()
