"""Character dataset for the recogniser: patches cut from photo-simulated, rectified pages.

For each synthetic annotated drawing (``GeneratorConfig.annotated()``):

1. render the hand-drawn sketch and simulate the phone photo (``augment_pattern``),
2. run ``preprocess`` to get the rectified page, which is what WP10 will see
   (if that fails the sketch itself is used, and the fallback is counted),
3. map every ground-truth character box into the page and cut normalised patches
   (``recognise.group_crops``), several times with box jitter,
4. cut "not a character" crops (reject class) from the same page: centred on part lines, bend
   lines, dimension lines and arrowheads, or on blank paper, never on text.

Optionally *glyph pages* are rendered straight from ``handwriting.py`` (random hands, random
strings with rare symbols over-weighted, plus junk strokes) to balance rare classes.

Splits are by drawing index, in disjoint ranges: train ``0..``, validation ``100000..``, test
``200000..``. Output is one ``.npz`` per split in ``data/cache/``.

Command line::

    python -m sketch2cad.annotate.dataset --train-drawings 500 --val-drawings 60 --test-drawings 120 \
        --glyph-pages 300 --out data/cache
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from ..annotations import char_boxes_px
from ..augment import SampleLabels, augment_pattern
from ..camera import project
from ..handwriting import arrowhead_strokes, layout_text, sample_hand
from ..preprocess import preprocess
from ..synthetic import GeneratorConfig, generate_pattern
from .recognise import CHARSET, N_FEATS, PATCH, REJECT_INDEX, box_frame, group_crops, jitter_polygon, make_polygon, to_gray

SPLIT_START = {"train": 0, "val": 100_000, "test": 200_000}
SPLIT_END = {"train": 100_000, "val": 200_000, "test": 300_000}
_BASE = 91_000  # seed namespace of this module
JITTER = 0.15


def split_of(index: int) -> str:
    for name in SPLIT_START:
        if SPLIT_START[name] <= index < SPLIT_END[name]:
            return name
    raise ValueError(f"drawing index {index} outside every split range")


def split_indices(split: str, n: int) -> list[int]:
    if n > SPLIT_END[split] - SPLIT_START[split]:
        raise ValueError("too many drawings for the split range")
    return list(range(SPLIT_START[split], SPLIT_START[split] + n))


@dataclass
class _Out:
    patches: list
    feats: list
    labels: list
    jit: list  # 0 = exact GT box, 1 = jittered box, 2 = reject
    group: list  # annotation / pseudo-group id within the drawing

    def __init__(self):
        self.patches, self.feats, self.labels, self.jit, self.group = [], [], [], [], []

    def add(self, patches, feats, labels, jit, group):
        for p, f, lab in zip(patches, feats, labels):
            self.patches.append(p), self.feats.append(f), self.labels.append(lab)
            self.jit.append(jit), self.group.append(group)

    def arrays(self, drawing: int, source: int) -> dict:
        n = len(self.labels)
        return {
            "patches": np.array(self.patches, np.uint8).reshape(n, PATCH, PATCH),
            "feats": np.array(self.feats, np.float32).reshape(n, N_FEATS),
            "labels": np.array(self.labels, np.int16),
            "jit": np.array(self.jit, np.int8),
            "group": np.array(self.group, np.int32),
            "drawing": np.full(n, drawing, np.int32),
            "source": np.full(n, source, np.int8),  # 0 page (preprocess), 1 sketch fallback, 2 glyph page
        }


# --------------------------------------------------------------------------- #
# Reject crops
# --------------------------------------------------------------------------- #


def sample_junk_boxes(rng, n: int, junk_mask: np.ndarray, text_mask: np.ndarray, H: float) -> list[np.ndarray]:
    """``n`` random non-text boxes as polygons (BL, BR, TR, TL).

    ~70% are centred on a pixel of ``junk_mask`` (part, bend, dimension graphics), the rest on random
    paper. Boxes are rejected if text lies close to the centre. ``H`` is the text height in pixels.
    """
    hh, ww = text_mask.shape
    dist = cv2.distanceTransform((text_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(junk_mask)
    out: list[np.ndarray] = []
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        h = H * float(np.exp(rng.uniform(np.log(0.35), np.log(1.7))))
        w = h * float(np.exp(rng.uniform(np.log(0.25), np.log(2.2))))
        if len(xs) and rng.random() < 0.7:
            k = int(rng.integers(len(xs)))
            c = np.array([xs[k], ys[k]], float) + rng.normal(0, 0.25 * h, 2)
        else:
            c = np.array([rng.uniform(0, ww), rng.uniform(0, hh)])
        if not (0 <= c[0] < ww and 0 <= c[1] < hh) or dist[int(c[1]), int(c[0])] < 0.6 * max(w, h):
            continue
        a = float(rng.choice([0.0, 0.0, 90.0, rng.uniform(-180, 180)]))
        t = np.radians(a)
        ex = np.array([np.cos(t), np.sin(t)])
        out.append(make_polygon(c, ex, np.array([-ex[1], ex[0]]), w, h))
    return out


def _text_mask(shape, polys) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 255)
    return m


def _add_chars_and_junk(out: _Out, gray, groups, junk_mask, rng, copies: int, junk_ratio: float, ref_h: float):
    """Append char patches for every group (exact copy first, then jittered copies) and reject crops."""
    n_chars = 0
    for gid, (polys, labels) in enumerate(groups):
        for v in range(copies):
            ps = polys if v == 0 else [jitter_polygon(p, rng, JITTER) for p in polys]
            patches, feats = group_crops(gray, ps)
            out.add(patches, feats, labels, 0 if v == 0 else 1, gid)
        n_chars += len(labels)
    tm = _text_mask(gray.shape, [p for polys, _ in groups for p in polys])
    n_junk = int(round(junk_ratio * n_chars * copies))
    boxes = sample_junk_boxes(rng, n_junk, junk_mask, tm, ref_h)
    ref_pool = [p for polys, _ in groups for p in polys]
    for j, b in enumerate(boxes):
        # Features are relative to a group: give the junk box one real neighbour half of the time.
        group = [b] if (not ref_pool or rng.random() < 0.4) else [b, ref_pool[int(rng.integers(len(ref_pool)))]]
        patches, feats = group_crops(gray, group)
        out.add(patches[:1], feats[:1], [REJECT_INDEX], 2, 10_000 + j)


# --------------------------------------------------------------------------- #
# One drawing -> samples
# --------------------------------------------------------------------------- #


def drawing_samples(index: int, copies: int = 3, junk_ratio: float = 0.3) -> dict:
    """All patches of one synthetic annotated drawing (deterministic in ``index``)."""
    rng = np.random.default_rng([_BASE, index])
    pattern = generate_pattern(np.random.default_rng([_BASE + 1, index]), GeneratorConfig.annotated())
    sketch, photo, info, H, style, cam, lab, plab = augment_pattern(
        pattern, np.random.default_rng([_BASE + 2, index]), return_labels=True)
    sl = SampleLabels("", info, H.tolist(), photo.shape[1], photo.shape[0], style, cam, [index])
    boxes = char_boxes_px(pattern, sl.mm_to_photo_px)
    source = 0
    try:
        pre = preprocess(photo)
        gray = to_gray(pre.page)
        ph, pw = gray.shape
        labmap = cv2.warpPerspective(plab, pre.M, (pw, ph), flags=cv2.INTER_NEAREST)
        boxes = [{**b, "chars": [{**c, "box": project(pre.M, np.array(c["box"])).tolist()} for c in b["chars"]]}
                 for b in boxes]
    except Exception:  # PaperNotFound or a degenerate warp: fall back to the flat sketch
        source = 1
        gray = to_gray(sketch)
        labmap = lab
        boxes = char_boxes_px(pattern, sl.mm_to_sketch_px)
    groups, hs = [], []
    for b in boxes:
        if not b["chars"]:
            continue
        polys = [np.array(c["box"], float) for c in b["chars"]]
        labels = [CHARSET.index(c["char"]) for c in b["chars"] if c["char"] in CHARSET]
        if len(labels) != len(polys):
            continue
        groups.append((polys, labels))
        hs += [box_frame(p)[4] for p in polys]
    out = _Out()
    if groups:
        junk = np.isin(labmap, (1, 2, 3))
        _add_chars_and_junk(out, gray, groups, junk, rng, copies, junk_ratio, float(np.median(hs)))
    return out.arrays(index, source)


# --------------------------------------------------------------------------- #
# Glyph pages rendered straight from handwriting.py
# --------------------------------------------------------------------------- #


def _wobbly(rng, pts: np.ndarray, amp: float) -> np.ndarray:
    n = len(pts)
    if n < 2:
        return pts
    k = max(2, n // 6)
    noise = np.stack([np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.normal(0, amp, k)) for _ in range(2)], 1)
    return pts + noise


def glyph_page(index: int, copies: int = 3, junk_ratio: float = 0.3) -> dict:
    """A page of random strings (rare symbols over-weighted) with junk strokes, ~like a photo of paper."""
    rng = np.random.default_rng([_BASE + 3, index])
    Hpx, Wpx = int(rng.integers(360, 560)), int(rng.integers(480, 760))
    paper = float(rng.uniform(170, 245))
    ink = float(rng.uniform(15, 120))
    img = np.full((Hpx, Wpx), paper, np.float32)
    img += cv2.resize(rng.normal(0, 1, (4, 5)).astype(np.float32), (Wpx, Hpx), interpolation=cv2.INTER_CUBIC) * 4
    height = float(rng.uniform(13, 34))
    thick = float(rng.uniform(1.0, 2.6))
    ink_layer = np.zeros((Hpx, Wpx), np.float32)
    junk = np.zeros((Hpx, Wpx), np.uint8)
    rare = [c for c in CHARSET if not c.isdigit()]

    def draw(layer, pts, th=thick):
        cv2.polylines(layer, [np.round(pts * 16).astype(np.int32)], False, 1.0,
                      max(1, int(round(th))), cv2.LINE_AA, shift=4)

    # junk first, so text can sit on top of nothing (its mask stays text-free by construction)
    for _ in range(int(rng.integers(2, 7))):
        kind = rng.choice(["line", "arrow", "dash", "circle", "arc"])
        layer = np.zeros_like(junk, dtype=np.float32)
        a = rng.uniform([0, 0], [Wpx, Hpx])
        ang = rng.uniform(0, 2 * np.pi)
        d = np.array([np.cos(ang), np.sin(ang)])
        if kind in ("line", "dash"):
            b = a + d * rng.uniform(60, 300)
            if kind == "dash":
                for t in np.arange(0, np.hypot(*(b - a)), 14):
                    draw(layer, np.array([a + d * t, a + d * min(t + 8, np.hypot(*(b - a)))]), thick * 0.8)
            else:
                draw(layer, _wobbly(rng, np.linspace(a, b, 24), 0.6), thick * 0.8)
        elif kind == "arrow":
            for s in arrowhead_strokes(a, d, str(rng.choice(["arrow", "tick", "dot"])), size=float(rng.uniform(8, 16))):
                draw(layer, s, thick * 0.8)
            draw(layer, np.array([a, a - d * rng.uniform(40, 160)]), thick * 0.8)
        elif kind == "circle":
            r = rng.uniform(10, 60)
            t = np.linspace(0, 2 * np.pi * rng.uniform(0.9, 1.05), 60)
            draw(layer, a + r * np.column_stack([np.cos(t), np.sin(t)]))
        else:
            r = rng.uniform(15, 70)
            t = np.linspace(ang, ang + rng.uniform(0.8, 3.0), 40)
            draw(layer, a + r * np.column_stack([np.cos(t), np.sin(t)]))
        ink_layer = np.maximum(ink_layer, layer)
        junk |= (cv2.dilate(layer, np.ones((3, 3), np.uint8)) > 0.2).astype(np.uint8)

    groups, polys_all = [], []
    occupied = np.zeros((Hpx, Wpx), np.uint8)
    for _ in range(int(rng.integers(3, 7))):
        n = int(rng.integers(1, 7))
        text = "".join(str(rng.choice(rare)) if rng.random() < 0.5 else str(rng.integers(0, 10)) for _ in range(n))
        rot = float(rng.choice([0.0, 0.0, 90.0, 90.0, rng.uniform(-10, 10), 180 + rng.uniform(-10, 10) if False else 0.0]))
        hand = sample_hand(rng)
        anchor = rng.uniform([60, 60], [Wpx - 60, Hpx - 60])
        lay = layout_text(text, anchor * [1, -1], height, rot, hand)
        polys = [c.polygon * [1, -1] for c in lay.chars]
        rect = lay.rect * [1, -1]
        if rect.min() < 3 or (rect[:, 0] > Wpx - 3).any() or (rect[:, 1] > Hpx - 3).any():
            continue
        m = _text_mask(occupied.shape, [rect])
        if (m & occupied).any():
            continue
        occupied |= m
        layer = np.zeros_like(ink_layer)
        for ch in lay.chars:
            for s in ch.strokes:
                draw(layer, _wobbly(rng, s * [1, -1], 0.012 * height))
        ink_layer = np.maximum(ink_layer, layer)
        groups.append((polys, [CHARSET.index(c.char) for c in lay.chars]))
        polys_all += polys
    img = paper - (paper - ink) * np.clip(ink_layer, 0, 1) * float(rng.uniform(0.7, 1.0))
    # light, blur, noise, JPEG
    xx, yy = np.meshgrid(np.linspace(-1, 1, Wpx), np.linspace(-1, 1, Hpx))
    g = rng.uniform(0, 0.25)
    img *= 1 + g * (xx * np.cos(a0 := rng.uniform(0, 6.28)) + yy * np.sin(a0)) * 0.5
    sigma = float(rng.uniform(0.3, 1.3))
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.normal(0, rng.uniform(1, 5), img.shape)
    ok, buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 96))])
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    out = _Out()
    if groups:
        _add_chars_and_junk(out, gray, groups, junk > 0, rng, copies, junk_ratio, height)
    return out.arrays(index, 2)


# --------------------------------------------------------------------------- #
# Building and caching
# --------------------------------------------------------------------------- #


def _work(args):
    kind, index, copies, junk_ratio = args
    try:
        return (glyph_page if kind == "glyph" else drawing_samples)(index, copies, junk_ratio)
    except Exception as e:  # keep going; the failure is counted
        return {"error": f"{kind} {index}: {type(e).__name__}: {e}"}


def build_split(split: str, n_drawings: int, n_glyph_pages: int = 0, copies: int = 3, junk_ratio: float = 0.3,
                workers: int | None = None, verbose: bool = True) -> dict:
    """Build one split. Returns the concatenated arrays plus ``stats``."""
    idx = split_indices(split, max(n_drawings, n_glyph_pages))
    jobs = [("drawing", i, copies, junk_ratio) for i in idx[:n_drawings]]
    jobs += [("glyph", i, copies, junk_ratio) for i in idx[:n_glyph_pages]]
    t0 = time.time()
    if workers == 1:
        results = [_work(j) for j in jobs]
    else:
        with Pool(workers or max(1, (__import__("os").cpu_count() or 2) - 1)) as pool:
            results = list(pool.imap(_work, jobs, chunksize=2))
    errors = [r["error"] for r in results if "error" in r]
    good = [r for r in results if "error" not in r and len(r["labels"])]
    data = {k: np.concatenate([r[k] for r in good]) for k in good[0]} if good else {}
    drawings_src = [int(r["source"][0]) for r in good]
    stats = {
        "split": split, "drawings": n_drawings, "glyph_pages": n_glyph_pages, "samples": int(len(data.get("labels", []))),
        "fallback_to_sketch": int(sum(s == 1 for s in drawings_src)),
        "preprocess_ok": int(sum(s == 0 for s in drawings_src)),
        "errors": len(errors), "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print(stats, flush=True)
        for e in errors[:5]:
            print("  error:", e)
    data["stats"] = stats
    return data


def save_cache(path: str | Path, data: dict) -> None:
    import json

    d = {k: v for k, v in data.items() if k != "stats"}
    d["stats_json"] = np.array(json.dumps(data["stats"]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)


def load_cache(path: str | Path) -> dict:
    import json

    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "stats_json"}
    d["stats"] = json.loads(str(z["stats_json"]))
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the character dataset cache (data/cache/chars_*.npz).")
    ap.add_argument("--train-drawings", type=int, default=500)
    ap.add_argument("--val-drawings", type=int, default=60)
    ap.add_argument("--test-drawings", type=int, default=150)
    ap.add_argument("--glyph-pages", type=int, default=300, help="glyph pages for train (val/test get a fifth of it)")
    ap.add_argument("--copies", type=int, default=3, help="crops per box: 1 exact + (copies-1) jittered")
    ap.add_argument("--junk-ratio", type=float, default=0.3, help="reject crops per character crop")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="data/cache")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    args = ap.parse_args(argv)
    n = {"train": (args.train_drawings, args.glyph_pages), "val": (args.val_drawings, args.glyph_pages // 5),
         "test": (args.test_drawings, args.glyph_pages // 5)}
    for split in args.splits:
        data = build_split(split, n[split][0], n[split][1], args.copies, args.junk_ratio, args.workers)
        save_cache(Path(args.out) / f"chars_{split}.npz", data)


if __name__ == "__main__":
    main()
