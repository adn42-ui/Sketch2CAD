"""Benchmark the character recogniser on the held-out test seeds.

    python -m sketch2cad.annotate.bench_chars [--cache data/cache] [--out docs/recognise_baseline.txt]
                                              [--emnist-dir PATH]

Reports overall and per-class accuracy, top confusions, reject-class precision/recall/F1, accuracy by box
jitter (exact GT boxes vs +-15% jittered), accuracy for photo-rectified pages vs sketch-fallback pages,
and CPU inference time. ``--emnist-dir`` evaluates on EMNIST digits if the files are already on disk
(nothing is downloaded).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import load_cache
from .recognise import CHARSET, REJECT_INDEX, CharRecogniser, index_to_label


def predict_probs(rec: CharRecogniser, d: dict, batch: int = 2048) -> np.ndarray:
    out = []
    for i in range(0, len(d["labels"]), batch):
        out.append(rec.predict_proba(d["patches"][i:i + batch], d["feats"][i:i + batch]))
    return np.concatenate(out)


def predict_all(rec: CharRecogniser, d: dict, batch: int = 2048) -> np.ndarray:
    return predict_probs(rec, d, batch).argmax(1)


def load_emnist_digits(root: str | Path, split: str = "test") -> tuple[np.ndarray, np.ndarray] | None:
    """EMNIST/MNIST-style digits from files already on disk, as (N, 28, 28) uint8 upright images + labels.

    Looks for idx files (``emnist-digits-<split>-images-idx3-ubyte`` (.gz); for ``split="test"`` also
    ``t10k-images-idx3-ubyte``) anywhere under ``root``. EMNIST stores images transposed; this undoes it.
    Returns None if no files exist.
    """
    import gzip

    root = Path(root)
    if not root.exists():
        return None

    def read(p: Path) -> bytes:
        return gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()

    cands = [(f"emnist-digits-{split}-images-idx3-ubyte", f"emnist-digits-{split}-labels-idx1-ubyte", True)]
    if split == "test":
        cands.append(("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte", False))
    for stem, lab, transpose in cands:
        for img in list(root.rglob(stem)) + list(root.rglob(stem + ".gz")):
            lp = img.with_name(lab + img.suffix)
            if not lp.exists():
                continue
            ib, lb = read(img), read(lp)
            n = int.from_bytes(ib[4:8], "big")
            x = np.frombuffer(ib, np.uint8, offset=16).reshape(n, 28, 28)
            y = np.frombuffer(lb, np.uint8, offset=8)
            return (x.transpose(0, 2, 1) if transpose else x).copy(), y.copy()
    return None


def emnist_to_crops(x: np.ndarray, rng: np.random.Generator | None = None, jitter: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N, 28, 28) white-on-black digits to recogniser inputs through ``crop_patch`` /
    ``group_features`` (each digit is a one-box group). With ``jitter`` > 0 (training only) each ink box is
    perturbed like an imperfect segmentation (``jitter_polygon``); evaluation uses jitter 0."""
    import cv2

    from .recognise import crop_patch, group_features, jitter_polygon, make_polygon

    patches, feats = [], []
    for img in x:
        paper = (255 - img).astype(np.uint8)  # dark ink on light, like a page
        ys, xs = np.nonzero(img > 60)
        if len(xs) == 0:
            patches.append(np.zeros((32, 32), np.uint8))
            feats.append(np.array([0, 1, 0, 1], np.float32))
            continue
        pad = cv2.copyMakeBorder(paper, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        box = make_polygon(np.array([(xs.min() + xs.max()) / 2 + 8.5, (ys.min() + ys.max()) / 2 + 8.5]),
                           np.array([1.0, 0.0]), np.array([0.0, -1.0]),
                           xs.max() - xs.min() + 3.0, ys.max() - ys.min() + 3.0)
        if jitter > 0 and rng is not None:
            box = jitter_polygon(box, rng, jitter)
        patches.append(crop_patch(pad, box))
        feats.append(group_features([box])[0])
    return np.array(patches), np.array(feats)


def eval_emnist(rec: CharRecogniser, root: str | Path, limit: int = 10000) -> dict | None:
    """Accuracy on the EMNIST digits *test* split (real handwritten digits written on forms; not
    engineering-sketch data). Each digit is cropped to its ink box and run through the same patch
    normalisation as training. Reports all-class accuracy (reject and letters count as errors) and
    digit-only accuracy (argmax restricted to the ten digit classes), per digit, with top confusions."""
    got = load_emnist_digits(root, "test")
    if got is None:
        return None
    x, y = got
    x, y = x[:limit], y[:limit]
    patches, feats = emnist_to_crops(x)
    probs = rec.predict_proba(patches, feats)
    pred = probs.argmax(1)
    pred_d = probs[:, :10].argmax(1)
    conf = Counter((int(a), int(b)) for a, b in zip(y, pred) if a != b)
    return {"n": len(y), "acc": float((pred == y).mean()), "acc_digit_only": float((pred_d == y).mean()),
            "per_digit": [float((pred_d[y == c] == c).mean()) for c in range(10)],
            "per_digit_all": [float((pred[y == c] == c).mean()) for c in range(10)],
            "rejected": int((pred == REJECT_INDEX).sum()), "confusions": conf.most_common(10)}


def report(rec: CharRecogniser, d: dict, emnist_dir: str | None = None) -> str:
    y, jit, src = d["labels"].astype(int), d["jit"], d["source"]
    t0 = time.time()
    probs = predict_probs(rec, d)
    pred = probs.argmax(1)
    infer_ms = (time.time() - t0) / len(y) * 1000
    is_char = y != REJECT_INDEX
    lines = []
    P = lines.append
    st = d["stats"]
    P("Character recogniser baseline")
    P("SECTION A: SYNTHETIC held-out test seeds (our own generator, handwriting.py glyphs; NOT real handwriting).")
    P("SECTION B: EMNIST digits test split (NIST; real digits handwritten on forms; NOT engineering-sketch data,")
    P("            NOT the project owner's handwriting; never used for training or model selection).")
    P("No real engineering-sketch results exist yet.")
    P("")
    P(f"model version {rec.meta['version']}, {rec.meta['parameters']} parameters, trained {rec.meta.get('train_seconds')}s on "
      f"{rec.meta.get('train_samples')} samples")
    P(f"test split: {st['drawings']} drawings + {st['glyph_pages']} glyph pages, {len(y)} crops "
      f"({int(is_char.sum())} characters, {int((~is_char).sum())} reject crops); drawings that fell back from "
      f"preprocess to the flat sketch: {st['fallback_to_sketch']}/{st['drawings']}")
    P("")
    P("== SECTION A: Character accuracy (reject class excluded from the ground truth) ==")
    sel = is_char
    P(f"all characters       {(pred[sel] == y[sel]).mean() * 100:6.2f}%  (n={int(sel.sum())})")
    dg = y < 10
    pd_ = probs[:, :10].argmax(1)
    P(f"digits only, argmax restricted to digit classes  {(pd_[dg] == y[dg]).mean() * 100:6.2f}%  (n={int(dg.sum())}; "
      f"all-class on the same digits {(pred[dg] == y[dg]).mean() * 100:.2f}%)")
    for name, m in (("exact GT boxes", jit == 0), ("jittered +-15% boxes", jit == 1)):
        s = sel & m
        P(f"  {name:22s} {(pred[s] == y[s]).mean() * 100:6.2f}%  (n={int(s.sum())})")
    for name, sc in (("rectified photo pages", 0), ("sketch fallback pages", 1), ("glyph pages (handwriting.py)", 2)):
        s = sel & (src == sc)
        if s.any():
            P(f"  {name:28s} {(pred[s] == y[s]).mean() * 100:6.2f}%  (n={int(s.sum())})")
    s = sel & (src < 2)
    P(f"  drawings only (no glyph pages) {(pred[s] == y[s]).mean() * 100:6.2f}%  (n={int(s.sum())})")
    P("")
    P("== Per-class accuracy ==")
    P("char   n      acc")
    for c in range(REJECT_INDEX):
        s = y == c
        if s.any():
            P(f"{CHARSET[c]!r:6} {int(s.sum()):6d} {(pred[s] == c).mean() * 100:6.2f}%")
    P("")
    P("== Top confusions (true -> predicted, count) ==")
    conf = Counter((int(a), int(b)) for a, b in zip(y[sel], pred[sel]) if a != b)
    for (a, b), n in conf.most_common(12):
        P(f"{CHARSET[a]!r} -> {index_to_label(b)!r}: {n}")
    P("")
    P("== Reject class ('not a character') ==")
    tp = int(((pred == REJECT_INDEX) & (y == REJECT_INDEX)).sum())
    fp = int(((pred == REJECT_INDEX) & (y != REJECT_INDEX)).sum())
    fn = int(((pred != REJECT_INDEX) & (y == REJECT_INDEX)).sum())
    prec, rec_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    P(f"precision {prec:.4f}  recall {rec_:.4f}  F1 {2 * prec * rec_ / max(prec + rec_, 1e-9):.4f}  (tp {tp}, fp {fp}, fn {fn})")
    for name, m in (("exact", jit == 0), ("jittered", jit == 1)):
        P(f"  characters wrongly rejected, {name} boxes: {((pred == REJECT_INDEX) & is_char & m).sum()}/{(is_char & m).sum()}")
    P("")
    P(f"CPU inference: {infer_ms:.3f} ms per crop (batched, {len(y)} crops)")
    if emnist_dir:
        P("")
        r = eval_emnist(rec, emnist_dir)
        P("== SECTION B: EMNIST digits test split (real handwritten digits from forms; not engineering sketches) ==")
        if r is None:
            P(f"no EMNIST idx files found under {emnist_dir}; skipped (nothing is downloaded)")
        else:
            P(f"{r['n']} digits. all-class accuracy {r['acc'] * 100:.2f}%  |  digit-only accuracy "
              f"{r['acc_digit_only'] * 100:.2f}%  |  rejected as not-a-character: {r['rejected']}")
            P("per-digit accuracy (digit-only): " + "  ".join(f"{c}: {a * 100:.1f}%" for c, a in enumerate(r["per_digit"])))
            P("per-digit accuracy (all-class):  " + "  ".join(f"{c}: {a * 100:.1f}%" for c, a in enumerate(r["per_digit_all"])))
            P("top confusions (true -> predicted, all-class): " + ", ".join(
                f"{a}->{index_to_label(b)!r}: {n}" for (a, b), n in r["confusions"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None, help="also write the report here (UTF-8)")
    ap.add_argument("--emnist-dir", default=None)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rec = CharRecogniser.load(args.model)
    text = report(rec, load_cache(Path(args.cache) / "chars_test.npz"), args.emnist_dir)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
