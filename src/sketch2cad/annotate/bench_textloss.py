"""Where is annotation text lost?  (WP8/WP9 diagnostic, synthetic data only.)

For every ground-truth annotation of the annotated synthetic drawings this walks the pipeline and records
the *first* stage that loses it:

separator
  * ``rejected:<tag>``  the drawing is returned unchanged (acceptance rule; tag = where it left)
  * ``as dimension``    the text ink is mostly labelled dimension graphics (text swallowed by a line/ring/leader)
  * ``as cut``          the text ink is mostly labelled part ink
  * ``text, no box``    ink labelled text but no word box covers it (>= 80 % of the character boxes)
  * ``partial box``     a word box covers 30-80 %
line stage
  * ``not read``        a box covers the word but no reading line matches the annotation
reading
  * ``cut wrong``       number of character slots differs from the ground truth
  * ``misread``         same number of slots, argmax string differs
  * ``parse wrong``     argmax string right, final string wrong
  * ``ok``              final string right

It also counts where digits and decimal points are lost (for annotations that are read) and how many
confident wrong readings there are.

    python -m sketch2cad.annotate.bench_textloss --n 60 --seed 1000
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

import cv2
import numpy as np

from ..detect import detect
from ..evalset import check_seed
from ..ink import separate as _sep
from ..ink.classes import TEXT, DIMENSION, CUT
from .bench_annotate import _poly_mask, make_sample, match_predictions, Prediction
from .associate import associate
from .parse import DEFAULT, normalise_text
from .recognise import CharRecogniser
from .textread import read_text


def analyse(rec: CharRecogniser, seed: int, i: int, flags: dict | None = None) -> list[dict]:
    s = make_sample(seed, i)
    if s is None:
        return []
    det = detect(s.mask, separate=True)
    exit_tag = _sep.DEBUG.get("exit", "?")
    cl = det.ink_classes
    boxes = det.text_boxes if cl is not None else []
    shape = s.gray.shape
    bmask = _poly_mask(shape, [b.polygon for b in boxes]) if boxes else np.zeros(shape, bool)
    reads = read_text(rec, s.gray, (s.mask > 0).astype(np.uint8), boxes, DEFAULT) if boxes else []
    ras = associate(reads, s.gt_det, s.gt_graphics, s.mask > 0, True) if reads else []
    preds = [Prediction(ra, r) for r, ra in zip(reads, ras)]
    match_predictions(s, preds)
    by_gt = {p.gt_index: p for p in preds if p.gt_index is not None}
    rows = []
    ink = s.mask > 0
    for gi, a in enumerate(s.pattern.annotations):
        if not s.char_polys[gi]:
            continue
        gm = _poly_mask(shape, s.char_polys[gi])
        area = max(int(gm.sum()), 1)
        cov = float((gm & bmask).sum()) / area
        gink = cv2.dilate(gm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ink
        n_ink = max(int(gink.sum()), 1)
        lab = cl.labels[gink] if cl is not None else np.zeros(0, np.uint8)
        fr = {k: float((lab == v).sum()) / n_ink for k, v in (("f_text", TEXT), ("f_dim", DIMENSION), ("f_cut", CUT))}
        gt_norm = normalise_text(a.text)
        row = {"sample": i, "gt": gi, "kind": a.kind, "text": a.text, "cov": cov, "exit": exit_tag, **fr}
        pr = by_gt.get(gi)
        if exit_tag != "accepted":
            row["stage"] = "rejected:" + exit_tag
        elif pr is None and cov >= 0.8:
            row["stage"] = "not read"
        elif pr is None:
            if cov >= 0.3:
                row["stage"] = "partial box"
            elif fr["f_text"] >= 0.5:
                row["stage"] = "text, no box"
            elif fr["f_dim"] >= fr["f_cut"]:
                row["stage"] = "as dimension"
            else:
                row["stage"] = "as cut"
        else:
            pt = pr.read.parsed
            final = normalise_text(pt.text) if pt.text else ""
            ok = final == gt_norm and pt.kind != "unknown"
            n_gt = len(gt_norm)
            if ok:
                row["stage"] = "ok"
            elif len(pr.read.probs) != n_gt:
                row["stage"] = "cut wrong"
            elif pt.argmax_text != gt_norm:
                row["stage"] = "misread"
            else:
                row["stage"] = "parse wrong"
            row.update(pred=pt.text, argmax=pt.argmax_text, status=pt.status, n_slots=len(pr.read.probs), n_gt=n_gt,
                       conf=pt.confidence, usable=ra_usable(pr))
            row["alt_has_truth"] = any(abs(x.value - a.value) < 1e-6 for x in pt.alternatives)
            row["value_ok"] = pt.value is not None and abs(pt.value - a.value) < 1e-6 and pt.kind == a.kind
        rows.append(row)
    return rows


_REC = None


def _one(args):
    global _REC
    from . import textread as _tr
    for kv in args[2]:
        k, v = kv.split("=")
        setattr(_tr, k, type(getattr(_tr, k))(int(v)) if isinstance(getattr(_tr, k), bool) else float(v))
    if _REC is None:
        _REC = CharRecogniser.load()
    try:
        return analyse(_REC, args[0], args[1])
    except Exception as exc:
        print(f"sample {args[1]}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return []


def ra_usable(pr) -> bool:
    return bool(pr.ra.parse_status == "ok")


ORDER = ["ok", "parse wrong", "misread", "cut wrong", "not read", "partial box", "text, no box", "as dimension", "as cut"]


def report(rows: list[dict], header: str) -> str:
    out = [header, ""]
    n = len(rows)
    c = Counter(r["stage"] for r in rows)
    keys = [k for k in ORDER if k in c] + sorted(k for k in c if k not in ORDER)
    out.append(f"annotations {n}; first stage that loses them (synthetic):")
    for k in keys:
        out.append(f"  {k:<28}{c[k]:>6}  {100 * c[k] / n:5.1f} %")
    out.append("")
    out.append("by kind: " + "; ".join(f"{kd} {sum(r['kind'] == kd for r in rows)}" for kd in ("length", "diameter", "radius", "angle", "note")))
    for kd in sorted({r["kind"] for r in rows}):
        kr = [r for r in rows if r["kind"] == kd]
        ck = Counter(r["stage"] for r in kr)
        out.append(f"  {kd:<10}" + ", ".join(f"{k} {ck[k]}" for k in keys if ck[k]))
    # digit / decimal point loss among the read annotations
    rd = [r for r in rows if "pred" in r]
    out.append("")
    out.append(f"read annotations {len(rd)}; final string right {sum(r['stage'] == 'ok' for r in rd)}")
    dropped = point_lost = dig_wrong = 0
    conf_wrong = conf_dropped = conf_point = 0
    for r in rd:
        if r["stage"] == "ok":
            continue
        g = normalise_text(r["text"])
        p = normalise_text(r["pred"]) if r["pred"] else ""
        gd, pd = sum(ch.isdigit() for ch in g), sum(ch.isdigit() for ch in p)
        confident = r["status"] == "ok"
        if "." in g and "." not in p and gd == pd:
            point_lost += 1
            conf_point += confident
        elif pd < gd:
            dropped += 1
            conf_dropped += confident
        else:
            dig_wrong += 1
        conf_wrong += confident
    out.append(f"  wrong strings: digit(s) dropped {dropped}, decimal point lost (digits all there) {point_lost}, other {dig_wrong}")
    out.append(f"  of the wrong strings, parse status 'ok' (confident): total {conf_wrong}, digits dropped {conf_dropped}, point lost {conf_point}")
    pts = [r for r in rd if "." in normalise_text(r["text"])]
    stc = Counter((r["status"], bool(r.get("value_ok"))) for r in rd)
    out.append("  usable readings (status ok): value right %d, wrong %d; ambiguous: best guess right %d, wrong %d; unreadable %d" % (
        stc[("ok", True)], stc[("ok", False)], stc[("ambiguous", True)], stc[("ambiguous", False)],
        sum(v for (k, _), v in stc.items() if k == "unreadable")))
    out.append(f"  point-bearing texts read {len(pts)}: point lost {sum('.' not in normalise_text(r['pred'] or '') for r in pts)}")
    # character-slot count mismatch detail
    cw = [r for r in rd if r["stage"] == "cut wrong"]
    if cw:
        more = sum(r["n_slots"] > r["n_gt"] for r in cw)
        out.append(f"  cut wrong: more slots than characters {more}, fewer {len(cw) - more}")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Where annotation text is lost (synthetic).")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", action="append", default=[], help="NAME=value override of a textread module constant (switches: 0/1)")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args(argv)
    check_seed(args.seed, False)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_one, [(args.seed, i, args.set) for i in range(args.n)]):
            rows += r
    if args.dump:
        import pickle
        pickle.dump(rows, open(args.dump, "wb"))
    text = report(rows, f"text loss breakdown  seed {args.seed}  n {args.n}  (synthetic)")
    print(text)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
