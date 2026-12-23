"""WP11 benchmark: the constraint solver with ground-truth and corrupted dimensions (synthetic ``annotated`` drawings).

Everything here is SYNTHETIC. Dimensions come from the ground truth (``dimensions.from_ground_truth``), so
the (b) numbers are an UPPER BOUND for what any dimension reader could achieve, not end-to-end accuracy. No real
sketch is involved. Seeds >= 900000 are the frozen final test and are refused (``evalset.check_seed``).

Two front ends feed the same reconstruction and solver:

* ``--front photo`` (default): the full chain, ``annotated`` generator -> sketch -> photo -> preprocess ->
  ``detect(separate=True)`` -> ``reconstruct``. Detection errors (missed holes, lost corners) are *not* fixed
  by the solver, so this is the honest "fully correct" number. Slow (detection), so samples are cached with ``--cache``.
* ``--front clean``: the same photo chain but the part is drawn WITHOUT its annotations (as if text/dimension
  ink separation were perfect); the dimensions still come from the ground truth. Isolates WP8 from the solver.
* ``--front gt``: the ground-truth detections with endpoint noise (``bench_reconstruct.gt_detections``). It
  isolates the reconstruction + solver from detection.

Variants per drawing (fully correct = ``bench_reconstruct.score_patterns`` definition, unchanged):

* ``a``   current pipeline, solver off, overall width given (as ``bench_reconstruct`` does);
* ``a0``  current pipeline, solver off, no scale given (A4 fallback), for contrast with ``b``;
* ``b``   solver, ground-truth dimensions, scale from the dimensions (no width given);
* ``bw``  solver, ground-truth dimensions, width also given (apples to apples with ``a``);
* ``c_*`` solver, ground-truth dimensions with one controlled corruption (see ``CORRUPTIONS``);
* ``d``   (experimental, off unless ``--wp10``) WP10's reader output through ``from_read_annotations``.

Pattern-frame ground-truth inputs are aligned to the reconstruction by bounding boxes (``solve.align_by_bbox``);
only correspondence, never a dimension value, enters the alignment.

    python -m sketch2cad.bench_solve --n 100 --seed 7400 [--front gt] [--cache DIR] [--corruptions]
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import pickle
import time
from pathlib import Path

import numpy as np

from .annotations import boundary_vertices
from .bench_detect import config_for
from .bench_reconstruct import _extent, gt_detections, score_patterns
from .camera import photograph
from .detect import detect
from .dimensions import DimensionInput, from_ground_truth
from .evalset import check_seed
from .preprocess import PaperNotFound, preprocess
from .reconstruct import ReconstructOptions, reconstruct
from .render import make_render_info
from .sketchify import sketchify
from .solve import SolveOptions, align_by_bbox
from .synthetic import generate_pattern

CORRUPTIONS = ("noise", "x10", "swap", "drop", "cand_wrong")
# What WP10 actually does wrong (inputs are marked source="wp10" with the misread text); added AFTER the original
# kinds so that the random draws of the original kinds are unchanged. "wp10_clean" is NOT a corruption: every
# dimension is correct but arrives as a WP10 reading (source wp10, text set); it measures what the guard costs.
WP10_CORRUPTIONS = ("decimal_lost", "digit_dropped", "wp10_clean")
ALL_CORRUPTIONS = CORRUPTIONS + WP10_CORRUPTIONS
LENGTH_KINDS = ("length", "diameter", "radius")


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #


def make_front(seed: int, i: int, front: str = "photo", cache: Path | None = None):
    """``(gt, det, page_shape, stroke_px)`` or None."""
    f = cache / f"{front}_{seed}_{i}.pkl" if cache else None
    if f is not None and f.exists():
        return pickle.loads(f.read_bytes())
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng, config_for("annotated"))
    if front == "gt":
        det, shape = gt_detections(gt, rng)
        out = (gt, det, shape, det.stroke_width)
    else:
        render = gt
        if front == "clean":  # the same part drawn without its annotations: perfect ink separation
            render = copy.copy(gt)
            render.annotations = []
        info = make_render_info(render, 4.0, margin_mm=float(rng.uniform(15, 40)))
        sketch, _ = sketchify(render, info, rng)
        photo, _, _ = photograph(sketch, rng)
        try:
            pre = preprocess(photo)
        except PaperNotFound:
            out = None
        else:
            det = detect(pre.mask, separate=(front == "photo"))
            out = (gt, det, pre.page.shape, det.stroke_width)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(out))
    return out


# --------------------------------------------------------------------------- #
# Corruptions (controlled; one per run)
# --------------------------------------------------------------------------- #


def corrupt(dims: list[DimensionInput], kind: str, rng: np.random.Generator):
    """Returns ``(dims', ids)``; ``ids`` are the corrupted inputs (None if no eligible input; "all" for noise)."""
    dims = copy.deepcopy(dims)
    lengths = [d for d in dims if d.kind in LENGTH_KINDS]
    if not lengths:
        return dims, None
    if kind == "noise":  # every length/diameter/radius off by N(0, 0.3 mm): small reading noise
        for d in lengths:
            d.value = max(0.1, round(d.value + float(rng.normal(0, 0.3)), 1))
        return dims, "all"
    d = lengths[int(rng.integers(len(lengths)))]
    if kind == "x10":  # the decimal point lost / misplaced
        d.value *= 10.0
        return dims, [d.id]
    if kind == "drop":
        dims.remove(d)
        return dims, [d.id]
    if kind == "swap":  # two dimensions of different value exchange their targets
        others = [e for e in lengths if e is not d and e.kind == d.kind and abs(e.value - d.value) > 0.15 * d.value]
        if not others:
            return dims, None
        e = others[int(rng.integers(len(others)))]
        d.target, e.target = e.target, d.target
        d.anchors, e.anchors = e.anchors, d.anchors
        return dims, [d.id, e.id]
    if kind == "cand_wrong":  # an ambiguous reading whose best value is wrong; the truth is only an alternative
        d.reliability = "candidate"
        d.alternatives = [d.value]
        d.value = d.value * 10.0 if d.value < 20 else d.value / 10.0
        d.confidence = 0.4
        return dims, [d.id]
    raise ValueError(kind)


def _fmt(v: float) -> str:
    return f"{v:g}"


def _as_wp10(d: DimensionInput, text: str | None = None, value: float | None = None) -> None:
    d.source = "wp10"
    d.confidence = 0.9
    d.text = text if text is not None else _fmt(d.value)
    if value is not None:
        d.value = value


def corrupt_wp10(dims: list[DimensionInput], kind: str, rng: np.random.Generator):
    """The WP10-style misreads. Returns ``(dims', ids)`` like :func:`corrupt` ("all" for ``wp10_clean``)."""
    dims = copy.deepcopy(dims)
    if kind == "wp10_clean":  # nothing is wrong, only the provenance changes
        for d in dims:
            if d.kind in LENGTH_KINDS:
                _as_wp10(d)
        return dims, "all"
    lengths = [d for d in dims if d.kind in LENGTH_KINDS]
    if kind == "decimal_lost":  # 146.5 -> 146 (point and digit lost) or 1465 (point lost); 12.5 -> 12 / 125
        el = [d for d in lengths if abs(d.value - round(d.value)) > 1e-9 and d.value >= 1.0]
        if not el:
            return dims, None
        d = el[int(rng.integers(len(el)))]
        if rng.random() < 0.5:
            _as_wp10(d, str(int(d.value)), float(int(d.value)))
        else:
            t = _fmt(d.value).replace(".", "")
            _as_wp10(d, t, float(t))
        return dims, [d.id]
    if kind == "digit_dropped":  # 149 -> 14 or 19; one digit of the integer part is lost
        el = [d for d in lengths if d.value >= 10 and len(str(int(d.value))) >= 2]
        if not el:
            return dims, None
        d = el[int(rng.integers(len(el)))]
        t = _fmt(d.value)
        digits = [i for i, ch in enumerate(t) if ch.isdigit() and (t.find(".") < 0 or i < t.find("."))]
        i = digits[int(rng.integers(len(digits)))]
        t2 = t[:i] + t[i + 1:]
        if not t2 or t2.startswith(".") or float(t2) <= 0:
            return dims, None
        _as_wp10(d, t2, float(t2))
        return dims, [d.id]
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Running one drawing
# --------------------------------------------------------------------------- #


def _score(gt, rec, stroke) -> dict:
    s = score_patterns(gt, rec.pattern, stroke, rec.px_per_mm, False)
    s["ok"] = True
    return s


def _scale_err(gt, pat) -> float:
    gw, gh = _extent(gt)
    w, h = _extent(pat)
    return max(abs(w - gw) / gw, abs(h - gh) / gh)


def _bend_accuracy(gt, pat) -> tuple[int, int, int]:
    """(bends with a note, direction right, direction and angle right), matched by position."""
    noted = {a.target["index"] for a in gt.annotations if a.kind == "bend_note"}
    n = dr = da = 0
    for i in noted:
        g = gt.bends[i]
        horiz = abs(g.end.y - g.start.y) < abs(g.end.x - g.start.x)
        best = None
        for b in pat.bends:
            bh = abs(b.end.y - b.start.y) < abs(b.end.x - b.start.x)
            if bh != horiz:
                continue
            d = abs((b.start.y if horiz else b.start.x) - (g.start.y if horiz else g.start.x))
            if d <= 5.0 and (best is None or d < best[0]):
                best = (d, b)
        n += 1
        if best is not None:
            dr += best[1].direction == g.direction
            da += best[1].direction == g.direction and abs(best[1].angle - g.angle) < 1e-6
    return n, dr, da


def displacement(a, b) -> float:
    """Largest displacement (mm) of corresponding outline vertices, holes and bend ends; inf if topologies differ."""
    try:
        va, vb = boundary_vertices(a.boundary), boundary_vertices(b.boundary)
    except ValueError:
        return math.inf
    if len(va) != len(vb) or len(a.holes) != len(b.holes) or len(a.bends) != len(b.bends):
        return math.inf
    d = [math.dist((p.x, p.y), (q.x, q.y)) for p, q in zip(va, vb)]
    d += [a_.center.distance_to(b_.center) for a_, b_ in zip(a.holes, b.holes)]
    d += [abs(a_.diameter - b_.diameter) for a_, b_ in zip(a.holes, b.holes)]
    d += [a_.start.distance_to(b_.start) for a_, b_ in zip(a.bends, b.bends)]
    return max(d) if d else 0.0


def run_drawing(sample, rng_seed, solve_opts: SolveOptions | None = None, corruptions: bool = True,
                variants=("a", "a0", "b", "bw")) -> dict:
    gt, det, shape, stroke = sample
    width, _ = _extent(gt)
    row: dict = {"n_dims": len(gt.annotations)}
    base_opts = dict(thickness=gt.thickness)
    t0 = time.perf_counter()
    rec_a = reconstruct(det, shape, ReconstructOptions(width_mm=width, **base_opts))
    rec_a0 = reconstruct(det, shape, ReconstructOptions(**base_opts))
    row["a"] = _score(gt, rec_a, stroke) if rec_a.pattern else {"ok": False}
    row["a0"] = _score(gt, rec_a0, stroke) if rec_a0.pattern else {"ok": False}
    if rec_a.pattern:
        row["a"]["bend"] = _bend_accuracy(gt, rec_a.pattern)
        row["a"]["scale_err"] = _scale_err(gt, rec_a.pattern)
    if rec_a0.pattern:
        row["a0"]["scale_err"] = _scale_err(gt, rec_a0.pattern)
    if rec_a0.pattern is None or rec_a0.used_fallback:
        row["b"] = {"ok": False, "reason": "no graph reconstruction"}
        return row
    align = align_by_bbox(gt, rec_a0.pattern)
    truth = from_ground_truth(gt)
    base_so = solve_opts or SolveOptions()

    def solved(dims, with_width=False):
        # stroke in DRAWN mm (the solver scales it by the fitted k): px per mm of the scale the solver starts from
        ppm = rec_a.px_per_mm if with_width else rec_a0.px_per_mm
        so = dataclasses.replace(base_so, stroke_mm=float(stroke) / ppm)
        o = ReconstructOptions(width_mm=width if with_width else None, solve=True, dimensions=dims,
                               solve_options=so, alignment=None if with_width else align, **base_opts)
        if with_width:  # the model frame is true mm already: align pattern_mm by bounding boxes of a width-given drawing
            o.alignment = align_by_bbox(gt, rec_a.pattern) if rec_a.pattern else None
        return reconstruct(det, shape, o)

    rec_b = solved(truth)
    if rec_b.pattern is not None and rec_b.solve_report is not None and rec_b.solve_report.solved:
        row["b"] = _score(gt, rec_b, stroke)
        row["b"]["scale_err"] = _scale_err(gt, rec_b.pattern)
        row["b"]["bend"] = _bend_accuracy(gt, rec_b.pattern)
        row["b"]["report"] = rec_b.solve_report.to_dict()
        row["b"]["classification"] = rec_b.solve_report.classification()
        row["b"]["statuses"] = [d.status for d in rec_b.solve_report.dims]
    else:
        row["b"] = {"ok": False, "reason": "solver returned the drawn geometry"}
        if rec_b.pattern is not None and rec_b.solve_report is not None:
            row["b"]["warnings"] = rec_b.solve_report.warnings
    if "bw" in variants and rec_a.pattern is not None:
        rec_bw = solved(truth, True)
        if rec_bw.solve_report is not None and rec_bw.solve_report.solved:
            row["bw"] = _score(gt, rec_bw, stroke)
            row["bw"]["bend"] = _bend_accuracy(gt, rec_bw.pattern)
        else:
            row["bw"] = {"ok": False}
    if corruptions and row["b"].get("ok"):
        rng = np.random.default_rng(rng_seed)
        row["c"] = {}
        for kind in ALL_CORRUPTIONS:
            dims, ids = (corrupt_wp10 if kind in WP10_CORRUPTIONS else corrupt)(truth, kind, rng)
            if ids is None:
                continue
            rec_c = solved(dims)
            rep = rec_c.solve_report
            if rec_c.pattern is None or rep is None or not rep.solved:
                row["c"][kind] = {"ok": False}
                continue
            out = _score(gt, rec_c, stroke)
            if ids == "all":
                ids = [d.id for d in dims]
                ref_pat = rec_b.pattern
            else:
                # reference: what the solver gives if it correctly discards the corrupted input(s)
                ref = solved([d for d in truth if d.id not in ids]).pattern
                ref_pat = ref if ref is not None else rec_b.pattern
            if kind == "drop":
                feat_flagged = bool(rep.insufficient.get("free_parameters"))  # reported as unconstrained
                status = "dropped"
            else:
                statuses = [rep.status(i) for i in ids]
                status = statuses[0] if len(statuses) == 1 else "multiple"
                feat_flagged = (any if kind in ("noise", "wp10_clean") else all)(rep.flagged(i) for i in ids)
            out.update(target=ids, status=status, flagged=feat_flagged,
                       displaced=displacement(rec_c.pattern, ref_pat), classification=rep.classification(),
                       warnings=len(rep.warnings))
            if kind == "cand_wrong":
                out["candidate_applied"] = rep.status(ids[0]) == "applied"
            row["c"][kind] = out
    row["time"] = time.perf_counter() - t0
    return row


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _fc(rows, key, all_rows=None) -> str:
    ok = [r[key] for r in rows if r.get(key, {}).get("ok")]
    n_all = sum(1 for r in rows if key in r)
    if not ok:
        return "(none)"
    return (f"{100 * np.mean([o['fully_correct'] for o in ok]):5.1f}% of {len(ok)} reconstructed   "
            f"{100 * sum(o['fully_correct'] for o in ok) / max(n_all, 1):5.1f}% of {n_all} drawings   "
            f"topology {100 * np.mean([o['topology_ok'] for o in ok]):.0f}%  counts {100 * np.mean([o['counts_ok'] for o in ok]):.0f}%")


def summarise(rows: list[dict], label: str = "") -> str:
    out = [f"SYNTHETIC annotated drawings{label}: {len(rows)} drawings (ground-truth dimensions are an UPPER BOUND, not end-to-end accuracy)"]
    names = {"a": "(a)  solver off, width given (current pipeline)",
             "a0": "(a0) solver off, no scale (A4 fallback)",
             "b": "(b)  solver, GT dimensions, scale from dimensions",
             "bw": "(bw) solver, GT dimensions, width also given"}
    for k, nm in names.items():
        out.append(f"fully correct {nm}: {_fc(rows, k)}")
    # same-population comparison: drawings where every variant reconstructed
    both = [r for r in rows if r.get("a", {}).get("ok") and r.get("b", {}).get("ok")]
    if both:
        out.append(f"on the {len(both)} drawings where (a) and (b) both produced a pattern: fully correct "
                   f"(a) {100 * np.mean([r['a']['fully_correct'] for r in both]):.1f}%  "
                   f"(b) {100 * np.mean([r['b']['fully_correct'] for r in both]):.1f}%  "
                   f"improved {sum(r['b']['fully_correct'] and not r['a']['fully_correct'] for r in both)}  "
                   f"regressed {sum(r['a']['fully_correct'] and not r['b']['fully_correct'] for r in both)}")
    for k in ("a0", "b"):
        e = [r[k]["scale_err"] for r in rows if r.get(k, {}).get("ok")]
        if e:
            out.append(f"scale-recovery error ({k}, worst of width/height rel. error): median {100 * np.median(e):.2f}%  "
                       f"p90 {100 * np.percentile(e, 90):.2f}%  within 2%: {100 * np.mean(np.array(e) <= 0.02):.0f}%")
    for k, nm in (("a", "assumed up/90 (a)"), ("b", "from notes (b)")):
        t = [r[k]["bend"] for r in rows if r.get(k, {}).get("ok") and "bend" in r[k]]
        n = sum(x[0] for x in t)
        if n:
            out.append(f"bend notes {nm}: {n} noted bends, direction right {100 * sum(x[1] for x in t) / n:.0f}%, "
                       f"direction+angle right {100 * sum(x[2] for x in t) / n:.0f}%")
    cls: dict[str, int] = {}
    for r in rows:
        for c in r.get("b", {}).get("classification", []):
            cls[c] = cls.get(c, 0) + 1
    if cls:
        out.append("diagnostic classification of (b) drawings (a drawing can have several): "
                   + ", ".join(f"{k} {v}" for k, v in sorted(cls.items())))
    st: dict[str, int] = {}
    for r in rows:
        for s in r.get("b", {}).get("statuses", []):
            st[s] = st.get(s, 0) + 1
    if st:
        out.append("ground-truth dimension outcomes in (b): " + ", ".join(f"{k} {v}" for k, v in sorted(st.items())))
    cr = [r["c"] for r in rows if "c" in r]
    if cr:
        out.append("")
        out.append("corrupted ground-truth dimensions (each run has ONE corruption; clean (b) is the reference)")
        out.append(f"{"corruption":<14}{"n":>4} {'fully correct':>14} {'clean b':>9} {'reported':>9} {'silent':>7} "
                   f"{'distorted>1mm':>14} {'silent+distorted':>17} {'dist>0.4mm':>11} {'silent+d>0.4':>13}")
        for kind in ALL_CORRUPTIONS:
            items = [(r["c"][kind], r["b"]) for r in rows if "c" in r and kind in r["c"] and r["c"][kind].get("ok")]
            if not items:
                continue
            n = len(items)
            fcc = np.mean([c["fully_correct"] for c, _ in items])
            fcb = np.mean([b["fully_correct"] for _, b in items])
            reported = sum(c["flagged"] for c, _ in items)
            dist = sum(c["displaced"] > 1.0 for c, _ in items)
            sil = sum((not c["flagged"]) for c, _ in items)
            sil_d = sum((not c["flagged"]) and c["displaced"] > 1.0 for c, _ in items)
            d4 = sum(c["displaced"] > 0.4 for c, _ in items)
            sd4 = sum((not c["flagged"]) and c["displaced"] > 0.4 for c, _ in items)
            extra = ""
            if kind == "cand_wrong":
                extra = f"   candidate applied as constraint: {sum(c.get('candidate_applied', False) for c, _ in items)}"
            out.append(f"{kind:<14}{n:>4} {100 * fcc:>13.0f}% {100 * fcb:>8.0f}% {100 * reported / n:>8.0f}% "
                       f"{100 * sil / n:>6.0f}% {100 * dist / n:>13.0f}% {100 * sil_d / n:>16.0f}% "
                       f"{100 * d4 / n:>10.0f}% {100 * sd4 / n:>12.0f}%{extra}")
        out.append("reported = the report flags the corrupted input (rejected / conflict / unmatched / candidate use) or, for "
                   "'drop', lists unconstrained parameters; silent = nothing about it in the report;")
        out.append("distorted = some outline vertex, hole, diameter or bend moved > 1 mm relative to the solve that correctly discards the corrupted input(s) (for 'noise': the clean solve). 'noise' "
                   "perturbs every dimension by N(0, 0.3 mm) and is expected to be absorbed (within tolerance).")
    t = [r["time"] for r in rows if "time" in r]
    if t:
        out.append(f"mean time per drawing for all variants (excluding detection): {np.mean(t):.1f} s")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="WP11 constraint-solver benchmark on synthetic annotated drawings.")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--front", choices=("photo", "clean", "gt"), default="photo")
    ap.add_argument("--cache", type=Path, default=None, help="directory for cached detections (speeds re-runs)")
    ap.add_argument("--corruptions", action="store_true")
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--equal-length", action="store_true", help="infer soft equal-length relations (off by default)")
    ap.add_argument("--no-tidy", action="store_true")
    ap.add_argument("--no-guard", action="store_true", help="switch the unreliable-reading guard and its report notice off (the pre-guard baseline)")
    ap.add_argument("--no-half-step", action="store_true", help="guard without the lost-.5 rule")
    args = ap.parse_args(argv)
    check_seed(args.seed, args.final_test)
    so = SolveOptions(equal_length=args.equal_length, tidy_grid_mm=None if args.no_tidy else 0.5,
                      reading_guard=not args.no_guard, half_step_guard=not args.no_half_step)
    rows = []
    for i in range(args.start, args.start + args.n):
        s = make_front(args.seed, i, args.front, args.cache)
        if s is None:
            rows.append({"a": {"ok": False}})
            continue
        rows.append(run_drawing(s, [args.seed, i, 77], so, args.corruptions))
    print(summarise(rows, f" (seed {args.seed}, front {args.front})"))


if __name__ == "__main__":
    main()
