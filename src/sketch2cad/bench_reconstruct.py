"""End-to-end accuracy: synthetic photo -> DXF geometry, compared in mm.

The true outline width (and with ``--both`` also the height) is given to the
reconstruction, as a user would type it, so every other number measures what
the pipeline recovered by itself.

Reported:

* outline height error (width is given)
* hole centre error, diameter error, and how often the diameter is exactly
  right after rounding to the 0.5 mm grid
* bend line position error
* slot centre / length / width errors
* feature count accuracy, and the share of drawings that come out
  **fully correct**: right number of every feature, every position within
  1 mm, every hole diameter exact, outline within 1 mm

Command line::

    python -m sketch2cad.bench_reconstruct --n 100
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from .camera import photograph
from .detect import detect
from .geometry import Arc, FlatPattern
from .preprocess import PaperNotFound, preprocess
from .reconstruct import ReconstructOptions, reconstruct
from .render import make_render_info
from .sketchify import sketchify
from .synthetic import generate_pattern

POS_TOL = 1.0  # mm, "correct" position


def _extent(p: FlatPattern) -> tuple[float, float]:
    xs = [s.start.x for s in p.boundary.segments]
    ys = [s.start.y for s in p.boundary.segments]
    return max(xs) - min(xs), max(ys) - min(ys)


def _slot_params(loop) -> tuple[float, float, float, float]:
    arcs = [s for s in loop.segments if isinstance(s, Arc)]
    c0, c1 = arcs[0].center, arcs[1].center
    r = arcs[0].radius
    return (c0.x + c1.x) / 2, (c0.y + c1.y) / 2, c0.distance_to(c1) + 2 * r, 2 * r


def _match_points(gt: list[tuple], got: list[tuple], max_d: float = 5.0) -> list[tuple[int, int, float]]:
    pairs = sorted((math.dist(g[:2], q[:2]), i, j) for i, g in enumerate(gt) for j, q in enumerate(got))
    used_g, used_q, out = set(), set(), []
    for d, i, j in pairs:
        if d <= max_d and i not in used_g and j not in used_q:
            used_g.add(i)
            used_q.add(j)
            out.append((i, j, d))
    return out


def score_sample(seed: int, i: int, both: bool = False) -> dict:
    rng = np.random.default_rng([seed, i])
    gt = generate_pattern(rng)
    info = make_render_info(gt, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, style = sketchify(gt, info, rng)
    photo, _, _ = photograph(sketch, rng)
    row = {"ok": False, "ink": style.ink}
    try:
        pre = preprocess(photo)
    except PaperNotFound:
        return row
    width, height = _extent(gt)
    opts = ReconstructOptions(width_mm=width, height_mm=height if both else None, thickness=gt.thickness)
    rec = reconstruct(detect(pre.mask), pre.page.shape, opts)
    if rec.pattern is None:
        return row
    got = rec.pattern
    row["ok"] = True
    gw, gh = _extent(got)
    row["height_err"] = abs(gh - height)

    gh_ = [(h.center.x, h.center.y, h.diameter) for h in gt.holes]
    qh_ = [(h.center.x, h.center.y, h.diameter) for h in got.holes]
    m = _match_points(gh_, qh_)
    row["hole_center_err"] = [d for _, _, d in m]
    row["hole_dia_err"] = [qh_[j][2] - gh_[i][2] for i, j, _ in m]
    row["holes"] = (len(gh_), len(qh_), len(m))

    gs = [_slot_params(c) for c in gt.cutouts]
    qs = [_slot_params(c) for c in got.cutouts]
    ms = _match_points(gs, qs)
    row["slot_center_err"] = [d for _, _, d in ms]
    row["slot_len_err"] = [qs[j][2] - gs[i][2] for i, j, _ in ms]
    row["slot_wid_err"] = [qs[j][3] - gs[i][3] for i, j, _ in ms]
    row["slots"] = (len(gs), len(qs), len(ms))

    def bend_key(b):  # position across the bend: y for horizontal bends, x for vertical
        horiz = abs(b.end.y - b.start.y) < abs(b.end.x - b.start.x)
        return ("h", b.start.y) if horiz else ("v", b.start.x)

    gb = [bend_key(b) for b in gt.bends]
    qb = [bend_key(b) for b in got.bends]
    errs, used = [], set()
    for k, pos in gb:
        cands = [(abs(pos - qpos), j) for j, (qk, qpos) in enumerate(qb) if qk == k and j not in used]
        if cands and min(cands)[0] <= 5.0:
            d, j = min(cands)
            used.add(j)
            errs.append(d)
    row["bend_err"] = errs
    row["bends"] = (len(gb), len(qb), len(errs))

    counts_ok = all(row[k][0] == row[k][1] == row[k][2] for k in ("holes", "slots", "bends"))
    row["counts_ok"] = counts_ok
    row["fully_correct"] = (
        counts_ok
        and row["height_err"] <= POS_TOL
        and all(e <= POS_TOL for e in row["hole_center_err"] + row["slot_center_err"] + row["bend_err"])
        and all(abs(e) < 1e-9 for e in row["hole_dia_err"])
    )
    return row


def summarise(rows: list[dict]) -> str:
    ok = [r for r in rows if r["ok"]]
    out = [f"drawings: {len(rows)}   reconstructed: {len(ok)}"]

    def stat(name, values, unit="mm"):
        v = np.array(values, float)
        if len(v) == 0:
            return f"{name:<22} (none)"
        return (f"{name:<22} mean {np.mean(np.abs(v)):.2f} {unit}   median {np.median(np.abs(v)):.2f}   "
                f"p90 {np.percentile(np.abs(v), 90):.2f}   bias {np.mean(v):+.2f}")

    out.append(stat("outline height error", [r["height_err"] for r in ok]))
    out.append(stat("hole centre error", [e for r in ok for e in r["hole_center_err"]]))
    dia = [e for r in ok for e in r["hole_dia_err"]]
    out.append(stat("hole diameter error", dia))
    if dia:
        out.append(f"{'hole diameter exact':<22} {100 * np.mean(np.abs(dia) < 1e-9):.1f}%")
    out.append(stat("slot centre error", [e for r in ok for e in r["slot_center_err"]]))
    out.append(stat("slot length error", [e for r in ok for e in r["slot_len_err"]]))
    out.append(stat("slot width error", [e for r in ok for e in r["slot_wid_err"]]))
    out.append(stat("bend position error", [e for r in ok for e in r["bend_err"]]))
    for k in ("holes", "slots", "bends"):
        g = sum(r[k][0] for r in ok)
        q = sum(r[k][1] for r in ok)
        m = sum(r[k][2] for r in ok)
        out.append(f"{k:<22} true {g}  found {q}  matched {m}")
    out.append(f"{'feature counts right':<22} {100 * np.mean([r['counts_ok'] for r in ok]):.1f}% of drawings")
    out.append(f"{'fully correct':<22} {100 * np.mean([r['fully_correct'] for r in ok]):.1f}% of drawings "
               f"(counts right, positions within {POS_TOL:g} mm, diameters exact)")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="End-to-end reconstruction accuracy on synthetic photos.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--both", action="store_true", help="give both width and height (default: width only)")
    args = parser.parse_args(argv)
    print(summarise([score_sample(args.seed, i, args.both) for i in range(args.n)]))


if __name__ == "__main__":
    main()
