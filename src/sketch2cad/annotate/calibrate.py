"""Confidence calibration of a :class:`~sketch2cad.annotate.associate.ReadAnnotation` (WP10 round 2).

The raw confidence is ``parse confidence x association confidence``. Two stages are not probabilities
of being right: the character network is over-confident in the middle and the association score is a
heuristic. The map here is a monotone (isotonic) function from raw confidence to the observed share of
fully correct annotations (kind, value and target right), fitted by pool-adjacent-violators on the
*tuning* seeds 1000-1099 of the synthetic benchmark at level 3 (end to end) and stored as knots.

It is a calibration on synthetic drawings; on real sketches it will need refitting. Reading and
association confidences (``parse_confidence``, ``assoc_confidence``) are left raw.
"""

from __future__ import annotations

import numpy as np

# (raw confidence, calibrated probability) knots, piecewise linear, monotone non-decreasing.
# Fitted by ``python -m sketch2cad.annotate.calibrate`` on seeds 1000-1039 (see docs/annotate_round2.md).
KNOTS: list[tuple[float, float]] = [(0.0, 0.0), (0.0022, 0.0), (0.3348, 0.2273), (0.5921, 0.875), (0.8542, 0.9091), (1.0, 0.9091)]


def fit_isotonic(conf, correct, min_block: int = 12) -> list[tuple[float, float]]:
    """Monotone calibration knots: pool-adjacent-violators, then blocks smaller than ``min_block`` points
    are merged with their nearer neighbour (tiny blocks are noise at these sample sizes). Knots sit at the
    mean confidence of each block; the ends are pinned at 0 and 1."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    order = np.argsort(conf, kind="stable")
    c, y = conf[order], correct[order]
    blocks: list[list[float]] = []  # [sum conf, sum y, n]
    for ci, yi in zip(c, y):
        blocks.append([float(ci), float(yi), 1.0])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
            b2, b1 = blocks.pop(), blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2] + b2[2]])
    while len(blocks) > 1 and min(b[2] for b in blocks) < min_block:
        k = int(np.argmin([b[2] for b in blocks]))
        nb = k - 1 if k == len(blocks) - 1 else (k + 1 if k == 0 else (k - 1 if blocks[k - 1][2] <= blocks[k + 1][2] else k + 1))
        a, b = sorted((k, nb))
        merged = [blocks[a][0] + blocks[b][0], blocks[a][1] + blocks[b][1], blocks[a][2] + blocks[b][2]]
        blocks[a:b + 1] = [merged]
        # merging can break monotonicity: pool again
        i = 1
        while i < len(blocks):
            if blocks[i - 1][1] / blocks[i - 1][2] >= blocks[i][1] / blocks[i][2]:
                blocks[i - 1:i + 1] = [[blocks[i - 1][0] + blocks[i][0], blocks[i - 1][1] + blocks[i][1], blocks[i - 1][2] + blocks[i][2]]]
                i = max(i - 1, 1)
            else:
                i += 1
    knots = [(b[0] / b[2], b[1] / b[2]) for b in blocks]
    ys = np.maximum.accumulate([k[1] for k in knots])
    knots = [(k[0], float(y_)) for k, y_ in zip(knots, ys)]
    return [(0.0, 0.0)] + knots + [(1.0, knots[-1][1] if knots else 1.0)]


def apply(conf: float, knots: list[tuple[float, float]] | None = None) -> float:
    k = knots if knots is not None else KNOTS
    xs = [a for a, _ in k]
    ys = [b for _, b in k]
    return float(np.interp(min(max(conf, 0.0), 1.0), xs, ys))


def reliability(conf, correct, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001)) -> list[tuple[float, float, float, int]]:
    """(bin low, mean confidence, accuracy, n) per bin, and the expected calibration error as the last tuple's
    first element sentinel is not used: use :func:`ece`."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        out.append((lo, float(conf[m].mean()) if m.any() else 0.0, float(correct[m].mean()) if m.any() else 0.0, int(m.sum())))
    return out


def ece(conf, correct, bins: int = 10) -> float:
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    if len(conf) == 0:
        return 0.0
    edges = np.linspace(0, 1.0001, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            tot += m.sum() / len(conf) * abs(conf[m].mean() - correct[m].mean())
    return float(tot)


def main() -> None:  # pragma: no cover - fitting script
    import pickle
    import sys

    rows = pickle.load(open(sys.argv[1], "rb"))
    rows = [r for r in rows if r.get("found") and "conf" in r]
    conf = [r["conf"] for r in rows]
    correct = [r["correct"] for r in rows]
    knots = fit_isotonic(conf, correct)
    print("n", len(rows), "ECE before", round(ece(conf, correct), 3))
    print("KNOTS =", [(round(a, 4), round(b, 4)) for a, b in knots])
    print("ECE after (in sample)", round(ece([apply(c, knots) for c in conf], correct), 3))


if __name__ == "__main__":  # pragma: no cover
    main()
