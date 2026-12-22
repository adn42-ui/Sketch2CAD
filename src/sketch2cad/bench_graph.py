"""Benchmark the sketch graph on the real front end (photo -> preprocess -> detect -> graph).

For each synthetic sample the pipeline is run end to end and the traced outline is
compared with the ground truth by topology only:

* ``closed``   an outer loop was found;
* ``outer ok`` ... and it has exactly as many edges as the ground-truth boundary;
* ``inner ok`` the number of traced inner loops equals the number of rectangular
  (non-slot) cutouts;
* ``all ok``   both of the above.

It also reports the mean number of dangling edges per drawing and the mean
``build_graph`` time. Detection errors count against the graph here, so this is an
end-to-end number, not a test of ``graph.py`` alone (see ``tests/test_graph.py``).

Command line::

    python -m sketch2cad.bench_graph --n 60 --seed 7300 --shapes varied
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .camera import photograph
from .detect import detect
from .geometry import Arc
from .graph import build_graph
from .preprocess import PaperNotFound, preprocess
from .render import make_render_info
from .sketchify import sketchify
from .synthetic import GeneratorConfig, generate_pattern
from .evalset import check_seed


def run_sample(seed: int, i: int, cfg: GeneratorConfig):
    """Returns (pattern, page, detections, graph, graph_seconds) or None if the page was not found."""
    rng = np.random.default_rng([seed, i])
    pattern = generate_pattern(rng, cfg)
    info = make_render_info(pattern, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, _ = sketchify(pattern, info, rng)
    photo, _, _ = photograph(sketch, rng)
    try:
        result = preprocess(photo)
    except PaperNotFound:
        return None
    det = detect(result.mask)
    t0 = time.perf_counter()
    graph = build_graph(det)
    return pattern, result.page, det, graph, time.perf_counter() - t0


def truth_counts(pattern) -> tuple[int, int]:
    n_outer = len(pattern.boundary.segments)
    n_inner = sum(1 for lp in pattern.cutouts
                  if not (len(lp.segments) == 4 and sum(isinstance(s, Arc) for s in lp.segments) == 2))
    return n_outer, n_inner


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark sketch-graph outline recovery on synthetic photos.")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7300)
    ap.add_argument("--final-test", action="store_true", help="run a frozen final-test block (milestones only; see docs/EVALUATION_LOG.md)")
    ap.add_argument("--shapes", choices=["classic", "varied"], default="varied")
    args = ap.parse_args(argv)
    check_seed(args.seed, args.final_test)
    cfg = GeneratorConfig.varied() if args.shapes == "varied" else GeneratorConfig()

    n_ok = closed = outer_ok = inner_ok = all_ok = dangling = 0
    times = []
    for i in range(args.n):
        r = run_sample(args.seed, i, cfg)
        if r is None:
            continue
        pattern, _, _, g, dt = r
        n_ok += 1
        times.append(dt)
        n_outer, n_inner = truth_counts(pattern)
        c = bool(g.outer)
        o = c and len(g.outer) == n_outer
        n = len(g.inner) == n_inner
        closed += c
        outer_ok += o
        inner_ok += n
        all_ok += o and n
        dangling += len(g.dangling)
    d = max(n_ok, 1)
    print(f"shapes={args.shapes} seed={args.seed} samples={args.n} preprocessed={n_ok}")
    print(f"outer loop closed            {closed / d:6.1%}  ({closed}/{n_ok})")
    print(f"outer loop edge count right  {outer_ok / d:6.1%}  ({outer_ok}/{n_ok})")
    print(f"inner loop count right       {inner_ok / d:6.1%}  ({inner_ok}/{n_ok})")
    print(f"outer and inner both right   {all_ok / d:6.1%}  ({all_ok}/{n_ok})")
    print(f"dangling edges per drawing   {dangling / d:6.2f}")
    print(f"build_graph time             mean {1000 * np.mean(times):.1f} ms, max {1000 * np.max(times):.1f} ms")


if __name__ == "__main__":
    main()
