"""One front door for every benchmark.

    python -m sketch2cad.bench                 # list the benchmarks
    python -m sketch2cad.bench detect --n 50 --seed 1000 --shapes varied

``bench <name> [args]`` runs the named benchmark's own ``main`` with the remaining arguments unchanged. The
benchmarks and their scoring are not touched; each still calls ``evalset.check_seed`` itself, and this
dispatcher checks ``--seed`` once more beforehand, so frozen final-test seeds (>= 900000) stay refused
(the benchmarks without their own check, e.g. ``preprocess``, are covered by this).
"""

from __future__ import annotations

import importlib
import sys

from .evalset import check_seed

#: name -> (module, one-line description)
BENCHMARKS: dict[str, tuple[str, str]] = {
    "detect": ("sketch2cad.bench_detect", "line / hole / slot / bend detection (WP2)"),
    "graph": ("sketch2cad.bench_graph", "planar sketch graph (WP3)"),
    "reconstruct": ("sketch2cad.bench_reconstruct", "reconstruction against ground truth"),
    "solve": ("sketch2cad.bench_solve", "constraint solver (WP11, experimental)"),
    "ink": ("sketch2cad.bench_ink", "ink separation (WP8, experimental)"),
    "annotate": ("sketch2cad.annotate.bench_annotate", "annotation reading and association (WP10, experimental)"),
    "chars": ("sketch2cad.annotate.bench_chars", "character recogniser"),
    "preprocess": ("sketch2cad.bench_preprocess", "page finding and ink mask"),
    "digital": ("sketch2cad.bench_digital", "digital-drawing input vs photos (synthetic)"),
}


def _seed_of(args: list[str]) -> int | None:
    for i, a in enumerate(args):
        if a == "--seed" and i + 1 < len(args):
            return int(args[i + 1])
        if a.startswith("--seed="):
            return int(a.split("=", 1)[1])
    return None


def _usage() -> str:
    lines = ["usage: python -m sketch2cad.bench <name> [benchmark args]", "", "benchmarks:"]
    lines += [f"  {n:<12} {d}" for n, (_, d) in BENCHMARKS.items()]
    lines.append("\nRun `bench <name> --help` for a benchmark's own options.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "list"):
        print(_usage())
        return
    name, rest = argv[0], argv[1:]
    if name not in BENCHMARKS:
        raise SystemExit(f"unknown benchmark {name!r}\n\n{_usage()}")
    seed = _seed_of(rest)
    if seed is not None:
        check_seed(seed, "--final-test" in rest)
    module = importlib.import_module(BENCHMARKS[name][0])
    module.main(rest)


if __name__ == "__main__":
    main()
