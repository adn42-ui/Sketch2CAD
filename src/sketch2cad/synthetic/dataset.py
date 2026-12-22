"""Write samples (PNG, DXF, JSON, render info) and whole datasets.

Command line::

    python -m sketch2cad.synthetic --n 100 --out data/synthetic/clean --seed 0
    python -m sketch2cad.synthetic --shapes varied --n 100 --out data/synthetic/varied

See ``generator`` for the placement rules.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..dxf_export import save_dxf
from ..geometry import FlatPattern
from ..render import render
from .config import GeneratorConfig
from .generator import generate_pattern

GENERATOR_NAME = "sketch2cad.synthetic"
GENERATOR_VERSION = "0.1"


def save_sample(pattern: FlatPattern, out_dir: str | Path, name: str, px_per_mm: float = 4.0) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img, info = render(pattern, px_per_mm=px_per_mm)
    cv2.imwrite(str(out / f"{name}.png"), img)
    info.save(out / f"{name}.render.json")
    save_dxf(pattern, out / f"{name}.dxf")
    pattern.to_json(out / f"{name}.json")


def generate_dataset(
    n: int,
    out_dir: str | Path,
    seed: int = 0,
    px_per_mm: float = 4.0,
    config: GeneratorConfig | None = None,
) -> Path:
    """Write ``n`` samples plus an ``index.csv`` summary. Returns the index path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "width_mm", "height_mm", "thickness_mm", "holes", "slots", "bends"])
        for i in range(n):
            rng = np.random.default_rng([seed, i])  # each sample reproducible on its own
            pattern = generate_pattern(rng, config)
            pattern.metadata = {
                **pattern.metadata,
                "generator": GENERATOR_NAME,
                "generator_version": GENERATOR_VERSION,
                "seed": seed,
                "index": i,
            }
            problems = pattern.validate()
            if problems:  # should never happen; fail loudly rather than write bad labels
                raise RuntimeError(f"sample {i} is invalid: {problems}")
            name = f"flat_{seed:04d}_{i:06d}"
            save_sample(pattern, out, name, px_per_mm)
            pts = pattern.boundary.ordered_points()
            width = max(p.x for p in pts) - min(p.x for p in pts)
            height = max(p.y for p in pts) - min(p.y for p in pts)
            writer.writerow([name, width, height, pattern.thickness, len(pattern.holes),
                             len(pattern.cutouts), len(pattern.bends)])
    return index_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sheet-metal flat patterns.")
    parser.add_argument("--n", type=int, default=100, help="number of samples")
    parser.add_argument("--out", default="data/synthetic/clean", help="output folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--px-per-mm", type=float, default=4.0, help="image resolution")
    parser.add_argument(
        "--shapes",
        choices=["classic", "varied"],
        default="classic",
        help="classic: rectangles only; varied: L/T/U, notches, tabs, chamfers, fillets, rectangular cutouts",
    )
    parser.add_argument(
        "--annotations",
        action="store_true",
        help="add hand-drafted dimensions, callouts and bend notes to the ground truth (schema 0.2)",
    )
    args = parser.parse_args(argv)
    config = GeneratorConfig.varied() if args.shapes == "varied" else None
    if args.annotations:
        config = replace(config or GeneratorConfig(), annotations=True)
    index = generate_dataset(args.n, args.out, args.seed, args.px_per_mm, config)
    print(f"wrote {args.n} samples to {Path(args.out).resolve()} (summary: {index.name})")

