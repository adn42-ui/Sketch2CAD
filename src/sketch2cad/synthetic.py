"""Generate random, manufacturable sheet-metal flat patterns.

Each sample is written as four files sharing one name:

* ``<name>.png``          clean black-on-white drawing
* ``<name>.dxf``          the same geometry as CAD
* ``<name>.json``         ground truth (see docs/ground_truth_format.md)
* ``<name>.render.json``  how mm map to pixels in the PNG

Command line::

    python -m sketch2cad.synthetic --n 100 --out data/synthetic/clean --seed 0

Placement follows common sheet-metal design rules of thumb, so the patterns
look like parts a shop would actually make:

* hole/slot edge to part edge   >= max(2 t, 2 mm)
* hole/slot edge to bend line   >= 2.5 t + bend radius
* hole/slot edge to each other  >= max(2 t, 2 mm)

where t is the sheet thickness.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .dxf_export import save_dxf
from .geometry import Arc, BendLine, FlatPattern, Hole, Line, Loop, Point, rectangle
from .render import render

GENERATOR_NAME = "sketch2cad.synthetic"
GENERATOR_VERSION = "0.1"

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass
class GeneratorConfig:
    width_range: tuple[float, float] = (60.0, 300.0)  # mm
    height_range: tuple[float, float] = (40.0, 200.0)
    thicknesses: tuple[float, ...] = (0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
    materials: tuple[str, ...] = ("Mild steel", "Stainless 304", "AL 5052-H32", "Galvanized steel")
    bend_side_probability: float = 0.6  # chance of a flange on each eligible side
    max_holes: int = 6
    hole_diameters: tuple[float, ...] = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 8.0, 10.0, 12.0)
    max_slots: int = 2
    placement_tries: int = 200
    grid_mm: float = 0.5  # sizes and positions are rounded to this, like a real drawing


@dataclass
class _Layout:
    width: float
    height: float
    edge_clear: float
    bend_clear: float
    bend_bands: list[Rect] = field(default_factory=list)
    placed: list[Rect] = field(default_factory=list)

    def fits(self, r: Rect) -> bool:
        x0, y0, x1, y1 = r
        e = self.edge_clear
        if x0 < e or y0 < e or x1 > self.width - e or y1 > self.height - e:
            return False
        if any(_overlaps(r, band, self.bend_clear) for band in self.bend_bands):
            return False
        return not any(_overlaps(r, other, e) for other in self.placed)


def _overlaps(a: Rect, b: Rect, clearance: float) -> bool:
    return not (
        a[2] + clearance <= b[0]
        or b[2] + clearance <= a[0]
        or a[3] + clearance <= b[1]
        or b[3] + clearance <= a[1]
    )


def _snap(value: float, grid: float) -> float:
    return round(value / grid) * grid


def obround_slot(center: Point, length: float, width: float, vertical: bool) -> Loop:
    """A slot with straight sides and round ends (length includes the ends)."""
    r = width / 2
    half = length / 2 - r  # distance from slot center to each end-arc center
    cx, cy = center.x, center.y
    if not vertical:
        left, right = Point(cx - half, cy), Point(cx + half, cy)
        return Loop([
            Line(Point(left.x, cy - r), Point(right.x, cy - r)),
            Arc(right, r, -90, 90),
            Line(Point(right.x, cy + r), Point(left.x, cy + r)),
            Arc(left, r, 90, 270),
        ])
    bottom, top = Point(cx, cy - half), Point(cx, cy + half)
    return Loop([
        Line(Point(cx + r, bottom.y), Point(cx + r, top.y)),
        Arc(top, r, 0, 180),
        Line(Point(cx - r, top.y), Point(cx - r, bottom.y)),
        Arc(bottom, r, 180, 360),
    ])


def generate_pattern(rng: np.random.Generator, config: GeneratorConfig | None = None) -> FlatPattern:
    """One random rectangular flat pattern with flanges, slots and holes."""
    cfg = config or GeneratorConfig()
    g = cfg.grid_mm

    width = _snap(rng.uniform(*cfg.width_range), g)
    height = _snap(rng.uniform(*cfg.height_range), g)
    thickness = float(rng.choice(cfg.thicknesses))
    inner_radius = float(thickness * rng.choice([1.0, 1.5, 2.0]))

    layout = _Layout(
        width=width,
        height=height,
        edge_clear=max(2 * thickness, 2.0),
        bend_clear=2.5 * thickness + inner_radius,
    )

    # --- Bends: flanges along one axis only, so bend lines never cross. ------ #
    bends: list[BendLine] = []
    horizontal = bool(rng.random() < 0.5)  # True: bend lines parallel to x
    span = height if horizontal else width
    min_flange = max(8.0, 4 * thickness)
    max_flange = 0.3 * span
    if max_flange > min_flange:
        for near_side in (True, False):
            if rng.random() >= cfg.bend_side_probability:
                continue
            flange = _snap(rng.uniform(min_flange, max_flange), g)
            pos = flange if near_side else span - flange
            direction = "up" if rng.random() < 0.7 else "down"
            angle = float(rng.choice([90.0, 90.0, 90.0, 45.0, 135.0]))
            if horizontal:
                start, end = Point(0, pos), Point(width, pos)
                layout.bend_bands.append((0, pos, width, pos))
            else:
                start, end = Point(pos, 0), Point(pos, height)
                layout.bend_bands.append((pos, 0, pos, height))
            bends.append(BendLine(start, end, direction, angle, inner_radius))

    # --- Slots ---------------------------------------------------------------- #
    cutouts: list[Loop] = []
    for _ in range(int(rng.integers(0, cfg.max_slots + 1))):
        slot_w = _snap(rng.uniform(3.0, 10.0), g)
        slot_l = _snap(rng.uniform(2.5 * slot_w, max(2.5 * slot_w, min(40.0, 0.4 * min(width, height)))), g)
        vertical = bool(rng.random() < 0.5)
        half_x, half_y = (slot_w / 2, slot_l / 2) if vertical else (slot_l / 2, slot_w / 2)
        for _ in range(cfg.placement_tries):
            c = Point(_snap(rng.uniform(0, width), g), _snap(rng.uniform(0, height), g))
            r = (c.x - half_x, c.y - half_y, c.x + half_x, c.y + half_y)
            if layout.fits(r):
                layout.placed.append(r)
                cutouts.append(obround_slot(c, slot_l, slot_w, vertical))
                break

    # --- Holes ---------------------------------------------------------------- #
    holes: list[Hole] = []
    diameters = [d for d in cfg.hole_diameters if d <= min(width, height) / 4]
    for _ in range(int(rng.integers(0, cfg.max_holes + 1))):
        if not diameters:
            break
        d = float(rng.choice(diameters))
        for _ in range(cfg.placement_tries):
            c = Point(_snap(rng.uniform(0, width), g), _snap(rng.uniform(0, height), g))
            r = (c.x - d / 2, c.y - d / 2, c.x + d / 2, c.y + d / 2)
            if layout.fits(r):
                layout.placed.append(r)
                holes.append(Hole(c, d))
                break

    return FlatPattern(
        boundary=rectangle(width, height),
        thickness=thickness,
        holes=holes,
        cutouts=cutouts,
        bends=bends,
        material=str(rng.choice(cfg.materials)),
    )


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
            x1 = pattern.boundary.segments[1].end
            writer.writerow([name, x1.x, x1.y, pattern.thickness, len(pattern.holes),
                             len(pattern.cutouts), len(pattern.bends)])
    return index_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sheet-metal flat patterns.")
    parser.add_argument("--n", type=int, default=100, help="number of samples")
    parser.add_argument("--out", default="data/synthetic/clean", help="output folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--px-per-mm", type=float, default=4.0, help="image resolution")
    args = parser.parse_args(argv)
    index = generate_dataset(args.n, args.out, args.seed, args.px_per_mm)
    print(f"wrote {args.n} samples to {Path(args.out).resolve()} (summary: {index.name})")


if __name__ == "__main__":
    main()
