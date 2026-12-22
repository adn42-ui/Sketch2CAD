"""Pattern generation: the classic rectangle generator and the varied one.

``generate_pattern`` dispatches on the config. With the default
``GeneratorConfig`` it runs the original rectangle-only code unchanged, so
seeded benchmarks keep producing identical patterns. Any opt-in setting
(``GeneratorConfig.varied()``) switches to the outline-based generator below.

Varied generator, in order (each step draws from the same ``rng``):

1. pick an outline family and build a rectilinear polygon (``outlines.py``),
   then round or chamfer its convex corners;
2. place bends: all on one axis, each a single horizontal/vertical chord from
   boundary to boundary that crosses only straight vertical (resp. horizontal)
   edges, stays ``2.5 t + R`` away from every other edge, corner and arc, and
   leaves the part in exactly two points. A bend with no valid position is
   dropped, so a part may get fewer bends;
3. place slots, rectangular cutouts and round holes by random search, keeping
   max(2 t, 2 mm) from the boundary and from each other and 2.5 t + R from
   bends (see ``layout._OutlineLayout``).
"""

from __future__ import annotations

import numpy as np

from ..geometry import BendLine, FlatPattern, Hole, Line, Point, rectangle
from .config import GeneratorConfig
from .features import obround_slot, rounded_rect
from .layout import _Layout, _OutlineLayout, _snap
from .outlines import _weighted_choice, apply_corners, bbox_size, build_outline


def _generate_classic(rng: np.random.Generator, cfg: GeneratorConfig) -> FlatPattern:
    """The original rectangle-only generator. Its random draws must never change."""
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


def _crossings(boundary, c: float, horizontal: bool, clear: float):
    """Crossing coordinates of the bend line at ``c``, or None if it is not allowed.

    Only straight edges perpendicular to the bend may be crossed; any other
    segment (parallel edges, chamfers, arcs) forbids positions within ``clear``
    of its extent.
    """
    hits: list[float] = []
    for seg in boundary.segments:
        if isinstance(seg, Line):
            along = (seg.start.x, seg.end.x) if horizontal else (seg.start.y, seg.end.y)  # runs along the bend
            across = (seg.start.y, seg.end.y) if horizontal else (seg.start.x, seg.end.x)
            if abs(across[0] - across[1]) > 1e-9:
                # Edge crossed by the bend line (it is perpendicular to the bend direction).
                lo, hi = min(across), max(across)
                if abs(along[0] - along[1]) <= 1e-9:
                    if lo - clear < c < hi + clear and not lo + clear <= c <= hi - clear:
                        return None  # too close to this edge's end
                    if lo < c < hi:
                        hits.append(along[0])
                    continue
                if lo - clear < c < hi + clear:  # oblique chamfer
                    return None
                continue
            lo, hi = across[0], across[0]
            if lo - clear < c < hi + clear:  # parallel to the bend, too close
                return None
        else:
            pts = seg.sample(24)
            vals = [(p.y if horizontal else p.x) for p in pts]
            if min(vals) - clear < c < max(vals) + clear:
                return None
    if len(hits) != 2:
        return None
    return sorted(hits)


def _place_bends(rng, cfg: GeneratorConfig, boundary, bbox: tuple[float, float], thickness: float,
                 inner_radius: float, layout: _OutlineLayout) -> list[BendLine]:
    g = cfg.grid_mm
    bends: list[BendLine] = []
    horizontal = bool(rng.random() < 0.5)
    span = bbox[1] if horizontal else bbox[0]
    min_flange = max(8.0, 4 * thickness)
    max_flange = 0.45 * span
    clear = layout.bend_clear
    if max_flange <= min_flange:
        return bends
    chosen: list[float] = []
    for near_side in (True, False):
        if rng.random() >= cfg.bend_side_probability:
            continue
        direction = "up" if rng.random() < 0.7 else "down"
        angle = float(rng.choice([90.0, 90.0, 90.0, 45.0, 135.0]))
        for _ in range(8):
            flange = _snap(rng.uniform(min_flange, max_flange), g)
            pos = flange if near_side else span - flange
            if any(abs(pos - other) < max(min_flange, 2 * clear) for other in chosen):
                continue
            hits = _crossings(boundary, pos, horizontal, clear)
            if hits is None or hits[1] - hits[0] < 10.0:
                continue
            chosen.append(pos)
            if horizontal:
                start, end = Point(hits[0], pos), Point(hits[1], pos)
                layout.bend_bands.append((hits[0], pos, hits[1], pos))
            else:
                start, end = Point(pos, hits[0]), Point(pos, hits[1])
                layout.bend_bands.append((pos, hits[0], pos, hits[1]))
            bends.append(BendLine(start, end, direction, angle, inner_radius))
            break
    return bends


def _generate_varied(rng: np.random.Generator, cfg: GeneratorConfig) -> FlatPattern:
    cfg.validate_shapes()
    g = cfg.grid_mm
    family = _weighted_choice(rng, cfg.shapes)

    width = _snap(rng.uniform(*cfg.width_range), g)
    height = _snap(rng.uniform(*cfg.height_range), g)
    thickness = float(rng.choice(cfg.thicknesses))
    inner_radius = float(thickness * rng.choice([1.0, 1.5, 2.0]))

    verts = build_outline(rng, family, width, height, g)
    boundary = apply_corners(rng, verts, cfg.corner_styles)
    bw, bh = bbox_size(verts)

    layout = _OutlineLayout(
        boundary,
        edge_clear=max(2 * thickness, 2.0),
        bend_clear=2.5 * thickness + inner_radius,
    )
    bends = _place_bends(rng, cfg, boundary, (bw, bh), thickness, inner_radius, layout)

    cutouts = []
    for _ in range(int(rng.integers(0, cfg.max_slots + 1))):
        slot_w = _snap(rng.uniform(3.0, 10.0), g)
        slot_l = _snap(rng.uniform(2.5 * slot_w, max(2.5 * slot_w, min(40.0, 0.4 * min(bw, bh)))), g)
        vertical = bool(rng.random() < 0.5)
        half_x, half_y = (slot_w / 2, slot_l / 2) if vertical else (slot_l / 2, slot_w / 2)
        for _ in range(cfg.placement_tries):
            c = Point(_snap(rng.uniform(0, bw), g), _snap(rng.uniform(0, bh), g))
            r = (c.x - half_x, c.y - half_y, c.x + half_x, c.y + half_y)
            if layout.fits_rect(r):
                layout.placed.append(r)
                cutouts.append(obround_slot(c, slot_l, slot_w, vertical))
                break

    for _ in range(int(rng.integers(0, cfg.max_rect_cutouts + 1))):
        cw = _snap(rng.uniform(6.0, max(6.0, min(40.0, 0.4 * bw))), g)
        ch = _snap(rng.uniform(6.0, max(6.0, min(30.0, 0.4 * bh))), g)
        radii = [r for r in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0) if r <= 0.4 * min(cw, ch)]
        radius = float(rng.choice(radii)) if radii and rng.random() < 0.5 else 0.0
        for _ in range(cfg.placement_tries):
            c = Point(_snap(rng.uniform(0, bw), g), _snap(rng.uniform(0, bh), g))
            r = (c.x - cw / 2, c.y - ch / 2, c.x + cw / 2, c.y + ch / 2)
            if layout.fits_rect(r):
                layout.placed.append(r)
                cutouts.append(rounded_rect(*r, radius=radius))
                break

    holes: list[Hole] = []
    diameters = [d for d in cfg.hole_diameters if d <= min(bw, bh) / 4]
    for _ in range(int(rng.integers(0, cfg.max_holes + 1))):
        if not diameters:
            break
        d = float(rng.choice(diameters))
        for _ in range(cfg.placement_tries):
            c = Point(_snap(rng.uniform(0, bw), g), _snap(rng.uniform(0, bh), g))
            if layout.fits_circle(c, d / 2):
                layout.placed.append((c.x - d / 2, c.y - d / 2, c.x + d / 2, c.y + d / 2))
                holes.append(Hole(c, d))
                break

    return FlatPattern(
        boundary=boundary,
        thickness=thickness,
        holes=holes,
        cutouts=cutouts,
        bends=bends,
        material=str(rng.choice(cfg.materials)),
        metadata={"shape": family},
    )


def generate_pattern(rng: np.random.Generator, config: GeneratorConfig | None = None) -> FlatPattern:
    """One random flat pattern with flanges, slots, holes (and, if enabled, other outlines)."""
    cfg = config or GeneratorConfig()
    pattern = _generate_classic(rng, cfg) if cfg.is_classic() else _generate_varied(rng, cfg)
    if cfg.annotations:
        # A separate stream, seeded from the caller's rng only now (after every geometry draw), so the
        # part itself is identical with annotations on or off.
        from .annotate import annotate_pattern

        seed = [int(v) for v in rng.integers(0, 2**31 - 1, size=3)]
        annotate_pattern(pattern, np.random.default_rng(seed + [7]), cfg)
    return pattern
