"""Generator configuration."""

from __future__ import annotations

from dataclasses import dataclass, field

#: Outline families the varied generator knows about.
OUTLINE_FAMILIES = ("rectangle", "L", "T", "U", "notches", "tabs")
#: Corner treatments for convex outline corners.
CORNER_STYLES = ("sharp", "chamfer", "fillet")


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

    # --- Opt-in shape variety. The defaults reproduce the classic generator exactly. --- #
    #: Outline family -> relative weight (see OUTLINE_FAMILIES).
    shapes: dict[str, float] = field(default_factory=lambda: {"rectangle": 1.0})
    #: Convex-corner treatment -> relative weight (see CORNER_STYLES).
    corner_styles: dict[str, float] = field(default_factory=lambda: {"sharp": 1.0})
    #: Maximum number of rectangular cutouts (optionally with corner radii).
    max_rect_cutouts: int = 0

    # --- Hand-drafted annotations (dimensions, callouts, bend notes). Off by default. --- #
    annotations: bool = False
    #: Per-drawing annotation density is drawn uniformly from this range (0 = width only, 1 = everything).
    annotation_density: tuple[float, float] = (0.0, 1.0)
    #: Chance that a drawing with annotations also carries a "T=" thickness note.
    annotation_thickness_prob: float = 0.5

    def is_classic(self) -> bool:
        """True if this config selects the original rectangle-only generator."""
        return (
            set(self.shapes) == {"rectangle"}
            and set(self.corner_styles) == {"sharp"}
            and self.max_rect_cutouts == 0
        )

    @classmethod
    def varied(cls, **overrides) -> GeneratorConfig:
        """Preset: a mix of outline families (plain rectangles ~25%), corner
        treatments and rectangular cutouts."""
        base = dict(
            shapes={"rectangle": 0.25, "L": 0.15, "T": 0.12, "U": 0.12, "notches": 0.18, "tabs": 0.18},
            corner_styles={"sharp": 0.4, "chamfer": 0.3, "fillet": 0.3},
            max_rect_cutouts=2,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def annotated(cls, **overrides) -> GeneratorConfig:
        """Preset: ``varied()`` shapes plus hand-drafted annotations."""
        return cls.varied(**{"annotations": True, **overrides})

    def validate_shapes(self) -> None:
        for name, table, allowed in (
            ("shapes", self.shapes, OUTLINE_FAMILIES),
            ("corner_styles", self.corner_styles, CORNER_STYLES),
        ):
            unknown = set(table) - set(allowed)
            if unknown:
                raise ValueError(f"unknown {name} {sorted(unknown)}; choose from {allowed}")
            if not table or sum(table.values()) <= 0 or any(v < 0 for v in table.values()):
                raise ValueError(f"{name} needs non-negative weights with a positive sum")
