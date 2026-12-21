"""The stricter FlatPattern.validate() checks: self-intersection, nesting, bends through gaps."""

from sketch2cad.geometry import BendLine, FlatPattern, Hole, Line, Loop, Point, rectangle
from sketch2cad.synthetic import rounded_rect


def poly(*pts) -> Loop:
    P = [Point(*p) for p in pts]
    return Loop([Line(P[i], P[(i + 1) % len(P)]) for i in range(len(P))])


def bend(a, b) -> BendLine:
    return BendLine(Point(*a), Point(*b), "up", 90.0, 1.5)


def test_bowtie_boundary_is_rejected():
    p = FlatPattern(boundary=poly((0, 0), (10, 10), (10, 0), (0, 10)), thickness=1.5)
    assert any("crosses or touches itself" in m for m in p.validate())


def test_simple_polygon_is_accepted():
    assert FlatPattern(boundary=rectangle(50, 30), thickness=1.5).validate() == []


def test_cutout_outside_crossing_or_overlapping():
    base = dict(boundary=rectangle(100, 60), thickness=1.5)
    assert FlatPattern(**base, cutouts=[rounded_rect(10, 10, 30, 30)]).validate() == []
    assert any("outside" in m for m in FlatPattern(**base, cutouts=[rounded_rect(110, 10, 130, 30)]).validate())
    assert any("crosses" in m for m in FlatPattern(**base, cutouts=[rounded_rect(90, 10, 110, 30)]).validate())
    two = FlatPattern(**base, cutouts=[rounded_rect(10, 10, 30, 30), rounded_rect(20, 20, 40, 40)])
    assert any("overlaps cutout" in m for m in two.validate())
    nested = FlatPattern(**base, cutouts=[rounded_rect(10, 10, 50, 50), rounded_rect(20, 20, 30, 30)])
    assert any("nested" in m for m in nested.validate())


def test_hole_overlapping_cutout():
    p = FlatPattern(boundary=rectangle(100, 60), thickness=1.5,
                    cutouts=[rounded_rect(10, 10, 30, 30)], holes=[Hole(Point(31, 20), 4)])
    assert any("overlaps cutout 0" in m for m in p.validate())
    p.holes = [Hole(Point(40, 20), 4)]
    assert p.validate() == []


def test_hole_inside_a_notch_is_rejected():
    l_shape = poly((0, 0), (100, 0), (100, 30), (50, 30), (50, 60), (0, 60))
    p = FlatPattern(boundary=l_shape, thickness=1.5, holes=[Hole(Point(75, 45), 4)])
    assert any("outside" in m for m in p.validate())


def test_bend_must_run_through_the_part():
    l_shape = poly((0, 0), (100, 0), (100, 30), (50, 30), (50, 60), (0, 60))
    through = FlatPattern(boundary=l_shape, thickness=1.5, bends=[bend((0, 45), (50, 45))])
    assert through.validate() == []
    # Endpoints are on the boundary, but the chord leaves the part across the notch.
    across = FlatPattern(boundary=l_shape, thickness=1.5, bends=[bend((0, 30), (100, 30))])
    assert across.validate() != []
    gap = poly((0, 0), (100, 0), (100, 60), (60, 60), (60, 40), (40, 40), (40, 60), (0, 60))  # U with a slot
    leaves = FlatPattern(boundary=gap, thickness=1.5, bends=[bend((0, 50), (100, 50))])
    assert any("bend 0" in m for m in leaves.validate())


def test_bend_through_cutout_or_hole_is_rejected():
    base = dict(boundary=rectangle(100, 60), thickness=1.5)
    cut = FlatPattern(**base, cutouts=[rounded_rect(10, 20, 30, 40)], bends=[bend((0, 30), (100, 30))])
    assert any("crosses the cutout 0" in m for m in cut.validate())
    hole = FlatPattern(**base, holes=[Hole(Point(50, 30), 6)], bends=[bend((0, 30), (100, 30))])
    assert any("crosses hole 0" in m for m in hole.validate())
