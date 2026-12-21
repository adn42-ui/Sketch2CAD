import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sketch2cad.geometry import (  # noqa: E402
    Arc,
    BendLine,
    FlatPattern,
    Hole,
    Line,
    Loop,
    Point,
    rectangle,
)

EXAMPLE = ROOT / "docs" / "examples" / "bracket_example.json"


def plate(**kwargs) -> FlatPattern:
    return FlatPattern(boundary=rectangle(100, 60), thickness=1.0, **kwargs)


def test_example_file_loads_and_is_valid():
    p = FlatPattern.from_json(EXAMPLE)
    assert p.validate() == []
    assert len(p.holes) == 2 and len(p.bends) == 1 and len(p.cutouts) == 1


def test_json_round_trip():
    p = FlatPattern.from_json(EXAMPLE)
    again = FlatPattern.from_json(p.to_json())
    assert again.to_dict() == p.to_dict()


def test_valid_plate_has_no_problems():
    p = plate(
        holes=[Hole(Point(20, 30), 5)],
        bends=[BendLine(Point(50, 0), Point(50, 60), "down", 90, 1.0)],
    )
    assert p.validate() == []


def test_open_boundary_is_rejected():
    open_loop = Loop([Line(Point(0, 0), Point(10, 0)), Line(Point(10, 0), Point(10, 10))])
    p = FlatPattern(boundary=open_loop, thickness=1.0)
    assert any("not closed" in m for m in p.validate())


def test_reversed_segments_still_form_a_loop():
    a, b, c = Point(0, 0), Point(10, 0), Point(0, 10)
    loop = Loop([Line(a, b), Line(c, b), Line(c, a)])  # middle one stored backwards
    assert len(loop.ordered_points()) == 3


def test_full_circle_is_a_loop():
    circle = Loop([Arc(Point(0, 0), 5, 0, 360)])
    assert circle.contains(Point(1, 1))
    assert not circle.contains(Point(6, 0))


def test_rounded_corner_contains():
    loop = Loop([
        Line(Point(0, 0), Point(20, 0)),
        Line(Point(20, 0), Point(20, 10)),
        Arc(Point(10, 10), 10, 0, 90),
        Line(Point(10, 20), Point(0, 20)),
        Line(Point(0, 20), Point(0, 0)),
    ])
    assert loop.contains(Point(15, 15))      # inside the rounded corner
    assert not loop.contains(Point(19.5, 19.5))  # cut away by the arc


@pytest.mark.parametrize(
    "hole, message",
    [
        (Hole(Point(200, 30), 5), "outside the boundary"),
        (Hole(Point(2, 30), 10), "crosses the boundary"),
        (Hole(Point(20, 30), -1), "diameter must be positive"),
    ],
)
def test_bad_holes(hole, message):
    assert any(message in m for m in plate(holes=[hole]).validate())


def test_overlapping_holes():
    p = plate(holes=[Hole(Point(20, 30), 10), Hole(Point(25, 30), 10)])
    assert any("overlaps hole 0" in m for m in p.validate())


def test_bend_must_touch_boundary():
    p = plate(bends=[BendLine(Point(50, 5), Point(50, 60), "up", 90, 1.0)])
    assert any("start point is not on the boundary" in m for m in p.validate())


def test_bad_bend_values():
    p = plate(bends=[BendLine(Point(50, 0), Point(50, 60), "sideways", 270, -1)])
    problems = " ".join(p.validate())
    assert "direction" in problems and "angle" in problems and "inner_radius" in problems


def test_unknown_schema_version_rejected():
    d = FlatPattern.from_json(EXAMPLE).to_dict()
    d["schema_version"] = "9.9"
    with pytest.raises(ValueError, match="schema_version"):
        FlatPattern.from_dict(d)
