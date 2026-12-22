"""The WP10 -> WP11 contract (sketch2cad.dimensions)."""

import numpy as np
import pytest

from sketch2cad.annotate.associate import ReadAnnotation
from sketch2cad.dimensions import DimensionInput, from_ground_truth, from_read_annotations


def test_roundtrip_and_validation():
    d = DimensionInput("x", "length", 37.5, {"type": "part"}, "hard", 1.0, "user", "pattern_mm")
    assert DimensionInput.from_dict(d.to_dict()) == d
    with pytest.raises(ValueError):
        DimensionInput("x", "length", 1.0, {}, "maybe", 1.0, "user", "pattern_mm")
    with pytest.raises(ValueError):
        DimensionInput("x", "length", 1.0, {}, "hard", 1.5, "user", "pattern_mm")


def _ra(**kw):
    base = dict(text="37.5", value=37.5, kind="length", bbox=(0, 0, 1, 1),
                target={"type": "distance", "a": {"boundary_segment": 0}, "b": {"hole": 0}, "axis": "x"},
                confidence=0.9, status="ok", parse_status="ok")
    base.update(kw)
    return ReadAnnotation(**base)


def test_read_annotations_reliability():
    ok = _ra()
    amb = _ra(value=None, parse_status="ambiguous",
              alternatives=[{"value": 37.5, "text": "37.5"}, {"value": 375.0, "text": "375"}])
    unassigned = _ra(status="unassigned", target=None)
    unreadable = _ra(value=None, parse_status="unreadable")
    inputs, rejected = from_read_annotations([ok, amb, unassigned, unreadable])
    assert [i.reliability for i in inputs] == ["hard", "candidate"]
    assert inputs[1].value == 37.5 and inputs[1].alternatives == [375.0]
    assert rejected == [unassigned, unreadable]
    assert all(i.frame == "page_px" and i.source == "wp10" for i in inputs)


def test_ground_truth_inputs_have_anchors():
    from sketch2cad.synthetic import GeneratorConfig, generate_pattern

    pattern = generate_pattern(np.random.default_rng([1000, 3]), GeneratorConfig.annotated())
    dims = from_ground_truth(pattern)
    assert len(dims) == len(pattern.annotations) > 0
    assert all(d.reliability == "hard" and d.frame == "pattern_mm" for d in dims)
    for d in dims:
        if d.target["type"] == "distance":
            assert d.anchors["a"] and d.anchors["b"]
        assert DimensionInput.from_dict(d.to_dict()) == d
