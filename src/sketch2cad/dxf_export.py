"""Write a FlatPattern to a DXF file.

Layer layout (the usual convention for laser/punch shops):

* ``CUT``        outer boundary, cutouts and holes; continuous lines.
* ``BEND_UP``    bend lines folded toward the viewer; dashed.
* ``BEND_DOWN``  bend lines folded away from the viewer; dashed.
* ``BEND_NOTES`` text next to each bend, e.g. "UP 90° R1.5".
"""

from __future__ import annotations

from pathlib import Path

import ezdxf
from ezdxf.document import Drawing

from .geometry import Arc, FlatPattern, Line, Loop

CUT_LAYER = "CUT"
BEND_LAYERS = {"up": "BEND_UP", "down": "BEND_DOWN"}
NOTES_LAYER = "BEND_NOTES"

#: Header custom properties (read back by dxf_import).
THICKNESS_VAR = "SKETCH2CAD_THICKNESS"
SCHEMA_VAR = "SKETCH2CAD_SCHEMA"


def _add_loop(msp, loop: Loop) -> None:
    for seg in loop.segments:
        if isinstance(seg, Line):
            msp.add_line(seg.start.to_list(), seg.end.to_list(), dxfattribs={"layer": CUT_LAYER})
        elif isinstance(seg, Arc):
            if seg.sweep == 360.0:
                msp.add_circle(seg.center.to_list(), seg.radius, dxfattribs={"layer": CUT_LAYER})
            else:
                msp.add_arc(
                    seg.center.to_list(),
                    seg.radius,
                    seg.start_angle,
                    seg.end_angle,
                    dxfattribs={"layer": CUT_LAYER},
                )


def to_dxf(pattern: FlatPattern, include_notes: bool = True) -> Drawing:
    """Build an in-memory DXF document for the pattern."""
    doc = ezdxf.new("R2010", setup=True)  # setup=True loads standard linetypes
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1  # metric
    # Thickness is not geometry, so keep it in the header for dxf_import.
    doc.header.custom_vars.append(THICKNESS_VAR, repr(float(pattern.thickness)))
    doc.header.custom_vars.append(SCHEMA_VAR, str(pattern.schema_version))

    doc.layers.add(CUT_LAYER, color=7)
    doc.layers.add(BEND_LAYERS["up"], color=3, linetype="DASHED")
    doc.layers.add(BEND_LAYERS["down"], color=1, linetype="DASHED")
    doc.layers.add(NOTES_LAYER, color=8)

    msp = doc.modelspace()
    _add_loop(msp, pattern.boundary)
    for cutout in pattern.cutouts:
        _add_loop(msp, cutout)
    for hole in pattern.holes:
        msp.add_circle(hole.center.to_list(), hole.radius, dxfattribs={"layer": CUT_LAYER})

    for bend in pattern.bends:
        msp.add_line(
            bend.start.to_list(),
            bend.end.to_list(),
            dxfattribs={"layer": BEND_LAYERS[bend.direction]},
        )
        if include_notes:
            mid = ((bend.start.x + bend.end.x) / 2, (bend.start.y + bend.end.y) / 2)
            note = f"{bend.direction.upper()} {bend.angle:g}° R{bend.inner_radius:g}"
            msp.add_text(note, height=2.5, dxfattribs={"layer": NOTES_LAYER}).set_placement(mid)

    # Dash length scaled to the part so bend lines look dashed at normal zoom.
    doc.header["$LTSCALE"] = 0.5
    return doc


def save_dxf(pattern: FlatPattern, path: str | Path, include_notes: bool = True) -> None:
    to_dxf(pattern, include_notes=include_notes).saveas(str(path))
