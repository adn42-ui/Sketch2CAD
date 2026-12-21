# Ground-Truth Format (schema 0.1)

Every flat pattern in Sketch2CAD, whether generated, hand-labelled or predicted by a
model, is stored as one JSON file in this format. The Python model is
[`src/sketch2cad/geometry.py`](../src/sketch2cad/geometry.py); a full example is
[`examples/bracket_example.json`](examples/bracket_example.json).

## Conventions

| Item | Convention | Why |
|---|---|---|
| Units | Millimetres everywhere | Standard for sheet-metal shops and DXF exchange. |
| Axes | Origin bottom-left, **x right, y up** | Matches CAD/DXF. Image pixels have y pointing down, so the conversion happens once, at the image boundary. |
| Angles | Degrees | Matches DXF and human-readable drawings. |
| Arcs | Counter-clockwise from `start_angle` to `end_angle` | Same rule as a DXF `ARC`, so export is a direct copy. |
| Points | `[x, y]` arrays | Compact and easy to load with NumPy. |

## Top-level fields

```json
{
  "schema_version": "0.1",
  "units": "mm",
  "thickness": 1.5,
  "material": "AL 5052-H32",
  "boundary": { "segments": [ ... ] },
  "holes":    [ ... ],
  "cutouts":  [ { "segments": [ ... ] } ],
  "bends":    [ ... ],
  "metadata": { "source": "...", "seed": 42 }
}
```

| Field | Required | Meaning |
|---|---|---|
| `schema_version` | yes | Format version; loading rejects unknown versions. |
| `units` | yes | Always `"mm"`. |
| `thickness` | yes | Sheet thickness in mm. Needed later for bend allowance. |
| `material` | no | Free text, or `null`. |
| `boundary` | yes | The outer cut edge: one closed loop. |
| `holes` | no | Round holes. |
| `cutouts` | no | Any other internal opening (slots, rectangles, odd shapes): closed loops. |
| `bends` | no | Fold lines. |
| `metadata` | no | Where it came from: generator name, random seed, source file, notes. |

## Segments and loops

A **loop** is an ordered list of segments that connect end to end and close back on
the start. Two segment types:

```json
{ "type": "line", "start": [0, 0], "end": [120, 0] }
{ "type": "arc",  "center": [110, 70], "radius": 10, "start_angle": 0, "end_angle": 90 }
```

Segments may be stored in either direction; consecutive segments only need to share
an endpoint. (Arcs are always stored counter-clockwise, so an arc that is walked
clockwise around the loop simply appears reversed.) A loop of a single 360° arc is a
full circle.

## Holes

```json
{ "center": [20, 50], "diameter": 6.0 }
```

Round holes get their own type, rather than being a one-arc cutout, because they are
the most common feature and the easiest to measure: a circle detector predicts
exactly a centre and a diameter.

## Bend lines

```json
{ "start": [0, 25], "end": [120, 25], "direction": "up", "angle": 90, "inner_radius": 1.5 }
```

| Field | Meaning |
|---|---|
| `start`, `end` | Endpoints. Both must lie on the boundary: a bend runs edge to edge. |
| `direction` | `"up"` folds toward the viewer, `"down"` away, as seen on the drawing. |
| `angle` | Bend angle in degrees, in (0, 180]. |
| `inner_radius` | Inside bend radius in mm (often roughly equal to the thickness). |

## Validation

`FlatPattern.validate()` returns a list of problems (empty means valid). It checks:

- the boundary and every cutout form a single closed chain;
- thickness, diameters and arc radii are positive;
- every hole lies fully inside the boundary and no two holes overlap;
- every bend has a valid direction, an angle in (0, 180], a non-negative radius,
  non-zero length, and both endpoints on the boundary.

Not checked yet (planned): cutouts inside the boundary and not overlapping each
other or holes, minimum hole-to-bend distance, and bends crossing cutouts.

## Not in schema 0.1 (planned)

- **Dimensions and annotations**: dimension lines, their text, and bend notes as
  written on the drawing. Needed for Phase 4 OCR.
- **Per-sketch image data** (pixel-to-mm scale, perspective transform): this belongs
  in a separate per-image file, since one pattern can be rendered many ways.
