# Ground-Truth Format (schema 0.2)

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
  "schema_version": "0.2",
  "units": "mm",
  "thickness": 1.5,
  "material": "AL 5052-H32",
  "boundary": { "segments": [ ... ] },
  "holes":    [ ... ],
  "cutouts":  [ { "segments": [ ... ] } ],
  "bends":    [ ... ],
  "metadata": { "source": "...", "seed": 42 },
  "annotations": [ ... ]
}
```

Schema 0.2 adds `annotations`. Files with `"schema_version": "0.1"` (no annotations) still load;
they are upgraded in memory and written back as 0.2.

| Field | Required | Meaning |
|---|---|---|
| `schema_version` | yes | `"0.2"` (or `"0.1"` on load); other versions are rejected. |
| `units` | yes | Always `"mm"`. |
| `thickness` | yes | Sheet thickness in mm. Needed later for bend allowance. |
| `material` | no | Free text, or `null`. |
| `boundary` | yes | The outer cut edge: one closed loop. |
| `holes` | no | Round holes. |
| `cutouts` | no | Any other internal opening (slots, rectangles, odd shapes): closed loops. |
| `bends` | no | Fold lines. |
| `metadata` | no | Where it came from: generator name, random seed, source file, notes. |
| `annotations` | no (0.2) | Drafting dimensions, callouts and notes as written on the drawing; default empty. See below. |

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

## Annotations (schema 0.2)

Each entry is one thing written on the drawing. Everything is in mm, CAD y-up (like the
rest of the file). Python model: [`src/sketch2cad/annotations.py`](../src/sketch2cad/annotations.py).

```json
{
  "kind": "length",
  "text": "37.5",
  "value": 37.5,
  "target": { "type": "distance", "a": {"boundary_segment": 0}, "b": {"hole": 1}, "axis": "x" },
  "text_anchor": [58.2, 31.9], "text_height": 3.6, "text_rotation": 0.0,
  "char_boxes": [ { "char": "3", "polygon": [[x, y], [x, y], [x, y], [x, y]] }, ... ],
  "dim_line": [[0.8, 30.0], [37.5, 30.0]],
  "ext_lines": [[[37.5, 33.0], [37.5, 31.8]]],
  "leader": null,
  "arrow": "arrow",
  "hand": { "slant_deg": 8.0, "width": 1.0, "spacing": 0.2, "jitter": 0.5, "seed": 123 },
  "extra": {}
}
```

| Field | Meaning |
|---|---|
| `kind` | `length`, `diameter`, `radius`, `angle`, `bend_note` or `thickness`. |
| `text` | The exact string drawn, in drafting style: `120`, `37.5` (no trailing `.0`), `Ø6`, `2x Ø6`, `R3`, `UP 90°`, `DN 90° R2`, `T=1.5`. |
| `value` | The true number: length, diameter or radius in mm; bend angle in degrees (`bend_note`); thickness in mm. For `2x Ø6` it is 6. |
| `target` | What it refers to (below). |
| `text_anchor`, `text_height`, `text_rotation` | Centre of the text box, digit height in mm, counter-clockwise rotation in degrees. |
| `char_boxes` | One entry per non-space character: the character and a 4-corner polygon in mm (a slanted box that contains the glyph with a small margin). |
| `dim_line` | The two end points of the dimension line (`length` only), else `null`. |
| `ext_lines` | Extension lines, each `[[x0, y0], [x1, y1]]`. They start a small gap from the part. |
| `leader` | Leader polyline, text end first; its last point lies on the target (hole rim, arc). |
| `arrow` | Arrowhead style at the dimension-line ends and at a leader's target end: `arrow`, `tick`, `dot` or `none`. |
| `hand` | The writer's habits for this text (slant, width, spacing, per-character jitter and its seed); with `text`, `text_anchor`, `text_height` and `text_rotation` it reproduces the glyph layout exactly. |
| `extra` | Kind-specific detail: bend notes `{"direction": "up", "angle": 90, "inner_radius": 1.5 or null}`; repeated holes `{"count": 2, "also": [j, ...]}`. |

### Targets

```
{"type": "distance", "a": REF, "b": REF, "axis": "x" | "y" | "aligned"}
{"type": "hole", "index": i}            diameter callout
{"type": "boundary_arc", "index": i}    fillet radius callout (index into boundary.segments)
{"type": "bend", "index": i}            bend note
{"type": "part"}                        thickness note
```

A `REF` is `{"boundary_segment": i}`, `{"hole": i}` (its centre), `{"bend": i}` or `{"vertex": i}`.
`vertex i` is the junction where boundary segment `i` starts when the loop is walked in order
(`annotations.boundary_vertices`). For axis `x` the value is the difference of the refs' x coordinates
(segments and bends must be perpendicular to the axis), for `y` the difference of y coordinates, and for
`aligned` the straight-line distance between two point refs. `annotations.true_distance` computes it;
generated values always equal it to 1e-6.

### Drawing conventions the generator follows

* Overall width and height sit outside the outline, with extension lines and a gap from the part.
* Hole-position dimensions run from an edge to a hole centre beside the hole; notch, step, tab and
  chamfer dimensions sit outside. Dimension lines never touch the part.
* Ø callouts have a leader ending on the hole rim; repeated diameters may read `2x Ø6`. R callouts
  have a leader to the fillet. A bend note sits beside its bend line.
* No annotation ink crosses the part (only a leader's end touches its target) and annotations never
  overlap one another. Density varies per drawing, from the overall width only to everything.

### Rendered label images

`sketchify(..., return_labels=True)` and the dataset writer (`<name>.classes.png`) give a per-pixel
class image: `0` background, `1` cut geometry (outline, cutouts, holes), `2` bend line, `3` dimension
graphics (dimension, extension and leader lines, arrowheads), `4` text. Each class's strokes are
rasterised into their own mask with the same widths as the ink; a pixel takes the highest class whose
coverage exceeds one half. Character boxes in page pixels come from
`SampleLabels.char_boxes(pattern, "sketch" | "photo")` and are listed in `<name>.labels.json`
(`annotation_boxes`).

## Not in schema 0.2 (planned)

* **Per-sketch image data** (pixel-to-mm scale, perspective transform): this belongs in a separate
  per-image file, since one pattern can be rendered many ways.
* Tolerances, surface finish and other drawing notes; chamfer callouts (`C5`), angular dimensions.
