# Digital input

Sketch2CAD reads photos of paper by default. It can also read a **digital drawing**: a raster image
exported from a tablet or drawing app, or a screenshot (PNG including transparent PNG, JPG, BMP, TIFF, WebP).

```
sketch2cad drawing.png --digital --width 200          # width of the outline in mm
sketch2cad drawing.png --digital --width 200 --height 120
sketch2cad anything.png --input auto --width 200      # decide photo vs digital from the image
sketch2cad photo.jpg --width 200                      # unchanged: photo of paper (the default)
```

Python: `run(path, PipelineOptions(input="digital", reconstruct=ReconstructOptions(width_mm=200)))`.
`input` is `"photo"` (default, behaviour unchanged), `"digital"` or `"auto"`.
`PipelineResult.input_mode` says what was used; `PipelineResult.digital` holds the details (scale, measured
stroke width, background colour, crop).

**PDF is not supported.** No PDF renderer is installed (and none was added). Export the page as PNG.
(A vector PDF is the preferred source for the later stroke front end, see below.)

## Size: the drawing has no page

A photo is scaled from the A4 page. A digital image has no page, so the real size must come from you:
`--width` / `--height` (mm) or dimensions read by the solver, exactly as for photos. Without them the size is a
**guess** and the warnings say so: 1 pixel is taken as 1/96 inch (or the file's own DPI when it records one,
`--dpi` is available in Python as `PipelineOptions.digital_dpi`). The DXF metadata lists `scale (guess from dpi)`
as assumed. Do not trust unscaled output.

## What `digital.py` does

1. Decode keeping alpha and bit depth; transparent areas are composited onto white (onto black if the opaque
   strokes are all light).
2. Background = the modal colour (flat in a digital canvas). Contrast = colour distance from it, so coloured
   strokes and light-on-dark work. The ink threshold is half the stroke contrast, so anti-aliased and
   coloured strokes both binarise cleanly.
3. **Scale normalisation.** `detect` is tuned to strokes of a few pixels on a drawing about 1000 px across (what a
   rectified A4 photo gives). The ink crop is resized until the measured stroke width is 3 px, within a
   700-2400 px drawing diagonal, then padded with a 15% margin. Detection therefore does not depend on canvas
   size: 800 px and 4000 px renders of the same drawing end up as nearly the same mask.
4. The result is an ordinary `PreprocessResult` (page, mask, transform from input pixels), so detection,
   reconstruction and DXF export are unchanged.

## How `auto` decides

Digital if the image has real transparency (alpha < 250 on more than 0.1% of pixels), or if both:

* one colour value *exactly* fills at least 50% of the pixels (a flat canvas). On synthetic data digital
  renders give 85% or more (also when JPEG-compressed), photos 23% or less (sensor noise, lighting, paper
  texture);
* that colour fills at least 90% of a thin border strip (in a photo the edge is the desk, not paper).

Otherwise it is a photo. If a photo has no findable page (`PaperNotFound`), `auto` falls back to digital.

## Results (SYNTHETIC only, not real handwriting)

Tuned only on seeds 1000-1099; the tables below are filled in from `python -m sketch2cad.bench digital`
(see the end of this file). Digital renders: canvas 800-4000 px, stroke 1.5-8 px, black/blue/red/green/orange/grey
ink (white on dark), white / tinted / dark / transparent backgrounds, light anti-aliasing, 0-30% of the generator's
hand wobble, 15% JPEG. Photos: the existing camera simulation. Same patterns, width given.

SYNTHETIC, development seeds (not a clean test), n=100 each, width given, default pipeline (no text separation).
"Fully correct" = the existing `bench_reconstruct` definition, % of all drawings.

| Seed / shapes | Input | Reconstructed | Fully correct | Topology right | Counts right | Cutouts right |
|---|---|---|---|---|---|---|
| 7000 classic | digital | 100% | 78.0% | 100% | 78.0% | 96.0% |
| 7000 classic | photo | 98% | 45.0% | 98.0% | 75.5% | 96.9% |
| 7100 varied | digital | 100% | 29.0% | 51.0% | 64.0% | 75.0% |
| 7100 varied | photo | 97% | 22.0% | 55.7% | 64.9% | 72.2% |
| 7400 annotated | digital | 98% | 0.0% | 14.3% | 11.2% | 49.0% |
| 7400 annotated | photo | 93% | 1.0% | 15.1% | 8.6% | 40.9% |

(Topology / counts / cutouts are % of reconstructed drawings.) Tuning seeds 1000-1099 gave the same picture
(classic digital 86% vs photo 43%; varied 31% vs 14%). `auto` chose correctly on 100/100 digital renders and
100/100 photos on every block above (an earlier flatness test misread 5/100 blurry photos as digital on seed 1000;
fixed by the exact-colour test).

Reading: digital is as good as or better than photo on clean geometry because there is no page-finding, perspective or
lighting error, but the same detector limits remain (varied outlines, annotations): digital does not fix those, and
the digital result is not "real-world accuracy". Digital classic still misses about 20% of drawings on feature counts
(mostly small holes / dashes lost in the detector, the same failure class as photos), not a digital-front-end problem
that was diagnosed in detail.


## Limitations

* Synthetic only. No real tablet export has been tested; real apps add paper textures, grid / ruled backgrounds,
  pressure-varying widths, highlighter strokes, UI chrome in screenshots and so on.
* A coloured background pattern (grid, ruled lines) is only removed if it is much fainter than the strokes.
  Pale strokes (highlighter yellow) are treated as background.
* The ink bounding box is taken as the drawing: stray marks far from the part (a watermark, a page number) shrink
  the drawing in the normalised frame and may hurt.
* Annotations still go through the experimental text separation as with photos.
* No PDF; no multi-page; no vector strokes yet.

## Design note: a later vector-stroke front end (design only, no code)

Raster export throws away what a tablet knows: the strokes as ordered points. A vector front end would skip
binarisation and skeletonisation and feed clean polylines to the detector. The decision is that it must be
**app-independent**: every export is converted by a small per-format converter into ONE standard stroke
format, and the stroke reader reads only that format.

### Standard stroke format (JSON)

```json
{ "schema": "sketch2cad.strokes/0.1",
  "unit": "mm",                       // "mm" | "px" | "pt"; mm only if the source states physical size
  "page": {"width": 297.0, "height": 210.0},          // optional extent in `unit`, y DOWN, origin top-left
  "strokes": [                        // in drawing order
    {"points": [[x, y, pressure, t], ...],   // pressure in [0,1] and t in seconds are optional (2 to 4 numbers)
     "width": 0.45,                   // nominal pen width in `unit`; optional
     "color": "#1a1a1a",              // optional, used only to tell part ink from annotation ink
     "kind": "pen"}                   // "pen" | "pencil" | "highlighter" | "eraser"; erased strokes are dropped by the converter
  ]}
```

Converters flatten curves (Bezier to polyline, tolerance well under a pen width), apply the source's transform
to a single y-down coordinate system, and drop eraser strokes and strokes hidden by them where the source
records that. Rule: the converter does the format-specific work; nothing downstream knows which app produced the
file.

### Converter priority

1. **Vector PDF.** GoodNotes, Notability and OneNote export PDFs with the ink as vector paths. Read content-stream
   path operators (`m l c re h`, `w`, `RG`, `q Q cm`) into strokes; stroke width and colour come from the graphics
   state. Pages with background images or text are ignored except for the ink paths.
2. **SVG.** `path` / `polyline` / `line` elements with `stroke`, `stroke-width` and `transform`.
3. **InkML** (W3C): `trace` elements are already point lists with channels (X, Y, F pressure, T time).
4. Raster-only exports fall back to the digital-image mode described above.

Installed Python libraries that could do the parsing without adding dependencies (checked with `pip list`): none
is a PDF or SVG library. There is no pypdf / PyMuPDF / pdfminer, no svg path package. Available: `defusedxml`
(safe XML parsing; enough for SVG and InkML, whose path data and traces are simple to parse by hand),
`matplotlib` (its Path class can flatten Bezier curves, an optional helper), `numpy`, `ezdxf` and `fonttools`.
PDF content streams are zlib-compressed and need a small parser of our own (zlib is in the standard library) or one
new dependency; the choice should be made when the work starts. InkML and SVG need no new dependency.

### Where it plugs in

Two possible interfaces, in order of preference:

* **`SketchGraph` (graph.py)**: the strongest option. Strokes are already clean, ordered and endpoint-accurate,
  so primitive fitting (line / arc / circle per stroke), classification (solid outline vs dashed bend vs
  annotation by pen, colour and shape) and endpoint snapping can be done per stroke, then handed to the existing
  graph, annotation and solver stages. It would bypass `ink/`, `primitives.py` RANSAC and `detect.py`.
* **`Detections` (detect.py)**: the cheaper first step. A stroke fitter that emits `cut_lines`, `bend_lines`,
  `holes`, `slots`, `arcs` (plus `stroke_width` and `drawing_size`) from strokes makes the rest of the pipeline
  (reconstruction, DXF) work unchanged, and is directly comparable with the raster detector on the same drawings.
  Start here, and move to `SketchGraph` once the fitter beats the raster detector.

Both need one scale input (mm per unit from the file's physical size when known; else the user's width/height
as always).

### SketchEPM (Tsinghua, ~33k digital freehand sketches)

* **Could help**: it is real human stroke data with real pen dynamics, so it could test a stroke fitter
  (line / curve / circle segmentation) or train a classifier for stroke types on real wobble, overshoot and
  closing, which the synthetic generator only imitates.
* **Cannot**: the licence does not allow redistribution, so it cannot be bundled with Sketch2CAD or used in
  shared test fixtures (local research use only, and never in the public repo). The sketches are 3D product
  sketches (perspective views, shading, construction lines), not flat patterns, with no bend lines, holes,
  slots or dimensions, so they carry no sheet-metal labels and give no ground truth for DXF output. It can
  help with stroke-level robustness only. Sheet-metal accuracy needs its own data: synthetic strokes generated
  from the existing generator (cheap and already labelled) first, then real tablet drawings of flat patterns
  collected from the actual users, with their consent and the true DXF.
