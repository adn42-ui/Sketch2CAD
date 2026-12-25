# Current Limitations

*Last updated: 25 December 2026*

Sketch2CAD is an experimental research prototype and is not yet suitable for production manufacturing workflows.

| Limitation | Current performance |
|---|---|
| Synthetic handwriting recognition (model v0.2, all classes) | 96.4% accuracy (v0.1: 97.4%; target 97.0%, not yet met); 98.4% when restricted to digits. Most errors are 0 vs O and x vs ×, which WP10 must resolve by context |
| Real handwritten digits (EMNIST test, model v0.2, all classes) | 99.2% accuracy (v0.1: 53%) |
| Real handwritten digits (EMNIST test, digit-restricted) | 99.2% accuracy (v0.1: 69%) |
| Fully correct rectangular reconstruction | 50–57% on synthetic drawings |
| Fully correct complex-shape reconstruction | 18–26% on synthetic drawings (was 9%) |
| Valid complex-shape geometry | 97% on synthetic drawings |
| Dimension reading and association (WP10, end to end) | 12–19% of dimensions correct end to end on synthetic drawings (seeds 7400 and 8000); 90–95% given perfect text and geometry; a text line is found for only 50–57% of annotations |
| Constraint solver (WP11, opt-in, synthetic, ground-truth dimensions) | 64–77% fully correct (upper bound); about 1–3% on synthetic annotated photos |
| U-Net ink classifier (WP13, opt-in, not used by default) | mIoU 0.757 on synthetic drawings (target 0.85); text recall 0.87 vs 0.57 classical; unsafe on drawings without annotations (changes 267 of 300) |
| Digital image input (WP21, opt-in) | 78% fully correct on simple synthetic parts (photos: 46%); no real tablet export tested; no PDF |
| Real sketches | 1 labelled sketch (pencil on lined notebook paper); the pipeline could not rebuild its outline; no real accuracy figure yet |

How these numbers were measured (the full history, with commits and conditions, is in [docs/EVALUATION_LOG.md](docs/EVALUATION_LOG.md)):

- **Handwriting recognition** is single characters, cut from simulated photos using their known positions. The synthetic test drawings were never used in training.
- **EMNIST** is the official NIST digits test set: 10,000 isolated digits written on forms by members of the public. These are real handwriting, but not engineering sketches and not the user's own handwriting. Model v0.2 is trained on EMNIST's *training* digits too, so the high EMNIST score shows it has learned that dataset's style, not that it reads engineering handwriting. Real sketch accuracy is unmeasured (see E11 in the evaluation log).
- **Reconstruction** runs on simulated photos of synthetic drawings. The overall width and height are given to the program (`--width-mm` and `--height-mm`). The program does not yet read the dimensions written on the drawing.
- **"Fully correct"** means all of the following hold:
  - the outline has the right number of edges and arcs and is within 1 mm everywhere;
  - every hole, slot and bend is found;
  - positions are within 1 mm;
  - hole diameters are exact.
- **"Valid geometry"** only means the output is a well-formed part (closed outline, features inside it). It may still differ from the intended part.

## Domain shift

The character recognition model performs substantially better on synthetic handwriting than on real handwriting, due to differences in stroke thickness, irregularity and writing styles.

## Geometric ambiguity

Small chamfers and rounded corners can be difficult to distinguish, particularly when drawings contain thick pen strokes.

- Corner features smaller than about two pen-stroke widths (roughly 3 mm on a typical phone photo) cannot be measured. They are drawn as sharp corners, and the program warns when it does this.
- When the outline of a concave part (L, T, U, notches) cannot be closed, the program falls back to the part's outer hull. That loses the notch or step. The program warns when this happens.

## Annotated drawings (dimensions and text on the sketch)

When a drawing carries handwritten dimensions and notes, the detector can mistake text, arrows and dimension lines for part features. On synthetic annotated drawings, mean detection F1 is about 0.69 without separation and about 0.75 with the experimental separator (measured on different seeds and code versions, so treat the difference as approximate), compared with about 0.90 on the same shapes without annotations. The separator (WP8) has not met its targets: it now finds a little over half of the handwritten text (recall 0.57; precision 0.82; target 0.90), and it is switched off by default. Expect real annotated sketches to be harder still.

## Dimension interpretation

Complete engineering dimension recognition, feature association and dimension-driven constraint solving are still under development.

- Until then, scale comes from the width and/or height typed on the command line.
- Positions are rounded to a 0.5 mm grid, which by itself causes errors of up to about 0.7 mm at a corner.

Dimension reading (WP10) now exists. Given perfect text and geometry, it reads and links 90–95% of dimensions on synthetic drawings. Fully end to end, it manages only about 12–19% (synthetic), because handwritten text and dimension lines are not yet separated reliably from the part. Uncertain readings are marked ambiguous or unreadable instead of guessed. A dropped decimal point can still produce a confident wrong value (for example, 2935 for 293.5). Whole digits can also be dropped (for example 149 read as 14), and some of these readings are still marked confident. None of this has been measured on real sketches.

A constraint solver (WP11) now exists but is off by default and is not yet connected to dimension reading. On synthetic drawings with perfect (ground-truth) dimensions it reaches 64–77% fully correct; this is an upper bound. On synthetic annotated photos it reaches only about 1–3%, because detection misses features. It refuses decimal-point (x10) errors and never applies uncertain readings, but small misreads within 15% / 2 mm are applied silently. No real-sketch results exist yet. When it was fed real (synthetic-photo) WP10 readings, it gained nothing, and in one test drawing a confident reading with a lost decimal point (146 for 146.5) was applied and made the result wrong, so the connection stays switched off.

## Real-world validation

End-to-end performance on authentic handwritten engineering sketches has not yet been established. EMNIST evaluates isolated handwritten digits rather than complete engineering drawings.

The first real sketch (pencil on lined notebook paper) exposed weaknesses that synthetic tests did not: faint pencil strokes and small labels are lost, and notebook bindings and punch holes appear as ink. Notebook-paper support is in progress. None of the synthetic figures above are real-world accuracy.

Collection of real sketches is starting. The process is described in [docs/real_data.md](docs/real_data.md). All other figures in this document are synthetic, apart from the EMNIST rows.

## Manufacturing reliability

A geometrically valid output does not necessarily represent the intended component accurately. Generated CAD files require independent verification before engineering or manufacturing use.
