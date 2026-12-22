# Current Limitations

*Last updated: 22 December 2026*

Sketch2CAD is an experimental research prototype and is not yet suitable for production manufacturing workflows.

| Limitation | Current performance |
|---|---|
| Synthetic handwriting recognition | 97.4% accuracy |
| Real handwritten digits (EMNIST, unrestricted classes) | Approximately 52–53% accuracy |
| Real handwritten digits (EMNIST, digit-restricted classification) | 69% accuracy |
| Fully correct rectangular reconstruction | 42% on synthetic drawings |
| Fully correct complex-shape reconstruction | 9% on synthetic drawings |
| Valid complex-shape geometry | 97% on synthetic drawings |

How these numbers were measured (the full history, with commits and conditions, is in [docs/EVALUATION_LOG.md](docs/EVALUATION_LOG.md)):

- **Handwriting recognition** is single characters, cut from simulated photos using their known positions. The synthetic test drawings were never used in training.
- **EMNIST** is the official NIST digits test set: 10,000 isolated digits written on forms by members of the public. These are real handwriting, but not engineering sketches and not the user's own handwriting. A retrained model that also learns from EMNIST's training digits is in progress, and this table will be updated when it is validated.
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

## Dimension interpretation

Complete engineering dimension recognition, feature association and dimension-driven constraint solving are still under development.

- Until then, scale comes from the width and/or height typed on the command line.
- Positions are rounded to a 0.5 mm grid, which by itself causes errors of up to about 0.7 mm at a corner.

## Real-world validation

End-to-end performance on authentic handwritten engineering sketches has not yet been established. EMNIST evaluates isolated handwritten digits rather than complete engineering drawings.

Collection of real sketches is starting. The process is described in [docs/real_data.md](docs/real_data.md). All other figures in this document are synthetic, apart from the EMNIST rows.

## Manufacturing reliability

A geometrically valid output does not necessarily represent the intended component accurately. Generated CAD files require independent verification before engineering or manufacturing use.
