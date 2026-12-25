# Sketch2CAD architecture and build plan

Status: draft for review (2026-12-21). Covers everything still to build.

## 1. Where we are

| Stage (README §System Architecture) | Module | State |
|---|---|---|
| Synthetic data | `synthetic.py`, `sketchify.py`, `camera.py`, `augment.py` | Done: rectangles, holes, obround slots, straight bends |
| 1 Acquisition | `demo.py`, `convert.py` | Still images only |
| 2 Preprocessing | `preprocess.py` | Done. 100% pages found, 0.18 mm point error |
| 3 Feature recognition | `detect.py` (classical) | F1 0.92–0.97 on unseen data; no arcs |
| 4 Annotation recognition | — | Not started |
| 5 Reconstruction | `reconstruct.py` | Convex outlines only, scale from typed width/height, grid snapping |
| 6 CAD generation | `dxf_export.py` | Done (CUT / BEND_UP / BEND_DOWN / BEND_NOTES) |
| 7 Visualisation | — | Not started |

End-to-end baseline (`docs/reconstruct_baseline.txt`, width+height given):
- 148 of 150 drawings come out as a DXF.
- Median position error is 0 mm, and the 90th-percentile error is 1 mm.
- 80% of drawings have every feature found.
- 40% of drawings are fully correct.

## 2. Target pipeline

```
photo ──► preprocess ──► ink classes ──► primitives ──► sketch graph ──► constraints + solve ──► FlatPattern ──► DXF
          (page, mask)   (cut/bend/       (lines, arcs,   (snapped         (inferred relations,     (validated)
                          text/...)        circles, text)  endpoints,       typed dimensions)
                                                           loops, labels)
                               ▲                                 ▲
                         classical or ML              annotations: parsed dimensions,
                         (swappable, §4.3)            bend notes, associated to geometry
```

Each arrow is a typed, serialisable data structure (§3). Each stage can be
benchmarked on its own against ground truth. This is already true for
preprocessing and detection, and stays true for the new stages.

### Module map (target)

```
src/sketch2cad/
  geometry.py        FlatPattern, Line, Arc, Loop ...          (exists, extend with chamfer/fillet helpers)
  synthetic/         generator package (split synthetic.py)    outlines, features, annotations
  sketchify.py camera.py augment.py                            (exist; augment emits new label layers)
  preprocess.py                                                (exists)
  ink/               ink classification
    classical.py     component heuristics (moved out of detect.py)
    unet.py          ML segmentation model + training
  primitives.py      line / arc / circle fitting from classified ink (fitting code moved from detect.py)
  graph.py           SketchGraph: endpoint snapping, planar loops, outer/inner loop finding
  annotate/          annotation recognition
    text_regions.py  group text ink into words
    recognise.py     character recogniser (small CNN)
    parse.py         "Ø6", "R10", "120", "UP 90° R1.5" -> typed values
    associate.py     link each value to the geometry it dimensions
  solve.py           constraint inference + least-squares solve
  reconstruct.py     orchestrates graph -> solve -> FlatPattern (exists, rewritten)
  dxf_export.py dxf_import.py                                  (import is new: DXF -> FlatPattern for labelling)
  pipeline.py        one entry point: run(photo, options) -> PipelineResult with every intermediate
  app/               PySide6 live-camera review app
  bench/             one benchmark harness, one module per stage
```

`detect.py` will be split up rather than rewritten. Its tested fitting code
moves into `primitives.py` and its routing heuristics move into
`ink/classical.py`.

## 3. Data contracts (stable interfaces between stages)

All coordinates are in page pixels until `solve.py`, which is the first place
mm and CAD y-up are used. All are dataclasses with `to_dict`/`from_dict`.

```python
# ink/
class InkClasses:                 # implemented, WP8 (ink/classes.py); one label per ink pixel
    labels: np.ndarray            # uint8 HxW, WP7 numbering: 0 bg, 1 cut, 2 bend, 3 dimension line/arrow, 4 text, 5 other
    confidence: np.ndarray | None # float HxW, ML only (None for the classical separator)
    text_boxes: list[TextBox]     # one oriented box per word: polygon (TL,TR,BR,BL), angle_deg, char_count_estimate, height
    # to_dict()/from_dict() round-trip; part_ink() = cut|bend mask fed to geometry detection

# primitives.py
class Primitive:                  # one fitted stroke
    kind: Literal["line", "arc", "circle"]
    params: dict                  # line: p0,p1 | arc: center,radius,start_deg,end_deg | circle: center,radius
    role: Literal["cut", "bend", "dimension"]
    support: float                # fraction of the fit backed by ink (0..1)
    residual_px: float

# graph.py   (implemented, WP3; all coordinates page px, y down)
class Node:       id: int; xy: tuple[float, float]
class Edge:       id: int; kind: Literal["line", "arc"]; node_a: int; node_b: int
                  geometry: Segment | ArcSegment   # runs node_a -> node_b; role: "cut"
class BendAttachment:  segment: Segment             # ends snapped onto outer-loop edges
                       edge_a: int | None; edge_b: int | None
class SketchGraph:
    nodes: list[Node]             # snapped endpoints / corners
    edges: list[Edge]
    outer: list[tuple[int, bool]] # outer loop as (edge_id, reversed), counter-clockwise in the CAD sense:
                                  # counter-clockwise as seen on the page; with y down the plain shoelace
                                  # sum is NEGATIVE; SketchGraph.loop_area() returns the CAD-signed area (> 0)
    inner: list[list[tuple[int, bool]]]  # traced inner loops (rectangular cutouts), clockwise (area < 0)
    bends: list[BendAttachment]
    circles: list[Circle]         # holes: passed through from the detector, not traced
    slots: list[Slot]             # obround slots: passed through, not traced
    dangling: list[int]           # edges in no closed loop (spurs, strays, internal chords); reported, not exported
    warnings: list[str]
build_graph(det: Detections, *, snap_tol=None, extend_tol=None) -> SketchGraph   # to_dict / from_dict
# annotate/
class Annotation:
    text: str                     # raw recognised string, e.g. "Ø6"
    value: float | None
    kind: Literal["length", "diameter", "radius", "angle", "bend_note", "thickness", "unknown"]
    bbox: tuple                   # page px
    target: Target | None         # edge id(s) / node pair / circle the value refers to
    confidence: float

# dimensions.py   (implemented; the WP10 -> WP11 contract, see the module docstring)
class DimensionInput:  id, kind, value (mm / deg), target (GT vocabulary), reliability: hard | candidate,
                       confidence, source: ground_truth | wp10 | user, frame: pattern_mm | page_px,
                       anchors (feature coordinates in that frame), count, extra, alternatives, target_candidates
from_ground_truth(pattern) / from_read_annotations(reads, det) -> (inputs, rejected)

# solve.py
class Constraint:                 # inferred or from an annotation
    kind: str                     # horizontal, vertical, parallel, perpendicular, equal_length,
                                  # tangent, concentric, distance, radius, diameter, angle, on_edge
    refs: tuple[int, ...]
    value: float | None
    weight: float                 # hard (annotation) >> soft (inferred)

class PipelineResult:             # pipeline.py: every intermediate, for the app and benchmarks
    preprocess, ink, primitives, graph, annotations, constraints, pattern, warnings, timings_ms
```

## 4. Key design decisions

### 4.1 General outlines: a planar graph, not a convex hull
- Snap primitive endpoints that lie within about 1.5 stroke widths of each
  other into shared nodes, using union-find.
- Break edges where a T-junction would otherwise leave a node floating
  partway along an edge.
- Trace the faces of the planar graph. The largest closed face is the outer
  loop, and the faces inside it are the cutouts.
- Lines whose ends do not meet are joined by extending both lines to their
  intersection, but only when the gap is short. This is what the current
  convex-hull code does, applied to each corner separately.
- Result: L-shapes, notches, tabs, chamfers and fillets all fall out of the
  same code.

### 4.2 Arcs and fillets
- Primitive fitting tries a line first, then an arc (Kasa fit with angular
  coverage), on the same skeleton chains RANSAC uses.
- A corner fillet is an arc tangent to its two neighbouring lines. The
  solver enforces that tangency (§4.5).

### 4.3 Classical vs ML vs hybrid (a project objective)
The ink-classification stage is the swap point.
- **Classical:** today's component heuristics.
- **ML:** a small U-Net with about 1–2 M parameters, run at 512 px so it is
  trainable on CPU overnight (a GPU, if one is available, speeds this up).
  - It classifies each ink pixel into the `InkClasses` labels.
  - Labels cost nothing: the synthetic renderer knows which stroke drew each
    pixel, so `augment.py` writes a label image next to each photo.
- **Hybrid:** ML decides what each ink pixel is, and the classical fitters
  measure it precisely. This is the expected winner, because a CNN is good
  at deciding what a stroke is, while least-squares fitting is better than
  a CNN at sub-millimetre geometry.
- All three run through the same benchmark, and the comparison goes in a
  report (WP14).

### 4.4 Annotations
- **Synthetic first:**
  - The generator places dimensions, diameter/radius callouts and bend notes
    following drafting conventions: extension lines, dimension lines with
    arrows, text.
  - Text is rendered with handwriting-like stroke fonts plus the same wobble
    as the geometry.
  - Each annotation's string, value, kind and target are written to the
    ground truth (schema 0.2, which stays backward compatible with 0.1).
- **Recognition:**
  - Group text ink into words.
  - Recognise characters with a small CNN over a fixed character set
    (`0-9 . , Ø R ° x × U P D O W N T = mm` and a few others), trained on
    EMNIST digits plus the synthetic text.
  - A full handwriting OCR model is overkill for this vocabulary.
- **Association:**
  - A dimension line with arrows maps to the two features it spans.
  - "Ø/R" text maps to the nearest circle or arc.
  - A bend note maps to the nearest bend line.
  - When association is unclear, the value is reported, not guessed.

#### WP10: parsing and association (implemented)
- `annotate/parse.py`: per-character probabilities (not just argmax) -> grammar-constrained beam search ->
  `ParsedText(text, kind, value, count, extra, confidence, status, alternatives)`. Grammar: `120`, `Ø6`,
  `2x Ø6`, `R3`, `UP 90°`, `DN 90° R2`, `T=1.5`, `45°`. Context decides 0 vs O and x vs ×. `status` is `ok`,
  `ambiguous` (runner-up with another meaning within 20% of the best; both are listed) or `unreadable`.
- `annotate/textread.py`: bridges WP8 word boxes to the recogniser (lines, character cutting, full stops
  recovered from the gray page, 180-degree orientation by likelihood).
- `annotate/associate.py`: `ReadAnnotation` (the section 3 `annotate/Annotation`, named differently from the
  ground-truth `annotations.Annotation`). Length -> dimension line + extension lines -> two refs and an axis;
  Ø/R -> leader -> hole/arc; bend note -> nearest bend; thickness -> part. `target` is set only when the
  association is `ok`; `value` only when the reading is `ok`; otherwise the candidates stay in `candidates` /
  `alternatives`. A length that disagrees with the scale from the other dimensions by more than 15% gets
  `conflict` (reported, not fixed; WP11 decides).
- `annotate/bench_annotate.py`: three levels (oracle text + geometry / oracle geometry / end to end), all on
  synthetic drawings; see `docs/annotate_baseline.txt`.

### 4.5 Reconstruction as constraint solving
- Replace grid snapping with `scipy.optimize.least_squares` over node
  positions and arc/circle parameters. The residuals are:
  - **Soft:** stay close to the observed geometry.
  - **Soft, inferred:** horizontal or vertical within 3°, parallel,
    perpendicular, equal length, tangency at fillets, collinear bend ends.
  - **Hard:** typed or recognised dimensions.
- Scale comes from the dimensions. `--width-mm` remains a fallback.
- Over-constrained conflicts (a dimension that disagrees with the drawing by
  more than 15%) are reported to the user, not silently fitted.
- Grid rounding stays as a final, optional tidy-up.

#### WP11: solver (implemented, opt-in; details and results in `docs/solver.md`)
- `solve.py`: `Constraint` (kind, refs, value, weight), `Model` (merged coordinate parameters, inference),
  `solve_pattern(pattern, dims, ...)` -> `SolveResult(pattern, report, constraints, scale)`.
  `reconstruct()` calls it only with `ReconstructOptions(solve=True, dimensions=[...])`; the default path and
  every existing benchmark number are unchanged by construction.
- Dimensions arrive as `dimensions.DimensionInput` and are matched to features by their anchors, never by
  index; an ambiguous match is reported `unmatched`. Only `hard` inputs become hard constraints; `candidate`
  inputs are checked and ranked, and every use is reported.
- The report classifies the system as contradictory (culprits named), redundant (implied value) and/or
  insufficient (free parameters, which keep the drawn geometry; "no scale"). A dimension that disagrees with
  the drawing by more than max(15 %, 2 mm) is rejected and reported, never fitted.

### 4.6 Real data and labelling
- `dxf_import.py` reads a DXF on our layers back into a FlatPattern.
- **Labelling workflow:** photograph a sketch, run `convert`, fix the DXF in
  any CAD program, then import it. That gives ground truth for real photos
  at about 5 minutes per sketch.
- Target: 40 real sketches from 3+ people, using pens, pencils, different
  papers and different phones, stored in `data/raw/` (untracked) with an
  index.
- The real-photo benchmark is the headline number from then on.

### 4.7 Live app
- A PySide6 window with a camera feed via OpenCV.
- The full pipeline runs in a worker thread on a frame whenever the page is
  steady (low frame difference). The overlay is drawn on the live feed.
- Clicking a feature edits it: change its role (cut/bend), delete it, or
  type its value.
- Export writes the DXF.
- Real-time target: overlay refresh ≥ 10 fps and a full re-solve in under
  1.5 s on this laptop's CPU.

### 4.8 Other domains (HVAC, single-line, P&ID)
These stay out of scope for now. The plan only avoids blocking them:
- Roles, layers and generator rules sit behind one `Domain` object, which
  sheet metal implements.
- No plugin framework will be built until a second domain exists.

## 5. Milestones and work packages

Each work package (WP) is sized for one Sonnet build in about 1–4 hours of
agent time. Each one names its files, its interface and a "done when"
condition. "∥" marks WPs that can be built at the same time, each in its own
worktree.

### M1 General geometry (week 1)
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 1 | Generator: L/T/U outlines, notches, tabs, corner chamfers & fillets, rectangular cutouts, bends on non-rectangular outlines | `synthetic/` | 300 random patterns validate; tests for each shape family | — |
| 2 | Split `detect.py` into `primitives.py` + `ink/classical.py`, add arc fitting | `primitives.py`, `ink/classical.py` | `bench_detect` unchanged ±0.01 F1; arc unit tests | — ∥1 |
| 3 | `SketchGraph`: endpoint snapping, face tracing, outer/inner loops | `graph.py` | Hand-made graph tests (L, notch, fillet, open gap) pass; 100% loops closed on clean renders | 2 |
| 4 | Reconstruct from the graph (replaces convex hull) | `reconstruct.py` | Benchmark on WP1 data: ≥95% reconstructed; old rectangle numbers not worse | 1, 3 |
| 5 | `dxf_import.py` + round-trip tests | `dxf_import.py` | export→import gives an identical FlatPattern for 300 patterns | — ∥ |
| 6 | Missed-feature analysis: why 20% of drawings miss a feature; fix the top 2 causes | `detect`/`primitives` | feature counts right ≥ 88% | 2 |

### M2 Annotations (week 2)
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 7 | Generator places dimensions, Ø/R callouts and bend notes; schema 0.2; per-pixel class label images | `synthetic/`, `augment.py`, `geometry.py` | Rendered drawings look like real drafting; labels pass alignment tests | 1 |
| 8 | Text/dimension ink separation (classical) | `ink/classical.py` | Text pixel precision/recall ≥ 0.9 | 7 |
| 9 | Character recogniser: dataset builder + small CNN + training script | `annotate/recognise.py` | ≥ 97% character accuracy on held-out synthetic; ≥ 90% on EMNIST digits | 7 ∥8 |
| 10 | Parsing + association | `annotate/parse.py`, `associate.py` | ≥ 85% of annotations correctly valued and targeted end to end | 8, 9 |

### M3 Constraint solver (week 3, first half)
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 11 | Constraint inference + least-squares solve + conflict report | `solve.py`, `reconstruct.py` | With annotations: fully correct ≥ 70% (from 40%); bend direction/angle read from notes | 4, 10 |
| 12 | `pipeline.py` + `PipelineResult`; `convert`/`demo` rebuilt on it; one `bench` CLI | `pipeline.py`, `bench/` | All current CLIs work through it; per-stage timings | 11 |

### M4 ML comparison (week 3 second half – week 4)
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 13 | U-Net ink classifier: dataset, training, inference, CPU-friendly | `ink/unet.py` | mIoU ≥ 0.85 on synthetic; model file in `models/` | 7 ∥ M3 |
| 14 | Hybrid mode + three-way comparison report | `pipeline.py`, `docs/` | `docs/comparison.md` with classical / ML / hybrid on synthetic and real | 12, 13, 16 |

### M5 Real photos (starts week 2, runs alongside)
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 15 | Collection protocol + index format + labelling guide | `docs/real_data.md` | The user can label one sketch in ≤ 10 min | 5 |
| 16 | Real benchmark + fix the top domain-gap failures (tune sim if needed) | `bench/`, sim modules | Real fully-correct within 15 points of synthetic | 15, 12, user's photos |
| 21 | Digital image input: PNG/JPG/screenshots (and PDF if a renderer is installed) from drawing apps, opt-in `--digital` / auto-detect, no page finding | `digital.py`, `pipeline.py`, `bench_digital.py` | Synthetic digital renders score no worse than the same patterns as photos; photo default byte-identical | 12 |

### M6 App (week 4–5)
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 17 | PySide6 app: camera / file input, steady-frame trigger, overlay, export | `app/` | Live demo on the laptop camera | 12 |
| 18 | Review/edit tools (role change, delete, type a value → re-solve) | `app/` | Edit → re-solve → export round trip | 17 |
| 19 | Performance pass to hit the real-time budget | various | ≥ 10 fps overlay, ≤ 1.5 s solve | 17 |
| 22 | Vector stroke input for tablet users, as an app input option. App-independent by design: every export (vector PDF first, which covers GoodNotes/Notability/OneNote; then SVG, InkML) is converted by a small per-format converter into ONE standard stroke format that the stroke reader consumes; raster-only exports fall back to WP21. Plan in `docs/digital_input.md` | `vector.py`, `pipeline.py`, `app/` | A vector export gives the same DXF as a photo of the same part (synthetic); one real tablet export converts | 17, 21 |

### M7 Write-up (week 5)
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 20 | README overhaul, architecture figures, results tables, limitations, demo video script | `README.md`, `docs/` | — | all (incl. 21, 22) |

### M8 Folding into 3D (future; starts only after M1–M7 meet their goals)
Builds on what the pipeline already extracts: the flat pattern, bend lines, bend direction and angle, bend
radius and sheet thickness. Nothing in M1–M7 waits on it.
| WP | What | Files | Done when | Needs |
|---|---|---|---|---|
| 23 | Bend model: bend allowance / K-factor, bend regions from bend lines, fold order; flat ↔ folded consistency checks | `fold.py` | Folding then unfolding a synthetic part reproduces the flat pattern within 0.1 mm | 11, 20 |
| 24 | 3D sheet-metal solid from the folded model; STEP export (choose a library then; no new heavy dependency without asking) | `fold.py`, `export3d.py` | Synthetic parts export valid STEP that opens in a CAD viewer; thickness and angles match the notes | 23 |
| 25 | 3D preview and export in the app; conflict report for unfoldable or self-intersecting parts | `app/` | Photo → flat DXF + folded STEP in one run on real sketches | 17, 24 |

Critical path: 1 → 3 → 4 → 7 → 10 → 11 → 12 → 17. Real-photo collection
(15/16) is the main risk and needs the user's sketches early.

## 6. How we build: plan and review here, build and refine on Sonnet

For each WP:
1. **Brief (Opus, here).** A self-contained brief with the goal, the files it
   may touch, the interfaces from §3 it must honour, and the done-when check
   as a runnable command plus threshold. It also states what not to change.
2. **Build (Sonnet subagent).**
   - The subagent implements the WP and adds tests, then runs pytest and the
     WP's benchmark.
   - It reports what changed, the numbers, and anything it could not do.
   - WPs marked ∥ run at the same time in separate worktrees.
3. **Review (Opus, here).**
   - Read the diff and rerun the tests and benchmark independently (the
     subagent's numbers are not trusted on their own).
   - Look at failure images and check the code against §3/§4.
4. **Refine (Sonnet).** Review findings go back to the same subagent as a
   numbered list, and it repeats from step 2 until the review passes.
5. **Commit (here).**
   - One local commit per WP, with the benchmark numbers in the message.
   - Baselines are updated in `docs/`.
   - Nothing is pushed unless the user asks.

Ground rules for every brief:
- Existing tests must keep passing.
- Benchmarks are run on unseen seeds (tuning uses seed 1000, reporting uses
  7000+).
- No new heavy dependencies without asking.
- Windows paths: read images with `np.fromfile` + `imdecode`.
- Every new module gets a docstring that explains the method.

### WP12: pipeline entry point (implemented)

`pipeline.run(photo, PipelineOptions) -> PipelineResult` keeps every intermediate and per-stage timings;
`convert` and `demo` are built on it with unchanged flags and outputs, and `python -m sketch2cad.bench <name>`
dispatches to the existing benchmarks. Experimental stages (WP8 separation, WP10 reading, WP11 solver) are
opt-in flags, off by default. `PipelineResult` has the fields listed in `docs/pipeline.md` (it uses the names
`preprocess`, `detections`, `reconstruction`, `annotations`, `dimensions`, `solve_report`, `timings_ms`
rather than the sketch in section 3). See `docs/pipeline.md`.
