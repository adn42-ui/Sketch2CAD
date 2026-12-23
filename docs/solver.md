# WP11: constraint inference, least-squares solve and conflict report

Module: [`src/sketch2cad/solve.py`](../src/sketch2cad/solve.py). Benchmark: [`src/sketch2cad/bench_solve.py`](../src/sketch2cad/bench_solve.py).
Raw benchmark output: [`solve_baseline.txt`](solve_baseline.txt). Tests: `tests/test_solve.py`, `tests/test_solve_integration.py`.

**Every number in this file is synthetic.** No real sketch has been through the solver. Results that use ground-truth
dimensions are an **upper bound** for what any dimension reader (WP10) could give, not end-to-end accuracy.

## What it does

`solve_pattern(pattern, dimensions, options)` takes the pattern `reconstruct()` built (without the 0.5 mm grid)
and a list of `dimensions.DimensionInput`, and returns `SolveResult(pattern, report, constraints, scale)`.
It is **opt-in**: `ReconstructOptions(solve=True, dimensions=[...])`. With the default options `reconstruct()` takes
exactly the old code path (checked, see "Solver off").

### Method

1. **Model.** Every coordinate is a slot (outline/cutout vertex x, y, arc centre and radius, hole centre and
   diameter, bend end points). A line within 3 degrees of horizontal or vertical merges the two slots it keeps
   equal (exact by construction, as a sketch kernel does); merged slots are one solver parameter. Slots of
   bend ends join the outline edge they end on, and collinear bends share a coordinate.
2. **Inferred constraints** (`Constraint(kind, refs, value, weight)`): `horizontal`, `vertical`, `collinear`
   (realised by merging), `parallel` and `perpendicular` (slanted lines of one loop, within 3 degrees),
   `equal_legs` (45 degree chamfers), `tangent` (arc end vs neighbouring line, observed within 8 degrees),
   `on_circle` (arc end points on the circle), `on_edge` (bend end on a slanted outline edge), `equal_length`
   (two lines within 1.5 %, **off by default**: it cost fully correct on the tuning seeds, 72 vs 75 %), and `coord` (the
   soft "stay at the drawn value", weight 1). From dimensions: `coord_diff` (x or y distance), `distance`
   (aligned distance of two points), `diameter`, `radius`. `concentric` and `angle` dimensions are not implemented.
3. **Weights.** observation 1 (sigma 1 mm), soft inferred 20, structure (tangent, on circle) 1000, hard
   dimensions 1000, grid tidy 100. `scipy.optimize.least_squares` (trf, finite-difference Jacobian).
4. **Dimension -> feature matching by anchors** (never by index). Anchors are mapped into the model frame
   (`pattern_mm`: an `Alignment`; `page_px`: the `PixelFrame` that `reconstruct` records), then the nearest
   feature of the right type is taken only if no other candidate is comparably near (`unmatched` otherwise).
   An outline edge also needs the right orientation and overlap along the edge.
5. **Scale from the dimensions.** Every hard length, diameter and radius implies `value / drawn`; the group
   that agrees within `max(15 %, 2 mm)` (1 mm for diameters and radii) wins and the scale is the least-squares fit over it
   (absolute error: drawing noise does not grow with length). With `--width-mm` the scale is fixed and the
   dimensions are only checked. A scale that rests on one dimension is flagged "cannot be cross-checked"; a scale that
   would make the page implausibly large (outside 50-800 mm long side) is not applied.
6. **Rejection, not fitting.** A hard dimension off by more than the tolerance is `rejected_disagrees` and
   leaves the geometry unchanged. A dimension that is applied but moves the drawn geometry by more than 1 mm is
   still listed in the report ("moves the drawn geometry by x mm").
7. **Diagnostics.**
   - *Contradictory*: after the solve the residual of every hard dimension must be below 0.05 mm. If not, each
     member of the conflict set is tried for removal; the culprits are named. If one member disagrees with the
     drawing at least 1.5x more than the next, only that one is dropped; otherwise **all** members are left out ("which one is wrong
     cannot be told"). The scale is re-estimated without dropped dimensions.
   - *Redundant*: a dimension whose Jacobian row lies in the span of the other rows (structure, inferred
     geometry, other dimensions; rank by SVD). The report gives the value the others imply and whether it is consistent.
   - *Insufficient*: the null space of the Jacobian (with the origin pinned) names the parameters that no
     dimension or geometric relation fixes; they keep the drawn geometry (then the grid tidy-up). "Scale not
     determined" is reported when no dimension fixes it.
8. **Reliability.** Only `reliability == "hard"` inputs become constraints. A `candidate` is checked against
   the solved geometry and ranked (which of `value` / `alternatives` agrees; exactly one -> reported as the one
   that agrees) and the use is written into the report (`candidate_use`). It never enters the solve and never writes a
   bend note or a thickness.
9. **Output.** Origin at the outline's bottom-left (as `reconstruct` does). Applied diameters and radii are written exactly.
   Grid tidy-up (`tidy_grid_mm`, 0.5 mm; `None` = off): parameters that no dimension touches are pulled to the grid and the
   solve is repeated; the tidy is essential (without it hole diameters are not exact and fully correct falls from 75 % to 19 %
   on the tuning seeds). Bend direction, angle and inner radius come from hard `bend_note` inputs; thickness from `thickness`. If the
   refined pattern fails `validate()` the drawn pattern is returned with a warning.

### Known limits

- The solver refines what the pipeline already drew: **it cannot add a missing feature or fix a missing/lost corner**
  (topology), or a missed hole. These dominate the "fully correct" failures (below).
- The input geometry is the pipeline's output (axis snapping within 5 degrees already applied by `reconstruct`); the raw
  graph is not re-fitted, so the 3 degree horizontal/vertical inference rarely has anything left to decide.
- Not supported: angle dimensions, chamfer callouts, slot dimensions (slots are passed through and grid-tidied), `count > 1`
  (`2x O6` is applied to the matched hole only), concentric inference, hole alignment inference.
- `pattern_mm` inputs need an `Alignment`; the harness gets it from bounding boxes (`align_by_bbox`; no dimension value enters it).
  WP10 `page_px` inputs use the exact pixel mapping of `reconstruct` but were **not** run against real WP10 output here (no (d) result).

## Results (synthetic; dimensions from the ground truth = upper bound)

Development seeds 7400 and 8000, 100 `annotated` drawings each (never tuned on; tuning used seeds 1000-1099: equal length off,
tidy on, tolerances). The frozen final test set was not used. Command:
`python -m sketch2cad.bench_solve --n 100 --seed S --front F --corruptions`. "Fully correct" is `bench_reconstruct.score_patterns`
unchanged (topology right, outline and every position within 1 mm, hole diameters exact, all counts right).

Three front ends feed the same reconstruction and solver (the solver cannot repair what they get wrong):

- `gt`: detections derived from the ground truth with endpoint noise (`bench_reconstruct.gt_detections`). Isolates reconstruction + solver.
- `clean`: full photo chain, part drawn without its annotations (perfect text/dimension separation); dimensions still from the ground truth.
- `photo`: full photo chain with annotations and `detect(separate=True)` (what the pipeline does today).

Fully correct, solver off vs on (GT dimensions):

| front | seed | (a) off, width given | (a0) off, no scale | (b) solver, scale from dims | (bw) solver, width given |
|---|---|---|---|---|---|
| gt | 7400 | 64.0 % | 0.0 % | 64.0 % | 65.0 % |
| gt | 8000 | 73.0 % | 1.0 % | 77.0 % | 77.0 % |
| clean | 7400 | 14.0 % | 0.0 % | 14.0 % | 15.3 % |
| clean | 8000 | 20.0 % | 0.0 % | 20.0 % | 20.4 % |
| photo | 7400 | 1.0 % | 0.0 % | 1.0 % | 1.2 % |
| photo | 8000 | 3.0 % | 0.0 % | 3.0 % | 3.6 % |

- **Target (>= 70 %) is met on the `gt` front for seed 8000 (77 %) and missed for seed 7400 (64 %; mean 70.5 %), and is not met
  on any photo front.** On the photo fronts the limit is detection (topology right 18-60 %, feature counts right 15-65 %), which
  dimensions cannot fix. On the `gt` front the failures left are lost sub-drawable corner features (topology right 80 %/87 %).
  Among drawings with the right topology, (b) is 80 % (7400) and 89 % (8000) fully correct.
- **The solver does not raise "fully correct" over the existing pipeline when the width is given** (a vs bw: within +-1.3 points on
  every row; 5 improved / 1 regressed on gt 8000, 3 / 3 on gt 7400). The existing 0.5 mm grid is already
  accurate enough for the 1 mm criterion. What it adds: **scale from the dimensions** (no `--width-mm`: 0-1 % without any scale becomes
  equal to the width-given result on the `gt` front, scale error median 0.05 %, p90 0.5 %), **bend direction/angle from notes**
  (gt front 100 % correct vs 69-75 % direction and 44-47 % direction+angle assumed up/90; clean 81-82 %), exact diameters/radii, and the diagnostics below.
- Scale-recovery error ((b), worst of width/height relative error): gt median 0.05 %/0.04 %, p90 0.54 %/0.48 % (seeds 7400/8000); clean median 0.35 %/0.36 %,
  p90 12.4 %/2.4 % (outline errors of the detector); photo median 15 %/11 % (outline wrong in most drawings).
- On photo fronts most dimensions cannot be matched (`unmatched` 249/252 of about 350): the feature they refer to was not detected.
  That is reported, not guessed.
- A bend note is only written to a bend that was matched by its anchors, so bend accuracy on the photo front is limited by the bends detected.

### Corrupted ground-truth dimensions (seed 7400 / 8000, `gt` front; ONE corruption per run)

| corruption | fully correct 7400 / 8000 (clean: 64 / 77) | reported | silent | silent and distorted > 1 mm |
|---|---|---|---|---|
| value noise N(0, 0.3 mm) on every dimension | 27 % / 34 % | 40 % / 42 % | 60 % / 58 % | 6 % / 3 % |
| one value x10 (decimal point) | 43 % / 51 % | 100 % / 100 % | 0 % / 0 % | 0 % / 0 % |
| two dimensions swap targets | 46 % / 56 % | 95 % / 90 % | 5 % / 10 % | 0 % / 0 % |
| one dimension dropped | 44 % / 50 % | 100 % / 100 % (listed as unconstrained) | 0 % / 0 % | 0 % / 0 % |
| one candidate with a wrong best value (truth only in `alternatives`) | 44 % / 52 % | 100 % / 100 % | 0 % / 0 % | 0 % / 0 % |

- The x10 value was never applied and never moved the geometry (rejected as disagreeing with the drawing). When it is the only
  scale evidence it is refused by the page-size plausibility check (unit test), and when it is not, by the scale consensus.
- A wrong candidate was never applied (`candidate applied as constraint: 0`), and every use is written to the report (checked or ranked).
- **Silent absorption is not zero for small errors**: noise of 0.3 mm per dimension is, by design, within tolerance and mostly
  unreported (60 % silent); it distorts the solved geometry by more than 1 mm in 6 %/3 % of the drawings with nothing in the report. Two swapped
  dimensions with similar values (within the 15 % / 2 mm tolerance) are applied to the wrong feature in 5-10 % of the runs and nothing
  is reported unless the value moves the drawing by more than 1 mm. A written value that differs from the drawing by up to 15 % is
  accepted by specification (a hand sketch is not to scale); we only list those that move the geometry by more than 1 mm.
- "Distorted" is measured against the solve that correctly discards the corrupted input(s). The fully-correct drop after a corruption
  (64 -> 43-46 %) is not distortion: a rejected or missing dimension leaves its feature at the drawn (noisy) position.

### Diagnostics in practice (unit tests on hand-made shapes, and the benchmark)

- Contradictory: `W=100`, hole at 20 and 50 from the left, written gap 33 (drawn 30) -> culprits `[h0, h1, gap]`, `gap` dropped (only it
  disagrees with the drawing), drawn geometry kept; with 22/52/33 (nothing decisive) all three are dropped.
- Redundant: the same set with gap 30 -> `gap` redundant, implied value 30.0, consistent (benchmark: redundant 4-6 of 100 drawings).
- Insufficient: every drawing in the benchmark (the generator does not dimension everything): the report lists the free parameters
  (vertices, hole centres, ...) and says they keep the drawn geometry; with no dimension at all: "No dimension fixes the scale".

### Solver off

`reconstruct()` with the default options is the old code path: `bench_reconstruct` on classic seed 7000 (n=100) and varied seed
7100 (n=100) gives output byte-identical to main at c7ccfc5 (fully correct 45.9 % and 22.7 %), and the `reconstruct()` JSON of 270 reconstructions
(width given, none, both) is identical to main's. `tests/test_solve_integration.py::test_solver_off_is_the_old_path_and_ignores_dimensions` checks it on every run.

### Not achieved

- Fully correct >= 70 % on annotated synthetic drawings with GT dimensions: met on 1 of 2 dev seeds with the GT-driven front end only. Not met with photo detection (1-3 % with `separate`, 14-20 % with perfect separation).
- Not run: (d) WP10 reader output (`from_read_annotations`), so no end-to-end number exists.

## Unreliable readings: lost decimal point, dropped or extra digit (reading guard)

**Every number below is SYNTHETIC** (tuning seeds 1000-1099, reported on development seeds 7400 and 8000, see `solve_baseline.txt`). No real sketch has been through this.

Problem (E19): WP10 read "146.5" as "146" with status hard. The 0.5 mm difference is far inside the acceptance tolerance
(`max(15 %, 2 mm)`), so it was applied and broke a drawing that was right. WP10 also drops digits ("149" -> "14") and
decimal points ("293.5" -> "2935"); the tolerance and the x10 check catch the large cases, not the small ones.

### What the solver does now

The guard looks only at inputs with `source == "wp10"` (ground-truth and user inputs behave as before; the guard is off with
`SolveOptions(reading_guard=False)`). For a hard length, diameter or radius it takes the reading's text
(`DimensionInput.text`; the token that equals the value, else the value itself), builds the **variants** the text could have been
before a typical misread (`_variants`), and compares reading and variants with what the drawing shows (`m`, the drawn
measure at the fitted scale):

- variants: the lost half step (`v + 0.5`: "146" -> 146.5); the decimal point inserted at every position ("1465" -> 146.5, 14.65,
  1.465); one digit 0-9 inserted at every position ("14" -> 149, 114, 140, ...); each digit deleted ("146" -> 14, 16, 46);
  and WP10's own `alternatives`.
- measurement uncertainty: `sigma = stroke_mm * sqrt(2) / 2` (each of the two edges that bound a distance is placed to within half a pen
  width; `stroke_mm` is the pen width in drawn mm and is scaled by the fitted scale `k`). With an unknown stroke the 0.5 mm grid
  step is used. This is derived from the drawing, not tuned. `u = 2 sigma` is the "fits the drawing" distance.
- **A reading is suspect** (status `suspect`, not applied, drawn geometry kept, listed in the report) when
  (a) a variant fits the drawing (`|w - m| <= u`) and fits better than the reading by more than one sigma
  (no margin for a variant that WP10 itself lists in `alternatives`), or
  (b) the text is an integer and the drawing puts it nearer `v + 0.5` than `v` (`m - v > 0.25`, `|v + 0.5 - m| <= u`): a lost ".5"
  cannot be excluded, and the drawing alone cannot decide below one sigma. This rule is `half_step_guard` and costs correct integers (below).
- Suspect readings are removed before the final fit, so they take no part in the constraints or in the scale (the fit is repeated).
- **Suggestions.** `DimReport.suggestion` holds a variant only if exactly one variant fits the drawing within `u`; it is
  written in `detail` as "suggestion only" and is **never applied**. Ambiguous cases (146 and 146.5 both fit) give none. A reading
  that already disagrees with the drawing (`rejected_disagrees`) gets the same suggestion ("19" drawn 149 -> 149).
- The decision not to apply (rather than apply a corrected value) is deliberate: the drawing cannot confirm a variant to better than
  about one sigma, and a hard constraint from a guess is the failure we are removing. The unapplied dimension leaves the drawn
  geometry, which the 0.5 mm grid tidy rounds.

### Reporting what is applied

An applied dimension that moves the geometry by more than one sigma of the drawing's own measurement (previously a fixed 1 mm) is
listed ("moves the drawn geometry by x mm"; `DimReport.notice`; `SolveReport.flagged()`), for every source. This changes the report only,
not the geometry. It needs `SolveOptions.stroke_mm`; without it the 1 mm rule applies.

### Not possible

- A decimal lost below the drawing's noise is **not detectable from the drawing**: 146 vs 146.5 differ by less than one sigma
  (about 0.6 mm at a 0.9 mm pen). Rule (b) is a prior-based choice, not evidence, and costs some correct integer readings (below).
- `stroke_mm` is not yet passed by `reconstruct()` (not part of this change): callers (the benchmark does) set `SolveOptions.stroke_mm`.
  Proposed: `reconstruct` sets `stroke_mm = det.stroke_width / px_per_mm_of_the_drawn_scale` when it builds the solver call.

Benchmark: `bench_solve.py` adds corruption kinds `decimal_lost` (146.5 -> 146 or 1465; 12.5 -> 12 or 125), `digit_dropped` (149 -> 14, 19 or 49)
and `wp10_clean` (nothing wrong, inputs only relabelled as WP10 readings, to measure what the guard costs). The original kinds
and scoring are unchanged; two new columns (`dist>0.4mm`, `silent+d>0.4`) were added. `--no-guard` gives the pre-guard behaviour.

### Results (SYNTHETIC; development seeds 7400 / 8000, n = 100, ground-truth detections `gt` and perfect-separation `clean` fronts)

Baseline (`--no-guard`) -> guard. Fully correct / reported / silent / silent and moved > 1 mm. Full tables in `solve_baseline.txt`.

| kind | gt 7400 | gt 8000 | clean 7400 | clean 8000 |
|---|---|---|---|---|
| decimal_lost | 51 -> 58 / 66 -> 83 / 34 -> 17 / 12 -> 9 | 56 -> 61 / 57 -> 85 / 43 -> 15 / 4 -> 3 | 11 -> 11 / 77 -> 91 / 23 -> 9 / 8 -> 7 | 12 -> 12 / 60 -> 82 / 40 -> 18 / 7 -> 4 |
| digit_dropped | 42 -> 42 / 100 / 0 / 0 | 46 -> 46 / 100 / 0 / 0 | 9 -> 9 / 100 / 0 / 0 | 7 -> 7 / 100 / 0 / 0 |
| noise (GT source, N(0, 0.3 mm)) | 27 -> 27 / 40 -> 47 / 60 -> 53 / 6 -> 4 | 34 -> 34 / 42 -> 56 / 58 -> 44 / 3 -> 2 | 5 -> 5 / 69 -> 73 / 31 -> 27 / 2 -> 1 | 13 -> 13 / 65 -> 71 / 35 -> 29 / 1 -> 0 |
| wp10_clean (cost) | 64 -> 63 | 77 -> 76 | 14 -> 14 | 20 -> 19 |

The other original kinds (x10, swap, drop, cand_wrong) have identical fully-correct values; swap is now 100 % reported on `gt` (95 / 90 % before). Uncorrupted
ground-truth inputs (clean (b)): 64 / 77 / 14.0 / 20.0 % fully correct, unchanged. Remaining weaknesses: a lost ".5" that the drawing cannot distinguish stays
silent in 9-17 % (moved > 1 mm in 3-9 %); `noise` stays largely silent because 0.3 mm misreads are below one sigma by design; the half-step rule costs
about one point of fully correct on correct WP10 integers (`wp10_clean`) and 6 % of drawings move by more than 0.4 mm (drawn value kept instead of the integer).

Solver off: `reconstruct()` with default options is untouched (the guard lives in `solve.py`, imported only when `solve=True`); `bench_reconstruct` classic seed 7000 n=100
(fully correct 45.9 %) is byte-identical between this branch and main at 9775d04.
