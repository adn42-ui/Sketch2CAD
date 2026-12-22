# Why only 9% of "varied" drawings come out fully correct

Failure analysis of the end-to-end pipeline on the `varied` synthetic shapes
(L, T, U, notched and tabbed outlines, chamfers, fillets, rectangular cutouts).
Analysis only: no pipeline code was changed.

> **All of this is synthetic data.** Every drawing is a computer-generated
> "hand drawing" that was rendered, warped and photographed by the simulator.
> None of these numbers describe real photos of real sketches, and none must
> be quoted as real-world accuracy. Seeds 8100 and 8200 (n = 100 each) are
> *development / validation* data. No test seed block was run or created; the
> frozen final test set (seeds 900000 and above) was not touched.

> **Reviewer's note (Opus, 22 Dec 2026).** Item 1 below calls 51 failures "not the pipeline's
> fault". That is true for this metric, but not for the user: if a real drawing has a 2 mm
> chamfer or radius, the DXF we produce really is missing it. The feature is dropped because a
> thick pen makes it unmeasurable, not because it doesn't matter. Two honest ways forward:
> (a) read the size from a written callout ("R2", "2x45°"), planned in WP10/WP11, or
> (b) leave the metric strict and report a second, clearly labelled number that ignores
> sub-drawable corners. Do not relax the headline metric to raise the score.

## 1. The short answer

Of 200 drawings, 19 (9.5%) are fully correct. Of the 181 that are not:

1. **About a quarter (28% of failures, 25.5% of all drawings) are not the
   pipeline's fault at all.** Even if the detector were perfect (we feed it
   the true lines), these drawings fail, because the true outline contains a
   small chamfer or corner radius that is thinner than two pen widths. The
   pipeline drops such features on purpose (a 2 mm chamfer drawn with a
   1.5 mm marker is a dot), but the "outline within 1 mm" test still counts
   them. This is a metric/generator inconsistency, not a model failure
   (section 4).
2. **Almost everything else (70% of failures) is detection**, mainly outline
   edges that are missed or only partly found (short notch/tab edges and
   chamfers), rounded corners read as straight chamfers, rectangular cutouts
   read as round holes or slots, and hole diameters measured a little too
   small. Most of these drawings (79 of 127) have **two or more independent
   detection errors**, so fixing any single one rarely turns a drawing
   correct.
3. **Preprocessing (1.5%) is minor. The graph and reconstruct stages
   contribute nothing on their own**: with true detections they reproduce the
   drawing exactly (apart from item 1), and they tolerate 2 px of endpoint
   noise at no cost.

## 2. What "fully correct" demands

Defined in `bench_reconstruct.py`. A drawing is fully correct only if all hold:
outline topology right (same number of lines and arcs, ignoring corner
features under two pen widths); outline within 1 mm (Hausdorff distance);
every hole, slot, bend and cutout position within 1 mm; every hole diameter
*exactly* right (to the 0.5 mm grid); and the counts of holes, slots, bends
and cutouts all right. A typical varied drawing has 5 or more such features
(82 of 200 have 7 or more), so one error anywhere fails the drawing.

## 3. Method

* Drawings are regenerated exactly as `bench_reconstruct --shapes varied
  --both` does (width and height given), seeds 8100 and 8200, n = 100 each.
  The fully-correct counts match that benchmark (see section 9).
* **Counterfactual repair.** The pipeline's detections are compared with the
  true drawing mapped onto the page. Every difference found (a missed edge, a
  spurious line, a chamfer read as an arc, ...) has a repair: add the true
  edge, delete the false line, and so on. The *unchanged* reconstruction is
  rerun with repairs applied. A difference is only called a cause if repairing
  it makes the drawing fully correct. Repairs are applied in priority order
  until the drawing is correct, then pruned to a minimal set. A one-item set
  is a *sole cause*; larger ones are *compound* and are counted under their
  highest-priority member (missed outline edge first, then chamfer/arc, then
  spurious lines, then cutouts, holes, slots, bends).
* If piecewise repairs do not fit together (exact true geometry placed next to
  hand-wobbled ink), whole groups (outline, holes, slots, bends) are replaced
  by truth instead, and the cause is the highest-priority difference inside
  the smallest group that works (34 drawings). If a group works but contains
  no categorical difference, the cause is reported as "geometry too inexact".
* **Oracle ladder.** The fully-correct rate when parts of the detections are
  replaced by truth (section 5).
* Preprocess check: the true outline mapped to the page must lie within 2.5
  mm of ink for at least 85% of its length.
* No drawing is "undetermined" in the primary table, and none of the 181
  failures needed a stage the method cannot see. The weaker points are listed
  in section 8.

## 4. Primary cause (first failing stage)

Stage order: 1 preprocess, 2 detection, 3 graph, 4 reconstruct, 5 metric
artefact. "Sole cause" = repairing that one difference alone fixes the
drawing.

<!-- tables:overview -->
| seed | drawings | fully correct | rate | rate with the consistent outline test |
|---|---:|---:|---:|---:|
| 8100 | 100 | 9 | 9.0% | 14.0% |
| 8200 | 100 | 10 | 10.0% | 12.0% |
| both | 200 | 19 | 9.5% | 13.0% |
<!-- /tables:overview -->

<!-- tables:primary -->
| first-failing cause | drawings | % of failures | % of all | of which sole cause |
|---|---:|---:|---:|---:|
| **1 Preprocess** | **3** | **1.7%** | **1.5%** |  |
| &nbsp;&nbsp;preprocess: true outline > 2.5 mm off the ink (rectification or extreme hand wobble; not separable) | 3 | 1.7% | 1.5% | 3 |
| **2 Detection** | **127** | **70.2%** | **63.5%** |  |
| &nbsp;&nbsp;missed outline edge | 33 | 18.2% | 16.5% | 7 |
| &nbsp;&nbsp;outline edge partly detected | 18 | 9.9% | 9.0% | 5 |
| &nbsp;&nbsp;arc reported as chamfer | 17 | 9.4% | 8.5% | 5 |
| &nbsp;&nbsp;rectangular cutout read as hole | 14 | 7.7% | 7.0% | 5 |
| &nbsp;&nbsp;hole size wrong | 10 | 5.5% | 5.0% | 7 |
| &nbsp;&nbsp;missed cutout edge | 10 | 5.5% | 5.0% | 4 |
| &nbsp;&nbsp;rectangular cutout read as slot | 7 | 3.9% | 3.5% | 3 |
| &nbsp;&nbsp;line/arc/feature geometry too inexact (no categorical error): outline | 6 | 3.3% | 3.0% | 6 |
| &nbsp;&nbsp;dashed bend read as cut | 5 | 2.8% | 2.5% | 0 |
| &nbsp;&nbsp;missed hole | 3 | 1.7% | 1.5% | 3 |
| &nbsp;&nbsp;missed arc | 1 | 0.6% | 0.5% | 1 |
| &nbsp;&nbsp;spurious arc | 1 | 0.6% | 0.5% | 1 |
| &nbsp;&nbsp;missed bend | 1 | 0.6% | 0.5% | 0 |
| &nbsp;&nbsp;chamfer reported as arc | 1 | 0.6% | 0.5% | 1 |
| **3 Graph** | **0** | **0.0%** | **0.0%** |  |
| **4 Reconstruct** | **0** | **0.0%** | **0.0%** |  |
| **5 Metric artefact** | **51** | **28.2%** | **25.5%** |  |
| &nbsp;&nbsp;metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test | 51 | 28.2% | 25.5% | 51 |
<!-- /tables:primary -->

How to read the rows:

* **missed outline edge** (33) and **partly detected** (18): the outline
  cannot close if one side is missing. 21 of the 33 total misses are short
  straight edges of notches/tabs/steps and 12 are chamfers; 15 are shorter
  than 5 pen widths and 9 are 5 to 10:

<!-- tables:miss_kind -->
| missed outline edge, kind | drawings |
|---|---:|
| short straight edge (notch / tab / step) | 21 |
| chamfer | 12 |
<!-- /tables:miss_kind -->

<!-- tables:miss_len -->
| missed outline edge, length | drawings |
|---|---:|
| under 5 stroke widths | 15 |
| 5 to 10 stroke widths | 9 |
| 10 to 20 stroke widths | 3 |
| over 20 stroke widths | 6 |
<!-- /tables:miss_len -->

* **arc reported as chamfer** (17): a rounded corner (fillet) is detected as a
  straight line across the corner, and the neighbouring lines run through the
  corner. The reverse (chamfer read as arc) is rare (1 primary, 2 secondary).
  Counting every role, 72 of 200 drawings have some chamfer/arc error.
* **rectangular cutout read as hole / slot** (14 + 7): the closed rectangle is
  classified as a hole or slot, so its four edges never reach the outline
  graph. **missed cutout edge** (10) is the partial version.
* **hole size wrong** (10 primary): the hole is found but its diameter, after
  rounding to 0.5 mm, is not the true one. Measured diameters are on average
  0.09 mm too small (std 0.17 mm; bias -0.16 mm and only 65% exact for pen
  widths above 1.8 mm, versus 88% exact below 0.9 mm). 70 of 200 drawings have
  at least one wrong hole diameter, which makes this the most widespread
  single problem, but it is usually accompanied by something else.
* **Graph stage: 0 primary.** The convex-hull fallback was used in only 5
  failing drawings, every one of which had a missed or broken outline edge
  or an arc/chamfer error upstream. In no case did the graph fail to close the
  outline although all edges were detected. (The 6 drawings with no pattern at
  all are likewise detection or preprocess failures.)

<!-- tables:graph -->
| graph stage | failing drawings |
|---|---:|
| convex-hull fallback used (outer loop did not close) | 5 |
|   of which with no outline-edge / arc / spurious-line difference found | 0 |
| reconstruction returned no pattern at all | 6 |
<!-- /tables:graph -->

* **Reconstruct stage: 0 primary.** With true detections the only failures are
  the metric artefact below. The reconstruct warnings that appear in failing
  drawings (corner features dropped as too small in 9, a feature dropped as
  invalid in 27) are consequences of upstream detection errors.

### The metric artefact (51 drawings, 25.5% of all)

With true detections the reconstruction reproduces the *sharpened* true
outline (corner features under two pen widths turned into sharp corners)
exactly (vertex error 0.0 mm). It still fails the 1 mm outline test because
that test measures against the *unsharpened* outline, while the topology test
(and the pipeline) forgive those corners. A chamfer with a 2 mm leg moves the
outline by 1.4 mm when dropped. The median drawable threshold is 2.6 mm
(10th to 90th percentile 1.8 to 4.0 mm) because the simulated pen is 1.3 mm
wide at median (up to 2 mm) at the drawing's scale, while the generator draws
chamfers and radii down to 1 to 2 mm. It hits notched (17 of 37) and tabbed
(16 of 35) outlines hardest.

If the 1 mm outline test were made against the sharpened outline ("consistent
outline test"), the real pipeline would be 13.0% fully correct instead of
9.5% (+7 drawings), and the ceiling set by perfect detection would rise from
74% to 100% (section 5). Whether that is the right fix, or whether the
generator should stop producing features below the drawable threshold, is a
judgement for the project owner; the report only quantifies it. A third
option, making the reconstruction keep features down to one pen width, is a
real-world question that synthetic data cannot answer.

## 5. Oracle ladder

Fully-correct rate when the listed parts of the detections are replaced by
the true ones (endpoint noise 0 unless stated), rest real. Left rate = strict
metric (as benchmarked); right rate = consistent outline test. "Outline" means
all cut lines and arcs including cutout edges and corners.

<!-- tables:ladder -->
| detections replaced by ground truth | fully correct | rate (of 200) | rate with the consistent outline test |
|---|---:|---:|---:|
| real | 19 | 9.5% | 13.0% |
| gt holes | 29 | 14.5% | 19.5% |
| gt slots | 19 | 9.5% | 13.5% |
| gt bends | 19 | 9.5% | 13.0% |
| gt outline | 64 | 32.0% | 46.0% |
| gt holes+slots | 29 | 14.5% | 20.0% |
| gt holes+slots+bends | 30 | 15.0% | 20.5% |
| gt outline+bends | 77 | 38.5% | 53.5% |
| gt outline+holes+slots | 122 | 61.0% | 84.5% |
| gt all (0 px) | 148 | 74.0% | 100.0% |
| gt all + 1 px noise | 147 | 73.5% | 99.0% |
| gt all + 2 px noise | 147 | 73.5% | 98.5% |
| gt all + 3 px noise | 139 | 69.5% | 96.0% |
<!-- /tables:ladder -->

Reading it:

* The top rung is **74%, not 100%**: that is the ceiling the metric imposes on
  an otherwise perfect pipeline (the 26% above).
* The outline is by far the biggest single lever: true outline alone gives
  32% (from 9.5%), while true holes, slots or bends alone give 14.5%, 9.5%
  and 9.5%. Slots and bends alone do nothing because other errors remain.
* The outline, holes and slots together give 61%; bends are the last piece.
* Graph and reconstruct are not limiting: 1 and 2 px of endpoint noise cost
  at most one drawing and 3 px costs 9 of 148 (a Gaussian-noise oracle, which
  is easier than real wobble).
* Caveat: "true detections" are perfectly straight lines at the true
  positions. Real hand-wobbled ink is harder even for a perfect detector, so
  these ceilings are optimistic.

Same ladder re-run with the consistent outline test used throughout (every
repair search and cause assignment redone):

<!-- tables:overview_c -->
| seed | drawings | fully correct | rate | rate with the consistent outline test |
|---|---:|---:|---:|---:|
| 8100 | 100 | 14 | 14.0% | 14.0% |
| 8200 | 100 | 12 | 12.0% | 12.0% |
| both | 200 | 26 | 13.0% | 13.0% |
<!-- /tables:overview_c -->

<!-- tables:primary_c -->
| first-failing cause | drawings | % of failures | % of all | of which sole cause |
|---|---:|---:|---:|---:|
| **1 Preprocess** | **3** | **1.7%** | **1.5%** |  |
| &nbsp;&nbsp;preprocess: true outline > 2.5 mm off the ink (rectification or extreme hand wobble; not separable) | 3 | 1.7% | 1.5% | 3 |
| **2 Detection** | **171** | **98.3%** | **85.5%** |  |
| &nbsp;&nbsp;missed outline edge | 57 | 32.8% | 28.5% | 9 |
| &nbsp;&nbsp;outline edge partly detected | 23 | 13.2% | 11.5% | 8 |
| &nbsp;&nbsp;arc reported as chamfer | 19 | 10.9% | 9.5% | 5 |
| &nbsp;&nbsp;rectangular cutout read as hole | 14 | 8.0% | 7.0% | 5 |
| &nbsp;&nbsp;missed cutout edge | 12 | 6.9% | 6.0% | 4 |
| &nbsp;&nbsp;hole size wrong | 12 | 6.9% | 6.0% | 9 |
| &nbsp;&nbsp;rectangular cutout read as slot | 8 | 4.6% | 4.0% | 3 |
| &nbsp;&nbsp;line/arc/feature geometry too inexact (no categorical error): outline | 7 | 4.0% | 3.5% | 7 |
| &nbsp;&nbsp;missed hole | 5 | 2.9% | 2.5% | 4 |
| &nbsp;&nbsp;spurious arc | 5 | 2.9% | 2.5% | 4 |
| &nbsp;&nbsp;dashed bend read as cut | 5 | 2.9% | 2.5% | 0 |
| &nbsp;&nbsp;missed arc | 1 | 0.6% | 0.5% | 1 |
| &nbsp;&nbsp;missed bend | 1 | 0.6% | 0.5% | 0 |
| &nbsp;&nbsp;chamfer reported as arc | 1 | 0.6% | 0.5% | 1 |
| &nbsp;&nbsp;missed slot | 1 | 0.6% | 0.5% | 1 |
| **3 Graph** | **0** | **0.0%** | **0.0%** |  |
| **4 Reconstruct** | **0** | **0.0%** | **0.0%** |  |
| **5 Metric artefact** | **0** | **0.0%** | **0.0%** |  |
<!-- /tables:primary_c -->

<!-- tables:ladder_c -->
| detections replaced by ground truth | fully correct | rate (of 200) | rate with the consistent outline test |
|---|---:|---:|---:|
| real | 26 | 13.0% | 13.0% |
| gt holes | 39 | 19.5% | 19.5% |
| gt slots | 27 | 13.5% | 13.5% |
| gt bends | 26 | 13.0% | 13.0% |
| gt outline | 92 | 46.0% | 46.0% |
| gt holes+slots | 40 | 20.0% | 20.0% |
| gt holes+slots+bends | 41 | 20.5% | 20.5% |
| gt outline+bends | 107 | 53.5% | 53.5% |
| gt outline+holes+slots | 169 | 84.5% | 84.5% |
| gt all (0 px) | 200 | 100.0% | 100.0% |
| gt all + 1 px noise | 198 | 99.0% | 99.0% |
| gt all + 2 px noise | 197 | 98.5% | 98.5% |
| gt all + 3 px noise | 192 | 96.0% | 96.0% |
<!-- /tables:ladder_c -->

(The right-hand column repeats the left one in this run.) With a consistent
test the metric artefact disappears, detection accounts for 98% of failures,
and missed or partly detected outline edges are 41% of them.

## 6. Secondary causes

Other differences present in a failing drawing that are *not* its primary
cause (a drawing can appear in several rows). The last row counts failing
drawings that would still fail even with perfect detections.

<!-- tables:secondary -->
| secondary cause present (not the primary one) | failing drawings | % of failures |
|---|---:|---:|
| hole size wrong | 61 | 33.7% |
| missed outline edge | 49 | 27.1% |
| spurious line | 47 | 26.0% |
| outline edge partly detected | 44 | 24.3% |
| spurious arc | 36 | 19.9% |
| missed arc | 30 | 16.6% |
| arc reported as chamfer | 27 | 14.9% |
| missed cutout edge | 27 | 14.9% |
| arc found with wrong radius or sweep | 23 | 12.7% |
| rectangular cutout read as hole | 22 | 12.2% |
| missed hole | 21 | 11.6% |
| missed slot | 13 | 7.2% |
| false bend | 13 | 7.2% |
| rectangular cutout read as slot | 12 | 6.6% |
| dashed bend read as cut | 11 | 6.1% |
| missed bend | 8 | 4.4% |
| chamfer reported as arc | 2 | 1.1% |
| sub-drawable corner kept as chamfer | 1 | 0.6% |
| (metric) would still fail with perfect detections: corner feature below the drawable threshold | 52 | 28.7% |
| (reconstruct) a feature dropped as invalid | 27 | 14.9% |
| (reconstruct) corner feature(s) dropped as too small (threshold) | 9 | 5.0% |
| (reconstruct) convex-hull fallback used | 5 | 2.8% |
<!-- /tables:secondary -->

Which clause of "fully correct" fails (a drawing can fail several):

<!-- tables:clauses -->
| part of 'fully correct' that fails | failing drawings | % of failures |
|---|---:|---:|
| outline > 1 mm | 112 | 61.9% |
| topology | 106 | 58.6% |
| cutout count | 82 | 45.3% |
| holes count | 72 | 39.8% |
| hole diameter not exact | 62 | 34.3% |
| slots count | 50 | 27.6% |
| bends count | 36 | 19.9% |
| position > 1 mm | 28 | 15.5% |
| no pattern | 6 | 3.3% |
<!-- /tables:clauses -->

## 7. Breakdowns

"Mean detection diffs" = average number of detection differences per drawing.
Stroke width is the pen width measured on the rectified page, in mm of
drawing.

<!-- tables:by_family -->
| outline family | drawings | fully correct | mean detection diffs per drawing | top two first-failing causes |
|---|---:|---:|---:|---:|
| rectangle | 56 | 19.6% | 2.8 | arc reported as chamfer (8); rectangular cutout read as hole (7) |
| L | 36 | 8.3% | 4.2 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (7); rectangular cutout read as slot (4) |
| T | 20 | 5.0% | 5.5 | arc reported as chamfer (4); metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (4) |
| U | 16 | 18.8% | 2.8 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (3); missed cutout edge (2) |
| notches | 37 | 2.7% | 4.1 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (17); missed outline edge (8) |
| tabs | 35 | 0.0% | 5.6 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (16); missed outline edge (10) |
<!-- /tables:by_family -->

<!-- tables:by_ink -->
| ink | drawings | fully correct | mean detection diffs per drawing | top two first-failing causes |
|---|---:|---:|---:|---:|
| pencil | 49 | 8.2% | 4.7 | missed outline edge (13); outline edge partly detected (8) |
| pen | 86 | 14.0% | 3.3 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (22); arc reported as chamfer (9) |
| marker | 65 | 4.6% | 4.6 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (24); missed outline edge (13) |
<!-- /tables:by_ink -->

<!-- tables:by_stroke -->
| stroke width (measured on the page) | drawings | fully correct | mean detection diffs per drawing | top two first-failing causes |
|---|---:|---:|---:|---:|
| under 0.9 mm | 21 | 28.6% | 2.6 | line/arc/feature geometry too inexact (no categorical error): outline (2); arc reported as chamfer (2) |
| 0.9 to 1.2 mm | 63 | 11.1% | 3.2 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (11); outline edge partly detected (9) |
| 1.2 to 1.5 mm | 35 | 8.6% | 4.6 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (10); missed outline edge (5) |
| 1.5 to 1.8 mm | 42 | 4.8% | 4.1 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (15); missed outline edge (6) |
| over 1.8 mm | 39 | 2.6% | 5.7 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (14); missed outline edge (13) |
<!-- /tables:by_stroke -->

<!-- tables:by_scale -->
| page scale (rectified page, px per mm of drawing) | drawings | fully correct | mean detection diffs per drawing | top two first-failing causes |
|---|---:|---:|---:|---:|
| under 5 px/mm | 23 | 4.3% | 5.5 | missed outline edge (8); metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (4) |
| 5 to 6 px/mm | 45 | 2.2% | 4.7 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (13); missed outline edge (9) |
| 6 to 7 px/mm | 38 | 7.9% | 4.5 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (12); missed outline edge (6) |
| over 7 px/mm | 94 | 14.9% | 3.2 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (22); missed outline edge (10) |
<!-- /tables:by_scale -->

<!-- tables:by_features -->
| holes + slots + bends + cutouts in the drawing | drawings | fully correct | mean detection diffs per drawing | top two first-failing causes |
|---|---:|---:|---:|---:|
| 0-2 features | 23 | 26.1% | 2.3 | missed outline edge (6); arc reported as chamfer (3) |
| 3-4 features | 42 | 14.3% | 3.7 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (17); missed outline edge (7) |
| 5-6 features | 53 | 5.7% | 3.2 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (12); missed outline edge (8) |
| 7 or more features | 82 | 4.9% | 5.3 | metric artefact: sub-drawable corner feature (< 2 stroke widths) still counted by the 1 mm outline test (19); missed outline edge (12) |
<!-- /tables:by_features -->

* **Family:** tabs 0% and notches 2.7%: they have many short edges, which are
  both hard to detect and, with chamfers, hit the artefact. Rectangles are
  19.6%.
* **Ink:** marker is worst (4.6%) because it is the thickest pen; pencil
  fails mostly through missed edges (faint, broken strokes).
* **Stroke width and scale:** pass rate falls steadily with stroke width
  (28.6% under 0.9 mm to 2.6% above 1.8 mm); thick pens raise the drawable
  threshold, merge close lines and hide small features. Low page scale (under
  5 px/mm) behaves the same way. These are correlated (both come down to pen
  width relative to the features); the data cannot separate them.
* **Rectangles inside the varied set vs the 42% rectangle benchmark.** The
  42% figure uses the classic generator: plain rectangles with holes, slots
  and bends only. Rectangles in the varied set are 19.6% because 43 of 56
  also carry a corner chamfer or fillet and 35 a rectangular cutout:

<!-- tables:rect -->
| rectangles in the varied set | drawings | fully correct | of which with holes+slots+bends >= 4 |
|---|---:|---:|---:|
| chamfer/fillet and cutout | 25 | 12.0% | 16 |
| corner chamfer/fillet only | 18 | 33.3% | 10 |
| plain: sharp corners, no cutout | 3 | 33.3% | 2 |
| rectangular cutout only | 10 | 10.0% | 8 |
<!-- /tables:rect -->

  (Only 3 plain rectangles exist in this sample, so that row is not
  meaningful.) Cutouts are the larger penalty (10 to 12% with a cutout versus
  33% without).

## 8. Examples

Images in `docs/examples/failures/`. Green is the truth, red the detected cut
lines, orange arcs, blue holes, magenta slots, cyan bends; yellow rings mark
differences. They are synthetic photos.

| file | shows |
|---|---|
| `01_missed_outline_edge_8100_51.png` | a notch edge not detected |
| `02_rectangular_cutout_read_as_hole_8100_3.png` | cutout detected as a round hole |
| `03_rectangular_cutout_read_as_slot_8200_79.png` | cutout detected as a slot |
| `04_hole_size_wrong_8100_11.png` | hole measured too small |
| `05_arc_reported_as_chamfer_8100_7.png` | fillet detected as a straight line |
| `06_metric_8200_60.png` | detection perfect, 2 mm chamfer below the drawable threshold |
| `07_dashed_bend_read_as_cut_8200_91.png` | dashed bend detected as a cut line |
| `08_missed_cutout_edge_8100_31.png` | part of a cutout missing |
| `09_preprocess_8100_81.png` | true outline off the ink on one side |
| `10_chamfer_reported_as_arc_8200_20.png` | chamfer detected as an arc |

Limits of the method (stated plainly):

* The 3 preprocess cases cannot be separated into rectification error and
  extreme hand wobble: the check only sees that the true outline is more than
  2.5 mm off the ink. In `09` the right edge is visibly off.
* Where several detection errors coexist, the primary cause follows a fixed
  priority, not a measurement; the number of sole-cause drawings (48 of 127)
  is the firm figure.
* 34 detection drawings were attributed by whole-group replacement, which is
  coarser than per-item repair.
* "Hole size wrong" mixes detector measurement bias and the 0.5 mm rounding
  threshold; the analysis cannot tell which the pipeline should change.
* Drawings with no way to determine a cause: **0 of 181**. 6 were assigned
  "geometry too inexact (no categorical error)", i.e. every item was found
  and typed correctly but positions or sizes were not exact enough.

## 9. Ranked fixes, with estimated gains

"Turned correct by this fix alone" is measured (repair sets that contain only
that kind of difference). The cumulative table adds fixes greedily, each
assumed perfect, under the strict metric; gains are upper bounds because the
real fixes will be imperfect and because the oracle is optimistic (section 5).

<!-- tables:fixes -->
| fix (done perfectly) | drawings turned correct by this fix alone | drawings that need this fix (among others) |
|---|---:|---:|
| Rectangular cutouts recognised as cutouts (not slot / hole; all edges found) | 14 | 55 |
| Chamfer / arc (fillet) typing and arc fit | 11 | 48 |
| Outline edges not missed or broken | 9 | 51 |
| Hole size measurement | 8 | 56 |
| Holes found, no false holes | 3 | 17 |
| Bends found, not read as cut lines | 1 | 18 |
| Spurious lines removed | 0 | 18 |
| Slots found, no false slots | 0 | 6 |
<!-- /tables:fixes -->

<!-- tables:fixes_cum -->
| fix added (greedy order) | extra drawings correct | fully correct after | rate |
|---|---:|---:|---:|
| Rectangular cutouts recognised as cutouts (not slot / hole; all edges found) | +14 | 33 | 16.5% |
| Hole size measurement | +18 | 51 | 25.5% |
| Chamfer / arc (fillet) typing and arc fit | +22 | 73 | 36.5% |
| Outline edges not missed or broken | +27 | 100 | 50.0% |
| Spurious lines removed | +10 | 110 | 55.0% |
| Holes found, no false holes | +10 | 120 | 60.0% |
| Bends found, not read as cut lines | +14 | 134 | 67.0% |
| Slots found, no false slots | +6 | 140 | 70.0% |
<!-- /tables:fixes_cum -->

Under the consistent outline test the same fixes reach higher:

<!-- tables:fixes_cum_c -->
| fix added (greedy order) | extra drawings correct | fully correct after | rate |
|---|---:|---:|---:|
| Rectangular cutouts recognised as cutouts (not slot / hole; all edges found) | +15 | 41 | 20.5% |
| Hole size measurement | +20 | 61 | 30.5% |
| Chamfer / arc (fillet) typing and arc fit | +27 | 88 | 44.0% |
| Outline edges not missed or broken | +46 | 134 | 67.0% |
| Spurious lines removed | +13 | 147 | 73.5% |
| Holes found, no false holes | +14 | 161 | 80.5% |
| Bends found, not read as cut lines | +17 | 178 | 89.0% |
| Slots found, no false slots | +12 | 190 | 95.0% |
<!-- /tables:fixes_cum_c -->

Ranked recommendation (current strict metric; baseline 19 of 200):

1. **Resolve the sub-drawable-feature inconsistency** (metric or generator).
   +7 drawings right now (9.5% to 13.0%), and it lifts the ceiling from 74%
   to 100%; it is the precondition for every other number being fully
   attainable. It is not a pipeline fix and no accuracy is gained in a real
   sense: it only stops counting an unreadable feature as an error.
2. **Rectangular cutouts: keep them out of holes and slots, and find all four
   edges.** 14 drawings alone, 55 drawings need it in combination (cutouts are
   in 35 of 56 rectangles and many others). Largest single sole-cause gain.
3. **Chamfer/fillet typing and arc fit** (arc read as chamfer, missed arcs):
   11 drawings alone, 48 in combination; 72 of 200 drawings have such an
   error.
4. **Outline edges not missed or broken** (short notch/tab edges, chamfers
   treated as edges): 9 alone, 51 in combination; by far the most frequent
   primary row (51 drawings counting partly detected edges) and the largest
   greedy step once others are done.
5. **Hole diameter measurement:** 8 alone, 56 in combination; 70 of 200
   drawings have at least one wrong hole diameter; a bias correction for
   stroke width is the cheapest of these.
6. Spurious lines, then false/missed holes, slots and bends: small alone,
   needed to reach the last 10 to 20%.

Top 3 by sole-cause gain: (1) the metric consistency, (2) cutout recognition,
(3) chamfer/arc typing; by combined effect the outline edge fix overtakes
them.

## 10. Cross-check and reproduction

The fully-correct counts equal `bench_reconstruct --shapes varied --both`
rerun today: seed 8100 gives 9.3% and seed 8200 gives 10.3% of the 97
reconstructed drawings, i.e. 9 and 10 drawings. This report divides by all
100 drawings per seed (9.0% and 10.0%), because a drawing with no output is a
failure too.

```
PYTHONPATH=src python tools/failure_analysis.py run --seeds 8100 8200 --n 100 --cache outputs/fa_cache.pkl
PYTHONPATH=src python tools/failure_analysis.py run --reuse --metric consistent --cache outputs/fa_cache_consistent.pkl --fe outputs/fa_cache.fe.pkl
PYTHONPATH=src python tools/failure_analysis.py report --doc docs/failure_analysis_varied.md
PYTHONPATH=src python tools/failure_analysis.py examples --cache outputs/fa_cache.pkl
```

`run` takes about 7 minutes on 7 cores the first time (photo, preprocess and
detect are cached in `<cache>.fe.pkl`; `--reuse` re-analyses in about 2
minutes). `report` rewrites every table between the `<!-- tables:NAME -->`
markers and leaves the text alone, so the prose numbers must be checked after
a re-run. The `outputs/` caches are not committed.
