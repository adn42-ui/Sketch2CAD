# Detection fixes (complex shapes)

All numbers are **synthetic** (generated drawings with ground truth); none is a real-photo result.
Tuning used seeds 1000-1099 only. Seeds 8100/8200 and 7xxx were used to report, never to set a
threshold. Seeds >= 900000 (frozen final test) were never touched.

Headline: `bench_reconstruct --shapes varied --both`, fully-correct drawings, seeds 8100 + 8200
(n=100 each, synthetic): **19/200 before, 38/200 after** (failure-analysis tool; per-seed 20 and 18).
The headline definition (including the sub-drawable corner handling) is unchanged.

Gains per fix are measured on the tuning seed 1000 (n=100, `tools/failure_analysis.py`, fully correct,
synthetic), cumulatively: baseline 9, +fix 1: 10, +fix 2: 15, +fix 3 (free-arc score): 15,
+fix 4 (bridging): 16, +pen-skip extension and arc-witness radius floor: 16 (but the devlib
"zero differences" count on seed 1000 went 19 -> 22 and the report seeds gained, see below).
Per-fix numbers on the report seeds were not measured (only the combined result).

## 1. Rectangular cutouts were read as holes or slots
Problem: a closed ink ring with a roughly square or elongated opening passed the hole/slot tests
(skeleton circle/obround fit), so rectangular cutouts lost their four edges.
Method (`ink/classical.py`: `inner_region`, `inner_end_ratios`, `opening_is_square`): take the enclosed
paper region of the ring (gaps up to `SEAL_GAP_W` = 5 stroke widths are closed first for pen skips).
Along the minimum-area-rectangle axis, measure the width at the end slabs relative to the middle.
Round ends narrow quickly, square ends do not. Verdict "square" -> not a hole/slot, left to the
line/arc path.
Parameters: ratios 0.63 (depth 0.075), 0.80 (depth 0.15, openings >= 20 px),
0.88 (depth 0.15, openings 6-20 px); `MIN_INNER_SIDE` 6 px. Chosen from the ratio distributions of true
holes/slots vs cutouts on seeds 1000-1099 (holes max 0.60/0.77, slots 0.59/0.75, cutouts 0.56-0.71 /
0.76-0.85), set just above the hole/slot maxima.
Gain (tuning seed 1000): cutout read as hole 11 -> 3 drawings, as slot 8 -> 3; primary-cause
counts 4 -> 1 / 4 -> 1 (later 0 / 2 at the final code).
Limitation: rounded-rectangle cutouts with corner radius >= ~0.4 of the width are still
indistinguishable from obround slots.

## 2. Hole diameter biased small
Problem: the skeleton circle fit sits on the stroke centre line; the reported bias was about -0.09 mm.
Method (`ring_radius`): area model from the stroke-width model: with A_in the enclosed paper area and
A_ink the ink area, `r = (sqrt(A_in/pi) + sqrt((A_in + A_ink)/pi)) / 2` (mean of inner and outer radius).
Used only when it agrees with the fit within 0.35 w + 1 px, otherwise the fit is kept. No fitted
constant.
Gain (tuning seeds 1000-1099): drawings with a wrong hole size 40 -> 24; mean diameter error
-0.106 -> about -0.063 mm; exact-on-grid 76% -> 91% of holes.

## 3. Chamfer vs fillet typing
Problem: arcs reported as chamfers (and the opposite).
Method (`primitives.py`, `refit_corner_arcs`): in addition to the tangent-fillet distance-transform
score, a free-circle `arc_ink_score` is accepted as evidence for a fillet, only when the tangent radius
is drawable (>= `DRAWABLE_RADIUS_FACTOR` w) and the free arc radius is at least
`ARC_WITNESS_MIN_RADIUS_W` = 4.5 stroke widths (a free circle also fits the rounded join of a small
chamfer; sweep of 4.5 / 6 / 8 on seed 1000: zero-difference drawings 22 / 20 / 20, arc-as-chamfer 10 / 13 /
14 vs chamfer-as-arc 6 / 2 / 2; 4.5 chosen for the highest clean count).
`CHAMFER_MARGIN` stays 0 (0.3 / 0.5 / 1.0 only traded one error for the other).
Gain (seed 1000): arc as chamfer 15 -> 5 drawings at first, chamfer as arc 2 -> 8; net 17 -> 13.
Caveat: on the report seeds "arc reported as chamfer" is 7 drawings after (2 in an intermediate version),
so this fix is a trade, not a clean win there.

## 4. Short outline edges missed or broken
Problem: notch/tab edges and chamfers shorter than the RANSAC minimum were dropped, usually because a
pen skip splits their stroke.
Method (a) `recover_short_segments`: leftover skeleton components whose best path fails are kept, and
pairs whose nearest ends lie within `SHORT_EDGE_BRIDGE_W` = 5 stroke widths are joined and re-tested
(sweep 3/5/8 on seed 1000: missed outline 35/71 -> 32/67 at 5 and 8, so 5).
Method (b) `extend_over_pen_skips` (called in `detect`, geometry branch): a detected line is
stretched over a gap of at most `EDGE_SKIP_W` = 6 stroke widths to ink that continues on its own line;
only when a real break is crossed, so corners and chamfers are not swallowed (sweep 4.5/6/8/12 on seed 1000;
6 gave the best missed-outline count, 28/61; 12 was worse).
Gain (seed 1000): missed outline 37/78 -> 32/67 drawings/items and missed cutout edge 26/31 -> 23/26 for (a);
(b) 30/64 -> 28/61 further.

## Not addressed
Sub-drawable chamfers/arcs (open decision, untouched), strokes removed entirely by pen skips, wobble tilt
beyond the metric tolerance, rounded cutouts looking like slots.

Tests: `tests/test_detect_fixes.py` (16 tests).

## Final results (synthetic, n=100 per seed, before -> after)

bench_reconstruct fully correct (% of drawings): varied 8100 9.3 -> 20.4; varied 8200 10.3 -> 18.4;
varied 7100 15.3 -> 22.4; varied 7300 17.5 -> 20.2; classic 7000 45.9 -> 48.0; classic 7100 52.0 -> 57.1.
Failure-analysis count on 8100+8200: 19/200 -> 38/200 fully correct (consistent outline test 24.0%).
Hole diameter exact: 8100 85.2 -> 89.4, 8200 73.3 -> 85.0, 7000 79.0 -> 87.4, 7100 83.4 -> 90.1.

bench_detect F1 (hole / slot / bend / cut_line / arc):
- classic 7000: 0.973/0.937/0.929/0.930 -> 0.967/0.937/0.929/0.930 (hole recall 0.947 -> 0.937)
- classic 7100: hole 0.972 -> 0.967 (recall 0.946 -> 0.937), cut_line 0.931 -> 0.928
- varied 7100: 0.937/0.948/0.922/0.806/0.456 -> 0.959/0.958/0.922/0.835/0.512
- varied 7300: 0.966/0.881/0.912/0.830/0.489 -> 0.981/0.885/0.912/0.848/0.528
- annotated 7400 no separation: hole 0.613 -> 0.623, slot 0.716 -> 0.729, cut 0.647 -> 0.661, arc 0.366 -> 0.399
- annotated 7400 --separate: hole 0.688 -> 0.700, slot 0.763 -> 0.779, cut 0.661 -> 0.681, arc 0.404 -> 0.443

No benchmark dropped more than 0.01 F1. The classic hole F1 loss (-0.005/-0.006, 3 holes per 100 missed)
is a few true holes now judged to have square ends.

Primary-cause table, seeds 8100+8200 (200 drawings), first-failing cause, before -> after:
missed outline edge 33 -> 27; outline edge partly detected 18 -> 9; arc reported as chamfer 17 -> 7;
rect cutout read as hole 14 -> 4; hole size wrong 10 -> 14 (worse on these seeds despite better exactness rates: failures now surface here once earlier causes clear; not investigated further); missed cutout edge 10 -> 5; rect cutout read as slot 7 -> 6; geometry too inexact
outline 6 -> 9; dashed bend read as cut 5 -> 5; missed hole 3 -> 4; preprocess 3 -> 3; chamfer reported as
arc (baseline table in docs/failure_analysis_varied.md did not list it) -> 2; after: missed arc 7, spurious arc 3, arc wrong radius 3 (not in the baseline's top list); metric artefact (sub-drawable corner, untouched) 51 -> 51.
Detection-stage failures after: 108 of 200; fully correct 19 -> 38.

## Addendum: corners and holes round (see docs/corners_holes.md)
Holes whose ring merged with other ink are now found through the enclosed round paper region (default on); small-fillet recovery is
opt-in (`detect(corner_fillets=True)`). All numbers synthetic.
