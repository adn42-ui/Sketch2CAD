# WP10 round 2: recovering dimension graphics and linking dimensions to features

**Every number on this page is synthetic** (generated drawings, simulated handwriting and photos). There
are no real-sketch results. Tuning used seeds 1000-1039 only (cached per-drawing state, 40 drawings, seed
1000); reporting seeds 7400 and 8000 (n=100 each) were run once as baseline and once as final. Seeds
>= 900000 were never touched (`check_seed` is still in the benchmark).

**WP10 is NOT complete.** The acceptance target (>= 85 % of annotations correctly valued and targeted at
level 3, end to end) is missed by a wide margin on both seeds: **0.117** (seed 7400) and **0.194**
(seed 8000), up from 0.071 and 0.126. The cap is not association: only 45 % (7400) and 52 % (8000) of
the annotations are found as a text line at all, and only 20 % / 28 % are both found and read ok and
right. Association alone could not reach 85 % even with perfect graphics (level 2, oracle geometry:
0.197 / 0.268).

## Results (seeds 7400 / 8000, n=100 each, synthetic, baseline = current main, final = this branch)

Correct = reading ok, association ok, kind + value + target right (the WP10 metric).

| Level | Seed | Baseline | Final | Valued (ok reading, value right) | Targeted before -> after |
|---|---|---|---|---|---|
| 1 oracle text + geometry | 7400 | 0.905 | 0.905 | 0.929 | 0.968 -> 0.968 |
| 1 | 8000 | 0.949 | 0.949 | 0.970 | 0.977 -> 0.977 |
| 2 oracle geometry, real text | 7400 | 0.194 | 0.197 | 0.197 | 0.326 -> 0.335 |
| 2 | 8000 | 0.264 | 0.268 | 0.277 | 0.409 -> 0.415 |
| 3 end to end | 7400 | 0.071 | **0.117** | 0.197 | 0.130 -> 0.227 |
| 3 | 8000 | 0.126 | **0.194** | 0.277 | 0.204 -> 0.296 |

Level 1 is identical (no regression). Per kind at level 3 (correct / annotations), 7400: length 15 -> 25 of
244, diameter 0 -> 10 of 97, radius 0 -> 1 of 20; 8000: length -> 50 of 244, diameter -> 14 of 95, radius
-> 5 of 26 (baseline 8000 per-kind numbers are in `annotate_baseline.txt`).

## Where dimension lines and leaders are lost (level 3)

The benchmark now reports, for every annotation that needs a dimension line (length) or a leader
(diameter, radius), the first stage at which it fails: text not found; line not in the ink; ink labelled
cut / text / split / other by the separator; labelled dimension but no detected segment along it; a segment
along it but association did not use it; used wrong; used right. Baseline (current main, round-1 code),
seed 8000:

| | n | no text | as cut | as text | split | other | dim, not found | found, not used | used wrong | used right |
|---|---|---|---|---|---|---|---|---|---|---|
| length | 244 | 130 | 12 | 3 | 5 | 1 | 1 | 36 | 0 | 55 |
| diameter | 95 | 48 | 9 | 25 | 1 | 2 | 9 | 0 | 0 | 1 |
| radius | 26 | 9 | 2 | 3 | 5 | 3 | 3 | 0 | 1 | 0 |

(Seed 7400 baseline: length 162 no text, 14 as cut, 28 found-not-used, 31 right; diameter 42 no text, 15 as
cut, 30 as text.) Final code, seed 8000 / seed 7400:

| | n | no text | as cut | as text | split | other | dim, not found | found, not used | used wrong | used right |
|---|---|---|---|---|---|---|---|---|---|---|
| length (8000) | 244 | 130 | 7 | 2 | 4 | 1 | 1 | 20 | 5 | 73 |
| diameter (8000) | 95 | 48 | 7 | 13 | 1 | 1 | 2 | 0 | 2 | 21 |
| radius (8000) | 26 | 9 | 2 | 1 | 4 | 0 | 2 | 0 | 3 | 5 |
| length (7400) | 244 | 162 | 5 | 0 | 2 | 2 | 0 | 17 | 8 | 48 |
| diameter (7400) | 97 | 42 | 10 | 11 | 2 | 0 | 3 | 0 | 2 | 27 |
| radius (7400) | 20 | 7 | 3 | 5 | 0 | 1 | 3 | 0 | 0 | 1 |

(In the final table an annotation that association linked correctly is "used right" whatever the
separator called its line: diameters are now mostly linked by the nearest-rim rule, which does not need
the leader.)

How much of the loss is WP8's separator, seed 8000 (the same shape on 7400):

* **Text not found: 187 of 365 graphic-needing annotations (51 %).** This is the word recall of the
  separator plus the line grouping. It is the largest loss and it is outside what association can fix.
* Of the 178 found texts, with ground-truth graphics association is right for 154; with detected graphics
  it was right for 56 (baseline) and is right for 99 now. The remaining 79 failures are:
  separator labelled the line cut 16, text 16, split 9, other 2 (**43 of 79 are the separator**), no ink
  1; a labelled dimension line with no usable segment 5; association did not use a found line 20 (features
  it needs are missing from the detection: edges lost into the dimension class, holes whose ring was taken
  as text, fillets not found); association used it wrongly 10.
* Dimension lines: of all 244 length annotations at seed 8000 the separator labelled the line dimension for
  126 (52 %) and cut for 92 (38 %); at seed 7400 dimension for 95 (39 %) and **cut for 127 (52 %)**. Leaders: of
  95 diameter leaders 19 are labelled dimension, 32 cut, 40 text. Leaders are short (about a glyph height)
  and sit against the hole ring and the text, so the separator rarely gets them.
* Hole or fillet arc detected at all, for the diameter/radius texts that were found (seed 8000): 38 of 64
  (59 %). A callout whose ring was taken for text cannot be linked to anything.

## What changed

1. **Instrumentation** (`annotate/bench_annotate.py`): the per-stage table above, the "separator view" of
   all dimension lines and leaders, whether the referred hole/arc was detected, `len_h` per reading,
   `--round1` (switches every round-2 addition off, including the separator change below, for
   before/after runs on the same code).
2. **Extension lines that continue a part edge** (`ink/separate.py`, `_split_ext`). A dimension's
   extension line is often drawn on as the part's own edge. The separator walks along it to find where
   the part begins (ink beside the line). It asked for 0.3 glyph heights of ink beside the line, but a part
   edge that meets it is only a pen stroke wide (a few pixels against a 30-40 px glyph), so the run was
   never long enough and whole part edges were labelled dimension graphics and lost from the cut lines.
   The run needed is now `min(0.3 H, 0.6 stroke widths)` (`EXT_CORNER_STROKES`). Tuning set effect
   (seed 1000, n=60): cut+bend recall 0.937 -> 0.956, dimension precision 0.716 -> 0.777, dimension recall
   0.505 -> 0.493, text unchanged. Reporting seed 7400, n=100: cut+bend recall 0.926 -> 0.950, dimension
   precision 0.623 -> 0.703, dimension recall 0.371 -> 0.371, **text P/R 0.819 / 0.572 -> 0.820 / 0.572**
   (not worse), word recall 0.516 -> 0.516.
3. **Dimension graphics from the text outwards** (`annotate/dimgraphics.py`, new). Joins collinear
   fragments (arrowheads cut a dimension line and its extension lines into pieces), extends a dimension line
   to the extension line it was meant to reach, and, for every length text with no dimension line beside it,
   looks in all long straight strokes of the page ink (outside the text) for an axis-parallel stroke beside
   the text and adds it with the strokes crossing it near its ends. It never adds a stroke when two
   differently oriented lines are equally near the text.
4. **Diameter and radius without a followed leader** (`associate._associate_rim`). The callout is linked
   to the feature whose rim is nearest to the text, within 2.5 glyph heights. It is `ok` only when
   unambiguous: the sole feature in reach, or a margin of one glyph height to the next, or ink joins the text
   to it and to no other (leader evidence along the straight way from the text to the rim). Otherwise
   `ambiguous` with the nearest features listed; farther than 2.5 glyph heights stays `unassigned`. Result
   `extra["via"]` is `"rim"`, with a lower association confidence than a followed leader.
5. **Size rule** (`associate._scale_checks`). With the scale from at least two other dimensions (lengths and
   leader-linked diameters, the rim-linked ones are never used to estimate the scale) a rim-linked callout is
   promoted from ambiguous to ok only when exactly one candidate feature has the written size (within 15 %),
   and is demoted to ambiguous when the chosen feature does not but another does. Never when two match.
6. **Bend lines that are extension lines** (`associate._is_graphic`, `_continues_edge`). A dashed or broken
   extension line is routed as a bend line by the classical detector and sat between the dimension line and the
   real edge. Bend candidates that lie along a graphics segment, or continue a part edge collinearly within four
   glyph heights, are not taken as the end of a dimension.
7. **Decimal-point plausibility** (`associate._decimal_variants`, `_demote_decimal`). When the digits of an ok
   length disagree with the scale of the other dimensions by more than 15 % and exactly one decimal-point
   placement (point removed, or inserted at any position) fits within 10 %, the reading becomes `ambiguous`,
   `value` is cleared, and both the written and the variant reading are listed in `alternatives`
   (`extra["decimal_suspect"]`). Nothing is replaced. A four-digit value that fits the scale stays ok.
8. **Confidence calibration** (`annotate/calibrate.py`). `confidence` (parse x association) is mapped by an
   isotonic function fitted on the tuning drawings (level 3, seed 1000, 40 drawings, 102 found annotations)
   to the observed share of fully correct annotations; the raw value stays in `extra["raw_confidence"]`.
   `parse_confidence` and `assoc_confidence` are raw.

`associate(texts, det, graphics, ink=None, round2=True)` has two new optional arguments; `round2=False`
reproduces round 1 exactly. `ReadAnnotation` fields and the meaning of `value`, `target` and `usable` are
unchanged; new information is in `extra` (`via`, `raw_confidence`, `decimal_suspect`, `size_disagrees`)
and an `evidence` key on rim candidates. `dimensions.py` was not touched; its converter keeps working
(`extra` is copied through).

## Decimal points

Lengths written with a point: 50 (seed 7400) and 73 (8000) among the found texts. Readings that lost the
point (written 293.5, read 2935, strict string compare): 12 (7400) and 5 (8000), the same before and after.
Their status, before -> after at level 2 / level 3: seed 7400 ok 11 -> 8 / 11 -> 10, ambiguous 1 -> 4 / 1 -> 2;
seed 8000 ok 4 -> 4 and ambiguous 1 -> 1. So the scale check turns 3 of 11 (level 2) and 1 of 11 (level 3)
confident wrong readings into ambiguous ones on seed 7400 and nothing on seed 8000. It is limited by
needing two other measured dimensions on the same drawing. Other attempts that did nothing on the tuning set:
treating a faint spot (evidence 0.2-0.4 of the glyph darkness) in a gap between two digits as doubt (the
reading it was meant to catch, 48.5 read as 485, has no spot at all; reverted). The recogniser/segmenter
also loses whole digits ("149" read as "14", "128" as "18"), a larger source of confident wrong readings
than the decimal point; see Remaining limits.

## Calibration

Final confidence against fully-correct, expected calibration error (10 bins, found annotations), before ->
after: level 2: seed 7400 0.105 -> 0.077, seed 8000 0.082 -> 0.072; level 3: 7400 0.054 -> 0.078, 8000
0.094 -> 0.077. The level 3 numbers are not comparable: the baseline level 3 has 70 % of its mass at
confidence near 0 (no association) and is trivially calibrated there; the final one has more annotations in
the middle. The tables (per level, per seed) are in `annotate_baseline.txt`. The fit used only 102
annotations, so the top plateau (0.91) is too optimistic: on 7400 the bin [0.80, 0.95) has accuracy 0.77.
Calibration of the reading confidence is unchanged.

## Abstain behaviour: wrong-but-ok rates

| | seed | ok readings wrong, before -> after | ok reading and ok association, wrong, before -> after (of which reading wrong / target wrong with reading right) |
|---|---|---|---|
| L2 | 7400 | 24/115 -> 20/111 | 21/111 -> 17/108 (17 / 0) |
| L3 | 7400 | 24/115 -> 23/114 | 11/44 -> 20/74 (17 / 3) |
| L2 | 8000 | 23/153 -> 21/151 | 18/142 -> 17/143 (17 / 0) |
| L3 | 8000 | 23/153 -> 22/152 | 9/68 -> 21/112 (15 / 6) |

The fraction of ok *readings* that are wrong did not rise at any level (it fell slightly). The fraction of
usable (reading ok and association ok) annotations that are wrong **rose at level 3**
(7400: 25 % -> 27 %, 8000: 13 % -> 19 %): association now succeeds on texts it used to leave unassigned,
including ones whose reading is a confident error (the 17 and 15 reading-wrong cases were previously hidden
behind "unassigned"), and 3 / 6 of the new wrong-but-ok annotations are association errors with a right reading
(baseline: 0). Of the associations marked ok, the wrong share is 10/115 (7400) and 11/150 (8000), against
4/64 and 2/98 before. This is the price of the larger recall and is reported rather than hidden.

## Regression checks

* `bench_ink --n 100 --seed 7400` (separator): text P/R 0.819 / 0.572 -> 0.820 / 0.572, dimension P/R
  0.623 / 0.371 -> 0.703 / 0.371, cut+bend R 0.926 -> 0.950 (see above).
* `bench_detect --separate` against the current-main separator (the same code with the extension-line rule
  set back, run row by row; unchanged rows are identical because the rule is the only difference and a row
  is only re-run when the rule decided differently):
  * classic, seed 7000, n=200: **0 rows change**; hole 0.964, slot 0.930, bend 0.920, cut 0.928 (identical).
  * varied, seed 7100, n=100: the rule decides differently on 2 rows. Row 53: one extra cut line predicted
    (cut_line pred 4 -> 5, true positives unchanged; this is a **small regression**, cut-line precision
    0.887 -> 0.886 over the 100 drawings). Row 79: counts identical. Per-feature F1 unchanged
    (hole 0.959, slot 0.952, bend 0.922, cut 0.830).
  (These are the unannotated drawings where the separator accepts something. Annotated-drawing detection
  is not scored here; the level 3 benchmark above uses it.)

## Remaining limits and recommended next steps

1. Text recall (about half of the annotations are never found as a text line) and reading accuracy
   (about 80-85 % of ok readings are right, and digits get dropped) cap WP10 far below 85 %. Even with
   perfect association the 7400 level 2 figure is 0.197. This is WP8/WP9 work.
2. 52 % (7400) of dimension lines and about half of the leaders are not labelled as dimension graphics by the
   separator; dimension and leader recovery from the page ink helps but a detection pass that does not delete
   dimension ink from the part (edges lost to extension lines, hole rings taken as text) would remove most of
   the "found, not used" cases and 40 % of diameter failures (feature not detected at all).
3. The calibration needs refitting on more tuning drawings and, eventually, real sketches.
4. Association errors at level 3 are now 7-9 % of the associations marked ok; the cases worth reading are
   lengths whose end is the wrong one of two nearby parallel edges.
