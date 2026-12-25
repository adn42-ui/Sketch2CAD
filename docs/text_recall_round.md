# Text recall and digit reading (WP8 / WP9 round 3)

All numbers on this page are **synthetic** (simulated photos of generated drawings, simulated handwriting).
Nothing here says anything about real handwriting. Tuning and the loss breakdown used seed 1000 only (the
first 60 annotated drawings, 256 annotations). Development seeds 7400 and 8000 were run once before and once
after (see the end). Seeds >= 900000 and `data/eval/test_v1` were not touched.

Tool: `python -m sketch2cad.annotate.bench_textloss --n 60 --seed 1000` (new; walks every ground-truth
annotation through the pipeline and counts the first stage that loses it).

## Where text is lost (baseline code, seed 1000, 256 annotations, synthetic)

| First stage that loses the annotation | n | share |
|---|---|---|
| read, final string right | 89 | 34.8 % |
| characters misread (same slot count, wrong string) | 4 | 1.6 % |
| characters cut wrong (slot count differs from the truth) | 39 | 15.2 % |
| word box covers it but no reading line exists ("not read") | 38 | 14.8 % |
| word box covers only 30-80 % | 6 | 2.3 % |
| ink labelled dimension, no box | 4 | 1.6 % |
| ink labelled part ("cut"), no box, drawing accepted | 41 | 16.0 % |
| drawing rejected by the acceptance rule (no clean word, no confirmed dimension line) | 31 | 12.1 % |
| drawing rejected, no word at all in the first look | 4 | 1.6 % |

Reading these:

* **Separator, 30 % of all annotations** (as cut 16 %, rejected 13.7 %, as dimension / partial 4 %). Looking at
  "as cut" cases, the text sits on a dimension or part line, or between two lines touching both, so
  the line removal cuts into the glyphs and no word survives; the glyph height `H` is then also wrong
  (17 px where glyphs are about 40 px in one drawing). Not fixed in this round.
* **"Not read", 15 %, was not a separator loss.** The word boxes were right, but `textread.segment_chars` took
  only connected components lying mostly inside the word boxes. Text touching a line fuses with it into
  one component that lies mostly outside the box, so every glyph was dropped and the line gave no reading
  at all. 28 of 38 are still lost after the fix below (thick pens: the glyphs are blobs).
* **Characters cut wrong, 15 %**: 33 of 39 have fewer slots than characters (a digit or the decimal point
  is missing or two glyphs are one slot), 6 have more.
* Of the 132 annotations that are read, 43 are wrong strings: 15 with digits dropped, 6 with the decimal
  point lost, 22 other. 16 of the 43 wrong strings had parse status `ok` (confident), 9 of them digits
  dropped, 2 point lost. Point-bearing texts read: 14 of 49 lost the point.

## What was changed

`annotate/textread.py` (switches are module constants so before/after runs can be repeated):

1. **Glyphs fused to a line** (`TOUCH_RESCUE`, on). A component that reaches well outside the word boxes
   (>= 0.1 H^2 pixels) is replaced by the pixels inside the boxes, with the stretch of line among them
   (a 1.0 H opening along the baseline) removed. Before, such a component was dropped completely (no reading
   line at all) or taken whole, line included.
2. **Fused glyph hypotheses** (`SPLIT_HYPOTHESIS`, on). The line is read twice, with the usual cut threshold
   (1.25 H) and with every touching component wider than 0.9 H cut. The better per-slot reading wins; if the
   two disagree about kind or value the result is `ambiguous` with both listed, never a silent pick. A third
   threshold (0.72 H) changed nothing and is not used.
3. **Gap rule for decimal points** (`GAP_RULE`, on; `GAP_ABS` 0.3 H, `GAP_REL` 0.2 H). A gap wider than
   0.3 H and 0.2 H wider than the tightest gap of the line, with no full-stop piece in it, makes the number
   doubtful: the readings with a point inserted are listed and the reading is `ambiguous`.
4. **Box overhang** (`OVERHANG_CHECK`, **off**). Doubting a reading whose word boxes extend beyond the cut
   characters cost 4 usable correct readings and prevented no wrong one on the tuning set; left in the code,
   off.

`ink/separate.py` (separation of unannotated drawings unchanged: see the regression section):

5. **Strays cut off a word** (`TRIM_WORDS`, on). A word that picked up a dash of a bend line or a fillet arc
   is no longer thrown away; the stray pieces are removed and the glyphs kept if they still form a row.
6. **Thick-pen blobs** (`SOLID_BLOB_LS` 3.0). A single filled convex blob of touching glyphs was always rejected
   as a thick dash; now only when it is at least 3 widths long.
7. Tried and **not used** (all measured on the tuning set, seed 1000, 60 drawings, 256 annotations):
   * Re-running the separator with the glyph height learned from the second look (`RELOOK_H`): word recall
     0.613 -> 0.578. Even the true glyph height (oracle) gives 156 of 256 words against 164 now, so the first-look
     height error is not the bottleneck.
   * Text-only acceptance by two or more agreeing short words (`NOTE_MULTI_MIN`): +3 words on the tuning set,
     but 4 of 300 unannotated reporting drawings (classic 7000 rows 72, 76, 105; varied 7100 row 61) and
     1 of 100 on seed 1001 started to change. Off by default (a unit test shows it works when enabled).
   * `NOTE_MIN_GLYPHS` 2: found 164 -> 173 but 10 of 120 unannotated tuning drawings change.
   * Band margin around line segments (`BAND_PAD`) 0 / 0.6 / 3.0 px: no gain or lower precision.
   * Splitting a fused two-line row with a tight tolerance and trimming rows (`TRIM_ROWS`): +1 word but one more
     unannotated row changed. Off.
   Where the rest goes (tuning set, words not covered by a box): 26 have glyph pieces that are fused blobs
   below the word grouping's reach, 14 have ink eaten by line bands, 11 drawings are rejected by the acceptance
   rule, 5 pieces form a word whose box misses.

Isolated effects on the tuning set for the reading stage (status counts of annotations that have a reading line):
all four reading switches off: 74 confident right / 14 confident wrong; hypotheses off: 68 / 12; final
configuration: 74 right / 6 confident wrong, 29 ambiguous with the best guess right, 26 ambiguous with it wrong.

## Results (all synthetic)

Tuning set (seed 1000, 60 drawings, 256 annotations), `bench_textloss`:

| | baseline | final |
|---|---|---|
| annotations with a reading line | 132 | 149 |
| final string right | 89 (34.8 %) | 101 (39.5 %) |
| wrong but confident (status ok) | 16 (digits dropped 9, point lost 2) | 6 (digits dropped 1, point lost 4) |
| separator word boxes covering a word (>= 80 %) | 164 / 256 | 169 / 256 |

Development seeds, n = 100 each (run once before the changes, once after):

| | seed 7400 before -> after | seed 8000 before -> after |
|---|---|---|
| found by a text line | 0.449 -> 0.505 | 0.521 -> 0.566 |
| level 1 (oracle text and geometry) | 0.905 -> 0.905 | 0.949 -> 0.949 |
| level 2 (oracle geometry, real text) | 0.197 -> 0.194 | 0.268 -> 0.268 |
| level 3 (end to end) | 0.117 -> 0.112 | 0.194 -> 0.196 |
| wrong but confident, level 2 / level 3 | 17 / 20 -> 16 / 17 | 17 / 21 -> 11 / 14 |
| string accuracy of found texts (after context) | 0.562 -> 0.615 | 0.673 -> 0.669 |
| ambiguous readings, share of found (level 2) | 0.293 -> 0.415 | 0.245 -> 0.338 |

Honest reading: more texts are found and fewer wrong readings are confident, but the end-to-end correct
rate did not move (the added texts are the hard ones and come out ambiguous), so **WP10 levels 2 and 3 are
unchanged within noise, and the 85 % target is still far**.

`bench_ink --seed 7400`: text P / R 0.820 / 0.572 -> 0.820 / 0.576, dimension P / R 0.703 / 0.371 -> 0.705 / 0.377,
word recall 0.516 -> 0.525, word-box precision 0.808 -> 0.815. **WP8 (0.90 / 0.90) is not met.**

`bench_chars` (recogniser untouched, test cache rebuilt): 96.44 % on held-out synthetic (target 97 %, **not met**);
EMNIST digits test 99.15 %. No retraining, no new model, no use of the "not a character" class in the separator.

Regression: `bench_detect` classic 7000 n=100 default is identical to main (timing line aside). Rows of
unannotated drawings whose separation changes anything, old code (main) against final code, same pixel counts:
classic 7000 n=200: row 199 only (2051 px, before and after); varied 7100 n=100: rows 53 and 79 only
(6480 and 5862 px, before and after). So 3 of 300, exactly as before, and no new row. (With
`NOTE_MULTI_MIN` = 2 four more rows changed, which is why it is off.)

Unannotated safety (separation changes at all): tuning seeds 1000: 1 of 60 classic, 0 of 60 varied; seed 1001:
0 of 100 classic, 1 of 100 varied (the same rows as before).
