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

## What was changed (all in `annotate/textread.py`; the separator code is unchanged except a debug tag)

1. **Glyphs fused to a line** (`TOUCH_RESCUE`). A component that reaches well outside the word boxes
   (>= 0.1 H^2 pixels) is replaced by the pixels inside the boxes, with the stretch of line among them
   (a 1.0 H opening along the baseline) removed. Before, such a component was either dropped completely
   or taken whole, line included.
2. **Fused glyph hypotheses** (`SPLIT_HYPOTHESIS`). The line is read twice, once with the usual cut
   threshold (1.25 H) and once cutting every touching component wider than 0.9 H. The reading with the
   better per-slot probability wins; if the two disagree about kind or value the result is
   `ambiguous` with both listed, never a silent pick.
3. **Box overhang** (`OVERHANG_CHECK`). If the separator's word boxes extend more than 0.6 H beyond the cut
   characters, something in the word was lost; an `ok` reading becomes `ambiguous`.
4. **Gap rule for decimal points** (`GAP_RULE`). A gap wider than 0.2 H and 0.15 H wider than the tightest gap
   of the line, with no full-stop piece in it, makes the number doubtful: the readings with a point
   inserted are listed and the reading is `ambiguous` (the old rule only triggered for gaps above 0.45 H).

Each switch is a module constant in `textread.py` so before/after runs can be repeated.

## Effect on the tuning set (seed 1000, 60 drawings, synthetic)

| | baseline | after |
|---|---|---|
| annotations with a reading line | 132 | 146 |
| final string right | 89 (34.8 %) | 100 (39.1 %) |
| wrong strings with status `ok` (confident) | 16 | 6 |
| of these, digits dropped / point lost | 9 / 2 | 1 / 4 |

(Intermediate: touch rescue alone 90 right; with hypotheses and overhang 96; with gap rule 96 and confident
wrong 5; with the all-component line removal 100 and 6.)

## Status at the time of the shutdown note

The final seed-7400/8000 `bench_annotate` runs were still running (machine heavily loaded), see
`docs/WIP_STATUS_text_recall.md`. Numbers below are what exists; none is final for WP10 levels 2/3.
