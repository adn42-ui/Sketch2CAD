# Text and annotation separation (WP8, second round)

All numbers on this page are **synthetic** (simulated photos of generated drawings). None of them
says anything about real handwriting. Tuning used seeds 1000-1099 only (the 60 annotated drawings of
seed 1000 for pixel scoring, and 60 classic + 60 varied unannotated drawings of seed 1000 for the
"does nothing on unannotated drawings" check). Reporting seeds (7400, 7000, 7100) were run once at
the end. Seeds >= 900000 (frozen final test) were never touched.

Code: `src/sketch2cad/ink/separate.py`. Benchmark: `python -m sketch2cad.bench_ink --n 100 --seed 7400`.
Reports: `docs/ink_baseline_v3.txt`, `docs/detect_baseline_annotated_v3.txt` (v1/v2 are untouched).

## How the separator works now

Input is the rectified binary ink mask; output is an `InkClasses` label image (cut / dimension / text)
plus rotated word boxes (`TextBox`, contract unchanged). Everything is relative to the stroke width `w`
and a glyph height `H` measured from the drawing itself.

1. **First word look.** Connected components of the (lightly closed) ink of glyph size are linked into
   rows; rows that are long thin dashes, hole rings or round "words" are dropped. The median glyph
   height gives `H`. No word at all: the drawing is returned unchanged (`CUT` everywhere).
2. **Straight lines.** Long straight strokes (> 1.5 `H`) are found by directional opening and merged
   into segments. Their pixels are cut out; what remains is cut into small pieces (glyphs, arrowheads,
   leaders, rings, fillets).
3. **Second word look** on the pieces, then filters: not a hole outline, not a circle, not lying on a
   long line, **not a piece of a closed outline** (new), **not a large-radius arc** (new).
4. **Dimension lines.** Segments are classified with evidence: text beside the middle, terminators at
   the ends (arrowhead, tick, dot, or an extension line that pokes through), not dashed, not meeting a
   long line end-on. Collinear segments are merged across gaps (new, see below). Extension lines are
   the perpendicular segments at the ends of a dimension line.
5. **Acceptance.** A drawing is separated only if a dimension line is confirmed (text beside it plus a
   good end) **or** it contains clean multi-glyph words (new, "text-only" mode, see below). Otherwise it
   is returned unchanged, which is what keeps unannotated drawings untouched.
6. **Extra words (new).** In confirmed drawings, small pieces that no row could use (glyphs broken by
   pen dropouts) are clustered by proximity; a cluster about one text line high and 1-14 `H` long is a
   word, unless it is next to a dimension-line end (arrowhead), a large arc, a circle or an outline
   fragment. Lone glyphs next to a dimension line are text too.
7. Arrowheads, ticks, dots next to dimension lines and leaders are labelled dimension graphics.

## What each change does (tuning set: 60 annotated drawings, seed 1000, synthetic)

Baseline = the code at the start of this round (E9): text P 0.833 / R 0.580, dimension P 0.703 /
R 0.449, cut+bend P 0.746 / R 0.942, word recall 0.520, word-box precision 0.877.

| Step | Text P / R | Dim P / R | Word recall | Unannotated drawings changed (of 120) |
|---|---|---|---|---|
| Baseline | 0.833 / 0.580 | 0.703 / 0.449 | 0.520 | 0 |
| Filter: words made of pieces of a closed outline (slots, cutouts cut open by line removal) are rejected | 0.868 / 0.558 | 0.698 / 0.443 | 0.500 | 0 |
| Text-only acceptance: no dimension line needed if the drawing has a clean word of >= 3 glyph pieces (no sliver pieces) | 0.843 / 0.634 | 0.687 / 0.444 | 0.574 | 2 (one word each, 350-370 px) |
| Fragment-cluster words | 0.805 / 0.690 | 0.687 / 0.448 | 0.648 | |
| Clusters only when a dimension line is confirmed, word axis from the ink box, merge of touching collinear segments | 0.794 / 0.712 | 0.702 / 0.477 | 0.648 | |
| A segment with text beside it and a good end is a dimension line (before it also needed a separate arrowhead piece) | 0.794 / 0.712 | 0.712 / 0.502 | 0.648 | |
| Arc filter on words and clusters, arrowhead-neighbourhood filter on clusters | 0.818 / 0.698 | 0.713 / 0.505 | 0.629 (box precision 0.816) | 2 |
| Text-only words must have glyph pieces of similar size and not be evenly spaced dashes (final code) | 0.816 / 0.679 | 0.716 / 0.505 | | 1 of 60 classic, 0 of 60 varied; seed 1001 (new tuning drawings): 0 of 100 classic, 1 of 100 varied |

Why each helps:

* **Text-only acceptance** is the largest recall gain: about 40 % of the annotated drawings were
  returned unchanged because no dimension line could be confirmed (fragmented lines, text touching
  them), although their words were found. Claiming only clean words (>= 3 glyph pieces, not slivers)
  recovers them. The two unannotated tuning drawings it touches are heavily degraded pencil drawings
  where a few fragments pass as a word (about 350 px each).
* **Closed-outline filter** is what makes text-only acceptance safe: the first attempt without it
  turned holes and slot ends of 9 of 60 unannotated drawings into "text".
* **Fragment clusters** recover words whose glyphs are broken into several small pieces by pen
  dropouts (R12, 27, T=1 in thin-pen drawings).
* **Strong line is a dimension line**: arrowheads that are part of the same stroke as the line were not
  separate pieces, so well-confirmed lines stayed `cut`.
* **Merging collinear segments** (gap up to 8 `H`, both pieces >= 1.5 `H`, plus the old "a word sits in
  the gap" rule) rejoins dimension lines that pen dropouts split; an off-by-one that left exactly
  touching pieces unmerged was fixed.

## Results on the reporting seeds (run once, final code; all synthetic)

`bench_ink --n 100 --seed 7400` (annotated drawings), before = E9 code (`docs/ink_baseline_v2.txt`):

| Class | Before P / R / F1 | After P / R / F1 |
|---|---|---|
| text | 0.816 / 0.461 / 0.589 | 0.819 / 0.572 / 0.674 |
| dimension | 0.646 / 0.346 / 0.451 | 0.623 / 0.371 / 0.465 |
| cut + bend | 0.710 / 0.936 / 0.807 | 0.724 / 0.926 / 0.813 |
| word recall / word-box precision | 0.413 / 0.841 | 0.516 / 0.806 |

**The WP8 acceptance targets (text precision and recall both >= 0.90) are not met**: text recall is 0.57,
dimension F1 is 0.47 (target 0.80). Full output: `docs/ink_baseline_v3.txt`.

`bench_detect --shapes annotated --n 100 --seed 7100 --separate` (detection on annotated drawings,
mean F1 over hole / slot / bend / cut): 0.746 (hole 0.720, slot 0.810, bend 0.787, cut 0.665) against 0.725
for the E9 code and 0.899 on unannotated varied drawings; the gap to unannotated is still 0.15
(`docs/detect_baseline_annotated_v3.txt`).

Unannotated drawings with separation on (rows that change; everything else is identical because the
separator returns the mask unchanged):

* classic, seed 7000, n=200: 1 row changes (row 199, a pen drawing; 266 px of dimension graphics are taken
  out and one of its two slots is no longer found). hole 0.968, slot 0.930 (baseline 0.933), bend 0.920, cut 0.927.
* varied, seed 7100, n=100: 2 rows change (rows 53 and 79, both pencil; a word-like fragment next to a part
  edge confirms a "dimension line" that is a notch wall; row 53 loses 2 cut lines and an arc, row 79 a slot and
  an arc and 2 cut lines). Per-feature F1 for these 100 is in the same range as the baseline
  (hole 0.937, slot 0.942 vs 0.948, bend 0.922, cut 0.802 vs 0.806; measured before the last
  consistency rules, which removed 4 of the 6 rows that changed at that point).
* So the "identical row for row" safety requirement is **not met**: 3 of 300 reporting drawings change.
  `detect(separate=True)` therefore stays opt-in.

## Parameters and how they were chosen (tuning seeds 1000-1099 only)

| Parameter | Value | Chosen because |
|---|---|---|
| `NOTE_MIN_GLYPHS` / `NOTE_MIN_WORDS` | 3 / 1 | 2 glyphs let junk through on unannotated tuning drawings; 3 keeps 60 % of the real words |
| `_clean_word` sliver test | longest piece short side >= 0.28 `H` and >= 1.4 `w` | 2nd percentile of real words on the tuning set; removed about a third of the junk words |
| `MERGE_MIN_LEN`, `MERGE_GAP` | 1.5 `H`, 8 `H` | wider gaps did not change the tuning score; narrower ones left lines split |
| `CLUSTER_GAP` | 0.6 `H` | link distance between glyph fragments |
| Cluster shape | height 0.5-1.9 `H`, length 1-14 `H`, >= 2 pieces | one text line of a few glyphs |
| `_big_arc` | radius 0.8-8 `H`, fit rms <= 6 % of r, >= 20 % of the circle | digits (0, 6, 9, 3) are arcs of radius below 0.5 `H`; fillets and slot ends are above |
| Outline filter | parent component > 1.8 `H` long, has a loop or outline shape, no ring | slot/cutout outlines; a ring with a leader is handled by the ring logic |

## What did not work (all tried on the tuning set)

* **Dimension line with both ends terminated, no text needed.** Dimension recall rose 0.45 to 0.55 but
  precision fell, and 7 of 120 unannotated drawings changed (part edges in notches look exactly like a
  dimension line with two extension lines). In the annotated set such lines were dimension in 8 cases and
  part edge in 17.
* **Looser text ownership** (word within 2.5 `H` and anywhere along the line): dimension R 0.505 -> 0.518
  but P 0.713 -> 0.668, and an unannotated drawing changed.
* **Mending pen dropouts** by closing the second-look pieces (1x and 2x stroke width): glyphs merged
  into the part and text recall fell to 0.35 and 0.19.
* **Bridging gaps up to 2.5 `w` and accepting lines with 60 % ink coverage** in line finding: dimension
  recall fell from 0.477 to 0.364.
* **A wider first-look closing** (1.7 `w`): dimension precision fell 0.03, text unchanged.
* **A filter that rejects a piece touching two parallel segments** (meant for slot ends): it did not
  remove the junk it was written for and rejected a real "39". Removed.
* **Component statistics of words** (touching count, foreign ink around the box, distance to the nearest
  line) separate real from junk words poorly: both groups overlap almost completely.

## Known limits and what the 0.90 target would still need

* Real words are missed mainly because of pen dropouts in thin pens (the glyphs are in pieces whose
  rows the grouping cannot see), text squeezed between two lines and touching both, and very thick
  strokes (blobs). The unit test with random 3x3 dropouts in 3 px strokes still fails (word not found).
* Dimension lines whose strokes are broken into pieces shorter than 1.5 `H` are not found at all.
* A different kind of evidence (a character recogniser's "not a character" class on every candidate
  glyph, available in `annotate/recognise.py`) would probably separate junk words from real ones far
  better than any shape statistic tried here; it was not used because it would make separation depend on
  the trained model.


## Round 3 additions (text recall; details and numbers in `docs/text_recall_round.md`)

All synthetic. Two small changes in `separate.py`, both on by default: stray pieces (a bend-line dash, a fillet
arc) are cut off a word instead of the whole word being rejected (`TRIM_WORDS`), and a single filled convex blob of
touching glyphs is rejected as a thick dash only when it is at least 3 stroke widths long (`SOLID_BLOB_LS`).
On the tuning drawings (seed 1000) boxes covering a word go 164 -> 169 of 256; `bench_ink` seed 7400 text recall
0.572 -> 0.576 at precision 0.820, word recall 0.516 -> 0.525. Unannotated drawings are unchanged (same three
rows of 300). Not used, because they changed unannotated drawings or did not help: acceptance by several short
words (`NOTE_MULTI_MIN`), a second pass with a corrected glyph height (`RELOOK_H`), row trimming (`TRIM_ROWS`),
other band margins (`BAND_PAD`). The text lost most often is text sitting on or fused to a line and thick-pen blobs
below the grouping's reach; the 0.90 / 0.90 target remains out of reach. The "not a character" evidence of the
recogniser was not used.
