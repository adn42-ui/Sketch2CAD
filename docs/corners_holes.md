# Small corner features and holes (all numbers SYNTHETIC)

Tuning used seeds 1000-1001 only (varied generator, n=100 each). Development seeds were run once before (main 9775d04)
and once after. Seeds >= 900000 were never used. Nothing here is a real-photo result.

## 1. Breakdown (tuning seeds 1000+1001, `tools/failure_analysis.py`, n=200)
Primary causes of not fully correct: sub-drawable corner metric artefact 46, missed outline edge 34, hole size wrong 15,
outline edge partly detected 12, missed cutout edge 10, missed hole 7, rest smaller. Fully correct 32/200 (strict),
41/200 with the outline tested against the sharpened truth.

### Sub-drawable corner artefact (the open scoring decision; NOT changed)
With ground-truth detections the strict metric passes only 154/200; the "consistent" variant passes 200/200. So 46/200
(23%) fail on scoring alone: 45 of them have a corner feature below 2 stroke widths whose sharpening moves the outline by
more than 1 mm (a chamfer leg L moves it by L/sqrt2, a fillet radius r by 0.414 r, so chamfers above 1.41 mm and, with thick
pens, fillets above 2.4 mm), and 10 have a feature within 0.3 mm of the threshold. These are not detection losses.
Genuine losses of drawable features (clean front, seed 1000, 100 drawings): outline fillets >= 2 stroke widths: 110 kept,
30 detected but dropped in reconstruct, 57 never detected; chamfers: 69 kept, 22 lost. A drawing with a lost drawable
feature accounts for 26 of the 40 topology failures.
`--front gt` (seed 1000): chamfers of 2.0 mm (2.3 w) lost 11 of 24, chamfers of 1.5 mm (below the 1.75 mm threshold) wrongly
kept 9 of 29: a coin flip from endpoint noise (sigma 1 px) around the threshold, not fixable in detection.

### Holes
595 holes on the two seeds: 46 missed (7.7%). Mostly marker blobs with diameter < 3 stroke widths (no opening: unrecoverable),
and about 20 rings that touch other ink (fixed below). Diameter error: bias -0.06 mm, sd 0.15 mm against a 0.25 mm
half-step tolerance, i.e. about 87% exact per hole; with about 3 holes per drawing this is why "hole size wrong" is the primary
cause for 15 drawings and why it moved 10 -> 14 after the last round (more drawings reach that stage once earlier causes
clear; no new defect found).

## 2. Changes
1. `ink/classical.enclosed_round_holes` (DEFAULT ON): a hole whose ring merged with other ink fails the single-component
   test. Round, enclosed paper regions (first as they are, then with gaps up to 1.5 stroke widths closed) are holes if a circle
   fits the edge (rms <= 0.08 r + 0.35 w), the region is not elongated (<= 1.3), not rectangle-like (fill <= 0.87,
   `region_is_square`) and >= 85% of its surroundings is ink. Size = region radius + half the ring thickness. Tuning seeds,
   hole-only: seed 1000 hit 270 -> 276, miss 20 -> 14, false 5 -> 5, drawings with a hole error 38 -> 35; seed 1001 hit 279 ->
   291, miss 26 -> 14, false 3 -> 3, drawings with an error 44 -> 41.
2. `primitives.recover_corner_fillets` (OPT-IN: `detect(..., corner_fillets=True)`): fillets (>= 3.0 w) and chamfers (leg
   >= 2.5 w) at gaps between two lines, fitted to the ink. Tuning: fully correct 32 -> 38 on the two seeds (17->20, 15->18), topology
   unchanged. On development seeds with it ON: varied 8100 20.4 -> 19.6 (topology 56.1 -> 54.6), classic 7000 topology 99.0 -> 97.4,
   so it is NOT the default. A thick pen smears sub-drawable chamfers (leg 1.3-1.8 w) into apparent fillets of 2.1-2.7 w, hence
   the 3.0 w floor; true fillets of 2-3 w stay undetectable.
3. `bench_reconstruct.py`: EXTRA column "fully correct (B, extra)": the outline is tested against the ground truth with
   sub-drawable corners made sharp. Shown next to, never instead of, the headline.

## 3. Development-seed results, before -> after (SYNTHETIC; after = holes on, corner recovery off)
bench_reconstruct fully correct %: varied 8100 20.4 -> 20.4; 8200 18.4 -> 18.4; 7100 22.4 -> 25.5; 7300 20.2 -> 20.2;
classic 7000 (n=200) 50.0 -> 50.5; classic 7100 57.1 -> 57.1. Hole diameter exact: 8100 89.4 -> 89.0, 8200 85.0 -> 85.2,
7100 90.8 -> 91.1, 7300 89.8 -> 89.8, classic 7000 86.5 -> 86.4, 7100 90.1 -> 90.2. Holes matched: classic 7000 519 -> 528 of 574,
7100 304 -> 306 of 324.
Option B extra column (after): varied 8100 27.6, 8200 21.4, 7100 27.6, 7300 21.2 (vs headline 20.4 / 18.4 / 25.5 / 20.2);
classic 7000 50.5 (same as headline).
bench_detect F1 hole/slot/bend/cut: classic 7000: 0.964/0.933/0.920/0.928 -> 0.972/0.933/0.920/0.929; varied 7100: hole 0.959 -> 0.977,
slot 0.958, bend 0.922, cut 0.835 -> 0.837 (arc F1 not re-read). No F1 fell.
bench_solve fully correct (solver off / with width): gt 7400 64/65, 8000 73/77; clean 7400 14.0/15.3, 8000 20.0/20.4: all unchanged
(the gt front does not use detection; the clean front has too few merged rings to move).
With corner recovery ON (not shipped): varied 8100 19.6 (B 25.8), classic 7000 50.0 with topology 97.4, clean 7400 15.0.

## 4. WP11 target
NOT met. gt front 64% / 73-77% (unchanged: dominated by the scoring artefact and endpoint noise), clean front 14-20%.

## 5. Options for the sub-drawable corner scoring (PROPOSAL, not applied)
A keep the headline as is. B outline test against the sharpened truth (implemented as an extra column; 8100/8200: 20.4 -> 27.6,
18.4 -> 21.4; ground-truth-detection ceiling 77% -> 100% on the tuning seeds). C report drawings with a feature within +-0.3 mm
of the threshold as ambiguous (10 of 46 artefact drawings).

## 6. Not addressed
Short step edges of 2-8 stroke widths absorbed by a neighbouring line (largest remaining detection cause), fillets of 2-3 stroke
widths, marker blobs for small holes, slots merged with other ink.
Tests: `tests/test_corners_holes.py` (6 tests).
