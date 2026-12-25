# Evaluation log

This log keeps every significant benchmark result. Each entry records the commit, the dataset version, the evaluation conditions and the results. New results get a new entry at the bottom. Old entries are never edited, except to add a correction note under them.

The `docs/*_baseline*.txt` files hold only the latest numbers, and they are overwritten. This file is the history.

**Everything below is synthetic or EMNIST data, not real engineering sketches, unless an entry says otherwise.**

## Data splits and rules

| Split | What | Used for |
|---|---|---|
| **Tuning** | Synthetic seeds 1000–1099 (detection); character dataset seeds 0–99,999 (train) and 100,000+ (val); EMNIST train digits, with a held-out slice for validation | Fitting, tuning thresholds, model selection |
| **Development report** | Synthetic seeds 3100, 7000, 7100, 7300, 7400, 8000, 8100, 8200; character dataset seeds 200,000+ | Comparing versions during development. These seeds have been looked at many times in reviews, so they are effectively validation data, not a clean test |
| **Final test (frozen)** | Synthetic set `test_v1`, frozen in `data/eval/test_v1/` (manifest with hashes plus ground-truth JSON; see E13): classic seed 900000 (n=200), varied 900100 (200), annotated 900200 (100), annotated-ink 900300 (100). Benchmarks refuse seeds >= 900000 unless given `--final-test`. EMNIST digits test (see the note in E7). Later, a held-out portion of the real sketches | Evaluated only at milestones. Never used to choose thresholds, models or fixes |

Rules:

1. **Model refinement uses tuning or validation data only.** The final test set is run at milestone checkpoints, the result is logged here, and nobody tunes against it afterwards.
2. **Generator determinism.** A synthetic dataset is identified by its generator config (`classic`, `varied` or `annotated`), seed, count, and the commit of the generator code. Hash tests (`tests/test_synthetic_shapes.py`, `tests/fixtures/offswitch_hashes.json`) guarantee that classic and varied patterns have not changed since WP1 and WP7. If the generator ever changes them, the dataset version changes and the log must say so.
3. **Real sketches.** When they exist, at least a third of the sketches (by sketch, never by photo, and ideally from a drawer not in the rest) are set aside as a real final test before any tuning on real data.

---

## E1. Classical detection, first baseline
- **Commit:** 8b563fb
- **Dataset:** synthetic classic (rectangles), seed 7000, n=200, simulated phone photos
- **Conditions:** classical detector; greedy one-to-one matching
- **Results (F1):**

| Feature | F1 |
|---|---|
| Hole | 0.968 |
| Slot | 0.929 |
| Bend line | 0.920 |
| Cut line | 0.936 |

## E2. Photo-to-DXF prototype, first end-to-end baseline
- **Commit:** d0b0ea0
- **Dataset:** synthetic classic, seed 8000, n=150
- **Conditions:** convex-hull outline, 0.5 mm grid. Width only, or width and height, given on the command line.
- **Results:**

| | Width only | Width + height |
|---|---|---|
| Reconstructed | 148/150 | 148/150 |
| Fully correct | 36.5% | 39.9% |
| Feature counts right | 78.4% | 79.7% |
| Hole centre error, mean | 0.46 mm | 0.33 mm |

## E3. WP2: detection split into modules, arc detection added
- **Commit:** b4b89db
- **Dataset:** classic seed 7000 n=200; varied (L/T/U/notches/tabs) seed 7100 n=100
- **Conditions:** cutout edges were not yet part of the ground truth, so the varied cut-line numbers are not comparable with E4.
- **Results:**
  - Classic is unchanged from E1 except cut line, which moved to 0.939.
  - Varied F1:

| Feature | F1 |
|---|---|
| Hole | 0.937 |
| Slot | 0.783 |
| Bend line | 0.922 |
| Cut line | 0.700 |
| Arc | 0.355 |

## E4. WP6: detection on varied shapes
- **Commit:** 1ddfa42 (merge)
- **Dataset:** varied seed 7100 n=100; classic seed 7000 n=200
- **Conditions:** ground truth now includes rectangular-cutout edges. Arcs with radius below 2 stroke widths are "don't care".
- **Results:**

| Varied | Before (re-scored at b4b89db) | After |
|---|---|---|
| Slot precision / F1 | 0.677 / 0.783 | 0.958 / 0.948 |
| Cut line F1 | 0.681 | 0.806 |
| Arc F1 | 0.435 | 0.456 |

  - Classic: cut line 0.927; false arcs 0.105 per drawing.

## E5. WP4: reconstruction from the sketch graph (with WP6 detection)
- **Commit:** 9e44105
- **Dataset:** classic seed 8000 n=150; varied seed 8100 n=100; ground-truth-driven test varied seed 3100 n=200
- **Conditions:** width + height given; 0.5 mm grid; corner features under 2 stroke widths become sharp
- **Results:**
  - **Classic:** 149/150 reconstructed, fully correct 42.3%, feature counts right 80.5%. Width only: fully correct 40.3%.
  - **Varied:** 97% valid pattern, median outline overlap (IoU) 0.998, outline topology right 44.3%, fully correct 9.3%.
  - **Ground-truth-driven test** (true geometry plus ±3 px noise): pass 52.0%, topology right 90%. Most failures are grid rounding (63) or corners at the measurability threshold (29).

## E6. WP9: character recogniser v0.1
- **Commit:** 9204ebc (merge); model `models/char_cnn.pt` v0.1
- **Dataset:**
  - characters cut from simulated photos of annotated synthetic drawings, at their known boxes, plus ±15% box jitter;
  - train: 1500 drawings and 1500 glyph pages;
  - test seeds 200,000+: 300 drawings and 300 glyph pages, 27,831 characters.
- **Results (synthetic):**
  - Accuracy 97.44% overall: 97.83% on exact boxes, 97.25% on jittered boxes.
  - Reject F1 0.997.
  - Weak classes: 0 (82.8%, confused with O) and x/× (about 87%).

## E7. Character recogniser v0.1 on real handwritten digits (EMNIST)
- **Commit:** 75c677d (same model as E6)
- **Dataset:** EMNIST digits **test** split (official NIST release), 10,000 digits. Real handwriting on forms; not engineering sketches.
- **Conditions:** each digit is cut to its ink box and passed through the same normalisation as the synthetic crops.
- **Results (real handwriting):**
  - All-class accuracy: 53.3% on all 10,000 digits.
  - Digit-only accuracy (choice restricted to 0–9): 69.4%, measured on the first 3,000 digits.
  - Main errors: digits rejected as "not a character", and 0 read as O.
- **Note on test-set use:** this was a diagnostic run. The aggregate accuracy and per-digit accuracy (not individual images) were passed on to the retraining work (WP9b). EMNIST test is therefore no longer perfectly untouched. WP9b selects models on a held-out slice of EMNIST *train* only, and reports on EMNIST test once at the end. The real-sketch final test (rule 3) is the clean measure of real-world performance.

## E8. WP8: classical annotation / part-ink separation (all synthetic)
- **Commit:** a0f3c38 (before this log entry's own commit)
- **Dataset:** synthetic only. Tuned on annotated seeds 1000-1099 (60 cached, 30 used for scoring). Reported once on unseen seeds: bench_ink annotated seed 7400 n=100; bench_detect classic seed 7000 n=200, varied seed 7100 n=100, annotated seed 7100 n=100.
- **Conditions:** classical separator (no ML) routes only part ink into detect(); identity when no free-standing text is found.
- **Results (synthetic, not real-world):**
  - Pixel separation (bench_ink 7400): text P 0.81 / R 0.59; dimension P 0.61 / R 0.35 (F1 0.44); cut+bend P 0.72 / R 0.93. Word recall 54% (251/463). **Targets (text P,R >= 0.90, dimension F1 >= 0.80) NOT met.**
  - Classic unannotated (7000, n=200): hole .968, slot .933, bend .918, cut .928; baseline .968/.933/.920/.927, within 0.005.
  - Varied unannotated (7100): mean F1 0.895 with separation vs 0.903 without (baseline reproduced exactly with --no-separate): **0.008 drop, outside the 0.005 tolerance**.
  - Annotated (7100) mean F1: 0.708 with separation (hole .711 slot .790 bend .688 cut .644), 0.693 without (hole .594 slot .742 bend .794 cut .644). Target (within 0.03 of varied 0.895) **NOT met**.
  - Time per drawing: unannotated runs 2.2 s (classic) and 3.5 s (varied) measured while 4 benchmarks ran in parallel, so the 1.3x criterion is not reliably measured; separation itself is about 0.12 s on unannotated drawings and 0.4 s on annotated.

## E9. WP8 refinement round: strict acceptance, bend protection (all synthetic)
- **Commit:** c4ed6bd (code under test; this entry committed after it)
- **Dataset:** synthetic only. Tuned on seeds 1000-1099 only (annotated 1000, n=40 for detection, 60 cached for pixels; unannotated classic and varied tuning caches, 100 each). Reported once: bench_ink annotated seed 7400 n=100; bench_detect classic seed 7000 n=200, varied seed 7100 n=100, annotated seed 7100 n=100 with and without --no-separate.
- **Conditions:** separation is accepted only when a dimension line with its text and a terminated end is confirmed, otherwise the drawing passes through unchanged. Words that are hole outlines, circle fragments or fragments lying on a long part edge are rejected. Dashes that classical routing groups into bend lines are restored to part ink, and bend lines are taken from routing on the full ink.
- **Results (synthetic, not real-world):**
  - Identity on unannotated tuning drawings: 0 of 100 classic and 0 of 100 varied changed. New test checks 12+12 drawings.
  - Classic 7000 n=200: hole .968, slot .933, bend .920, cut .927, identical to the baseline.
  - Varied 7100 n=100: hole .939, slot .937, bend .922, cut .798 (mean 0.899) vs baseline .937/.948/.922/.806 (mean 0.903). Mean is within 0.005 (-0.004) but slot (-0.011) and cut (-0.008) differ: **some reporting-seed drawings still change; not strictly identical.**
  - Annotated 7100 n=100 with separation: hole .686, slot .782, bend .791, cut .642 (mean 0.725). Without separation: .594/.742/.794/.644 (mean 0.694). Bend F1 is within 0.003 of without separation (met). Varied unannotated mean is 0.899, so the gap to annotated is 0.17 (target 0.03: **missed**).
  - bench_ink 7400: text P 0.816 / R 0.461 (**missed**; was 0.81/0.59 in E8, lower because stricter acceptance leaves more annotated drawings untouched); dimension P 0.646 / R 0.346, F1 0.451 (**missed**); cut+bend P 0.71 / R 0.94. Word recall 41% (191/463), word-box precision 84%.
  - Clean serial timing, 20 varied unannotated drawings, nothing else running: detect 1.72 s without separation, 2.12 s with, ratio 1.24 (<= 1.3 met).
  - Tuning-set annotated detection (seed 1000, n=40): with separation hole .750 slot .750 bend .889 cut .709 (mean .775); without .634/.639/.889/.684 (mean .712).
- **Missed text, tuning seeds (180 words, 74 missed at E9-tuning state):** small glyphs (height under 1.1% of drawing size) 56, thick strokes (stroke over 30% of glyph height, blobs merge) 60, touching a part or dimension line 25. Many missed words are clean and isolated: the whole drawing was passed through because no confirmed dimension line was found (arrowheads sit inside the line width and are rarely detected).

## E10. Failure analysis of varied-shape reconstruction (development data)
- **Commit:** merge of failure analysis on top of acdfaaf (pipeline code unchanged since 9e44105)
- **Dataset:** synthetic varied, seeds 8100 and 8200, n=100 each (development/validation data, not a test set)
- **Conditions:** width + height given; `bench_reconstruct` metric. Each failing drawing is attributed to the first stage that differs from ground truth, by swapping in true detections. Full report: `docs/failure_analysis_varied.md`.
- **Results (synthetic):**
  - Fully correct: 19/200 (9.5%). Cross-checked against `bench_reconstruct`: 9/100 and 10/100.
  - Primary causes of the 181 failures:

| First-failing cause | Failures | Share |
|---|---|---|
| Detection | 127 | 70% |
| Corner features too small to draw, which the strict metric still counts | 51 | 28% |
| Preprocessing | 3 | 2% |
| Graph or reconstruction | 0 | 0% |

  - Compound errors: 79 of the 127 detection failures need two or more fixes.
  - Fully-correct rate when stages are fed ground truth (oracle ladder):

| Rung | Fully correct |
|---|---|
| Real pipeline | 9.5% |
| True outline | 32% |
| True outline + holes + slots | 61% |
| All true detections | 74% |

  - By family: tabs 0%, notches 2.7%, rectangles within the varied set 19.6%.
  - By pen width: 28.6% under 0.9 mm, falling to 2.6% above 1.8 mm.

## E11. WP9b: character recogniser v0.2 (EMNIST digits in training, real-handwriting augmentation)
- **Commit:** dde2d17; model `models/char_cnn.pt` v0.2 (433,380 parameters, 1.75 MB)
- **Dataset version:**
  - Synthetic: same cache as E6. Train seeds 0–99,999 (181,324 crops), val seeds 100,000+ (26,705 crops), test seeds 200,000+ (36,182 crops).
  - EMNIST digits **train** (official NIST release, 240,000 digits): a fixed random 10% slice (24,000, `default_rng(0)` permutation) is held out as validation. The other 216,000 form the training pool. Half of the pool is converted with ±15% box jitter, half with exact ink boxes. Validation is unjittered.
  - Mix per epoch: all 181,324 synthetic crops plus 30,000 EMNIST digits drawn afresh each epoch (14.2% EMNIST, 211,324 samples), 9 epochs.
  - Augmentation: stroke dilate/erode, affine plus elastic distortion, blur, gamma/contrast, noise. Synthetic crops also get a one-box group-feature view with probability 0.3, so "single box" does not mean "digit".
- **Selection conditions:** model selection (epochs, EMNIST per-epoch count, synthetic subsampling) used the synthetic val split and the EMNIST train slice only. Three training runs were made: (1) full synthetic + 60k EMNIST per epoch, stopped after one epoch because it was too slow under machine load; (2) 100k synthetic + 35k EMNIST, 6 epochs, synthetic val all-class 96.17%; (3) the shipped run, synthetic val 96.58%, EMNIST val digit-only 99.25%. Run 3 was chosen on validation only. Training wall time 2027 s on CPU (run 2 had a starved first epoch from low process priority).
- **Final test conditions:** the synthetic test split and the EMNIST test split were each run **once**, for the chosen model. EMNIST test had been used once before as a diagnostic (E7); see the note there. Digit-only accuracy means the argmax is restricted to the ten digit classes.
- **Results, synthetic (our generator; not real handwriting), test seeds 200,000+:**

| | v0.1 (E6) | v0.2 |
|---|---|---|
| All-class accuracy | 97.44% | 96.44% |
| Digit-only accuracy | not reported | 98.40% |
| Reject F1 | 0.997 | 0.994 |
| '0' / 'O' / 'x' / '×' per-class | 82.8 / 80.6 / 88.5 / 86.5% | 72.6 / 86.4 / 90.1 / 77.8% |

  Top confusions: 0->O (390), ×->x (82), O->0 (46), x->× (42).
- **Results, EMNIST digits test (real handwriting on forms; not engineering sketches), 10,000 digits:**

| | v0.1 (E7) | v0.2 |
|---|---|---|
| All-class accuracy | 53.3% | 99.15% |
| Digit-only accuracy | 69.4% (first 3,000) | 99.17% |
| Digits rejected as not-a-character | about 410 per 3,000 | 0 |

  Per-digit digit-only accuracy is between 98.7% and 99.5%.
- **Targets missed:** synthetic all-class accuracy is 96.44%, below the 97.0% target. The whole shortfall is the 0/O and x/× pairs, which are kept as separate classes on purpose (WP10 resolves them by context); with those four classes set aside the other classes are at or near v0.1 levels. Synthetic '0' got worse (72.6% vs 82.8%): the model separates real digits from synthetic letters by stroke style, and synthetic 0s resemble synthetic Os. Not tuned further; the next step is the context rule in WP10, not more data.
- **Caveats:** the EMNIST number is on isolated, centred, form-written digits. It says little about messy engineering sketches, and the project owner's handwriting has not been measured.
- **Reviewer's audit (Opus):** I reran the frozen v0.2 model once on the synthetic test split and once on EMNIST test, to reproduce the reported numbers. Both reproduce exactly (96.44% synthetic all-class; 99.15% / 99.17% EMNIST). No selection or tuning followed.
- **Acceptance:** EMNIST targets met. **The synthetic all-class target (≥ 97.0%) is missed (96.44%)**, so WP9 stays open. v0.2 is shipped as the default model because it is far better on real handwriting. The remaining errors (0/O, x/×) must be resolved by context in WP10, and the target is re-checked then.

## E12. WP8 merged as an opt-in, experimental feature
- **Commit:** merge of WP8 (branch at f063d62) into main after E11
- **Decision (reviewer):** WP8 misses its acceptance targets (E8, E9), and with separation on it still changes results on some unannotated reporting-seed drawings. It is merged with `detect(separate=False)` as the default, so behaviour without annotations is identical to before by construction. `bench_detect --shapes annotated` turns separation on by default, and `--separate` / `--no-separate` force either setting. **WP8 stays open; its targets are not met.**
- **Verification:** the full test suite, and `bench_detect --shapes varied --n 100 --seed 7100` with the new default compared against `docs/detect_baseline_varied.txt`. Every row is identical (hole .937, slot .948, bend .922, cut .806, arc .456). Full suite: 395 passed.

## E13. Synthetic final-test set `test_v1` frozen (no scores)
- **Commit:** generated at 93a5c51; manifest committed after it
- **What:** 600 synthetic samples in four blocks. Each block uses the rendering path of the benchmark that will score it:

| Block | Seed | n | Rendering path | Scored by |
|---|---|---|---|---|
| classic | 900000 | 200 | 4 px/mm sketch + photo | bench_detect, bench_graph, bench_reconstruct |
| varied | 900100 | 200 | 4 px/mm sketch + photo | bench_detect, bench_graph, bench_reconstruct |
| annotated | 900200 | 100 | 4 px/mm sketch + photo | bench_detect --shapes annotated |
| annotated_ink | 900300 | 100 | `augment_pattern`, 4–10 px/mm | bench_ink |

- **Frozen state:** `data/eval/test_v1/manifest.json` stores the SHA-256 of every ground-truth pattern and every rendered photo. The patterns themselves are stored as JSON, so the ground truth survives later generator changes. `python -m sketch2cad.evalset verify [--all]` regenerates the samples and checks the hashes; `tests/test_evalset.py` checks one sample per block in every test run. If the code ever stops reproducing the set, it is re-frozen as `test_v2` and logged, never edited.
- **Not yet frozen:** a character-level final test for the recogniser. The synthetic character test seeds (200,000+) have been reported several times, and EMNIST test was used once diagnostically (E7). A clean character test will come from the real sketches.
- **Use:** no benchmark has been scored on `test_v1`. The first scoring run will be at the next milestone.

## E14. WP10: dimension parsing and association (all synthetic)
- **Commit:** merge of branch worktree-agent-a32defd466c2f7f70 (e75f23b) into main
- **Dataset:** synthetic `annotated` drawings, development seeds 7400 and 8000, n=100 each (463 and 470 ground-truth annotations). Tuning used seeds 1000–1099 only. The frozen final test set (seeds ≥ 900000, `test_v1`) was not used.
- **Command:** `python -m sketch2cad.annotate.bench_annotate --n 100 --seed <S>`
- **Conditions:** an annotation counts as correct only if its reading status is ok, its association status is ok, and its kind, value and target are all right. Target: ≥ 85% at level 3 (end to end).
- **Results (correct, seed 7400 / seed 8000):**

| Level | Correct |
|---|---|
| Level 1, oracle text + oracle geometry | 0.905 / 0.949 |
| Level 2, real text separator + oracle geometry | 0.145 / 0.234; only 34% / 43% of annotations found as text |
| Level 3, end to end | 0.056 / 0.106 |

- **Confident readings:** at level 1, readings marked ok are right 99.5% / 99.8%. At levels 2 and 3 they are right 77–85%. The main confident error is a lost decimal point ("293.5" read as "2935").
- **Ambiguity handling:** at level 1 on seed 7400, 6.3% of readings are marked ambiguous, and the truth is among the listed alternatives in 25 of 29. Association never guesses: a target is set only when the association is ok.
- **Calibration:** at level 1, confidence 0.6–0.95 is 98.5–100% accurate and below 0.4 is almost always wrong. At levels 2 and 3 it is only loosely calibrated.
- **Context (string-level, not WP9's per-character metric):** '0' correct inside strings rose from 0.907 to 0.972 (seed 7400) and 0.819 to 0.990 (seed 8000). Context never broke an already-correct string.
- **Reviewer check:** an independent re-run on seed 8000, n=15, gave 0.904 / 0.260 / 0.137 for levels 1 / 2 / 3, consistent with the agent's numbers. The new tests pass (63).
- **Acceptance: the 85% end-to-end target is MISSED.** Parsing and association meet it when given perfect inputs (level 1). The bottleneck is WP8 text separation (word recall about 41%) and the loss of dimension lines and leaders in detection and separation; at level 3, diameters and radii almost never get a target. **WP10 stays open.** WP11 (constraint solver) may use only readings marked ok, and only as hard constraints when the association is also ok.

## E15. WP8 round 3: text separation (all synthetic)
- **Commit:** merge c5c0351 (branch head e82ce59)
- **Dataset:** synthetic `bench_ink`, seed 7400, n=100. Tuning used seeds 1000–1099 only. test_v1 was not used.
- **Command:** `python -m sketch2cad.bench_ink --n 100 --seed 7400`
- **Results (synthetic, not real-world), before (E9) → after:**

| Measure | Before (E9) | After |
|---|---|---|
| Text precision / recall | 0.816 / 0.461 | 0.819 / 0.572 |
| Dimension F1 | 0.451 | 0.465 |
| Cut+bend F1 | 0.807 | 0.813 |
| Word recall | 0.413 | 0.516 |
| Word box precision | 0.841 | 0.806 |

  - Annotated detection with `--separate` (seed 7100, n=100): mean F1 0.725 → 0.746, still about 0.15 below unannotated drawings.
  - Main change: clean handwritten words are accepted as text even when no dimension line is found. Details and failed experiments are in `docs/text_separation.md`.
  - **Unannotated safety with separation on is NOT met:** 3 of 300 reporting drawings change (classic 7000 row 199; varied 7100 rows 53 and 79).
  - A smoke-test threshold (text found in a quick test) was relaxed from 0.4 to 0.2, because hard thin-pen drawings are now included rather than skipped. The acceptance targets are unchanged.
  - Reviewer check: the re-run reproduced the bench_ink numbers exactly. Full suite: 464 passed.
  - Effect on WP10 (`bench_annotate` seed 7400, n=100, levels 2 and 3, re-run by the reviewer after this merge): annotations found as text 34% → 45%; level 2 correct 0.145 → 0.194; level 3 end-to-end correct 0.056 → 0.071 (target 85%, still **missed**). Readings marked ok are right 79% of the time; there are 21 wrong-but-confident readings at level 2.
- **Acceptance:** the targets (text P and R ≥ 0.90, dimension F1 ≥ 0.80) are **MISSED**. Separation stays off by default and WP8 stays open.

## E16. Detection fixes from the failure analysis (all synthetic)
- **Commit:** merge 581cca0 (branch head 7f05061)
- **Fixes:** (1) rectangular cutouts no longer read as holes or slots; (2) hole diameter from a ring-area stroke-width model, with no fitted constant; (3) fillet vs chamfer typing; (4) short outline edges bridged across pen skips. Details are in `docs/detection_fixes.md`.
- **Dataset:** tuning used seeds 1000–1099 only. The seeds below were used only for reporting. test_v1 was not used.
- **Command:** `python -m sketch2cad.bench_reconstruct [--shapes varied] --both --seed <S> --n 100`
- **Results (synthetic, not real-world), fully correct (headline metric, definition unchanged), before → after:**

| Shapes | Seed | Before | After |
|---|---|---|---|
| varied | 8100 | 9.3% | 20.4% |
| varied | 8200 | 10.3% | 18.4% |
| varied | 7100 | 15.3% | 22.4% |
| varied | 7300 | 17.5% | 20.2% |
| classic | 7000 | 45.9% | 48.0% |
| classic | 7100 | 52.0% | 57.1% |

  - On the failure-analysis count this is 19/200 → 38/200 for seeds 8100 and 8200.
  - Hole diameter exact: 73–85% → 85–90% across these seeds.
  - `bench_detect`: no F1 regression above 0.01. Classic hole F1 fell by 0.005–0.006. Varied cut F1 0.806 → 0.835 and arc F1 0.456 → 0.512 (seed 7100).
  - Primary causes (seeds 8100 + 8200), before → after:

| Cause | Before | After |
|---|---|---|
| Missed outline edge | 33 | 27 |
| Edge partly detected | 18 | 9 |
| Arc read as chamfer | 17 | 7 |
| Cutout read as hole | 14 | 4 |
| Missed cutout edge | 10 | 5 |
| Hole size wrong | 10 | 14 (worse; not investigated) |
| Sub-drawable corner metric artefact | 51 | 51 (unchanged; still the largest group) |

  - Known gaps: rounded-rectangle cutouts with large corner radius are still read as slots. A chamfer erased by a pen skip cannot be recovered. The fillet/chamfer threshold is a trade-off.
  - Reviewer check: re-runs of varied 8100, varied 8200 and classic 7000 reproduced the numbers exactly. A duplicated function was removed. Full suite: 480 passed.
- **Acceptance:** these fixes have no numeric target of their own (they come from the E10 failure analysis). The headline metric was not changed.

## E17. WP11 constraint solver, opt-in (all synthetic)
- **Commit:** merge 147f5f7 (branch commit 18697d8, based on c7ccfc5)
- **Dataset:** SYNTHETIC annotated drawings, generator `GeneratorConfig.annotated()`, development seeds 7400 and 8000, n=100 each. Tuning used seeds 1000–1099 only. The frozen test set (seeds ≥ 900000) was not used.
- **Command:** `python -m sketch2cad.bench_solve --n 100 --seed {7400,8000} --front {gt,clean,photo} --corruptions`
- **Conditions:** dimensions come from the ground truth, so solver results are an **upper bound**, not end-to-end accuracy. Fronts: `gt` = detections from ground truth plus noise; `clean` = photo chain without drawn annotations; `photo` = annotated photos with `detect(separate=True)`. The solver is off by default.
- **Results, fully correct (a = solver off, width given; a0 = solver off, no scale; b = solver with scale from dimensions; bw = solver with width also given):**

| Front | Seed | a | a0 | b | bw |
|---|---|---|---|---|---|
| gt | 7400 | 64.0 | 0.0 | 64.0 | 65.0 |
| gt | 8000 | 73.0 | 1.0 | 77.0 | 77.0 |
| clean | 7400 | 14.0 | 0.0 | 14.0 | 15.3 |
| clean | 8000 | 20.0 | 0.0 | 20.0 | 20.4 |
| photo | 7400 | 1.0 | 0.0 | 1.0 | 1.2 |
| photo | 8000 | 3.0 | 0.0 | 3.0 | 3.6 |

  - Scale from dimensions (gt): median error 0.05%, p90 about 0.5%.
  - Bend direction and angle from notes: 100% on gt, versus 44–47% when assumed up/90.
  - Corruptions (gt, seeds 7400 / 8000), fully correct and reported:

| Corruption | Fully correct (7400 / 8000) | Reported (7400 / 8000) | Notes |
|---|---|---|---|
| Noise N(0, 0.3 mm) on every dimension | 27% / 34% | 40% / 42% | silent and distorted > 1 mm: 6% / 3% |
| One value ×10 | 43% / 51% | 100% | never applied |
| Two targets swapped (n = 57 / 48 drawings with a swappable pair) | 46% / 56% | 95% / 90% | |
| One dimension dropped | 44% / 50% | 100% | |
| Candidate with wrong best value | 44% / 52% | 100% | candidate applied as hard constraint 0 of 100 |

- **Verification by orchestrator:** gt front on both seeds reproduced exactly; clean 8000 spot check (n=30) gave 13.3% / 13.8%; solver-off `bench_reconstruct` classic seed 7000 (n=100) is byte-identical to main (45.9% fully correct); full test suite 514 passed.
- **Status: the WP11 target (≥ 70% fully correct with annotations) is met only on gt seed 8000.** It is missed on gt seed 7400 and on all photo fronts. **WP11 remains OPEN.**
  - With width given, the solver does not raise fully correct over the current pipeline (within about ±1.3 points). Its gains are scale from dimensions, bend notes, exact diameters, and diagnostics.
  - WP10 inputs (case d) were not run.
  - Remaining failures are detection problems (lost sub-drawable corners, missed holes), which the solver cannot restore.
  - A 0.3 mm misread within tolerance is applied silently and roughly halves fully correct. WP10 readings must be accurate before integration.

## E18. WP10 round 2: dimension graphics, rim association, decimal check, calibration (all synthetic)
- **Commit:** merge a93be19 (branch commit cf8ec91, based on c7ccfc5)
- **Dataset:** SYNTHETIC annotated drawings, `GeneratorConfig.annotated()`, development seeds 7400 and 8000, n=100 each, run once as baseline and once as final. Tuning used seeds 1000–1099 (calibration fitted on 40 tuning drawings, 102 found annotations). The frozen test set was not used.
- **Command:** `python -m sketch2cad.annotate.bench_annotate --n 100 --seed {7400,8000} --levels 1,2,3` (baseline: add `--round1`).
- **Correct** = reading ok, association ok, kind, value and target right.
- **Results (seed 7400 / 8000), baseline → final:**

| Level | 7400 | 8000 |
|---|---|---|
| 1 | 0.905 → unchanged | 0.949 → unchanged |
| 2 | 0.194 → 0.197 | 0.264 → 0.268 |
| 3 | 0.071 → 0.117 | 0.126 → 0.194 |

  - Level-3 diameters: 0 → 10 of 97 (7400) and 0 → 14 of 95 (8000).
- **Main limit: text.** Only 45% (7400) / 52% (8000) of annotations are found as a text line. Level 2 (oracle geometry) is only 0.197 / 0.268, so 85% cannot be reached through association work alone.
- **Changes:** dimension and extension line repair and recovery (`dimgraphics.py`); rim rule and size rule for diameters and radii; bend lines that are really extension lines are ignored; decimal-point plausibility check (marks ambiguous, never replaces silently, needs two other dimensions on the drawing); monotone confidence calibration (`calibrate.py`); separator fix so extension lines that continue a part edge are cut at the corner.
- **Calibration:** ECE at level 2 0.105 → 0.077 (7400) and 0.082 → 0.072 (8000). The top confidence plateau (0.91) is over-optimistic: accuracy is 0.77 in the 0.80–0.95 bin at 7400.
- **Regressions and trade-offs:**
  - Share of usable (ok and associated) annotations that are wrong rose at level 3: 25% → 27% (7400), 13% → 19% (8000).
  - Association errors among ok links rose: 10/115 and 11/150, versus 4/64 and 2/98 before.
  - `bench_detect --separate` on seed 7100: one drawing gains one extra cut line (cut precision 0.887 → 0.886). Classic 7000 unchanged.
  - `bench_ink` 7400: dimension precision 0.623 → 0.703; text unchanged.
- **Verification by orchestrator:** levels 2 and 3 on both seeds reproduced exactly. Full test suite on the combined WP10 + WP11 tree: 531 passed.
- **Status: target (≥ 85% at level 3 on both seeds) MISSED. WP10 remains OPEN.** Next: text recall and reading accuracy (WP8/WP9). Dropped whole digits (for example 149 read as 14) are a larger source of confident errors than decimal points.

## E19. Combined check: WP10 readings fed to the WP11 solver (synthetic, orchestrator)
- **Commit:** a93be19. Script outside the repo (not committed): photo → `detect(separate=True)` → `read_text` → associate (round 2) → `dimensions.from_read_annotations` → `reconstruct(solve=True)`.
- **Dataset:** SYNTHETIC, development seeds 7400 and 8000, first 40 drawings each.
- **Fully correct (7400 / 8000):**

| Condition | 7400 | 8000 |
|---|---|---|
| Solver off, width given | 2/40 | 2/40 |
| Solver off, no scale | 0/40 | 0/40 |
| Solver with WP10 dimensions, no scale | 1/40 | 1/40 |
| Solver with WP10 dimensions and width | 1/40 | 2/40 |

- **WP10 inputs:** hard 36 / 39, candidate 18 / 22, rejected 48 / 57.
- **Solver outcomes (with width):** applied 17 / 13; applied bend notes 7 / 5; checked 11 / 9; rejected because they disagree with the drawing 7 / 10; unmatched 7 / 12; candidate unused 2 / 4.
- **Regression (seed 7400, drawing 26):** WP10 read "146.5" as "146" with hard (confident) status. The 0.5 mm difference is inside the solver tolerance, so it was applied, the outline moved 0.34 mm, and the drawing failed fully correct. This confirms that confident decimal-point losses pass through the solver silently.
- **Status:** the interface works end to end, but the integration adds nothing yet on photos. It must stay disabled by default.

## E20. WP11 solver guard against misread decimals and digits (synthetic)
- **Commit:** merge 0b2c328 (branch commit 4b392e7). Files: solve.py, bench_solve.py, tests/test_solve_guard.py.
- **Dataset:** SYNTHETIC annotated drawings, development seeds 7400 and 8000, n=100; tuning seed 1000 only. Frozen test set not used.
- **Command:** `python -m sketch2cad.bench_solve --n 100 --seed {7400,8000} --front {gt,clean} --corruptions` (baseline: `--no-guard`).
- **Rule:** a hard WP10 reading is marked `suspect` and not applied when a variant of its text (lost ".5", decimal point inserted, digit inserted or deleted, WP10 alternatives) fits the drawing within 2 sigma and better than the reading by more than 1 sigma (sigma from pen width), or when an integer reading sits nearer v+0.5. Ground-truth inputs are never touched.
- **Results, fully correct, baseline -> guard:** decimal_lost gt 51 -> 58% (7400), 56 -> 61% (8000); reported (not silent) decimal_lost gt 66 -> 83% (7400), 57 -> 85% (8000). digit_dropped unchanged (already 100% reported). Uncorrupted ground-truth inputs unchanged at 64% / 77%. Cost on correct WP10 integers (wp10_clean): about -1 point fully correct (64 -> 63, 77 -> 76).
- **Verification by orchestrator:** gt 7400 and 8000 with guard, and gt 7400 `--no-guard`, reproduced line for line; full suite 544 passed.
- **Status:** improves safety; does not fix the E19 case (146 read for 146.5 within 0.34 mm), which is undetectable from the drawing. WP11 remains OPEN.

## E21. WP12 pipeline and bench CLI
- **Commit:** merge fd82ca1 (branch commit 8cf01d6). Files: pipeline.py, bench.py, convert.py, demo.py, pyproject.toml scripts, tests/test_pipeline.py, tests/_legacy_convert.py.
- **What:** `pipeline.run` returns `PipelineResult` with per-stage timings; convert and demo rebuilt on it; CLIs `sketch2cad` and `sketch2cad-bench`. The bench dispatcher refuses seeds >= 900000.
- **Verification:** `test_convert_identical_to_legacy` (old vs new convert on 6 synthetic photos from tuning seed 1000: warnings, DXF entities, part.json/part.png/comparison.jpg bytes identical) passes; frozen seed 900000 refused (checked by orchestrator); full suite 557 passed.
- **Status:** WP12 done-when (all CLIs through the pipeline, per-stage timings) met. No accuracy change by design.

## E22. WP13 U-Net ink classifier v1 (synthetic, opt-in, not wired in)
- **Commit:** merge a8bec51 (branch commit df3dd15). Model `models/ink_unet_v1.pt`, 1.55 MB, 377,795 parameters; trained on 209 synthetic drawings (seeds 1000, 2000, 2600; no development seed), 1200 steps, best step 750.
- **Command:** `python -m sketch2cad.bench_unet --seed 7400 --n 100` (annotated), plus unannotated blocks 7000 classic, 7100 varied, 7300 varied (n=100 each).
- **Results (SYNTHETIC seed 7400, classical -> U-Net):** part IoU 0.760 -> 0.860; dimension IoU 0.320 -> 0.590; text IoU 0.508 -> 0.820; mIoU 0.529 -> 0.757; text P/R 0.820/0.572 -> 0.932/0.872; dimension P/R/F1 0.703/0.371/0.485 -> 0.832/0.669/0.742. Unannotated drawings: U-Net relabels part ink on 267/300 drawings (8.35% of ink) vs classical 7/300 (0.29%). Inference 2.3 s vs 0.78 s per drawing on the loaded machine.
- **Verification by orchestrator:** reproduced exactly; full suite 564 passed.
- **Status:** target mIoU >= 0.85 MISSED; unsafe as default (unannotated drawings). WP13 OPEN. Next: retrain with far more annotated and unannotated data.

## E23. Corners and holes round (synthetic)
- **Commit:** merge 7c612f1 (branch commit 0b20d9e). Files: ink/classical.py (`enclosed_round_holes`, default on), primitives.py (`recover_corner_fillets`, opt-in), detect.py, bench_reconstruct.py (extra column only), tests/test_corners_holes.py.
- **Results (SYNTHETIC, bench_reconstruct fully correct, before -> after):** varied 7100 22.4 -> 25.5%; varied 8100 20.4, 8200 18.4, 7300 20.2 unchanged; classic 7000 n=200 50.0 -> 50.5%; classic 7100 57.1 unchanged. Holes matched classic 7000 519 -> 528 of 574. bench_detect hole F1 classic 7000 0.964 -> 0.972, varied 7100 0.959 -> 0.977; no F1 fell. bench_solve unchanged. Small-corner recovery was left opt-in because it lowered dev-seed results (varied 8100 20.4 -> 19.6%, classic 7000 topology 99.0 -> 97.4%).
- **New EXTRA column "fully correct (B, extra)"** (outline compared with ground truth whose sub-drawable corners are sharpened): varied 8100 27.6, 8200 21.4, 7100 27.6, 7300 21.2. It is NOT the headline; the headline metric is unchanged.
- **Verification by orchestrator:** varied 7100, classic 7000 n=200 and bench_detect varied 7100 reproduced exactly; full suite 570 passed.
- **Status:** improvement; WP11 70% target still not met.

## E24. Real-sketch cards and card alignment (tooling)
- **Commits:** merge 29dca53 (cards: real_data brief, `--brief`, fixed dev/test split with `check_real_split` guard, values printed horizontally) and merge 9a4f6fb (alignment: rotation/scale search with ink cleaning, bounded affine check aspect 0.80-1.25 and shear 0.1, `--accept-card` user confirmation shown as `labelled*`).
- **Dataset:** cards use seeds 50000-50999. 30 cards (b000-b029) generated for the user.
- **Verification:** tests/test_real_data.py passes; full suite 579 and 627 passed.
- **Status:** tooling only, no accuracy claim.

## E25. Text recall round 3 (synthetic)
- **Commit:** merge 88ccfde (branch commit 0e4dbd6). Files: annotate/textread.py, ink/separate.py, annotate/bench_textloss.py (new loss-breakdown tool).
- **Command:** `python -m sketch2cad.annotate.bench_annotate --n 100 --seed {7400,8000}`; `python -m sketch2cad.bench_ink --n 100 --seed 7400`.
- **Results (SYNTHETIC, before -> after, 7400 / 8000):** annotations found by a text line 0.449 -> 0.505 / 0.521 -> 0.566; level 2 correct 0.197 -> 0.194 / 0.268 -> 0.268; level 3 correct 0.117 -> 0.112 / 0.194 -> 0.196; wrong but confident (level 2/3) 17/20 -> 16/17 / 17/21 -> 11/14. bench_ink 7400 text P/R 0.820/0.572 -> 0.820/0.576.
- **Verification by orchestrator:** bench_annotate 8000 and bench_ink 7400 reproduced; default bench_detect classic 7000 identical to the previous main; full suite 583 passed.
- **Status:** more text found and fewer confident errors; correctness flat. WP8 (0.90/0.90), WP9 (97%) and WP10 (85%) targets NOT met.

## E26. WP21 digital image input (synthetic)
- **Commit:** merge b6c68c3 (branch commit 516a3d4). Files: digital.py, bench_digital.py, pipeline.py, convert.py, tests/test_digital.py, docs/digital_input.md (also the vector-stroke design note: one standard stroke format, vector PDF converter first).
- **Command:** `python -m sketch2cad.bench_digital --n 100 --seed 7000 --shapes classic --front both --auto`
- **Results (SYNTHETIC, width given, fully correct digital vs photo):** classic 7000 78.0% vs 46.0%; varied 7100 29% vs 22% (agent run); annotated 7400 0% vs 1% (agent run). Auto mode picks correctly on 100/100 digital renders and 100/100 photos.
- **Verification by orchestrator:** classic 7000 digital and auto reproduced (photo 46% on current main vs 45% in the agent's run, which predates the E23 hole change); full suite 622 passed.
- **Status:** WP21 done-when met on synthetic data. No real tablet export tested. PDF not supported (no renderer installed).

## E27. First real sketch (REAL, n=1, not an accuracy measurement)
- **Sketch:** s001: card b009 copied by the user in pencil on lined spiral-notebook paper; one photo; development split.
- **Observations:** on the badly framed photos the page finder cropped to the drawing and ruled lines became ink; on the good photo the page was found and ruled lines dropped out, but the spiral binding and punch holes appeared as ink and faint pencil (top edge, R15 corner, small holes, most small labels) was lost. The pipeline did not rebuild the outline (convex-hull fallback). The card overlay aligns upright (median gap 2.4 mm, 50% of outline on ink), so the automatic check reports mismatch; the user confirmed it is the card's part (`--accept-card`, status `labelled*`).
- **Status:** one sketch cannot measure accuracy. It shows that light pencil on lined notebook paper is a key real-world weakness. WP16 OPEN.
