# Evaluation log

This log keeps every significant benchmark result. Each entry records the commit, the dataset version, the evaluation conditions and the results. New results get a new entry at the bottom. Old entries are never edited, except to add a correction note under them.

The `docs/*_baseline*.txt` files hold only the latest numbers, and they are overwritten. This file is the history.

**Everything below is synthetic or EMNIST data, not real engineering sketches, unless an entry says otherwise.**

## Data splits and rules

| Split | What | Used for |
|---|---|---|
| **Tuning** | Synthetic seeds 1000–1099 (detection); character dataset seeds 0–99,999 (train) and 100,000+ (val); EMNIST train digits, with a held-out slice for validation | Fitting, tuning thresholds, model selection |
| **Development report** | Synthetic seeds 3100, 7000, 7100, 7300, 7400, 8000, 8100, 8200; character dataset seeds 200,000+ | Comparing versions during development. These seeds have been looked at many times in reviews, so they are effectively validation data, not a clean test |
| **Final test (frozen)** | A new seed block, 900,000+, defined in a frozen manifest with hashes (being built; see below). EMNIST digits test (see the note in E7). Later, a held-out portion of the real sketches | Evaluated only at milestones. Never used to choose thresholds, models or fixes |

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
