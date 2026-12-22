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
