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
