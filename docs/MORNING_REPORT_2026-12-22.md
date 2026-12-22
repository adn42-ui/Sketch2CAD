# Morning report: 22 December 2026 (overnight session)

**All numbers here are synthetic (computer-generated drawings and simulated phone photos), except
the rows marked EMNIST. EMNIST is real handwriting, but isolated digits written on forms, not
engineering sketches and not your handwriting. Real-world accuracy has not been measured yet.**

Everything is committed locally on `main`. Nothing was pushed. The full test suite passes on the
final commit: 400 passed.

## 1. What was done overnight

| Assignment | Outcome | Merged? |
|---|---|---|
| WP9b: retrain the character reader with real handwritten digits (EMNIST) | Real-digit accuracy up from 53% to 99.2%. The synthetic target (97.0%) is **missed** at 96.4% | Yes; WP9 stays **open** |
| WP8: separate handwritten text and dimension lines from part lines | Two build rounds; most targets **missed** | Yes, as an **opt-in experimental** feature, off by default; WP8 stays **open** |
| Failure analysis: why only 9% of complex shapes come out fully correct | Complete; causes ranked with estimated gains | Yes (report and tools only) |
| Freeze a synthetic final-test set | `test_v1` frozen: 600 drawings, hash-verified, benchmarks guarded | Yes |
| Evaluation log and limitations | Entries E8–E13 added; CURRENT_LIMITATIONS.md updated | Yes |

No WP10 work was started, no new agents were launched, and no acceptance criterion was lowered.

## 2. Results and benchmark changes

### Character reader (WP9b, model v0.2): log entry E11

| | v0.1 | v0.2 | Target |
|---|---|---|---|
| Synthetic test, all classes | 97.44% | 96.44% | ≥ 97.0%, **missed** |
| Synthetic test, digits only | n/a | 98.40% | none |
| Synthetic "not a character" rejection (F1) | 0.997 | 0.994 | ≥ 0.95, met |
| EMNIST test, all classes (real digits) | 53.3% | 99.15% | ≥ 93%, met |
| EMNIST test, digits only (real digits) | 69.4% | 99.17% | ≥ 97%, met |

- **Why the synthetic target is missed:** the whole shortfall is zero vs letter O, and x vs ×. These look nearly identical in our synthetic handwriting. The model now leans on "real-looking strokes mean digit", which made synthetic zeros look more like Os (0 accuracy 72.6%). WP10's parser is meant to fix this from context: an "O" inside a number is a zero.
- **How it was tuned:** model choice used validation data only. The two test sets were each run once by the agent, and once more by me only to confirm the figures. I tuned nothing afterwards.
- **Caveat:** v0.2 learned from EMNIST's training digits, so 99% on EMNIST mostly shows it has learned that dataset's style. Your handwriting on real sketches is the true test.

### Annotation separation (WP8): log entries E8, E9 and E12

| Measure (synthetic) | Result | Target |
|---|---|---|
| Handwritten text pixels found: precision / recall | 0.82 / 0.46 | ≥ 0.90 / ≥ 0.90, **missed** |
| Dimension lines and arrows (F1) | 0.45 | ≥ 0.80, **missed** |
| Detection on annotated drawings (mean F1) | 0.725 with separation, 0.694 without | within 0.03 of 0.90 unannotated, **missed** |
| Bend lines on annotated drawings | 0.791 with, 0.794 without | not worse, met |
| No change on drawings without annotations | changed a few varied drawings when on | identical, **missed when on** |
| Time | 1.24× | ≤ 1.3×, met |

- **What I did:** merged it with separation **off by default**. Behaviour on unannotated drawings is therefore identical to before by construction. I verified the varied benchmark row by row against the stored baseline.
- **What it's for now:** the code is ready as the classical baseline for the planned ML comparison (WP13).
- **Main remaining problems:**
  - Small or thick-marker text is missed.
  - Dimension lines running along part edges get read as part edges.
  - Arrowheads are too small to detect reliably.
  - Drawings where no dimension line is confirmed pass through untouched.

### Failure analysis (complex shapes): log entry E10 and `docs/failure_analysis_varied.md`

On 200 development drawings (synthetic), 19 (9.5%) come out fully correct. The first stage that went wrong in each failing drawing:

| First thing that went wrong | Share of failures |
|---|---|
| Detection | 70% |
| Corners too small to draw (under about two pen widths), which the strict metric still counts | 28% |
| Paper detection or rectification | 2% |
| Outline graph or reconstruction | 0% |

How far each fix could take the fully-correct rate, by feeding a stage the true answer:

| Stage fed the true answer | Fully correct |
|---|---|
| Nothing (real pipeline) | 9.5% |
| True outline | 32% |
| True outline, holes and slots | 61% |
| All true detections | 74% |

- **Compound errors:** 79 of the 127 detection failures need two or more separate fixes, so no single fix helps much on its own.
- **Ranked fixes:**
  1. Find short outline edges and chamfers.
  2. Recognise rectangular cutouts as cutouts, not holes or slots.
  3. Tell chamfers from rounded corners.
  4. Correct the small bias that makes hole diameters come out about 0.09 mm too small. A wrong diameter affects 70 of the 200 drawings.
- **Reviewer's note added to the report:** the 28% "too small to draw" group is not harmless. A real drawing with a 2 mm chamfer would get a wrong DXF. The honest fix is to read the size from a written callout (WP10/WP11), not to loosen the metric.
- **By shape and pen:**
  - tabs 0%, notches 3%, plain rectangles within the complex set 20%;
  - thin pens (under 0.9 mm) 29%, thick markers (over 1.8 mm) 3%.

### Frozen final-test set: log entry E13
- **Contents:** `data/eval/test_v1/`, four blocks (classic, varied, annotated, annotated-ink), 600 drawings in total. It stores SHA-256 hashes of every ground-truth pattern and every rendered photo, plus the ground-truth JSON.
- **Checking it:** `python -m sketch2cad.evalset verify` checks the code still reproduces it, and a unit test checks one drawing per block on every test run.
- **Guard:** every benchmark now refuses seeds of 900,000 and above unless given `--final-test`.
- **Use so far:** nothing has been scored on it. The first scoring is at the next milestone.

## 3. Failed or stalled processes, and fixes
- **WP8's test run never finished (over 45 minutes).** The cause was CPU contention, not a hang: the failure-analysis agent had launched duplicate copies of the same benchmark while model training was running. I had the duplicates stopped. WP8's own stale test run had one failing test, which it fixed.
- **Wrong download folder.** The first EMNIST download went to `data/external/`, which git does not ignore. I moved the digits to `data/raw/emnist/` (ignored) and deleted the 562 MB archive, so nothing large can be committed.
- **WP9b training restarts.** Its first two runs were starved for CPU by the other jobs and were restarted. Recorded in E11.
- **Log numbering.** Three agents added entries to the evaluation log in parallel. I resolved the numbering conflicts by keeping every entry in number order; no entry was lost or edited.

## 4. Remaining limitations (see CURRENT_LIMITATIONS.md)
- No real-sketch accuracy exists yet.
- Complex shapes are 9% fully correct (synthetic); detection is the bottleneck.
- Annotated drawings degrade detection (mean F1 about 0.69–0.73 against 0.90), and the separator is experimental.
- The program does not yet read written dimensions. Scale comes from the width and height you type, and positions are rounded to a 0.5 mm grid.
- Corners smaller than about two pen widths become sharp corners, with a warning.
- WP8 and WP9 acceptance criteria are not met; both stay open.

## 5. Blockers needing your attention
1. **Real sketches:** please start collecting them, as planned for today. The guide is `docs/real_data.md`. When the first ones are labelled, I will set aside about a third as a real final-test set (split by sketch, ideally including another person's drawings) before tuning anything on them.
2. **Decision: v0.2 as the default character model.** It misses the synthetic 97.0% target but is far better on real digits. I made it the default; say if you'd rather keep v0.1 until WP10's context rule is in.
3. **Decision: how to treat corners too small to draw** (28% of complex-shape failures). Recommended: keep the strict metric as the headline, add a second clearly labelled number that ignores those corners, and recover the true sizes from written callouts in WP10/WP11.

## 6. Recommended next steps (in order)
1. **WP10** (parse values and link them to features, with confidence scores and an explicit "ambiguous" result). It also fixes the 0/O and x/× errors from context, which is the remaining WP9 gap.
2. **Detection fixes ranked by the failure analysis:** short outline edges and chamfers, rectangular cutouts, the chamfer vs rounded-corner decision, and the hole-diameter bias.
3. **WP11, the constraint solver,** once WP10 is validated. It replaces grid rounding and uses written dimensions.
4. **First real-sketch benchmark (WP16)** as soon as labelled sketches exist.
5. **Implementation documentation** (your priority 6), not started tonight as instructed:
   - architecture decisions
   - algorithms
   - model training
   - limitations
6. **Annotation separation:** stop tuning the classical separator. Compare it with the ML segmenter (WP13), which is likely to do much better on text.
