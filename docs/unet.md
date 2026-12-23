# WP13: U-Net ink classifier (ML alternative to the classical separator)

All numbers on this page are **synthetic** (simulated photos of generated drawings). None says anything about real handwriting.
Training used seeds 1000 (rows 0-99), 2000 (rows 0-80) and 2600 (unannotated classic, rows 0-27), all below 7000 and none a development seed.
Seed 7400 (and 7000, 7100, 7300 for the unannotated check) were used once, for reporting. Nothing >= 900000 / `data/eval/test_v1` was touched.

Code: `src/sketch2cad/ink/unet.py` (model, inference, training), `src/sketch2cad/bench_unet.py` (benchmark), `tests/test_unet.py`.
Model: `models/ink_unet_v1.pt` (1.55 MB) and `models/ink_unet_v1.json` (config, training info, validation curve).
`models/` is gitignored; the v1 files are force-added to git (small). Not wired into `detect.py` or the pipeline.

## What it does
`classify_ink_unet(binary_or_gray, model_path=None, stroke_width=None) -> InkClasses`. Labels are 0 off ink and, on ink pixels,
`CUT` (part ink, bend lines are not told apart, as in the classical separator), `DIMENSION` (dimension / extension lines, arrowheads, leaders) or `TEXT`.
`confidence` is the softmax probability of the chosen class; `text_boxes` is empty (word boxes still come from the classical code).

Pipeline: ink mask -> rescale so the stroke width is about 3 px (`primitives.estimate_stroke_width`, or pass `stroke_width`) -> fully convolutional
U-Net run in 512 px tiles with 64 px overlap and a blending window -> logits resized to full resolution -> argmax, kept on ink pixels only.

## Architecture
U-Net with 4 max-pool levels, widths 8/16/32/48/64, batch norm, a dilated bottleneck (dilations 1, 2, 4) for context, bilinear upsampling, one input channel
(area-averaged ink), 3 output classes. **377,795 parameters** (the brief said 1-2 M; it was cut to make CPU training feasible on a shared, overloaded machine).

## Data and training
- Inputs: the binary ink mask exactly as `preprocess` makes it. Targets: `bench_ink.make_sample` + `fill_halo` classes (cut and bend -> part), ink pixels with no label within the halo are ignored. Unannotated drawings (as `bench_detect` makes them) have every ink pixel as part, so the net learns to leave plain drawings alone.
- 209 cached samples: 100 (seed 1000) + 81 (seed 2000) annotated, 28 unannotated (seed 2600). Every 5th sample of the 2000/2600 ranges (22) is validation, the rest (187) trains. Rendering is slow (1-6 s per sample), which is why the set is small; more data is the first thing to add (`python -m sketch2cad.ink.unet prepare`, edit `TRAIN_BLOCKS`).
- 1200 steps, batch 8, random 192 px crops (70 % centred on an annotation pixel, scale jitter 0.8-1.25, rot90, flip), AdamW lr 3e-3 one-cycle, cross entropy (weights 1/2/3 part/dim/text) + 0.5 dice, 1 torch thread. Wall time 5508 s (about 92 min; the machine was heavily loaded, 1-17 s/step).
- Model selection: best validation mIoU (step 750). Validation curve (22 samples, so noisy): step 250 0.519, 500 0.428, 750 **0.732**, 1000 0.640, 1200 0.634.
- Reproduce: `python -m sketch2cad.ink.unet prepare --workers 2` then `python -m sketch2cad.ink.unet train --steps 1200 --out models/<new name>.pt`. Training refuses to overwrite an existing model; `--resume` continues from `<out>_ckpt.pt`.

## Results (seed 7400, n=100, SYNTHETIC, `python -m sketch2cad.bench_unet --seed 7400 --n 100`)
Same drawings and pixel metric as `bench_ink` (ink pixels only; bench_ink's classical numbers are reproduced: text 0.820 / 0.572).
mIoU is over part (cut+bend ground truth vs predicted CUT), dimension, text.

| | Classical | U-Net |
|---|---|---|
| Part P / R / IoU | 0.795 / 0.944 / 0.760 | 0.895 / 0.957 / 0.860 |
| Dimension P / R / IoU | 0.703 / 0.371 / 0.320 | 0.832 / 0.669 / 0.590 |
| Text P / R / IoU | 0.820 / 0.572 / 0.508 | 0.932 / 0.872 / 0.820 |
| **mIoU** | 0.529 | **0.757** |
| bench_ink metric: cut P/R/F1 | 0.729 / 0.950 / 0.825 | 0.814 / 0.955 / 0.879 |
| bench_ink metric: dimension P/R/F1 | 0.703 / 0.371 / 0.485 | 0.832 / 0.669 / 0.742 |
| bench_ink metric: text P/R/F1 | 0.820 / 0.572 / 0.674 | 0.932 / 0.872 / 0.901 |
| Mean time per drawing (shared machine, 1-2 threads, separation only) | 511 ms | 665 ms |

Unannotated check: **fails** (see the last section): the U-Net re-labels part ink on most unannotated drawings.

## Status against targets
- WP13 target (mIoU >= 0.85 on synthetic): **NOT met** (0.757 on seed 7400).
- WP8 target (text pixel P and R >= 0.90): **not met** (P 0.932 passes, R 0.872 just misses), but far above the classical 0.820 / 0.572.
- Dimension F1 target (>= 0.80): not met (0.742; classical 0.485).

## Limits
- Small (378 k parameters), trained on 187 drawings for 1200 steps; validation is 22 samples and swung between 0.43 and 0.73, so the shipped checkpoint is partly luck of selection. More data and a longer schedule are expected to help.
- Part vs dimension confusion (long straight lines) is the main error; dimension recall is 0.67.
- Bends are not separated from cut lines; no word boxes; synthetic only (generator style, no real handwriting).
- Whole-drawing scale is normalised by stroke width, which can be wrong on very thick or very thin pens.
- Inference is on CPU only and is not faster than the classical code on this loaded machine.

## Recommended integration
Do not use it unconditionally: on unannotated drawings it relabels 8 % of the ink (below). Use it at most as an opt-in, or as a hybrid gated by annotation evidence (text found), with the classical code for word boxes. Retrain with far more unannotated and annotated drawings before relying on it.

## Unannotated drawings (SYNTHETIC)
`bench_unet` runs both methods on drawings without annotations (as `bench_detect` makes them) and counts ink pixels not labelled CUT (every one is a mislabelled part pixel).

| Block | Classical: drawings changed (px) | U-Net: drawings changed (px) |
|---|---|---|
| seed 7000 classic, n=100 | 0 (0) | 96 (556,554) |
| seed 7100 varied, n=100 | 2 (12,342) | 85 (356,153) |
| seed 7300 varied, n=100 | 5 (30,404) | 86 (329,936) |
| Total, 300 | 7 (42,746 px, 0.29 % of ink) | **267 (1,242,643 px, 8.35 % of ink)** |

The classical count here (7 of 300) differs from the 3 of 300 in `EVALUATION_LOG.md` E15 because that check used a different drawing set (classic 7000 row 199, varied 7100 rows 53 and 79); this benchmark uses seeds 7000, 7100 and 7300 with `bench_detect`'s generation. The U-Net is far less safe on plain drawings: **unannotated safety is NOT met**. Likely causes: only 28 unannotated training drawings (about 13 % of 209) and long cut lines that look like dimension lines locally. Fixes to try: many more unannotated drawings, a higher part-class weight, and a hybrid in which the U-Net only acts on drawings where the classical code (or a drawing-level gate, e.g. a minimum amount of confident text) finds annotation evidence.
