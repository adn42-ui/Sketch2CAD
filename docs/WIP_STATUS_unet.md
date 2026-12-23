# WIP status: WP13 ink U-Net (written before the 14:00 EST shutdown)

All numbers are SYNTHETIC. No development seed was used for training or selection.

## Done
- `src/sketch2cad/ink/unet.py`: model (`InkUNet`, ~378 k parameters, widths 8/16/32/48/64, 4 poolings, dilated
  bottleneck), scale-normalised tiled inference, `classify_ink_unet(binary_or_gray, model_path=None, stroke_width=None)`,
  data cache (`prepare`), training with checkpoint/resume (`train --resume`).
- `src/sketch2cad/bench_unet.py`: benchmark vs the classical separator (seed 7400) + unannotated check. NOT run yet.
- `tests/test_unet.py`: written; passed except a parameter-bound check that was then corrected (re-run pending).
- Not done: `docs/unet.md`, final model file, benchmark numbers, full `pytest -q`.

## Training data (cache in `data/cache/unet/*.npz`, gitignored, rendering is slow: ~1-6 s/sample)
Cached: seed 1000 annotated rows 0-99 (100), seed 2000 annotated rows 0-80 (81), seed 2600 classic unannotated rows 0-27 (28).
Total 209 samples; every 5th sample of the 2000/2600 ranges is validation (22), the rest train (187).
More samples can be rendered with `python -m sketch2cad.ink.unet prepare --workers 2` (it renders the blocks listed in
`TRAIN_BLOCKS`/`VAL_BLOCKS`; note `split_cache` then re-splits, which changes the validation set).

## Training settings
1200 steps, batch 8, 192 px random crops (scale jitter, rot90, flip), AdamW lr 3e-3 OneCycle, CE (weights 1/2/3) + 0.5 dice,
1 torch thread (`SKETCH2CAD_TORCH_THREADS=1`; the machine was overloaded), target stroke width 3 px.

## Progress so far (validation, 22 samples, mIoU over part/dimension/text)
- step 250: mIoU 0.519 (IoU part 0.466 / dim 0.257 / text 0.834; text P/R 0.889/0.931)
- step 500: mIoU 0.428 (IoU 0.473 / 0.278 / 0.531; text P/R 0.839/0.591), high learning-rate phase, noisy
- step ~675 of 1200 reached before this note; train loss 0.66. WP13 target (mIoU >= 0.85) NOT met so far.
- Part vs dimension confusion (both are long lines) is the weak spot; see the final benchmark.

## Resume / run
Checkpoints are written every 25 steps to `models/ink_unet_v1_ckpt.pt` (inside the worktree, gitignored; see git note below).
```
cd <worktree>
SKETCH2CAD_TORCH_THREADS=1 PYTHONPATH=src ../../../.venv/Scripts/python -u -m sketch2cad.ink.unet train --steps 1200 --resume
```
(The first run, started before checkpointing existed, has no checkpoint: if it did not finish, training restarts from step 0.)
Final output: `models/ink_unet_v1.pt` + `.json`. Then:
```
PYTHONPATH=src ../../../.venv/Scripts/python -m sketch2cad.bench_unet --seed 7400 --n 100
PYTHONPATH=src ../../../.venv/Scripts/python -m pytest -q
```
