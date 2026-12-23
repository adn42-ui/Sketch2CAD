# WIP status: text recall and digit reading (WP8/WP9 round 3)

Branch worktree-agent-a20d9d94920ed2568 (started from main 9775d04). All numbers SYNTHETIC. Nothing pushed.
Full tests: `pytest -q` -> 533 passed (run on the code of this commit before the note; includes new
`tests/test_text_recall_round3.py`). Commit is marked WIP only because final benchmark runs are not in.

## Done
* `src/sketch2cad/annotate/bench_textloss.py` (new): per-annotation first-loss-stage breakdown.
  `PYTHONPATH=src python -m sketch2cad.annotate.bench_textloss --n 60 --seed 1000 --workers 6`
* `ink/separate.py`: only a debug tag (`DEBUG["exit"]`, `_exit()`); separation behaviour unchanged.
  (Did NOT touch `ink/classical.py`, per the coordinator's ownership change.)
* `annotate/textread.py` (switches are module constants, all True): `TOUCH_RESCUE` (glyphs fused to a line are
  kept, line stretch removed), `SPLIT_HYPOTHESIS` (read with 1.25 H and 0.9 H cut thresholds, ambiguous with both
  readings if they differ), `OVERHANG_CHECK` (word box overhangs the cut characters -> doubt), `GAP_RULE`
  (unexplained wide gap -> possible lost decimal point -> ambiguous with point readings listed).
* `docs/text_recall_round.md`: loss breakdown and what changed (tuning seed 1000).

## Numbers so far
Tuning seed 1000, n=60 (256 annotations), bench_textloss:
* baseline: read ok 89 (34.8 %), annotations with a reading line 132, wrong+confident 16 (digits dropped 9, point lost 2).
* after: read ok 100 (39.1 %), reading line 146, wrong+confident 6 (digits dropped 1, point lost 4).
* Loss breakdown baseline: as cut 41, rejected (no clean word) 31 + 4, cut wrong 39, not read 38, partial box 6,
  as dimension 4, misread 4.
Baselines (code before my edits), all synthetic, n=100:
* `bench_ink --seed 7400`: text P/R 0.820/0.572, dimension P/R 0.703/0.371, word recall 0.516 (239/463),
  box precision 0.808. Final run on this code: identical (separator unchanged).
* `bench_annotate --seed 7400 --levels 1,2,3`: found 208/463 = 0.449; level 1 0.905; level 2 0.197; level 3 0.117;
  wrong-but-confident L2 17, L3 20.
* `bench_annotate --seed 8000`: found 245/470 = 0.521; level 1 0.949; level 2 0.268; level 3 0.194; wrong-but-confident L2 17, L3 21.
* `bench_chars` (test cache rebuilt into scratchpad s2c_cache with `dataset --splits test --test-drawings 300
  --glyph-pages 1500`): 96.44 % all characters (WP9 target 97 % NOT met); recogniser unchanged, no retraining.
* Regression `bench_detect`: classic 7000 n=100 default, classic 7000 n=200 --separate, varied 7100 n=100 --separate:
  output identical to main apart from timing lines (my code does not change separation or geometry).

## Half-done / pending
* Final `bench_annotate` on 7400 and 8000 with the new textread: started (output
  scratchpad `fin_ann7400.txt`, `fin_ann8000.txt`), not finished at shutdown. Rerun to get level 2/3 and the
  confident-wrong counts. Expected effect: found rate and level 2 up a little; level 3 unknown.
* Not touched: separator recall (words on a line / between two lines are chopped by line removal; H mis-estimated;
  31 drawings rejected by the acceptance rule). WP8 0.90/0.90 is far away (text R 0.572).
* Not tried: recogniser opt-in "not a character" evidence; retraining. EMNIST test not rerun after baseline.

## Ideas next
* Separator: when a word sits on a line, give band pixels back to glyph pieces next to the band; estimate H from
  words more robustly; relax acceptance only with the unannotated safety check (3 of 300 rows change today).
* Cut-wrong "fewer slots" cases (25 of 256): thick blob glyphs fused to one slot ("Ø4" -> one slot).

## Resume
```
cd <worktree>; export PYTHONPATH=src
../../../.venv/Scripts/python -m sketch2cad.annotate.bench_annotate --n 100 --seed 7400 --levels 1,2,3
../../../.venv/Scripts/python -m sketch2cad.annotate.bench_annotate --n 100 --seed 8000 --levels 1,2,3
../../../.venv/Scripts/python -m sketch2cad.bench_ink --n 100 --seed 7400
../../../.venv/Scripts/python -m sketch2cad.annotate.bench_chars --cache <cache dir with chars_test.npz> --emnist-dir C:/Users/akach/Documents/Sketch2CAD/data/raw/emnist
```
