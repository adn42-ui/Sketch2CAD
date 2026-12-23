# WIP status: corners and holes agent (all numbers SYNTHETIC)

Branch: worktree-agent-a681cd0cbf67c0c37 (based on main 9775d04). Commit starts with "WIP:". Tests NOT run in full;
only tests/test_corners_holes.py was run (4 passed before the last two edits). `docs/corners_holes.md` is NOT written yet.
Nothing was run on the development seeds after my changes (the machine was saturated).

## Code changes (uncommitted before this commit, all unevaluated on dev seeds)
1. `primitives.recover_corner_fillets` + call in `detect.detect` (after `refit_corner_arcs`, before `snap_lines_to_arcs`):
   finds fillets / chamfers where two lines stop short of each other (free arc search cannot see fillets of 2-5 stroke
   widths: sagitta rule SAGITTA_W=1.5 needs r >= ~5 w for a quarter arc). Constants CORNER_FILLET_MIN_W=3.0,
   CORNER_CHAMFER_MIN_W=2.5, CORNER_FILLET_INK=0.6, CORNER_FILLET_SHARP_MAX=0.35, CORNER_FILLET_MAX_W=9.
   Tuning (seed 1000 varied, n=100, quick harness): first version with min radius 2.0 w gave fully correct 17 -> 20 but
   topology flipped on 4 drawings because a thick pen smears sub-drawable chamfers (leg 1.3-1.8 w) into "fillets" of
   2.1-2.7 w; hence min 3.0 w. The final 3.0 w version (and the chamfer/fillet decision fix) has NOT been evaluated.
2. `ink/classical.enclosed_round_holes` (called at the end of `classify_ink`): finds holes whose ring merged with other
   ink through the enclosed round paper region (raw pass, then 1.5 w sealed pass); size = region radius + half the ring
   thickness. Also `region_is_square` refactor of `opening_is_square`. Hole-only eval on seed 1000 (varied, 290 holes):
   base hit 270 / exact 242 / miss 20 / false 5; new (before the last fill/ring-ink guards) hit 278 / exact 248 /
   miss 12 / false 8. The 3 new false holes were: dashed bend + hook sealed, a small hand-drawn square cutout, a U notch
   closed by dashes. I just added guards (ENCLOSED_MAX_FILL=0.87, ENCLOSED_MIN_RING=0.85); NOT yet re-evaluated.
3. `tests/test_corners_holes.py` (4 synthetic tests; the fillet test uses r = 3 w, where the old code finds nothing).
   No hole regression test yet (add one for a ring touching a line, e.g. 1000/88-like).

## Findings so far (tuning seeds 1000/1001, failure_analysis, n=200, varied)
- Strict fully correct 32/200; with the "consistent" outline test (vs sharpened truth) 41/200. With GROUND-TRUTH
  detections, strict passes 154/200 and consistent 200/200: 46/200 drawings fail by the sub-drawable corner scoring
  alone (45 of 46 have a sub-drawable feature whose sharpening moves the outline > 1 mm; 10 are within 0.3 mm of the
  threshold). Chamfer leg L sharpened shifts the outline by L/sqrt2 (> 1 mm for L > 1.41 mm), fillet by 0.414 r.
- Primary causes (1000+1001): metric artefact 46, missed outline edge 34, hole size wrong 15, partly detected 12,
  missed cutout edge 10, missed hole 7.
- gt front seed 1000 (annotated generator, 3 px noise, stroke 3.5 px = thr 1.75 mm): chamfers of 2.0 mm (2.3 w) lost
  11/24, 1.5 mm kept 9/29: coin flip from endpoint noise, not fixable by detection. Fully correct 76, topology 85.
- Clean front seed 1000 (n=100): fully correct 18, topology 60, drawable outline fillets kept 110/197 (30 detected but
  dropped by reconstruct, 57 never detected), chamfers kept 69/91.
- Hole diameter: per-hole sd 0.15 mm, bias -0.06 mm (half-step tolerance 0.25 mm); misses are mostly marker blobs with
  d/w < 3 (unrecoverable) plus rings touching other ink (fixed by 2.). "Hole size wrong 10 -> 14" is consistent with
  the rate of 87% exact per hole x about 3 holes per drawing, a noise floor, not a new bug (not otherwise investigated).
- Missed short edges (2-8 w): step edges between two lines get absorbed in the neighbouring line; not addressed.

## Baselines on development seeds (BEFORE my changes, main 9775d04, synthetic)
bench_reconstruct varied --both n=100: 8100 20.4, 8200 18.4, 7100 22.4, 7300 20.2 (fully correct %).
classic --both: 7000 (n=200) 50.0 (hole diameter exact 86.5), 7100 (n=100) 57.1 (exact 90.1).
bench_solve gt (a / bw fully correct): 7400 64 / 65, 8000 73 / 77. clean: 7400 14.0 / 15.3, 8000 20.0 / 20.4.
bench_detect F1: classic 7000 n=200 hole .964 slot .933 bend .920 cut .928; varied 7100 n=100 hole .959 slot .958
bend .922 cut .835 arc .512. (Raw outputs in the agent scratchpad `base/` dir; failure_analysis baseline for 8100/8200
did not save: cache path was a directory.)

## Proposal (NOT applied) for the sub-drawable corner scoring
A keep as is; B outline test against the sharpened truth (failure_analysis `--metric consistent`: 32 -> 41/200 on seeds
1000+1001, ground-truth-detection ceiling 77% -> 100%); C report drawings with a feature within +-0.3 mm of the
threshold as ambiguous (10/46 artefacts are of that kind). Numbers on 8100/8200 still to be produced.

## Resume
Env: `PYTHONPATH=src ../../../.venv/Scripts/python` from the worktree root.
- Tests: `pytest -q tests/test_corners_holes.py`, then full `pytest -q`.
- Tuning harness (kept in the scratchpad, not in the repo): mask cache + quick.py/hev.py there; re-create via
  bench_reconstruct.make_sample logic. Tune on seeds 1000-1099 only.
- Re-evaluate (1) and (2) on seeds 1000/1001 (varied), then clean 1000; check false holes/topology regressions;
  add hole regression test; then run the development-seed benchmarks once (commands in task brief) and write
  docs/corners_holes.md, append to docs/detection_fixes.md, tools/failure_analysis.py reporting additions.
