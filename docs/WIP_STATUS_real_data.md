# WIP status: real_data briefs / --brief / split (Opus agent, worktree agent-a7e6e540d01fb98a1)

Done (code, docs and tests written):
- `real_data.py`: `brief` command (make_briefs, brief_pattern, render_card; seeds 50000+k; PDF via matplotlib PdfPages,
  no new deps), `add --brief bNNN` (copies truth, validates, status labelled/mismatch), `split` (assign_split hash of id,
  stored in index; old entries get it on load), `brief` field, new status `mismatch`, `load_index(split=, final_test=)`,
  `check_real_split`. `evalset.check_real_split` added. `docs/real_data.md` updated (fast path, split rule, fields).
- Tests added at the end of `tests/test_real_data.py`.
- Mismatch criterion measured on synthetic photos: right card 0.84-1.0 on ink, gap 0.0 mm; wrong card 0.44-0.64, gap 6-7 mm.
  Rule: on-ink >= 0.6 AND median gap <= max(3 mm, 3% of the longer side) (`_brief_fit_ok`).

Update 12:56: all 9 new tests pass; older real_data tests passed earlier. Full-suite log was clobbered by another agent (shared full.log), so full pytest is NOT confirmed for this branch. Earlier note: the last full `pytest -q` was at ~92% with no failures when this note was written (run takes ~30 min on the
loaded machine). The one earlier failure (test_add_brief_mismatch_when_drawn_differently) was fixed by the gap rule above
and has not been re-run alone. Thresholds are untested on real hand drawings.

Resume: `PYTHONPATH=src ../../../.venv/Scripts/python -m pytest tests/test_real_data.py -q -p no:cacheprovider`
then full `pytest -q`; sample cards: `python -m sketch2cad.real_data brief --n 2 --out <tmp>`.
Then final commit (non-WIP) and report to coordinator.
