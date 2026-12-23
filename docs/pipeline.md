# Pipeline (WP12)

`sketch2cad.pipeline.run(photo_or_path, PipelineOptions)` is the single entry point. It returns a
`PipelineResult` with every intermediate: `preprocess` (page, ink mask, transform), `detections`,
`reconstruction`, and, when the experimental stages are on, `text_reads`, `annotations`,
`dimension_graphics`, `dimensions` (`DimensionInput`s), `rejected_readings`, `solve_report`; plus `dxf_path`
/ `dxf_bytes`, `warnings` and `timings_ms` (stages: `read`, `preprocess`, `detect`, `annotate`,
`reconstruct`, `export`; `convert` adds `render`).

## Options

| option | default | meaning |
|---|---|---|
| `reconstruct` | `ReconstructOptions()` | width/height/thickness/grid etc., as before |
| `separate_text` | off | EXPERIMENTAL (WP8): `detect(separate=True)` |
| `read_annotations` | off | EXPERIMENTAL (WP10): read and associate written dimensions (implies `separate_text`) |
| `solve` | off | EXPERIMENTAL (WP11): constraint solver fed with the WP10 readings (implies the two above) |
| `detect_only` | off | stop after detection (what `demo` uses) |
| `out_dir` | none | write `part.dxf` and `part.json` there |

WP8, WP10 and WP11 have not met their targets (see `CURRENT_LIMITATIONS.md`); with the defaults the pipeline
is exactly the old `convert` (proved by `tests/test_pipeline.py`, which compares against a frozen copy of
the old `convert.py`). WP10 readings go through `dimensions.from_read_annotations`: usable readings become
`hard`, ambiguous ones `candidate`; the solver decides what to do with candidates. The annotation stage
needs the trained recogniser in `models/`.

## CLIs

* `python -m sketch2cad.convert photo.jpg --width-mm 200` (also `python -m sketch2cad.pipeline`, and the
  `sketch2cad` console script): unchanged flags and outputs.
* `python -m sketch2cad.demo photo.jpg`: unchanged outputs.
* `python -m sketch2cad.bench <name> [args]` (also `sketch2cad-bench`): `detect`, `graph`, `reconstruct`,
  `solve`, `ink`, `annotate`, `chars`, `preprocess`. Arguments are passed to the benchmark unchanged.
  `--seed` is checked with `evalset.check_seed` first, so frozen test seeds (>= 900000) stay refused.
  `bench` with no arguments lists them.
