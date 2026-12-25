"""One entry point for the whole photo -> DXF pipeline, with every intermediate kept.

    from sketch2cad.pipeline import run, PipelineOptions
    res = run("photo.jpg", PipelineOptions(reconstruct=ReconstructOptions(width_mm=200), out_dir="outputs/x"))

``run`` accepts a path or an already decoded BGR photo and returns a :class:`PipelineResult` holding the
preprocessing result, ink mask, detections, reconstruction, the optional annotation reads, the
``DimensionInput``s (and the rejected readings), the solver report, the DXF (path and bytes), the warnings and
per-stage timings (ms).

The defaults reproduce ``convert`` exactly: text separation off, annotation reading off, solver off. The
experimental stages are opt-in and have NOT met their targets (WP8 text separation, WP10 annotation reading,
WP11 solver); see ``docs/pipeline.md``.

    python -m sketch2cad.pipeline photo.jpg --width-mm 200       # same as sketch2cad.convert
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detect import Detections, detect
from .dxf_export import save_dxf
from .preprocess import PaperNotFound, PreprocessResult, preprocess
from .reconstruct import ReconstructOptions, Reconstruction, reconstruct

_DEFAULT_DPI = 96.0
STAGES = ("read", "preprocess", "detect", "annotate", "reconstruct", "export")


def read_image(path: str | Path) -> np.ndarray:
    """Decode an image file (works with any characters in Windows paths)."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8) if path.is_file() else np.empty(0, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise FileNotFoundError(f"could not read an image from {path}")
    return img


@dataclass
class PipelineOptions:
    """Pipeline settings. The defaults reproduce the plain ``convert`` pipeline."""

    reconstruct: ReconstructOptions = field(default_factory=ReconstructOptions)
    #: EXPERIMENTAL (WP8): take dimension graphics and handwritten text out of the ink before detection.
    separate_text: bool = False
    #: EXPERIMENTAL (WP10): read and associate the written dimensions (implies ``separate_text``).
    read_annotations: bool = False
    #: EXPERIMENTAL (WP11): refine the geometry with the constraint solver, using the WP10 readings
    #: (implies ``read_annotations``). Only readings the parser judges usable become ``hard`` inputs; the
    #: solver itself decides what to do with ``candidate`` ones.
    solve: bool = False
    solve_options: object | None = None  # solve.SolveOptions
    #: Stop after "detect" (the demo does this); no reconstruction, no DXF.
    detect_only: bool = False
    #: Write ``part.dxf`` and ``part.json`` here (created if needed). None: nothing is written; the DXF is
    #: still produced in memory (``PipelineResult.dxf_bytes``).
    out_dir: str | Path | None = None
    seed: int = 0  # detector seed
    #: Kind of image: "photo" (default, unchanged: find the page, undo perspective), "digital" (a raster export from
    #: a drawing app or a screenshot: no page, see ``digital.py``) or "auto" (decide from the image; falls back to
    #: digital if no page is found).
    input: str = "photo"
    #: Digital input only: the file's dpi when ``run`` is given an array (a path supplies its own).
    digital_dpi: float | None = None


@dataclass
class PipelineResult:
    photo: np.ndarray
    preprocess: PreprocessResult
    detections: Detections
    reconstruction: Reconstruction | None = None
    #: WP10 readings: ``TextRead`` list and the associated ``ReadAnnotation`` list (None: stage not run).
    text_reads: list | None = None
    annotations: list | None = None
    dimension_graphics: list | None = None
    dimensions: list | None = None  # DimensionInput
    rejected_readings: list | None = None
    solve_report: object | None = None
    dxf_path: Path | None = None
    dxf_bytes: bytes | None = None
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    #: "photo" or "digital": what was actually used (relevant for input="auto").
    input_mode: str = "photo"
    digital: object | None = None  # digital.DigitalInfo when the input was digital
    input_evidence: dict | None = None  # auto-detection evidence

    @property
    def mask(self) -> np.ndarray:
        return self.preprocess.mask

    @property
    def page(self) -> np.ndarray:
        return self.preprocess.page

    @property
    def pattern(self):
        return self.reconstruction.pattern if self.reconstruction is not None else None


def _timed(res_timings: dict, name: str):
    class _T:
        def __enter__(self_):
            self_.t0 = time.perf_counter()

        def __exit__(self_, *a):
            res_timings[name] = res_timings.get(name, 0.0) + 1000 * (time.perf_counter() - self_.t0)

    return _T()


def _read_annotations(pre: PreprocessResult, det: Detections, params=None, recogniser=None):
    """WP10 on a detected page: text reads, dimension graphics, associations (all experimental)."""
    from .annotate.associate import associate
    from .annotate.dimgraphics import build_graphics
    from .annotate.parse import DEFAULT
    from .annotate.recognise import CharRecogniser, to_gray
    from .annotate.textread import read_text
    from .ink.separate import find_segments
    from .primitives import Segment

    params = params or DEFAULT
    binary = (pre.mask > 0).astype(np.uint8)
    if det.ink_classes is None or not det.text_boxes:
        return [], [], []
    rec = recogniser or CharRecogniser.load()
    reads = read_text(rec, to_gray(pre.page), binary, det.text_boxes, params)
    H = float(np.median([r.height for r in reads])) if reads else 0.016 * det.drawing_size
    m = (det.ink_classes.labels == 3).astype(np.uint8)
    sep: list = []
    if m.any():
        sep = [Segment((float(s.p0[0]), float(s.p0[1])), (float(s.p1[0]), float(s.p1[1])))
               for s in find_segments(m, det.stroke_width, det.drawing_size, max(1.2 * H, 6.0))]
    graphics = build_graphics(pre.mask, det, reads, sep, H)
    ras = associate(reads, det, graphics, pre.mask > 0, True)
    return reads, graphics, ras


def run(photo: str | Path | np.ndarray, options: PipelineOptions | None = None) -> PipelineResult:
    """Run the pipeline on a photo (path or BGR array). Raises ``FileNotFoundError`` / ``PaperNotFound``."""
    opt = options or PipelineOptions()
    if opt.input not in ("photo", "digital", "auto"):
        raise ValueError(f"input must be 'photo', 'digital' or 'auto', not {opt.input!r}")
    timings: dict[str, float] = {}
    mode, evidence, dig, dpi = "photo", None, None, opt.digital_dpi
    if opt.input == "photo":
        if isinstance(photo, (str, Path)):
            with _timed(timings, "read"):
                img = read_image(photo)
        else:
            img = photo
        with _timed(timings, "preprocess"):
            pre = preprocess(img)
    else:
        from . import digital as _digital
        raw = photo
        with _timed(timings, "read"):
            if isinstance(photo, (str, Path)):
                raw, dpi = _digital.load_any(photo)
        mode = opt.input
        if mode == "auto":
            mode, evidence = _digital.classify_input(raw)
        pre = None
        if mode == "photo":
            try:
                with _timed(timings, "preprocess"):
                    img = read_image(photo) if isinstance(photo, (str, Path)) else _digital.to_bgr(raw)[0]
                    pre = preprocess(img)
            except PaperNotFound:
                if opt.input != "auto":
                    raise
                mode = "digital"
                evidence = dict(evidence or {}, reason="no page found in the image: treated as digital")
        if mode == "digital":
            with _timed(timings, "preprocess"):
                img = _digital.to_bgr(raw)[0]
                pre, dig = _digital.digital_preprocess(raw, dpi)
    want_annotations = opt.read_annotations or opt.solve
    with _timed(timings, "detect"):
        det = detect(pre.mask, opt.seed, separate=opt.separate_text or want_annotations)
    res = PipelineResult(img, pre, det, timings_ms=timings, input_mode=mode, digital=dig, input_evidence=evidence)
    ropt = opt.reconstruct
    if dig is not None and not (ropt.width_mm or ropt.height_mm):
        # No A4 page in a digital image: the fallback scale is the file's dpi (96 if unknown), a guess.
        import dataclasses
        ropt = dataclasses.replace(ropt, page_long_side_mm=max(pre.page.shape[:2]) / dig.assumed_px_per_mm)
    if want_annotations:
        with _timed(timings, "annotate"):
            from .dimensions import from_read_annotations
            reads, graphics, ras = _read_annotations(pre, det)
            dims, rejected = from_read_annotations(ras, det)
        res.text_reads, res.dimension_graphics, res.annotations = reads, graphics, ras
        res.dimensions, res.rejected_readings = dims, rejected
        if opt.solve:
            import dataclasses
            ropt = dataclasses.replace(ropt, solve=True, dimensions=dims, solve_options=opt.solve_options)
    if opt.detect_only:
        return res
    with _timed(timings, "reconstruct"):
        rec = reconstruct(det, pre.page.shape, ropt)
    res.reconstruction = rec
    res.solve_report = rec.solve_report
    res.warnings = rec.warnings if rec.pattern is not None else rec.warnings + ["No DXF written."]
    if dig is not None:
        res.warnings = [w for w in res.warnings if not w.startswith("No dimension given: scale assumes the page is A4")]
        if not (ropt.width_mm or ropt.height_mm):
            if rec.pattern is not None:
                a = rec.pattern.metadata.get("assumed", [])
                rec.pattern.metadata["assumed"] = ["scale (guess from dpi)" if x.startswith("scale (A4") else x for x in a]
            res.warnings.insert(0, "Digital image with no size given: the real size is a GUESS (assumes "
                                f"{dig.dpi or _DEFAULT_DPI:g} dpi, i.e. 1 px = {25.4 / (dig.dpi or _DEFAULT_DPI):.3f} mm). "
                                "Pass --width-mm and/or --height-mm for real dimensions.")
    if rec.pattern is not None:
        with _timed(timings, "export"):
            if opt.out_dir is not None:
                out = Path(opt.out_dir)
                out.mkdir(parents=True, exist_ok=True)
                res.dxf_path = out / "part.dxf"
                save_dxf(rec.pattern, res.dxf_path)
                rec.pattern.to_json(out / "part.json")
                res.dxf_bytes = res.dxf_path.read_bytes()
            else:
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / "part.dxf"
                    save_dxf(rec.pattern, p)
                    res.dxf_bytes = p.read_bytes()
    return res


def main(argv: list[str] | None = None) -> None:
    from .convert import main as convert_main
    convert_main(argv)


if __name__ == "__main__":
    main()
