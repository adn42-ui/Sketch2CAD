"""Photo of a hand-drawn flat pattern -> DXF. The first end-to-end prototype.

    python -m sketch2cad.convert path/to/photo.jpg --width-mm 200

The outline can be a rectangle or a general shape (L, T, U, notches, tabs, chamfers,
fillets, rectangular cutouts); see ``reconstruct`` for how it is rebuilt.

Give the outline's real overall width (``--width-mm``) and/or height
(``--height-mm``) so the drawing gets the right size; both is most accurate.
Without either, the scale assumes the photo shows an A4 page.

Writes into ``outputs/<photo name>/``:

* ``part.dxf``        the CAD file (layers CUT, BEND_UP, BEND_DOWN, BEND_NOTES)
* ``part.json``       the same geometry in Sketch2CAD's ground-truth format
* ``part.png``        a clean drawing of the result, for checking
* ``comparison.jpg``  ink mask, detections and result side by side

Bend direction, angle and radius can't be read from the drawing yet, so they
default to "up", 90 degrees and the sheet thickness. Check the result before
using it for anything real.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .detect import draw_detections
from .geometry import FlatPattern
from .preprocess import PaperNotFound, PreprocessResult
from .reconstruct import ReconstructOptions, Reconstruction
from .pipeline import PipelineOptions, PipelineResult, read_image, run
from .render import render


_read_image = read_image  # kept for callers of the old private name


def _fit_height(img: np.ndarray, height: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = height / img.shape[0]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


@dataclass
class ConvertResult:
    """Everything ``convert_detailed`` produced, including the intermediate stages.

    ``pre.M`` is the photo -> rectified-page transform and ``pre.page`` / ``pre.mask`` the rectified page and
    its ink mask; ``rec.px_per_mm`` and ``rec.rotation_deg`` say how the pattern relates to that page.
    """

    out: Path
    warnings: list[str]
    pre: PreprocessResult
    rec: Reconstruction
    pipeline: PipelineResult | None = None  # every intermediate and the per-stage timings

    @property
    def pattern(self) -> FlatPattern | None:
        return self.rec.pattern


def convert_detailed(photo_path: str | Path, options: ReconstructOptions,
                     out_root: str | Path = "outputs", pipeline_options: PipelineOptions | None = None) -> ConvertResult:
    """Like ``convert`` but also returns the preprocessing and reconstruction results.

    Built on ``pipeline.run``. ``pipeline_options`` (optional) switches on the experimental stages; its
    ``reconstruct`` / ``out_dir`` are overridden by ``options`` and ``out_root``.
    """
    photo_path = Path(photo_path)
    popt0 = pipeline_options or PipelineOptions()
    # Photos are decoded here exactly as before; digital / auto inputs are decoded by the pipeline (alpha, dpi).
    photo = read_image(photo_path) if popt0.input == "photo" else photo_path
    out = Path(out_root) / photo_path.stem
    out.mkdir(parents=True, exist_ok=True)

    popt = dataclasses.replace(popt0, reconstruct=options, out_dir=out)
    res = run(photo, popt)
    pre, det, rec = res.preprocess, res.detections, res.reconstruction

    t0 = time.perf_counter()
    mask_view = cv2.cvtColor(255 - pre.mask, cv2.COLOR_GRAY2BGR)
    found = draw_detections(mask_view, det)
    panels = [_fit_height(mask_view, 600), _fit_height(found, 600)]
    if rec.pattern is not None:
        clean, _ = render(rec.pattern, px_per_mm=4.0)
        cv2.imwrite(str(out / "part.png"), clean)
        panels.append(_fit_height(clean, 600))
    gap = np.full((600, 16, 3), 90, np.uint8)
    row = [panels[0]]
    for p in panels[1:]:
        row += [gap, p]
    cv2.imwrite(str(out / "comparison.jpg"), np.hstack(row))
    res.timings_ms["render"] = 1000 * (time.perf_counter() - t0)
    return ConvertResult(out, res.warnings, pre, rec, res)


def convert(photo_path: str | Path, options: ReconstructOptions, out_root: str | Path = "outputs") -> tuple[Path, list[str]]:
    r = convert_detailed(photo_path, options, out_root)
    return r.out, r.warnings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert a photo of a hand-drawn flat pattern to DXF.")
    parser.add_argument("photo", help="path to a photo (jpg/png)")
    parser.add_argument("--width-mm", type=float, help="true overall width of the outline, in mm")
    parser.add_argument("--height-mm", type=float, help="true overall height of the outline, in mm "
                        "(give both for the most accurate result)")
    parser.add_argument("--thickness", type=float, default=1.0, help="sheet thickness in mm (default 1.0)")
    parser.add_argument("--grid", type=float, default=0.5, help="round dimensions to this many mm (default 0.5)")
    parser.add_argument("--out", default="outputs", help="folder for the results")
    parser.add_argument("--input", choices=("photo", "digital", "auto"), default="photo",
                        help="photo: a photo of paper (default); digital: an exported drawing / screenshot "
                        "(PNG incl. transparent, JPG); auto: decide from the image")
    parser.add_argument("--digital", action="store_true", help="shorthand for --input digital")
    parser.add_argument("--width", dest="width_mm", type=float, help="same as --width-mm")
    parser.add_argument("--height", dest="height_mm", type=float, help="same as --height-mm")
    args = parser.parse_args(argv)
    opts = ReconstructOptions(width_mm=args.width_mm, height_mm=args.height_mm,
                              thickness=args.thickness, grid_mm=args.grid)
    mode = "digital" if args.digital else args.input
    try:
        if mode == "photo":
            out, warnings = convert(args.photo, opts, args.out)
        else:
            r = convert_detailed(args.photo, opts, args.out, PipelineOptions(input=mode))
            out, warnings = r.out, r.warnings
            print(f"input treated as: {r.pipeline.input_mode}")
    except FileNotFoundError as e:
        sys.exit(str(e))
    except PaperNotFound as e:
        sys.exit(f"Couldn't find the page: {e}. Try a darker, plain background with all four corners visible.")
    for w in warnings:
        print(f"warning: {w}")
    print(f"Results written to {out.resolve()}")
    if (out / "part.dxf").exists():
        print("Open part.dxf in your CAD program, or comparison.jpg to check what was recognised.")


if __name__ == "__main__":
    main()
