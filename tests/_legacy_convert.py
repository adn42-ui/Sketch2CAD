# Frozen copy of the pre-WP12 convert.py, used only by test_pipeline.py to prove identical output.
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
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sketch2cad.detect import detect, draw_detections
from sketch2cad.dxf_export import save_dxf
from sketch2cad.geometry import FlatPattern
from sketch2cad.preprocess import PaperNotFound, PreprocessResult, preprocess
from sketch2cad.reconstruct import ReconstructOptions, Reconstruction, reconstruct
from sketch2cad.render import render


def _read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8) if path.is_file() else np.empty(0, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise FileNotFoundError(f"could not read an image from {path}")
    return img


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

    @property
    def pattern(self) -> FlatPattern | None:
        return self.rec.pattern


def convert_detailed(photo_path: str | Path, options: ReconstructOptions,
                     out_root: str | Path = "outputs") -> ConvertResult:
    """Like ``convert`` but also returns the preprocessing and reconstruction results."""
    photo_path = Path(photo_path)
    photo = _read_image(photo_path)
    out = Path(out_root) / photo_path.stem
    out.mkdir(parents=True, exist_ok=True)

    pre = preprocess(photo)
    det = detect(pre.mask)
    rec = reconstruct(det, pre.page.shape, options)

    mask_view = cv2.cvtColor(255 - pre.mask, cv2.COLOR_GRAY2BGR)
    found = draw_detections(mask_view, det)
    panels = [_fit_height(mask_view, 600), _fit_height(found, 600)]
    if rec.pattern is not None:
        pattern = rec.pattern
        save_dxf(pattern, out / "part.dxf")
        pattern.to_json(out / "part.json")
        clean, _ = render(pattern, px_per_mm=4.0)
        cv2.imwrite(str(out / "part.png"), clean)
        panels.append(_fit_height(clean, 600))
    gap = np.full((600, 16, 3), 90, np.uint8)
    row = [panels[0]]
    for p in panels[1:]:
        row += [gap, p]
    cv2.imwrite(str(out / "comparison.jpg"), np.hstack(row))
    warnings = rec.warnings if rec.pattern is not None else rec.warnings + ["No DXF written."]
    return ConvertResult(out, warnings, pre, rec)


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
    args = parser.parse_args(argv)
    opts = ReconstructOptions(width_mm=args.width_mm, height_mm=args.height_mm,
                              thickness=args.thickness, grid_mm=args.grid)
    try:
        out, warnings = convert(args.photo, opts, args.out)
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
