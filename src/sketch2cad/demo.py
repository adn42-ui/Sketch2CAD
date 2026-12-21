"""Try the pipeline on your own photo.

    python -m sketch2cad.demo path/to/photo.jpg

Writes into ``outputs/<photo name>/``:

* ``1_detected_page.jpg``  the photo with the found page outlined
* ``2_flattened.png``      the page with perspective removed
* ``3_ink_mask.png``       the strokes the pipeline will work from
* ``4_detections.png``     what was found: cut lines red, bend lines green,
                           holes blue, slots magenta
* ``overview.jpg``         all four side by side

Tips for a good photo: put the paper on a darker, plain surface, keep all four
corners in the frame, and avoid strong shadows across the page.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .detect import detect, draw_detections
from .preprocess import PaperNotFound, preprocess


def _fit_height(img: np.ndarray, height: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = height / img.shape[0]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def run(photo_path: str | Path, out_root: str | Path = "outputs") -> Path:
    photo_path = Path(photo_path)
    # imdecode(fromfile) instead of imread: works with any characters in Windows paths.
    data = np.fromfile(str(photo_path), dtype=np.uint8) if photo_path.is_file() else np.empty(0, np.uint8)
    photo = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if photo is None:
        raise FileNotFoundError(f"could not read an image from {photo_path}")
    out = Path(out_root) / photo_path.stem
    out.mkdir(parents=True, exist_ok=True)

    result = preprocess(photo)

    outlined = photo.copy()
    thickness = max(2, int(0.004 * max(photo.shape[:2])))
    cv2.polylines(outlined, [result.corners.astype(np.int32)], True, (0, 0, 255), thickness, cv2.LINE_AA)
    for x, y in result.corners:
        cv2.circle(outlined, (int(x), int(y)), thickness * 3, (0, 0, 255), -1, cv2.LINE_AA)
    mask_view = 255 - result.mask  # black ink on white

    cv2.imwrite(str(out / "1_detected_page.jpg"), outlined)
    cv2.imwrite(str(out / "2_flattened.png"), result.page)
    cv2.imwrite(str(out / "3_ink_mask.png"), mask_view)
    det = detect(result.mask)
    found = draw_detections(cv2.cvtColor(mask_view, cv2.COLOR_GRAY2BGR), det)
    cv2.imwrite(str(out / "4_detections.png"), found)
    print(f"Found {len(det.cut_lines)} cut lines, {len(det.bend_lines)} bend lines, "
          f"{len(det.holes)} holes, {len(det.slots)} slots.")
    gap = np.full((600, 16, 3), 90, np.uint8)
    overview = np.hstack([_fit_height(outlined, 600), gap, _fit_height(result.page, 600), gap,
                          _fit_height(mask_view, 600), gap, _fit_height(found, 600)])
    cv2.imwrite(str(out / "overview.jpg"), overview)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Sketch2CAD preprocessing on a photo of a sketch.")
    parser.add_argument("photo", help="path to a photo (jpg/png) of a hand-drawn flat pattern")
    parser.add_argument("--out", default="outputs", help="folder for the results")
    args = parser.parse_args(argv)
    try:
        out = run(args.photo, args.out)
    except FileNotFoundError as e:
        sys.exit(str(e))
    except PaperNotFound as e:
        sys.exit(f"Couldn't find the page: {e}. Try a darker, plain background with all four corners visible.")
    print(f"Results written to {out.resolve()}")
    print("Open overview.jpg to see the detected page, the flattened page, the ink mask and the detections.")


if __name__ == "__main__":
    main()
