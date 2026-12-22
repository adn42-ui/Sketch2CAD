"""Turn clean synthetic patterns into hand-drawn sketches and simulated photos.

Reads a folder written by ``sketch2cad.synthetic`` and, for every pattern,
writes ``--variants`` versions:

* ``<name>_v<k>.sketch.png``  hand-drawn on flat paper (no camera effects)
* ``<name>_v<k>.photo.jpg``   the same sketch photographed by a simulated phone
* ``<name>_v<k>.labels.json`` how to map the ground truth onto both images

For patterns with annotations (schema 0.2) it also writes the per-pixel class
images ``<name>_v<k>.classes.png`` (sketch space) and ``.classes_photo.png``
(warped with the same homography, nearest neighbour); values 0 background,
1 cut, 2 bend, 3 dimension graphics, 4 text. ``labels.json`` then lists every
annotation's character boxes in sketch and photo pixels (``annotation_boxes``).

The ground truth itself stays in ``<name>.json`` (copied alongside).

Command line::

    python -m sketch2cad.augment --src data/synthetic/clean --out data/synthetic/sketch --variants 2

Mapping a ground-truth point (mm) to pixels::

    labels = SampleLabels.load("..._v0.labels.json")
    labels.mm_to_sketch_px(points_mm)   # (N, 2) -> (N, 2)
    labels.mm_to_photo_px(points_mm)
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .camera import photograph, project
from .annotations import char_boxes_px
from .geometry import FlatPattern
from .render import RenderInfo, make_render_info
from .sketchify import sketchify

AUGMENT_VERSION = "0.1"


@dataclass
class SampleLabels:
    pattern_file: str  # ground-truth JSON, relative to this file's folder
    sketch: RenderInfo  # mm -> sketch px
    photo_homography: list[list[float]]  # sketch px -> photo px
    photo_width: int
    photo_height: int
    style: dict
    camera: dict
    seed: list[int]
    augment_version: str = AUGMENT_VERSION
    #: Per annotation: text, kind and character boxes in sketch and photo px (see annotations.char_boxes_px).
    annotation_boxes: list = field(default_factory=list)

    def mm_to_sketch_px(self, pts_mm: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
        s = self.sketch
        u = (pts[:, 0] - s.pattern_min_x + s.margin_mm) * s.px_per_mm
        v = (s.pattern_max_y - pts[:, 1] + s.margin_mm) * s.px_per_mm
        return np.column_stack([u, v])

    def mm_to_photo_px(self, pts_mm: np.ndarray) -> np.ndarray:
        return project(np.array(self.photo_homography), self.mm_to_sketch_px(pts_mm))

    def char_boxes(self, pattern: FlatPattern, space: str = "sketch") -> list[dict]:
        """Character boxes of ``pattern``'s annotations in ``space`` px ("sketch" or "photo")."""
        return char_boxes_px(pattern, self.mm_to_sketch_px if space == "sketch" else self.mm_to_photo_px)

    def save(self, path: str | Path) -> None:
        d = asdict(self)
        Path(path).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SampleLabels:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["sketch"] = RenderInfo(**d["sketch"])
        return cls(**d)


def augment_pattern(
    pattern: FlatPattern,
    rng: np.random.Generator,
    px_per_mm: float = 4.0,
    return_labels: bool = False,
) -> tuple:
    """Returns (sketch, photo, sketch RenderInfo, H, style dict, camera dict).

    The canvas margin is measured outside the pattern *and its annotations*
    (``make_render_info`` uses their extent). With ``return_labels`` a seventh
    item is appended: the (class id) label image warped into photo space.
    """
    info = make_render_info(pattern, px_per_mm, margin_mm=float(rng.uniform(15, 40)))
    if return_labels:
        sketch, style, labels = sketchify(pattern, info, rng, return_labels=True)
    else:
        sketch, style = sketchify(pattern, info, rng)
    photo, H, cam = photograph(sketch, rng)
    out = (sketch, photo, info, H, asdict(style), cam.to_dict())
    if return_labels:
        photo_labels = cv2.warpPerspective(labels, H, (photo.shape[1], photo.shape[0]), flags=cv2.INTER_NEAREST)
        return out + (labels, photo_labels)
    return out


def build_dataset(src: str | Path, out: str | Path, variants: int = 2, seed: int = 0,
                  px_per_mm: float = 4.0) -> int:
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pattern_files = sorted(p for p in src.glob("*.json") if not p.name.endswith((".render.json", ".labels.json")))
    count = 0
    for i, pattern_path in enumerate(pattern_files):
        pattern = FlatPattern.from_json(pattern_path)
        shutil.copyfile(pattern_path, out / pattern_path.name)
        for k in range(variants):
            rng = np.random.default_rng([seed, i, k])
            annotated = bool(pattern.annotations)
            sketch, photo, info, H, style, cam, *lab = augment_pattern(pattern, rng, px_per_mm, return_labels=annotated)
            stem = f"{pattern_path.stem}_v{k}"
            cv2.imwrite(str(out / f"{stem}.sketch.png"), sketch)
            cv2.imwrite(str(out / f"{stem}.photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if annotated:
                cv2.imwrite(str(out / f"{stem}.classes.png"), lab[0])
                cv2.imwrite(str(out / f"{stem}.classes_photo.png"), lab[1])
            sample = SampleLabels(
                pattern_file=pattern_path.name,
                sketch=info,
                photo_homography=H.tolist(),
                photo_width=photo.shape[1],
                photo_height=photo.shape[0],
                style=style,
                camera=cam,
                seed=[seed, i, k],
            )
            if annotated:
                sketch_boxes = sample.char_boxes(pattern, "sketch")
                photo_boxes = sample.char_boxes(pattern, "photo")
                sample.annotation_boxes = [
                    {**sb, "chars": [{"char": a["char"], "sketch_px": a["box"], "photo_px": b["box"]}
                                     for a, b in zip(sb["chars"], pb["chars"])]}
                    for sb, pb in zip(sketch_boxes, photo_boxes)
                ]
            sample.save(out / f"{stem}.labels.json")
            count += 1
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make hand-drawn sketches and photos from clean patterns.")
    parser.add_argument("--src", default="data/synthetic/clean", help="folder from sketch2cad.synthetic")
    parser.add_argument("--out", default="data/synthetic/sketch")
    parser.add_argument("--variants", type=int, default=2, help="versions per pattern")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--px-per-mm", type=float, default=4.0)
    args = parser.parse_args(argv)
    n = build_dataset(args.src, args.out, args.variants, args.seed, args.px_per_mm)
    print(f"wrote {n} sketch/photo pairs to {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
