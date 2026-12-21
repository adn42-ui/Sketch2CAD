"""Turn clean synthetic patterns into hand-drawn sketches and simulated photos.

Reads a folder written by ``sketch2cad.synthetic`` and, for every pattern,
writes ``--variants`` versions:

* ``<name>_v<k>.sketch.png``  hand-drawn on flat paper (no camera effects)
* ``<name>_v<k>.photo.jpg``   the same sketch photographed by a simulated phone
* ``<name>_v<k>.labels.json`` how to map the ground truth onto both images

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
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import photograph, project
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

    def mm_to_sketch_px(self, pts_mm: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
        s = self.sketch
        u = (pts[:, 0] - s.pattern_min_x + s.margin_mm) * s.px_per_mm
        v = (s.pattern_max_y - pts[:, 1] + s.margin_mm) * s.px_per_mm
        return np.column_stack([u, v])

    def mm_to_photo_px(self, pts_mm: np.ndarray) -> np.ndarray:
        return project(np.array(self.photo_homography), self.mm_to_sketch_px(pts_mm))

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
) -> tuple[np.ndarray, np.ndarray, RenderInfo, np.ndarray, dict, dict]:
    """Returns (sketch, photo, sketch RenderInfo, H, style dict, camera dict)."""
    info = make_render_info(pattern, px_per_mm, margin_mm=float(rng.uniform(15, 40)))
    sketch, style = sketchify(pattern, info, rng)
    photo, H, cam = photograph(sketch, rng)
    return sketch, photo, info, H, asdict(style), cam.to_dict()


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
            sketch, photo, info, H, style, cam = augment_pattern(pattern, rng, px_per_mm)
            stem = f"{pattern_path.stem}_v{k}"
            cv2.imwrite(str(out / f"{stem}.sketch.png"), sketch)
            cv2.imwrite(str(out / f"{stem}.photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
            SampleLabels(
                pattern_file=pattern_path.name,
                sketch=info,
                photo_homography=H.tolist(),
                photo_width=photo.shape[1],
                photo_height=photo.shape[0],
                style=style,
                camera=cam,
                seed=[seed, i, k],
            ).save(out / f"{stem}.labels.json")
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
