"""Contact sheet for WP7: annotated hand-drawn sketches, photo-simulated ones, and class label images.

    PYTHONPATH=src python tools/wp7_check.py [outputs/wp7_check.png]
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

from sketch2cad.camera import CameraParams, photograph, project
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import CLASS_NAMES, sketchify
from sketch2cad.synthetic import GeneratorConfig, generate_pattern

TILE_W, TILE_H = 600, 460
COLORS = [(255, 255, 255), (60, 60, 60), (0, 170, 255), (255, 120, 0), (0, 0, 220)]  # BGR per class


def fit(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(TILE_W / w, TILE_H / h)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    tile = np.full((TILE_H, TILE_W, 3), 255, np.uint8)
    y, x = (TILE_H - small.shape[0]) // 2, (TILE_W - small.shape[1]) // 2
    tile[y:y + small.shape[0], x:x + small.shape[1]] = small
    return tile


def caption(tile: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(tile, (0, 0), (TILE_W, 22), (235, 235, 235), -1)
    cv2.putText(tile, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return tile


def colour(labels: np.ndarray) -> np.ndarray:
    return np.array(COLORS, np.uint8)[labels]


def main(out_path: str = "outputs/wp7_check.png") -> None:
    cfg = GeneratorConfig.annotated(annotation_density=(0.55, 1.0))
    tiles, label_tiles, zoom = [], [], None
    seed = 100
    while len(tiles) < 8:
        seed += 1
        p = generate_pattern(np.random.default_rng([4242, seed]), cfg)
        kinds = {a.kind for a in p.annotations}
        if len(p.annotations) < 5 or not {"diameter", "bend_note"} <= kinds:
            continue
        rng = np.random.default_rng([4243, seed])
        info = make_render_info(p, 4.0, margin_mm=float(rng.uniform(15, 25)))
        sketch, _, labels = sketchify(p, info, rng, return_labels=True)
        k = len(tiles)
        if k % 2 == 1:  # every second one is photographed
            for _try in range(8):  # keep only photos where the paper fills enough of the frame to read
                params = CameraParams.sample(rng)
                params.fill = float(rng.uniform(0.85, 0.95))
                photo, H, _ = photograph(sketch, rng, params, long_side_px=1500)
                h, w = sketch.shape[:2]
                quad = project(H, np.array([[0, 0], [w, 0], [w, h], [0, h]], float)).astype(np.float32)
                if cv2.contourArea(quad) > 0.3 * photo.shape[0] * photo.shape[1]:
                    break
            tiles.append(caption(fit(photo), f"photo  seed {seed}  [{', '.join(a.text for a in p.annotations[:6])}...]"))
        else:
            tiles.append(caption(fit(sketch), f"sketch seed {seed}  [{', '.join(a.text for a in p.annotations[:6])}...]"))
        if len(label_tiles) < 2 and k in (0, 2):
            label_tiles.append(caption(fit(colour(labels)), f"class labels, seed {seed}"))
        if zoom is None:
            a = max(p.annotations, key=lambda a: len(a.text))
            u, v = info.to_px(__import__("sketch2cad.geometry", fromlist=["Point"]).Point(*a.text_anchor))
            x0, y0 = int(max(0, u - 150)), int(max(0, v - 115))
            crop = sketch[y0:y0 + 230, x0:x0 + 300]
            zoom = caption(fit(cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)), "zoom: annotation at native detail")
    legend = np.full((TILE_H, TILE_W, 3), 255, np.uint8)
    cv2.rectangle(legend, (0, 0), (TILE_W, 22), (235, 235, 235), -1)
    cv2.putText(legend, "label classes", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for i, name in enumerate(CLASS_NAMES):
        y = 60 + i * 50
        cv2.rectangle(legend, (30, y - 18), (80, y + 18), COLORS[i], -1)
        cv2.rectangle(legend, (30, y - 18), (80, y + 18), (0, 0, 0), 1)
        cv2.putText(legend, f"{i}  {name}", (100, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    allt = tiles + label_tiles + [zoom, legend]
    rows = [np.hstack(allt[r * 4:(r + 1) * 4]) for r in range(3)]
    sheet = np.vstack(rows)
    cv2.imwrite(out_path, sheet)
    print("wrote", out_path, sheet.shape)


if __name__ == "__main__":
    main(*sys.argv[1:2])
