"""Single-character recogniser for drawing annotations.

The recogniser is a small CNN (about 0.4 M parameters) over a 32x32 grayscale patch plus four
scalar *shape features*. It knows every character ``handwriting.py`` can draw, plus one extra
class, ``REJECT``, for crops that are not a character (part lines, arrowheads, dashes, paper).

Why shape features: a tight crop that keeps the aspect ratio cannot tell ``x`` from ``×``, ``.``
from ``°`` or ``0`` from ``O`` by ink alone, because only the size and height above the baseline
differ. The features carry that, measured against the other boxes of the same *group* (one word):

* ``log2(w / h)``                 box aspect
* ``h / H``                       box height over the tallest box in the group
* ``(bottom - baseline) / H``     height of the box bottom above the group's baseline
* ``w / H``                       box width over the group height

Typical use (WP10)::

    rec = CharRecogniser.load()
    for (ch, p), poly in zip(rec.predict_boxes(page_gray, word_polygons), word_polygons):
        ...            # ch == REJECT means "not a character, drop this box"

``polygons`` are (4, 2) pixel arrays in the order ``handwriting.py`` writes them: bottom-left,
bottom-right, top-right, top-left *in the text's own frame* (so text rotated by 90 degrees is
handled; the crop is rotated upright). A group is the set of polygons passed in one call.

Command line::

    python -m sketch2cad.annotate.recognise --train   # see train.py
    python -m sketch2cad.annotate.recognise --eval    # see bench_chars.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

PATCH = 32
N_FEATS = 4
#: Every character handwriting.py can draw (space excluded). Class index = position in this string.
CHARSET = "0123456789.,\u00b0x\u00d7=-\u00d8RUPDNOWTm"
#: Label for "not a character".
REJECT = "<reject>"
N_CLASSES = len(CHARSET) + 1  # last class is the reject class
REJECT_INDEX = len(CHARSET)
MODEL_VERSION = "0.2"
DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "models" / "char_cnn.pt"


def index_to_label(i: int) -> str:
    return REJECT if i == REJECT_INDEX else CHARSET[i]


# --------------------------------------------------------------------------- #
# Box frames, jitter, crops
# --------------------------------------------------------------------------- #


def box_frame(poly) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """(centre, ex, ey, w, h) of an oriented box; ex runs along the text, ey up the text, in pixels.

    ``w`` and ``h`` are the extents of the polygon in that frame (a slanted glyph box is a
    parallelogram; its upright bounding box is used and the slant stays in the crop).
    """
    p = np.asarray(poly, np.float64).reshape(4, 2)
    ex = p[1] - p[0]
    n = float(np.hypot(*ex))
    ex = ex / n if n > 1e-9 else np.array([1.0, 0.0])
    ey = np.array([-ex[1], ex[0]])
    if np.dot(p[3] - p[0], ey) < 0:
        ey = -ey
    a = (p - p[0]) @ ex
    b = (p - p[0]) @ ey
    c = p[0] + ex * (a.min() + a.max()) / 2 + ey * (b.min() + b.max()) / 2
    return c, ex, ey, float(a.max() - a.min()), float(b.max() - b.min())


def make_polygon(c, ex, ey, w: float, h: float) -> np.ndarray:
    """Rectangle with centre c, axes (ex, ey), size w x h; corners BL, BR, TR, TL."""
    return np.array([c - ex * w / 2 - ey * h / 2, c + ex * w / 2 - ey * h / 2,
                     c + ex * w / 2 + ey * h / 2, c - ex * w / 2 + ey * h / 2])


def jitter_polygon(poly, rng: np.random.Generator, amount: float = 0.15, rot_deg: float = 5.0) -> np.ndarray:
    """Perturb a box the way an imperfect segmentation would.

    Size (each side) and position are jittered uniformly by +-``amount`` of the box size; the box
    is rotated by up to +-``rot_deg``. Returns an upright rectangle in the (rotated) text frame.
    """
    c, ex, ey, w, h = box_frame(poly)
    w2 = w * (1 + rng.uniform(-amount, amount))
    h2 = h * (1 + rng.uniform(-amount, amount))
    c2 = c + ex * rng.uniform(-amount, amount) * w + ey * rng.uniform(-amount, amount) * h
    t = math.radians(rng.uniform(-rot_deg, rot_deg))
    ex2 = ex * math.cos(t) + ey * math.sin(t)
    ey2 = -ex * math.sin(t) + ey * math.cos(t)
    return make_polygon(c2, ex2, ey2, w2, h2)


def to_gray(page: np.ndarray) -> np.ndarray:
    """Gray page the recogniser expects: brightest channel (coloured grid lines fade, pen stays dark)."""
    return page.max(axis=2) if page.ndim == 3 else page


def crop_patch(gray: np.ndarray, poly, margin: float = 0.1) -> np.ndarray:
    """Normalised PATCHxPATCH uint8 patch (ink = bright) of one box.

    The window is square, centred on the box, side ``max(w, h) * (1 + 2 * margin)``, rotated upright
    in the text frame. Contrast is normalised against the window's own paper level.
    """
    c, ex, ey, w, h = box_frame(poly)
    S = max(max(w, h), 2.0) * (1 + 2 * margin)
    k = S / PATCH
    src = gray
    ox = oy = 0
    if k > 1.5:  # anti-alias big crops before shrinking
        r = int(S * 0.75) + 3
        x0, y0 = max(int(c[0]) - r, 0), max(int(c[1]) - r, 0)
        x1, y1 = min(int(c[0]) + r + 1, gray.shape[1]), min(int(c[1]) + r + 1, gray.shape[0])
        if x1 - x0 > 4 and y1 - y0 > 4:
            src = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), k / 2.0)
            ox, oy = x0, y0
    # patch pixel (i, j) -> image position
    A = np.array([[ex[0] * k, -ey[0] * k], [ex[1] * k, -ey[1] * k]])
    origin = c - ex * S / 2 + ey * S / 2 + (ex * 0.5 * k - ey * 0.5 * k) - 0.5 - np.array([ox, oy])
    M = np.hstack([A, origin[:, None]])
    p = cv2.warpAffine(src, M, (PATCH, PATCH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    bg = float(np.percentile(p, 90))
    lo = float(np.percentile(p, 1))
    d = max(bg - lo, 0.3 * max(bg, 1.0))
    return (np.clip((bg - p) / d, 0, 1) * 255).astype(np.uint8)


def group_features(polys) -> np.ndarray:
    """(n, N_FEATS) shape features of a group of boxes (see module docstring)."""
    fr = [box_frame(p) for p in polys]
    ey_g = np.mean([f[2] for f in fr], axis=0)
    ey_g = ey_g / (np.hypot(*ey_g) or 1.0)
    w = np.array([f[3] for f in fr])
    h = np.array([f[4] for f in fr])
    bottom = np.array([f[0] @ ey_g for f in fr]) - h / 2
    H = float(max(h.max(), 1e-6))
    tall = h >= 0.6 * H
    base = float(np.median(bottom[tall]))
    return np.column_stack([np.log2(np.maximum(w, 1e-3) / np.maximum(h, 1e-3)).clip(-4, 4), h / H,
                            (bottom - base) / H, w / H]).astype(np.float32)


def group_crops(gray: np.ndarray, polys) -> tuple[np.ndarray, np.ndarray]:
    """Patches (n, PATCH, PATCH) uint8 and features (n, N_FEATS) for a group of boxes (one word)."""
    polys = [np.asarray(p, np.float64) for p in polys]
    if not polys:
        return np.zeros((0, PATCH, PATCH), np.uint8), np.zeros((0, N_FEATS), np.float32)
    return np.stack([crop_patch(gray, p) for p in polys]), group_features(polys)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


def build_model():
    import torch.nn as nn

    class CharNet(nn.Module):
        def __init__(self, n_classes: int = N_CLASSES, n_feats: int = N_FEATS):
            super().__init__()

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

            self.conv = nn.Sequential(block(1, 24), nn.MaxPool2d(2), block(24, 48), nn.MaxPool2d(2),
                                      block(48, 96), nn.MaxPool2d(2), block(96, 128))  # -> 128 x 4 x 4
            self.feat = nn.Sequential(nn.Linear(n_feats, 32), nn.ReLU(inplace=True))
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128 * 16 + 32, 128), nn.ReLU(inplace=True),
                                      nn.Linear(128, n_classes))

        def forward(self, x, f):
            import torch
            return self.head(torch.cat([self.conv(x).flatten(1), self.feat(f)], 1))

    return CharNet()


class CharRecogniser:
    """Loaded model plus the crop pipeline. ``CharRecogniser.load()`` gives the shipped model."""

    def __init__(self, model, meta: dict):
        self.model = model.eval()
        self.meta = meta

    @classmethod
    def load(cls, path: str | Path | None = None) -> CharRecogniser:
        import torch

        path = Path(path) if path else DEFAULT_MODEL
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["charset"] != CHARSET:
            raise ValueError("model charset differs from sketch2cad.annotate.CHARSET")
        model = build_model()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(model, meta)

    def predict_proba(self, patches: np.ndarray, feats: np.ndarray | None = None) -> np.ndarray:
        """(n, N_CLASSES) probabilities; the last column is the reject class."""
        import torch

        patches = np.asarray(patches)
        if patches.ndim == 2:
            patches = patches[None]
        n = len(patches)
        if feats is None:  # neutral features: a lone, roughly square, full-height box on the baseline
            feats = np.tile(np.array([0.0, 1.0, 0.0, 1.0], np.float32), (n, 1))
        with torch.no_grad():
            x = torch.from_numpy(patches.astype(np.float32) / 255.0).unsqueeze(1)
            logits = self.model(x, torch.from_numpy(np.asarray(feats, np.float32)))
            return torch.softmax(logits, 1).numpy()

    def predict(self, patches: np.ndarray, feats: np.ndarray | None = None) -> tuple[list[str], np.ndarray]:
        """Return (labels, probs): one label per patch (``REJECT`` for non-characters) and the full
        (n, N_CLASSES) probability matrix. ``feats`` are the group shape features (``group_crops``)."""
        p = self.predict_proba(patches, feats)
        return [index_to_label(int(i)) for i in p.argmax(1)], p

    def predict_boxes(self, page_gray: np.ndarray, polygons) -> list[tuple[str, float]]:
        """Crop each polygon (one group = one word) from the gray page and classify it.

        Returns ``[(char, prob)]``; ``char == REJECT`` for junk boxes.
        """
        patches, feats = group_crops(page_gray, polygons)
        if len(patches) == 0:
            return []
        labels, p = self.predict(patches, feats)
        return [(lab, float(p[i].max())) for i, lab in enumerate(labels)]


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Character recogniser: --train or --eval (rest of the arguments go on).")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    args, rest = ap.parse_known_args(argv)
    if args.train:
        from .train import main as run
    elif args.eval:
        from .bench_chars import main as run
    else:
        ap.error("choose --train or --eval")
    run(rest)


if __name__ == "__main__":
    main()
