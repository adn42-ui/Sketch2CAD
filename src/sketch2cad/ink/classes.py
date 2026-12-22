"""Ink classes: the contract between ink classification and everything downstream.

``InkClasses.labels`` uses the same numbering as the synthetic class images (WP7,
``sketchify.CLASS_*``), plus 5 for stray marks::

    0 background   1 cut geometry   2 bend line   3 dimension graphics   4 text   5 other

"Dimension graphics" are dimension lines, extension lines, leaders and arrowheads / ticks / dots.
"Other" is ink that is neither part nor annotation (specks, smudges): detectors ignore it.

``TextBox`` is one handwritten word (or number group) found in the page: a rotated rectangle in
page pixels, which the recogniser (WP10) crops and reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BACKGROUND, CUT, BEND, DIMENSION, TEXT, OTHER = 0, 1, 2, 3, 4, 5
CLASS_NAMES = ("background", "cut", "bend", "dimension", "text", "other")


@dataclass
class TextBox:
    """A word box in page px.

    ``polygon``: four ``[x, y]`` corners, ordered along the reading direction (first two corners are
    the start edge: top-left, bottom-left of the upright word; i.e. the polygon runs
    top-left, top-right, bottom-right, bottom-left in the word's own frame).
    ``angle_deg``: direction of the baseline in page px (y down), degrees in (-90, 90]; 0 = left to
    right, 90 = reading downwards (text rotated clockwise), -90 excluded.
    ``char_count_estimate``: number of glyph components found in the box (a lower bound, because
    touching glyphs form one component).
    ``height`` is the glyph height in px (box side perpendicular to the baseline).
    """

    polygon: list[list[float]]
    angle_deg: float
    char_count_estimate: int
    height: float = 0.0

    def to_dict(self) -> dict:
        return {"polygon": [[float(x), float(y)] for x, y in self.polygon], "angle_deg": float(self.angle_deg),
                "char_count_estimate": int(self.char_count_estimate), "height": float(self.height)}

    @classmethod
    def from_dict(cls, d: dict) -> TextBox:
        return cls([[float(x), float(y)] for x, y in d["polygon"]], float(d["angle_deg"]),
                   int(d["char_count_estimate"]), float(d.get("height", 0.0)))


@dataclass
class InkClasses:
    labels: np.ndarray  # uint8 HxW
    confidence: np.ndarray | None = None  # float HxW, ML only (None for the classical separation)
    text_boxes: list[TextBox] = field(default_factory=list)

    def to_dict(self) -> dict:
        import base64
        import zlib

        lab = np.ascontiguousarray(self.labels, np.uint8)
        d = {"shape": list(lab.shape), "labels_zlib_b64": base64.b64encode(zlib.compress(lab.tobytes(), 6)).decode(),
             "confidence": None, "text_boxes": [t.to_dict() for t in self.text_boxes]}
        if self.confidence is not None:
            d["confidence"] = np.asarray(self.confidence, np.float32).tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> InkClasses:
        import base64
        import zlib

        h, w = d["shape"]
        lab = np.frombuffer(zlib.decompress(base64.b64decode(d["labels_zlib_b64"])), np.uint8).reshape(h, w).copy()
        conf = None if d.get("confidence") is None else np.array(d["confidence"], np.float32)
        return cls(lab, conf, [TextBox.from_dict(t) for t in d.get("text_boxes", [])])

    def mask(self, *classes: int) -> np.ndarray:
        """Boolean mask of the pixels labelled with any of ``classes``."""
        return np.isin(self.labels, classes)

    def part_ink(self) -> np.ndarray:
        """uint8 mask (1 = ink) of what detection should see: cut and bend ink (stray marks, class 5, are dropped)."""
        return self.mask(CUT, BEND).astype(np.uint8)
