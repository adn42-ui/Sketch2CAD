"""Single-stroke handwriting for drafting annotations.

Every glyph is a short list of polylines (pen strokes) in a unit cell: height 1
is the digit/capital height, x runs from 0 to the glyph's advance width. Curves
are sampled from ellipse arcs and Catmull-Rom splines, so nothing depends on a
system font. Supported characters::

    0-9  . , Ø R ° x × = -  U P D N O W T m  and space

``layout_text`` places a string in millimetres (CAD, y up). A *writer* is a
small dict (``sample_hand``): slant, width, letter spacing, and a per-character
jitter amplitude with its own seed, so the same annotation always lays out the
same way. The layout also returns one 4-corner box per character, which is the
ground truth for character recognition (boxes contain the glyph ink with a
small margin; pen wobble added at render time is far smaller than that margin).

Arrowheads, ticks and dots are strokes too (``arrowhead_strokes``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- #
# Glyph construction helpers
# --------------------------------------------------------------------------- #


def _ell(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int = 18) -> np.ndarray:
    """Elliptical arc from angle a0 to a1 (degrees; a1 < a0 runs clockwise)."""
    t = np.radians(np.linspace(a0, a1, max(4, int(n * abs(a1 - a0) / 360) + 3)))
    return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])


def _spline(pts: list[tuple[float, float]], per: int = 6) -> np.ndarray:
    """Open Catmull-Rom spline through ``pts``."""
    p = np.array(pts, float)
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for t in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-1])
    return np.array(out)


def _cat(*parts) -> np.ndarray:
    return np.vstack([np.asarray(q, float).reshape(-1, 2) for q in parts])


def _build_glyphs() -> dict[str, tuple[float, list[np.ndarray]]]:
    g: dict[str, tuple[float, list[np.ndarray]]] = {}
    g["0"] = (0.62, [_ell(0.31, 0.5, 0.27, 0.5, 100, 100 + 375, 30)])
    g["1"] = (0.5, [np.array([[0.08, 0.74], [0.34, 1.0], [0.34, 0.0]])])
    g["2"] = (0.62, [_cat(_ell(0.3, 0.72, 0.27, 0.28, 165, -35, 16), _spline([(0.5, 0.5), (0.04, 0.0)], 4),
                          [(0.6, 0.0)])])
    g["3"] = (0.6, [_cat(_ell(0.3, 0.76, 0.25, 0.24, 150, -90, 14), _ell(0.3, 0.27, 0.28, 0.27, 90, -150, 14))])
    g["4"] = (0.64, [np.array([[0.5, 0.0], [0.5, 1.0], [0.02, 0.3], [0.62, 0.3]])])
    g["5"] = (0.6, [_cat([(0.54, 1.0), (0.1, 1.0), (0.06, 0.56)], _ell(0.3, 0.32, 0.29, 0.32, 135, -150, 16))])
    g["6"] = (0.62, [_cat(_spline([(0.52, 0.97), (0.3, 1.0), (0.12, 0.78), (0.04, 0.42)], 5),
                          _ell(0.31, 0.3, 0.27, 0.3, 180, 180 - 380, 24))])
    g["7"] = (0.6, [np.array([[0.02, 1.0], [0.58, 1.0], [0.2, 0.0]])])
    g["8"] = (0.62, [_ell(0.31, 0.77, 0.23, 0.23, 90, 90 + 375, 24), _ell(0.31, 0.27, 0.27, 0.27, 90, 90 - 375, 28)])
    g["9"] = (0.62, [(_cat(_spline([(0.52, 0.97), (0.3, 1.0), (0.12, 0.78), (0.04, 0.42)], 5),
                           _ell(0.31, 0.3, 0.27, 0.3, 180, 180 - 380, 24)) * [-1, -1] + [0.62, 1.0])])
    g["."] = (0.16, [_ell(0.07, 0.05, 0.045, 0.045, 0, 380, 14)])
    g[","] = (0.16, [np.array([[0.08, 0.06], [0.04, -0.14]])])
    g["°"] = (0.28, [_ell(0.13, 0.86, 0.1, 0.1, 90, 90 + 370, 14)])
    g["x"] = (0.52, [np.array([[0.03, 0.58], [0.49, 0.0]]), np.array([[0.49, 0.58], [0.03, 0.0]])])
    g["×"] = (0.52, [np.array([[0.04, 0.7], [0.48, 0.2]]), np.array([[0.48, 0.7], [0.04, 0.2]])])
    g["="] = (0.55, [np.array([[0.04, 0.3], [0.5, 0.3]]), np.array([[0.04, 0.62], [0.5, 0.62]])])
    g["-"] = (0.45, [np.array([[0.04, 0.42], [0.4, 0.42]])])
    g["Ø"] = (0.74, [_ell(0.37, 0.5, 0.3, 0.5, 100, 100 + 375, 30), np.array([[0.04, 0.05], [0.7, 0.95]])])
    g["R"] = (0.64, [_cat([(0.06, 0.0), (0.06, 1.0), (0.32, 1.0)], _ell(0.32, 0.76, 0.25, 0.24, 90, -90, 14),
                          [(0.06, 0.52)]),
                     np.array([[0.3, 0.52], [0.6, 0.0]])])
    g["U"] = (0.64, [_cat([(0.06, 1.0), (0.06, 0.3)], _ell(0.32, 0.3, 0.26, 0.3, 180, 360, 14), [(0.58, 1.0)])])
    g["P"] = (0.6, [_cat([(0.06, 0.0), (0.06, 1.0), (0.32, 1.0)], _ell(0.32, 0.76, 0.25, 0.24, 90, -90, 14),
                         [(0.06, 0.52)])])
    g["D"] = (0.68, [_cat([(0.06, 0.0), (0.06, 1.0), (0.3, 1.0)], _ell(0.3, 0.5, 0.33, 0.5, 90, -90, 20),
                          [(0.06, 0.0)])])
    g["N"] = (0.72, [np.array([[0.06, 0.0], [0.06, 1.0], [0.64, 0.0], [0.64, 1.0]])])
    g["O"] = (0.74, [_ell(0.37, 0.5, 0.32, 0.5, 100, 100 + 375, 30)])
    g["W"] = (0.9, [np.array([[0.0, 1.0], [0.2, 0.0], [0.45, 0.78], [0.7, 0.0], [0.9, 1.0]])])
    g["T"] = (0.62, [np.array([[0.0, 1.0], [0.6, 1.0]]), np.array([[0.3, 1.0], [0.3, 0.0]])])
    g["m"] = (0.8, [np.array([[0.05, 0.0], [0.05, 0.6]]),
                    _cat(_spline([(0.05, 0.42), (0.16, 0.6), (0.3, 0.52), (0.33, 0.0)], 5)),
                    _cat(_spline([(0.33, 0.42), (0.45, 0.6), (0.58, 0.52), (0.62, 0.0)], 5))])
    g[" "] = (0.4, [])
    return g


GLYPHS = _build_glyphs()
#: Characters the writer can draw.
CHARSET = "".join(c for c in GLYPHS if c != " ") + " "


# --------------------------------------------------------------------------- #
# Writers and layout
# --------------------------------------------------------------------------- #


def sample_hand(rng: np.random.Generator) -> dict:
    """One writer's habits (kept per drawing, stored with each annotation)."""
    return {
        "slant_deg": float(round(rng.uniform(-3, 16), 2)),
        "width": float(round(rng.uniform(0.8, 1.25), 3)),
        "spacing": float(round(rng.uniform(0.1, 0.3), 3)),
        "jitter": float(round(rng.uniform(0.2, 1.0), 3)),
        "seed": int(rng.integers(0, 2**31 - 1)),
    }


@dataclass
class PlacedChar:
    char: str
    strokes: list[np.ndarray]  # mm polylines, CAD y-up
    polygon: np.ndarray  # (4, 2) mm, glyph box with margin


@dataclass
class TextLayout:
    chars: list[PlacedChar]
    rect: np.ndarray  # (4, 2) padded box around the whole string


def _rot(a_deg: float) -> np.ndarray:
    a = math.radians(a_deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def layout_text(text: str, anchor, height: float, rotation_deg: float, hand: dict) -> TextLayout:
    """Lay out ``text`` with its box centred on ``anchor`` and rotated by ``rotation_deg`` (CCW).

    ``height`` is the digit height in mm. Deterministic given ``hand['seed']``.
    """
    rng = np.random.default_rng(int(hand["seed"]))
    wscale, spacing, jit = float(hand["width"]), float(hand["spacing"]), float(hand["jitter"])
    slant = math.radians(float(hand["slant_deg"]))
    pad = 0.1 * height
    pen = 0.0
    local: list[tuple[str, list[np.ndarray], np.ndarray]] = []
    for ch in text:
        if ch not in GLYPHS:
            raise ValueError(f"no glyph for {ch!r}")
        adv, strokes = GLYPHS[ch]
        size = float(np.clip(1 + 0.05 * jit * rng.normal(), 0.88, 1.12))
        dy = float(np.clip(0.04 * jit * rng.normal(), -0.08, 0.08)) * height
        t = math.tan(slant + math.radians(2.0 * jit * rng.normal()))
        sx, sy = height * wscale * size, height * size
        if strokes:
            def tf(p: np.ndarray) -> np.ndarray:
                x = pen + p[:, 0] * sx
                y = p[:, 1] * sy
                return np.column_stack([x + y * t, y + dy])

            placed = [tf(s) for s in strokes]
            allp = np.vstack(strokes)
            gx0, gy0 = allp.min(axis=0)
            gx1, gy1 = allp.max(axis=0)
            x0, x1 = pen + gx0 * sx - pad, pen + gx1 * sx + pad
            y0, y1 = gy0 * sy - pad, gy1 * sy + pad
            box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            box = np.column_stack([box[:, 0] + box[:, 1] * t, box[:, 1] + dy])
            local.append((ch, placed, box))
        pen += adv * height * wscale * size + spacing * height

    boxes = [b for _, _, b in local]
    if boxes:
        allb = np.vstack(boxes)
        lo, hi = allb.min(axis=0), allb.max(axis=0)
    else:
        lo, hi = np.zeros(2), np.array([pen, height])
    lo = np.array([lo[0] - 0.05 * height, min(lo[1], -pad)])
    hi = np.array([hi[0] + 0.05 * height, max(hi[1], height + pad)])
    centre = (lo + hi) / 2
    R = _rot(rotation_deg)
    anchor = np.asarray(anchor, float)

    def to_world(p: np.ndarray) -> np.ndarray:
        return (p - centre) @ R.T + anchor

    chars = [PlacedChar(ch, [to_world(s) for s in strokes], to_world(box)) for ch, strokes, box in local]
    rect = to_world(np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]))
    return TextLayout(chars, rect)


def text_size(text: str, height: float, hand: dict) -> tuple[float, float]:
    """(width, height) of the padded text rectangle in mm."""
    r = layout_text(text, (0.0, 0.0), height, 0.0, hand).rect
    return float(r[:, 0].max() - r[:, 0].min()), float(r[:, 1].max() - r[:, 1].min())


# --------------------------------------------------------------------------- #
# Arrowheads
# --------------------------------------------------------------------------- #


def arrowhead_strokes(tip, direction, style: str, size: float = 2.6) -> list[np.ndarray]:
    """Strokes for an arrowhead whose tip is at ``tip`` and that points along ``direction``.

    ``style``: "arrow" (open V), "tick" (45-degree slash through the tip), "dot", or "none".
    """
    tip = np.asarray(tip, float)
    d = np.asarray(direction, float)
    d = d / (np.linalg.norm(d) or 1.0)
    if style == "arrow":
        a, b = _rot(17) @ -d, _rot(-17) @ -d
        return [np.array([tip + a * size, tip, tip + b * size])]
    if style == "tick":
        t = _rot(45) @ d
        return [np.array([tip - t * size * 0.5, tip + t * size * 0.5])]
    if style == "dot":
        return [_ell(tip[0], tip[1], 0.5, 0.5, 0, 380, 12)]
    return []
