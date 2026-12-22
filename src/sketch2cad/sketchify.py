"""Draw a FlatPattern the way a person would: wobbly, overshooting pen strokes.

Instead of distorting the clean PNG, the geometry is re-drawn stroke by stroke:

* each straight edge is its own stroke, with slow wobble, slight bowing,
  hand tremor, and ends that overshoot or stop short of the corner;
* circles start at a random angle, are slightly oval, and over- or under-close;
* bend lines are drawn as irregular hand-made dashes;
* stroke width varies with "pen pressure", and strokes sometimes skip;
* the paper can be plain or graph paper, the ink pencil, pen or marker.

Because strokes are generated in millimetres and mapped through the same
``RenderInfo`` as the clean drawing, the ground-truth labels still line up.

Patterns with annotations also get their dimension lines, extension lines,
leaders, arrowheads and handwritten text (``handwriting.py``), drawn with a thinner
pen. ``return_labels=True`` adds a per-pixel class image: each class's strokes are
rasterised into their own mask with the same stroke widths as the ink, and a
pixel takes the highest class whose coverage exceeds one half.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .geometry import Arc, FlatPattern, Line, Point
from .render import RenderInfo

_SS = 2  # supersampling factor for smooth strokes
_STEP_MM = 0.4  # spacing of points along a stroke

#: Per-pixel class ids of the label image.
CLASS_BACKGROUND, CLASS_CUT, CLASS_BEND, CLASS_DIM, CLASS_TEXT = 0, 1, 2, 3, 4
CLASS_NAMES = ("background", "cut", "bend", "dimension", "text")
_TEXT_PEN = 0.8  # text and dimension graphics use a thinner pen than the part outline
_DIM_PEN = 0.8


@dataclass
class SketchStyle:
    """One person's drawing habits on one day. Sample with ``SketchStyle.sample``."""

    wobble_mm: float  # amplitude of slow hand wobble
    wobble_wavelength_mm: float
    tremor_mm: float  # fast, small jitter
    bow_mm_per_100mm: float  # how much long lines bow
    overshoot_mm: tuple[float, float]  # (min, max); negative stops short of the corner
    circle_overshoot_deg: tuple[float, float]
    circle_ovality: float  # 0 = perfect circle
    stroke_px: float
    pressure_variation: float  # 0..1, relative width variation
    skip_probability: float  # chance a stroke has a gap in it
    dash_mm: float
    dash_gap_mm: float
    dash_irregularity: float  # relative std of dash and gap lengths
    ink: str  # "pencil", "pen" or "marker"
    ink_bgr: tuple[int, int, int]
    ink_alpha: float
    paper_bgr: tuple[int, int, int]
    graph_paper: bool
    grid_mm: float
    grid_bgr: tuple[int, int, int]

    @classmethod
    def sample(cls, rng: np.random.Generator, px_per_mm: float = 4.0) -> SketchStyle:
        ink = str(rng.choice(["pencil", "pen", "pen", "marker"]))
        if ink == "pencil":
            g = int(rng.integers(40, 90))
            ink_bgr, alpha, width_mm = (g, g, g), rng.uniform(0.45, 0.8), rng.uniform(0.3, 0.5)
        elif ink == "pen":
            blue = rng.random() < 0.4
            ink_bgr = (int(rng.integers(110, 170)), int(rng.integers(30, 60)), int(rng.integers(10, 40))) if blue else (20, 20, 25)
            alpha, width_mm = rng.uniform(0.85, 1.0), rng.uniform(0.35, 0.6)
        else:
            ink_bgr, alpha, width_mm = (15, 15, 15), rng.uniform(0.9, 1.0), rng.uniform(0.7, 1.1)

        base, warm = rng.uniform(228, 250), rng.uniform(0, 12)  # off-white, slightly warm
        paper = (int(base - warm), int(base - warm / 3), int(min(255, base + 2)))
        neat = rng.uniform(0.0, 1.0)  # 0 = careful drafter, 1 = quick scribbler
        return cls(
            wobble_mm=0.1 + 0.5 * neat * rng.uniform(0.5, 1.0),
            wobble_wavelength_mm=rng.uniform(30, 90),
            tremor_mm=rng.uniform(0.005, 0.03),
            bow_mm_per_100mm=rng.uniform(0.0, 2.5) * neat,
            overshoot_mm=(-1.5 * neat - 0.2, 0.5 + 3.0 * neat),
            circle_overshoot_deg=(-15 * neat - 3, 10 + 40 * neat),
            circle_ovality=rng.uniform(0.0, 0.08) * (0.5 + neat),
            stroke_px=width_mm * px_per_mm,
            pressure_variation=rng.uniform(0.1, 0.5),
            skip_probability=rng.uniform(0.0, 0.12),
            dash_mm=rng.uniform(3.0, 8.0),
            dash_gap_mm=rng.uniform(1.5, 4.0),
            dash_irregularity=rng.uniform(0.1, 0.4),
            ink=ink,
            ink_bgr=ink_bgr,
            ink_alpha=float(alpha),
            paper_bgr=paper,
            graph_paper=bool(rng.random() < 0.3),
            grid_mm=float(rng.choice([5.0, 5.0, 10.0])),
            grid_bgr=(int(rng.integers(200, 235)), int(rng.integers(190, 225)), int(rng.integers(150, 200))),
        )


# --------------------------------------------------------------------------- #
# Stroke geometry (all in mm)
# --------------------------------------------------------------------------- #


def _smooth_noise(rng, s: np.ndarray, amplitude: float, wavelength: float) -> np.ndarray:
    """Band-limited noise along arc length ``s``: a sum of random sinusoids."""
    out = np.zeros_like(s, dtype=float)
    for frac, weight in ((1.0, 1.0), (0.45, 0.3)):
        lam = max(wavelength * frac * rng.uniform(0.7, 1.3), 1e-3)
        out += weight * np.sin(2 * math.pi * s / lam + rng.uniform(0, 2 * math.pi))
    return amplitude * out / 1.3


def _tremor(rng, n: int, sigma: float, window: int = 9) -> np.ndarray:
    """Small, smoothed jitter (window * _STEP_MM ~ 3.6 mm correlation length)."""
    raw = rng.normal(0, sigma, n + window - 1)
    return np.convolve(raw, np.ones(window) / window, mode="valid")[:n] * math.sqrt(window)


def _line_path(rng, a: Point, b: Point, style: SketchStyle, overshoot: bool = True) -> np.ndarray:
    length = a.distance_to(b)
    u = np.array([b.x - a.x, b.y - a.y]) / length
    n = np.array([-u[1], u[0]])
    o0, o1 = (rng.uniform(*style.overshoot_mm), rng.uniform(*style.overshoot_mm)) if overshoot else (0.0, 0.0)
    o0, o1 = max(o0, -0.3 * length), max(o1, -0.3 * length)  # never lose most of a short edge
    s = np.arange(-o0, length + o1 + 1e-9, _STEP_MM)
    if len(s) < 2:
        s = np.array([-o0, length + o1])
    wobble = min(style.wobble_mm, 0.05 * length + 0.1)
    bow = style.bow_mm_per_100mm * length / 100 * rng.uniform(-1, 1)
    t = (s - s[0]) / max(s[-1] - s[0], 1e-9)
    offset = (
        _smooth_noise(rng, s, wobble, style.wobble_wavelength_mm)
        + bow * np.sin(math.pi * t)
        + _tremor(rng, len(s), style.tremor_mm)
    )
    return np.array([a.x, a.y]) + np.outer(s, u) + np.outer(offset, n)


def _arc_path(rng, center: Point, radius: float, start_deg: float, sweep_deg: float, style: SketchStyle) -> np.ndarray:
    arc_len = abs(math.radians(sweep_deg)) * radius
    n = max(int(arc_len / _STEP_MM), 12)
    theta = np.radians(start_deg + np.linspace(0, sweep_deg, n))
    s = np.linspace(0, arc_len, n)
    wobble = min(style.wobble_mm, 0.06 * radius)
    phase = rng.uniform(0, math.pi)
    r = (
        radius * (1 + style.circle_ovality * np.cos(2 * (theta - phase)))
        + _smooth_noise(rng, s, wobble, max(style.wobble_wavelength_mm, radius))
        + _tremor(rng, n, style.tremor_mm)
    )
    return np.column_stack([center.x + r * np.cos(theta), center.y + r * np.sin(theta)])


def _circle_path(rng, center: Point, radius: float, style: SketchStyle) -> np.ndarray:
    sweep = 360 + rng.uniform(*style.circle_overshoot_deg)
    direction = 1 if rng.random() < 0.5 else -1
    return _arc_path(rng, center, radius, rng.uniform(0, 360), direction * sweep, style)


def _maybe_skip(rng, path: np.ndarray, style: SketchStyle) -> list[np.ndarray]:
    """Occasionally lift the pen mid-stroke, leaving a small gap."""
    if len(path) < 20 or rng.random() >= style.skip_probability:
        return [path]
    gap = int(rng.uniform(1.0, 4.0) / _STEP_MM)
    start = int(rng.integers(5, max(6, len(path) - gap - 5)))
    return [path[:start], path[start + gap:]]


def _dashed_path(rng, a: Point, b: Point, style: SketchStyle) -> list[np.ndarray]:
    path = _line_path(rng, a, b, style, overshoot=False)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    dashes, t = [], rng.uniform(0, style.dash_gap_mm)
    while t < s[-1]:
        d = max(0.8, style.dash_mm * (1 + style.dash_irregularity * rng.normal()))
        g = max(0.6, style.dash_gap_mm * (1 + style.dash_irregularity * rng.normal()))
        mask = (s >= t) & (s <= t + d)
        if mask.sum() >= 2:
            dashes.append(path[mask])
        t += d + g
    return dashes


def pattern_strokes(rng, pattern: FlatPattern, style: SketchStyle) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (solid strokes, bend-line dash strokes), each an (N, 2) mm polyline."""
    solid: list[np.ndarray] = []

    def add_loop(loop) -> None:
        for seg in loop.segments:
            if isinstance(seg, Line):
                solid.extend(_maybe_skip(rng, _line_path(rng, seg.start, seg.end, style), style))
            elif isinstance(seg, Arc):
                if seg.sweep == 360.0:
                    path = _circle_path(rng, seg.center, seg.radius, style)
                else:
                    extra = math.degrees(rng.uniform(*style.overshoot_mm) / seg.radius) * 0.5
                    path = _arc_path(rng, seg.center, seg.radius, seg.start_angle - extra,
                                     seg.sweep + 2 * extra, style)
                solid.extend(_maybe_skip(rng, path, style))

    add_loop(pattern.boundary)
    for cutout in pattern.cutouts:
        add_loop(cutout)
    for hole in pattern.holes:
        solid.extend(_maybe_skip(rng, _circle_path(rng, hole.center, hole.radius, style), style))

    dashes: list[np.ndarray] = []
    for bend in pattern.bends:
        dashes.extend(_dashed_path(rng, bend.start, bend.end, style))
    return solid, dashes


def _densify(pts: np.ndarray, step: float) -> np.ndarray:
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return pts
    t = np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1))
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def _hand_stroke(rng, pts: np.ndarray, style: SketchStyle, amp: float) -> np.ndarray:
    """A short handwritten stroke: densified, with small slow wobble and tremor (both axes)."""
    d = _densify(pts, 0.3)
    s = np.arange(len(d)) * 0.3
    amp = min(amp, 0.08)
    out = d.copy()
    for k in (0, 1):
        out[:, k] += _smooth_noise(rng, s, amp, 5.0) + _tremor(rng, len(d), style.tremor_mm * 0.5, window=5)
    return out


def annotation_strokes(rng, pattern: FlatPattern, style: SketchStyle) -> list[tuple[int, np.ndarray, float]]:
    """Strokes of every annotation as ``(class id, (N, 2) mm polyline, pen width scale)``.

    Lines get the same wobble model as the part geometry (with shorter overshoot);
    text and arrowheads are short single-stroke glyphs with a little wobble.
    """
    dim_style = replace(style, overshoot_mm=(-0.4, 0.3 + 0.35 * style.overshoot_mm[1]),
                        wobble_mm=style.wobble_mm * 0.6, bow_mm_per_100mm=style.bow_mm_per_100mm * 0.5)
    out: list[tuple[int, np.ndarray, float]] = []
    for ann in pattern.annotations:
        if ann.dim_line is not None:
            a, b = (Point(*ann.dim_line[0]), Point(*ann.dim_line[1]))
            out.append((CLASS_DIM, _line_path(rng, a, b, dim_style), _DIM_PEN))
        for e in ann.ext_lines:
            ext_style = replace(dim_style, overshoot_mm=(-0.2, 0.2 + 0.2 * style.overshoot_mm[1]))
            out.append((CLASS_DIM, _line_path(rng, Point(*e[0]), Point(*e[1]), ext_style), _DIM_PEN))
        if ann.leader is not None:
            for p0, p1 in zip(ann.leader[:-1], ann.leader[1:]):
                out.append((CLASS_DIM, _line_path(rng, Point(*p0), Point(*p1), dim_style, overshoot=False), _DIM_PEN))
        for stroke, _ in ann.arrowhead_strokes():
            out.append((CLASS_DIM, _hand_stroke(rng, stroke, style, 0.05), _DIM_PEN))
        for ch in ann.text_layout().chars:
            for stroke in ch.strokes:
                out.append((CLASS_TEXT, _hand_stroke(rng, stroke, style, style.wobble_mm * 0.2), _TEXT_PEN))
    return out


# --------------------------------------------------------------------------- #
# Rasterising
# --------------------------------------------------------------------------- #


def _draw_stroke(mask, rng, pts_px: np.ndarray, style: SketchStyle, width_scale: float = 1.0) -> None:
    """Draw one stroke into ``mask`` (or into each mask of a list, with identical widths)."""
    masks = mask if isinstance(mask, (list, tuple)) else [mask]
    n = len(pts_px)
    s = np.arange(n) * _STEP_MM
    pressure = 1 + style.pressure_variation * _smooth_noise(rng, s, 1.0, rng.uniform(10, 40))
    # Pens start and end slightly lighter.
    taper = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 4 + 0.5)
    widths = np.clip(style.stroke_px * width_scale * pressure * taper, 0.6, None) * _SS
    fixed = np.round(pts_px * _SS * 16).astype(np.int32)
    for i in range(n - 1):
        for m in masks:
            cv2.line(m, tuple(fixed[i]), tuple(fixed[i + 1]), 255,
                     max(1, int(round(widths[i]))), cv2.LINE_AA, shift=4)


def _paper(rng, info: RenderInfo, style: SketchStyle) -> np.ndarray:
    h, w = info.height_px, info.width_px
    paper = np.empty((h, w, 3), np.float32)
    paper[:] = style.paper_bgr
    # Low-frequency fibre/shade variation.
    small = rng.normal(0, 1, (max(2, h // 40), max(2, w // 40), 1)).astype(np.float32)
    paper += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)[..., None] * 3
    if style.graph_paper:
        step = style.grid_mm * info.px_per_mm
        off_u, off_v = rng.uniform(0, step, 2)
        grid = np.zeros((h, w), np.float32)
        for u in np.arange(off_u, w, step):
            cv2.line(grid, (int(u), 0), (int(u), h - 1), 1.0, 1)
        for v in np.arange(off_v, h, step):
            cv2.line(grid, (0, int(v)), (w - 1, int(v)), 1.0, 1)
        grid *= 0.6
        paper = paper * (1 - grid[..., None]) + np.array(style.grid_bgr, np.float32) * grid[..., None]
    return paper


def sketchify(
    pattern: FlatPattern,
    info: RenderInfo,
    rng: np.random.Generator,
    style: SketchStyle | None = None,
    return_ink: bool = False,
    return_labels: bool = False,
):
    """Render ``pattern`` as a hand-drawn sketch on paper (BGR uint8).

    Returns ``(image, style)``, then ``ink`` if ``return_ink`` (the true per-pixel
    ink coverage in [0, 1]) and ``labels`` if ``return_labels`` (uint8 class image:
    0 background, 1 cut geometry, 2 bend line, 3 dimension graphics, 4 text; the
    higher class wins where they overlap). Pixel coordinates follow ``info``
    exactly, so labels map with ``info.to_px``.
    """
    style = style or SketchStyle.sample(rng, info.px_per_mm)
    h, w = info.height_px, info.width_px
    mask = np.zeros((h * _SS, w * _SS), np.uint8)

    def to_px(path_mm: np.ndarray) -> np.ndarray:
        u = (path_mm[:, 0] - info.pattern_min_x + info.margin_mm) * info.px_per_mm
        v = (info.pattern_max_y - path_mm[:, 1] + info.margin_mm) * info.px_per_mm
        return np.column_stack([u, v])

    class_masks = {c: np.zeros_like(mask) for c in (CLASS_CUT, CLASS_BEND, CLASS_DIM, CLASS_TEXT)} if return_labels else {}

    def targets(cls: int):
        return [mask, class_masks[cls]] if return_labels else mask

    solid, dashes = pattern_strokes(rng, pattern, style)
    for path in solid:
        _draw_stroke(targets(CLASS_CUT), rng, to_px(path), style)
    for path in dashes:
        _draw_stroke(targets(CLASS_BEND), rng, to_px(path), style, width_scale=0.85)
    if pattern.annotations:  # its own stream: annotation ink never disturbs the part's strokes
        arng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        for cls, path, scale in annotation_strokes(arng, pattern, style):
            if len(path) >= 2:
                _draw_stroke(targets(cls), arng, to_px(path), style, width_scale=scale)

    ink = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    if style.ink == "pencil":  # graphite grain
        ink *= np.clip(rng.normal(1.0, 0.25, ink.shape), 0.3, 1.3).astype(np.float32)
    alpha = np.clip(ink * style.ink_alpha, 0, 1)[..., None]

    paper = _paper(rng, info, style)
    out = paper * (1 - alpha) + np.array(style.ink_bgr, np.float32) * alpha
    img = np.clip(out, 0, 255).astype(np.uint8)
    result: list = [img, style]
    if return_ink:
        result.append(ink.clip(0, 1))
    if return_labels:
        labels = np.zeros((h, w), np.uint8)
        for cls in sorted(class_masks):  # ascending: the higher class overwrites
            cover = cv2.resize(class_masks[cls], (w, h), interpolation=cv2.INTER_AREA)
            labels[cover > 127] = cls
        result.append(labels)
    return tuple(result)
