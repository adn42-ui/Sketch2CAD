"""Simulate photographing a paper sketch with a phone.

The paper is placed on a desk and viewed through a pinhole camera that is
tilted away from straight-down (so perspective is physically consistent: a
real rectangle seen by a real lens). Then lighting gradients, shadows, colour
cast, blur, sensor noise and JPEG compression are applied.

The geometric part is a single homography ``H`` (3x3) from sketch pixels to
photo pixels, returned with the image, so every ground-truth point can be
projected onto the photo exactly.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class CameraParams:
    rotation_deg: float  # in-plane rotation of the paper on the desk
    tilt_x_deg: float  # camera pitch relative to looking straight down
    tilt_y_deg: float  # camera yaw relative to looking straight down
    focal_frac: float  # focal length / long side of the photo (phones: ~0.7-1.1)
    fill: float  # paper size relative to frame
    light_gradient: float
    vignette: float
    shadow: bool
    color_cast: tuple[float, float, float]
    blur_sigma: float
    motion_blur_px: int
    noise_sigma: float
    jpeg_quality: int

    @classmethod
    def sample(cls, rng: np.random.Generator) -> CameraParams:
        return cls(
            rotation_deg=float(np.clip(rng.normal(0, 6), -20, 20)),
            tilt_x_deg=float(np.clip(rng.normal(0, 12), -35, 35)),
            tilt_y_deg=float(np.clip(rng.normal(0, 12), -35, 35)),
            focal_frac=float(rng.uniform(0.7, 1.1)),
            fill=float(rng.uniform(0.6, 0.92)),
            light_gradient=float(rng.uniform(0.0, 0.35)),
            vignette=float(rng.uniform(0.0, 0.3)),
            shadow=bool(rng.random() < 0.3),
            color_cast=tuple(float(c) for c in rng.normal(1.0, 0.02, 3)),
            blur_sigma=float(rng.uniform(0.0, 1.3)),
            motion_blur_px=int(rng.choice([0, 0, 0, 0, 3, 5, 7])),
            noise_sigma=float(rng.uniform(1.0, 6.0)),
            jpeg_quality=int(rng.integers(50, 96)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def _background(rng, h: int, w: int) -> np.ndarray:
    """A desk: a random flat colour with low-frequency texture."""
    base = rng.uniform(40, 200) * np.array(rng.choice(
        [[1.0, 1.0, 1.0], [0.75, 0.9, 1.1], [0.9, 0.95, 1.0], [1.1, 1.0, 0.85]]
    ))
    small = rng.normal(0, 1, (max(2, h // 60), max(2, w // 60))).astype(np.float32)
    texture = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * rng.uniform(0.02, 0.08)
    return np.clip(base * (1 + texture[..., None]), 0, 255).astype(np.float32)


def _rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in (rx_deg, ry_deg, rz_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def _paper_quad(rng, w: int, h: int, out_w: int, out_h: int, p: CameraParams) -> np.ndarray:
    """Project the paper's corners through a tilted pinhole camera (TL, TR, BR, BL).

    The paper (w x h, in sketch pixels) lies in the plane Z=0 centred on the
    origin; the camera looks at it from distance ``dist`` with focal length
    ``f`` and principal point at the photo centre.
    """
    f = p.focal_frac * max(out_w, out_h)
    R = _rotation(p.tilt_x_deg, p.tilt_y_deg, p.rotation_deg)
    corners3d = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], float)
    shift = rng.uniform(-1, 1, 2)
    for _ in range(60):
        # Distance at which the untilted paper would fill ``fill`` of the frame.
        dist = f * max(w / out_w, h / out_h) / p.fill
        offset = np.array([shift[0] * (1 - p.fill) * 0.4 * out_w, shift[1] * (1 - p.fill) * 0.4 * out_h]) * dist / f
        cam = corners3d @ R.T + [offset[0], offset[1], dist]
        if (cam[:, 2] <= 0.1 * dist).any():
            p.fill *= 0.95
            continue
        corners = np.column_stack([f * cam[:, 0] / cam[:, 2] + out_w / 2, f * cam[:, 1] / cam[:, 2] + out_h / 2])
        margin = 0.01 * min(out_w, out_h)
        if (corners.min(axis=0) >= margin).all() and (corners.max(axis=0) <= [out_w - margin, out_h - margin]).all():
            return corners.astype(np.float32)
        p.fill *= 0.95  # too big for the frame after tilting; move the camera back
    raise RuntimeError("could not fit the paper in the frame")


def photograph(
    sketch: np.ndarray,
    rng: np.random.Generator,
    params: CameraParams | None = None,
    long_side_px: int | None = None,
) -> tuple[np.ndarray, np.ndarray, CameraParams]:
    """Return (photo BGR uint8, H mapping sketch px -> photo px, params used)."""
    p = params or CameraParams.sample(rng)
    h, w = sketch.shape[:2]
    long_side = long_side_px or int(rng.integers(960, 1601))
    short_side = int(round(long_side * 3 / 4))
    out_w, out_h = (long_side, short_side) if w >= h else (short_side, long_side)

    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = _paper_quad(rng, w, h, out_w, out_h, p)
    H = cv2.getPerspectiveTransform(src, dst)

    paper = cv2.warpPerspective(sketch.astype(np.float32), H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    mask = mask[..., None]

    photo = _background(rng, out_h, out_w)
    # Soft drop shadow under the paper.
    drop = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2.0, 0.01 * long_side))
    if drop.ndim == 2:
        drop = drop[..., None]
    shift = np.float32([[1, 0, 0.004 * long_side], [0, 1, 0.006 * long_side]])
    drop = cv2.warpAffine(drop, shift, (out_w, out_h))[..., None]
    photo *= 1 - 0.35 * drop
    photo = photo * (1 - mask) + paper * mask

    # Lighting: linear gradient, vignette, optional soft shadow (e.g. the phone/hand).
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    xn, yn = xx / out_w - 0.5, yy / out_h - 0.5
    phi = rng.uniform(0, 2 * math.pi)
    light = 1 + p.light_gradient * (xn * math.cos(phi) + yn * math.sin(phi))
    light *= 1 - p.vignette * (xn**2 + yn**2) * 2
    if p.shadow:
        sh = np.zeros((out_h, out_w), np.float32)
        center = (int(rng.uniform(0, out_w)), int(rng.uniform(0, out_h)))
        axes = (int(rng.uniform(0.2, 0.6) * out_w), int(rng.uniform(0.15, 0.4) * out_h))
        cv2.ellipse(sh, center, axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), sigmaX=0.08 * long_side)
        light *= 1 - rng.uniform(0.15, 0.4) * sh
    photo *= light[..., None] * np.array(p.color_cast, np.float32)

    # Optics and sensor.
    if p.blur_sigma > 0.2:
        photo = cv2.GaussianBlur(photo, (0, 0), sigmaX=p.blur_sigma)
    if p.motion_blur_px:
        k = np.zeros((p.motion_blur_px, p.motion_blur_px), np.float32)
        k[p.motion_blur_px // 2, :] = 1.0 / p.motion_blur_px
        center = (p.motion_blur_px / 2 - 0.5, p.motion_blur_px / 2 - 0.5)
        rot = cv2.getRotationMatrix2D(center, rng.uniform(0, 180), 1.0)
        k = cv2.warpAffine(k, rot, k.shape[::-1])
        photo = cv2.filter2D(photo, -1, k / max(k.sum(), 1e-6))
    photo += rng.normal(0, p.noise_sigma, photo.shape).astype(np.float32)
    photo = np.clip(photo, 0, 255).astype(np.uint8)

    ok, buf = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
    photo = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return photo, H, p


def project(H: np.ndarray, pts_px: np.ndarray) -> np.ndarray:
    """Apply homography H to an (N, 2) array of pixel coordinates."""
    pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)
