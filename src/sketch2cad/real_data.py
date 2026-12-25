"""Real photos of hand-drawn sketches, their ground-truth DXFs, and the tools to label them.

Layout (everything under ``data/real/`` is git-ignored: the photos are private)::

    data/real/index.json            list of entries (see ``Entry``)
    data/real/<id>/photo_1.jpg ...  the photos of ONE sketch
    data/real/<id>/draft.dxf        what ``convert`` made from the photo (a starting point to correct)
    data/real/<id>/draft_check.jpg  the draft drawn over the rectified photo
    data/real/<id>/truth.dxf        the corrected drawing = ground truth (you create this)
    data/real/<id>/truth_overlay.jpg  truth drawn over the rectified photo, to eyeball mistakes

Commands::

    python -m sketch2cad.real_data add photo1.jpg photo2.jpg --id s001 --width-mm 200 --height-mm 120
    python -m sketch2cad.real_data brief --n 30 --out data/real/briefs
    python -m sketch2cad.real_data add photo.jpg --id s001 --brief b007
    python -m sketch2cad.real_data validate [ID]
    python -m sketch2cad.real_data list
    python -m sketch2cad.real_data stats

Method of the overlay
---------------------
The photo is rectified with the normal preprocessing (page corners -> flat page). A DXF is in mm and
knows nothing about the page, so a similarity transform (uniform scale, rotation, translation; no
mirroring) from the DXF's coordinates to rectified page pixels is fitted: the DXF's cut outline is
sampled densely and the transform minimises the mean (truncated) distance from those samples to the
nearest ink pixel. The fit is started from several guesses (the scale and rotation the draft was
built with, the four 90 degree turns, the ink's centre) and refined with Nelder-Mead. The fit residual
is reported: a large one means the DXF does not match the drawing (or the photo could not be read).
Only a similarity is fitted, so a wrong dimension shows up as a visible mismatch, which is the point.

For the loader used by benchmarks see ``load_index`` and ``load_truth``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .convert import _read_image, convert_detailed
from .dxf_import import DxfImportError, load_dxf
from .geometry import Arc, FlatPattern, Line, Loop
from .preprocess import PaperNotFound, preprocess
from .reconstruct import ReconstructOptions

DEFAULT_ROOT = Path("data/real")
INDEX_NAME = "index.json"
STATUSES = ("draft", "labelled", "verified", "mismatch")  # "mismatch": drawn differently from its brief card
SPLITS = ("dev", "test")
PENS = ("pencil", "pen", "marker", "other")
PAPERS = ("plain", "graph", "lined", "other")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_PHOTO_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class RealDataError(ValueError):
    """The index or an entry is invalid, or an operation cannot be done. The message says how to fix it."""


# --------------------------------------------------------------------------- #
# Index entries
# --------------------------------------------------------------------------- #


@dataclass
class Entry:
    """One sketch. Paths are relative to the data root (e.g. ``s001/photo_1.jpg``)."""

    id: str
    photos: list[str]
    truth: str  # path of the ground-truth DXF; may not exist yet while status is "draft"
    thickness: float  # sheet thickness in mm
    pen: str  # one of PENS
    paper: str  # one of PAPERS
    has_dimensions: bool  # dimensions / notes written on the sketch
    notes: str = ""
    status: str = "draft"  # one of STATUSES
    drawn_by: str | None = None  # free text, optional
    brief: str | None = None  # id of the printed card this was drawn from (e.g. "b007"), if any
    split: str = "dev"  # "dev" (tune and look freely) or "test" (final test only); fixed at registration
    accepted_by_user: bool = False  # a person looked at the overlay and confirmed "same part as the card" (--accept-card)
    accept_reason: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["drawn_by"] is None:
            del d["drawn_by"]
        if d["brief"] is None:
            del d["brief"]
        if not d["accepted_by_user"]:
            del d["accepted_by_user"]
        if d["accept_reason"] is None:
            del d["accept_reason"]
        return d

    @property
    def folder(self) -> str:
        return self.id


_REQUIRED = {
    "id": str, "photos": list, "truth": str, "thickness": (int, float), "pen": str, "paper": str,
    "has_dimensions": bool, "notes": str, "status": str,
}


def validate_entry_dict(d: object, where: str = "entry") -> list[str]:
    """Return a list of problems with one raw index entry (empty = fine)."""
    if not isinstance(d, dict):
        return [f"{where}: must be an object, got {type(d).__name__}"]
    name = f"{where} '{d['id']}'" if isinstance(d.get("id"), str) else where
    problems: list[str] = []
    for key, typ in _REQUIRED.items():
        if key not in d:
            problems.append(f"{name}: missing field '{key}'")
        elif (isinstance(d[key], bool) and typ is not bool) or not isinstance(d[key], typ):
            problems.append(f"{name}: '{key}' must be {_type_name(typ)}, got {type(d[key]).__name__}")
    extra = set(d) - set(_REQUIRED) - {"drawn_by", "brief", "split", "accepted_by_user", "accept_reason"}
    if extra:
        problems.append(f"{name}: unknown field(s) {sorted(extra)}")
    if problems:
        return problems
    if not _ID_RE.match(d["id"]):
        problems.append(f"{name}: id must be letters, digits, '-' or '_' and start with a letter or digit")
    if not d["photos"] or not all(isinstance(p, str) and p for p in d["photos"]):
        problems.append(f"{name}: 'photos' must be a non-empty list of file paths")
    if not d["thickness"] > 0:
        problems.append(f"{name}: thickness must be > 0 mm")
    if d["pen"] not in PENS:
        problems.append(f"{name}: pen must be one of {list(PENS)}, got {d['pen']!r}")
    if d["paper"] not in PAPERS:
        problems.append(f"{name}: paper must be one of {list(PAPERS)}, got {d['paper']!r}")
    if d["status"] not in STATUSES:
        problems.append(f"{name}: status must be one of {list(STATUSES)}, got {d['status']!r}")
    if "drawn_by" in d and d["drawn_by"] is not None and not isinstance(d["drawn_by"], str):
        problems.append(f"{name}: 'drawn_by' must be text or null")
    if "brief" in d and d["brief"] is not None and not (isinstance(d["brief"], str) and d["brief"]):
        problems.append(f"{name}: 'brief' must be a card id like 'b007' or null")
    if "accepted_by_user" in d and not isinstance(d["accepted_by_user"], bool):
        problems.append(f"{name}: 'accepted_by_user' must be true or false")
    if "accept_reason" in d and d["accept_reason"] is not None and not isinstance(d["accept_reason"], str):
        problems.append(f"{name}: 'accept_reason' must be text or null")
    if "split" in d and d["split"] not in SPLITS:
        problems.append(f"{name}: split must be one of {list(SPLITS)}, got {d['split']!r}")
    return problems


def assign_split(sketch_id: str) -> str:
    """Deterministic dev/test split from the id alone: about 1 in 3 sketches is "test".

    Decided when a sketch is registered and then stored in index.json, so it never changes. Entries of an
    older index without the field get the value this function gives (the same one they would have got).
    """
    h = int.from_bytes(hashlib.sha256(sketch_id.encode("utf-8")).digest()[:4], "big")
    return "test" if h % 3 == 0 else "dev"


def _type_name(typ) -> str:
    if isinstance(typ, tuple):
        return " or ".join(t.__name__ for t in typ)
    return typ.__name__


def entry_from_dict(d: dict) -> Entry:
    problems = validate_entry_dict(d)
    if problems:
        raise RealDataError("; ".join(problems))
    return Entry(id=d["id"], photos=list(d["photos"]), truth=d["truth"], thickness=float(d["thickness"]),
                 pen=d["pen"], paper=d["paper"], has_dimensions=d["has_dimensions"], notes=d["notes"],
                 status=d["status"], drawn_by=d.get("drawn_by"), brief=d.get("brief"),
                 accepted_by_user=bool(d.get("accepted_by_user", False)), accept_reason=d.get("accept_reason"),
                 split=d.get("split") or assign_split(d["id"]))


def index_path(root: str | Path = DEFAULT_ROOT) -> Path:
    return Path(root) / INDEX_NAME


def check_real_split(split: str | None, final_test: bool) -> None:
    """Refuse the real "test" split unless a final test was explicitly requested (like ``evalset.check_seed``)."""
    if split not in (None, *SPLITS):
        raise RealDataError(f"split must be one of {list(SPLITS)} (or None for every entry), got {split!r}")
    if split == "test" and not final_test:
        raise RealDataError("the real 'test' split is for the final test only (milestones, logged in "
                            "docs/EVALUATION_LOG.md): pass final_test=True / --final-test. For tuning use split='dev'.")
    if final_test and split != "test":
        raise RealDataError("final_test is only meaningful with split='test'")


def load_index(root: str | Path = DEFAULT_ROOT, *, check_files: bool = False, split: str | None = None,
               final_test: bool = False) -> list[Entry]:
    """Read and validate ``<root>/index.json``. A missing index is an empty list.

    ``split`` keeps only "dev" or "test" entries; None returns all (for bookkeeping such as ``list`` and
    ``validate``; anything that tunes or scores must pass split="dev"). split="test" is refused unless
    ``final_test=True``.

    All problems found are reported together in one ``RealDataError``. With ``check_files`` the photos
    must exist, and the truth file must exist for labelled / verified entries.
    """
    check_real_split(split, final_test)
    path = index_path(root)
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RealDataError(f"{path} is not valid JSON ({e}); fix it by hand or restore a backup") from e
    if not isinstance(raw, list):
        raise RealDataError(f"{path} must contain a JSON list of entries")
    problems: list[str] = []
    ids: set[str] = set()
    for i, d in enumerate(raw):
        problems += validate_entry_dict(d, f"entry #{i}")
        if isinstance(d, dict) and isinstance(d.get("id"), str):
            if d["id"] in ids:
                problems.append(f"entry '{d['id']}': duplicate id")
            ids.add(d["id"])
    if problems:
        raise RealDataError(f"{path} has problems:\n  " + "\n  ".join(problems))
    entries = [entry_from_dict(d) for d in raw]
    if split is not None:
        entries = [e for e in entries if e.split == split]
    if check_files:
        for e in entries:
            for p in e.photos:
                if not (Path(root) / p).is_file():
                    problems.append(f"entry '{e.id}': photo {p} is missing")
            if e.status != "draft" and not (Path(root) / e.truth).is_file():
                problems.append(f"entry '{e.id}': status is {e.status!r} but {e.truth} is missing")
        if problems:
            raise RealDataError(f"{path} refers to missing files:\n  " + "\n  ".join(problems))
    return entries


def save_index(entries: list[Entry], root: str | Path = DEFAULT_ROOT) -> None:
    path = index_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([e.to_dict() for e in entries], indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_truth(entry: Entry, root: str | Path = DEFAULT_ROOT) -> FlatPattern:
    """The ground-truth pattern of an entry (raises if the DXF is missing or unusable)."""
    path = Path(root) / entry.truth
    if not path.is_file():
        raise RealDataError(f"{entry.id}: {entry.truth} does not exist yet")
    return _load_pattern(path, entry.thickness)[0]


def _load_pattern(path: Path, thickness: float) -> tuple[FlatPattern, list[str]]:
    try:
        res = load_dxf(path)
    except (DxfImportError, OSError) as e:
        raise RealDataError(f"{path.name} cannot be read as a flat pattern ({e}). Save it as a DXF "
                            "(R2010 or later, ASCII) from your CAD program") from e
    except ValueError as e:
        if "no thickness available" not in str(e):
            raise RealDataError(f"{path.name} cannot be read as a flat pattern: {e}") from e
        try:
            res = load_dxf(path, thickness=thickness)
        except (DxfImportError, ValueError, OSError) as e2:
            raise RealDataError(f"{path.name} cannot be read as a flat pattern: {e2}") from e2
        res.warnings.insert(0, f"the DXF has no thickness stored (a CAD program dropped it): used {thickness:g} mm "
                               "from the index")
    return res.pattern, res.warnings


# --------------------------------------------------------------------------- #
# Describing a pattern
# --------------------------------------------------------------------------- #


def shape_family(p: FlatPattern) -> str:
    """Coarse outline class: rectangle, rounded/chamfered rectangle, L-shape, notched/T/U shape, complex.

    Counted from the boundary's corners (arc ends excluded): a rectangle has no reflex corner, an L has
    one, T / U / notched / tabbed shapes have two, anything with more is "complex".
    """
    segs = p.boundary.segments
    lines = [s for s in segs if isinstance(s, Line)]
    arcs = [s for s in segs if isinstance(s, Arc)]
    poly = np.array([[q.x, q.y] for q in p.boundary.ordered_points(arc_samples=8)])
    area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
    sign = 1.0 if area >= 0 else -1.0  # +1 = counter-clockwise
    # reflex corners between consecutive straight pieces (arc joins are smooth, so not counted)
    n = len(segs)
    reflex = 0
    for i in range(n):
        a, b = segs[i], segs[(i + 1) % n]
        if isinstance(a, Line) and isinstance(b, Line):
            v1 = (a.end.x - a.start.x, a.end.y - a.start.y)
            v2 = (b.end.x - b.start.x, b.end.y - b.start.y)
            if sign * (v1[0] * v2[1] - v1[1] * v2[0]) < -1e-9:  # turning against the winding = reflex
                reflex += 1
    if reflex == 0:
        if not arcs and len(lines) == 4:
            return "rectangle"
        return "rounded rectangle" if arcs and not [s for s in lines if _slanted(s)] else "chamfered rectangle"
    if reflex == 1:
        return "L-shape"
    if reflex <= 4:
        return "notched / T / U"
    return "complex"


def _slanted(s: Line) -> bool:
    dx, dy = abs(s.end.x - s.start.x), abs(s.end.y - s.start.y)
    return min(dx, dy) > 1e-6 * max(dx, dy, 1.0)


def describe(p: FlatPattern) -> dict:
    """Dimensions and feature counts of a pattern."""
    pts = p.boundary.ordered_points(arc_samples=32)
    xs, ys = [q.x for q in pts], [q.y for q in pts]
    return {
        "width_mm": max(xs) - min(xs),
        "height_mm": max(ys) - min(ys),
        "family": shape_family(p),
        "holes": len(p.holes),
        "cutouts": len(p.cutouts),
        "bends": len(p.bends),
        "arcs": sum(isinstance(s, Arc) for s in p.boundary.segments),
        "thickness": p.thickness,
    }


# --------------------------------------------------------------------------- #
# Overlay: fit a similarity from DXF mm to rectified page px
# --------------------------------------------------------------------------- #


def _loop_points(loop: Loop) -> np.ndarray:
    pts = loop.ordered_points(arc_samples=24)
    a = np.array([[q.x, q.y] for q in pts], float)
    return np.vstack([a, a[:1]])


def _circle_points(cx: float, cy: float, r: float, n: int = 48) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n + 1)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def pattern_polylines(p: FlatPattern) -> dict[str, list[np.ndarray]]:
    """The pattern as mm polylines: ``cut`` (outline, cutouts, holes) and ``bend``."""
    cut = [_loop_points(p.boundary)] + [_loop_points(c) for c in p.cutouts]
    cut += [_circle_points(h.center.x, h.center.y, h.radius) for h in p.holes]
    bend = [np.array([[b.start.x, b.start.y], [b.end.x, b.end.y]], float) for b in p.bends]
    return {"cut": cut, "bend": bend}


def _densify(poly: np.ndarray, step: float) -> np.ndarray:
    out = []
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(n) / n)[:, None])
    out.append(poly[-1:])
    return np.vstack(out)


@dataclass
class Alignment:
    """px = scale * R(theta) @ A @ (x, -y) + t  (the -y turns y-up mm into y-down pixels).

    ``A = [[1, shear], [0, aspect]]`` is identity for a similarity (the default). A card-drawn sketch is fitted with a
    bounded affine (``ASPECT_LIMITS``, ``MAX_SHEAR``): people copy roughly, they do not trace.
    """

    scale: float  # px per mm
    theta: float  # radians
    tx: float
    ty: float
    residual_px: float = 0.0  # median distance of the outline to the nearest ink pixel
    inlier_frac: float = 0.0  # share of the outline within a few stroke widths of ink
    aspect: float = 1.0  # y scale relative to x scale (in the part's own frame)
    shear: float = 0.0

    def apply(self, pts_mm: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.theta), math.sin(self.theta)
        v = -pts_mm[:, 1] * self.aspect
        x, y = pts_mm[:, 0] + self.shear * v, v
        return np.column_stack([self.scale * (c * x - s * y) + self.tx, self.scale * (s * x + c * y) + self.ty])

    @property
    def residual_mm(self) -> float:
        return self.residual_px / self.scale if self.scale else float("inf")


def _sample_dt(dt: np.ndarray, px: np.ndarray, cap: float) -> np.ndarray:
    h, w = dt.shape
    x = px[:, 0].astype(np.float32)
    y = px[:, 1].astype(np.float32)
    v = cv2.remap(dt, x.reshape(-1, 1), y.reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                  borderValue=cap).ravel()
    return np.minimum(v, cap)


def clean_ink(mask: np.ndarray) -> np.ndarray:
    """Drop what is not drawing: components touching the page border (spiral binding, page edge, table) and
    small solid blobs (punched holes, stains). Drawn strokes are thin, so their bounding boxes are mostly empty."""
    h, w = mask.shape[:2]
    on = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    m = 0.02 * max(h, w)
    keep = np.ones(n, bool)
    keep[0] = False
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        touches = x < m or y < m or x + cw > w - m or y + ch > h - m
        solid = area >= 150 and area / float(cw * ch) >= 0.4 and max(cw, ch) <= 0.08 * max(h, w)
        if touches or solid:
            keep[i] = False
    out = keep[lab]
    return (out * 255).astype(np.uint8) if out.any() else mask


def fit_alignment(pattern: FlatPattern, ink_mask: np.ndarray, *, px_per_mm: float | None = None,
                  rotation_deg: float | None = None, search: bool = False) -> Alignment:
    """Best-fit similarity from the pattern (mm) to the ink mask (page px). See the module docstring.

    ``search``: do not trust ``px_per_mm`` / ``rotation_deg`` (a draft can be wrong). Clean the mask of binding
    and punched holes, then scan all 4 right-angle rotations and a range of scales (the part fills 30-98 % of the
    page) over every translation by correlating the outline with the ink distance map, and refine the best few
    together with the draft's guess. Mirroring is never tried: a mirror image of a part is not what was drawn.
    """
    if search:
        ink_mask = clean_ink(ink_mask)
    h, w = ink_mask.shape[:2]
    dt = cv2.distanceTransform((ink_mask == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    pts = np.vstack([_densify(c, 1.5) for c in pattern_polylines(pattern)["cut"]])
    if len(pts) > 3000:
        pts = pts[:: int(math.ceil(len(pts) / 3000))]
    centre_mm = pts.mean(axis=0)
    ys, xs = np.nonzero(ink_mask)
    if xs.size == 0:
        raise RealDataError("no ink found on the rectified page: cannot align the drawing")
    ink_c = np.array([xs.mean(), ys.mean()])
    ink_box_c = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])
    ink_w, ink_h = float(np.ptp(xs)) + 1, float(np.ptp(ys)) + 1
    ext = np.ptp(pts, axis=0) + 1e-6

    # Backward term: ink pixels should lie near the drawing too (stops a small copy sitting on any stroke).
    allpts = np.vstack([_densify(c, 1.5) for c in pattern_polylines(pattern)["cut"] + pattern_polylines(pattern)["bend"]])
    if len(allpts) > 4000:
        allpts = allpts[:: int(math.ceil(len(allpts) / 4000))]
    ink_xy = np.column_stack([xs, ys]).astype(np.float64)
    if len(ink_xy) > 1500:
        ink_xy = ink_xy[np.random.default_rng(0).choice(len(ink_xy), 1500, replace=False)]
    # the part cannot be much bigger than the ink, nor tiny compared with it (see cost)

    def make(params) -> Alignment:
        s, th, tx, ty = params[:4]
        if len(params) > 4:
            return Alignment(abs(s), th, tx, ty, aspect=float(np.clip(math.exp(params[4]), *ASPECT_LIMITS)),
                             shear=float(np.clip(params[5], -MAX_SHEAR, MAX_SHEAR)))
        return Alignment(abs(s), th, tx, ty)

    def box_scale(th: float) -> float:
        swap = abs(math.sin(th)) > 0.7
        return min(ink_w / (ext[1] if swap else ext[0]), ink_h / (ext[0] if swap else ext[1]))

    def cost(params, cap: float) -> float:
        a = make(params)
        sb = box_scale(a.theta)
        if not (0.3 * sb <= a.scale <= 1.15 * sb):
            return cap * (1.0 + abs(math.log(a.scale / sb)))
        fwd = float(_sample_dt(dt, a.apply(pts), cap).mean())
        d, _ = cKDTree(a.apply(allpts)).query(ink_xy)
        return fwd + 0.5 * float(np.minimum(d, cap).mean())

    def start_for(a0: Alignment, c_px: np.ndarray) -> list[float]:
        # put the pattern's centroid on c_px
        probe = Alignment(a0.scale, a0.theta, 0.0, 0.0).apply(centre_mm[None, :])[0]
        return [a0.scale, a0.theta, c_px[0] - probe[0], c_px[1] - probe[1]]

    thetas = [k * math.pi / 2 for k in range(4)]
    if rotation_deg is not None:
        thetas += [math.radians(rotation_deg) + k * math.pi / 2 for k in range(4)]
    cands = []
    for th in thetas:
        s_box = box_scale(th)
        scales = [s_box * f for f in (0.45, 0.6, 0.75, 0.9, 1.0)]
        if px_per_mm:
            scales += [px_per_mm * f for f in (0.9, 1.0, 1.1)]  # the draft's scale, if it was right
        for s in scales:
            for c_px in (ink_c, ink_box_c):
                p0 = start_for(Alignment(s, th, 0, 0), c_px)
                cands.append((cost(p0, 80.0), p0))
    if search:
        cands += _coarse_candidates(pattern, dt, h, w, ext, cost)
    cands.sort(key=lambda t: t[0])
    best = None
    seen: set[tuple] = set()
    n_runs = 0
    for _, p0 in cands:
        if n_runs >= (8 if search else 6):
            break
        key = (round(p0[1] / (math.pi / 8)), round(math.log(p0[0]) / 0.2), round(p0[2] / 60), round(p0[3] / 60))
        if key in seen:
            continue
        seen.add(key)
        n_runs += 1
        x = np.array(p0)
        for cap in (80.0, 40.0, 20.0):
            r = minimize(cost, x, args=(cap,), method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 600,
                                  "initial_simplex": _simplex(x)})
            x = r.x
        c = cost(x, 20.0)
        if best is None or c < best[0]:
            best = (c, x)
    x = best[1]
    if search:  # bounded affine refinement: same part, drawn a little stretched or skewed
        x = np.concatenate([x, [0.0, 0.0]])
        for cap, k in ((20.0, 1.0), (10.0, 0.5)):
            steps = np.array([0.03 * x[0], 0.02, 8.0, 8.0, 0.06, 0.04]) * k
            sim = [x] + [x + np.eye(6)[i] * steps[i] for i in range(6)]
            r = minimize(cost, x, args=(cap,), method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 900, "initial_simplex": np.array(sim)})
            x = r.x
    a = make(x)
    d = _sample_dt(dt, a.apply(pts), 1e6)
    stroke = max(2.0, 0.003 * max(h, w))
    a.residual_px = float(np.median(d))
    a.inlier_frac = float(np.mean(d < 2 * stroke))
    return a


def _coarse_candidates(pattern: FlatPattern, dt: np.ndarray, h: int, w: int, ext: np.ndarray, cost,
                       keep: int = 16) -> list[tuple[float, list[float]]]:
    """Exhaustive start points: 4 rotations x geometric scales x all translations (template correlation)."""
    dtc = np.minimum(dt, 30.0).astype(np.float32)
    polys = pattern_polylines(pattern)["cut"]
    ext_max = float(max(ext))
    lo, hi = 0.3 * min(h, w), 0.98 * max(h, w)
    out: list[tuple[float, float, list[float]]] = []
    for k in range(4):
        th = k * math.pi / 2
        for s in np.geomspace(lo / ext_max, hi / ext_max, 14):
            a0 = Alignment(float(s), th, 0.0, 0.0)
            tp = [a0.apply(p) for p in polys]
            allp = np.vstack(tp)
            mn = allp.min(axis=0)
            tw, tho = (int(math.ceil(v)) + 3 for v in (allp.max(axis=0) - mn))
            if tw >= w or tho >= h:
                continue
            tpl = np.zeros((tho, tw), np.uint8)
            for p in tp:
                cv2.polylines(tpl, [np.round(p - mn + 1).astype(np.int32)], False, 1, 1)
            n = float(tpl.sum())
            if n < 10:
                continue
            res = cv2.matchTemplate(dtc, tpl.astype(np.float32), cv2.TM_CCORR) / n
            _, _, (x0, y0), _ = cv2.minMaxLoc(-res)  # location of the smallest mean distance
            out.append((float(res[y0, x0]), 0.0, [float(s), th, x0 + mn[0] * -1 + 1.0, y0 + mn[1] * -1 + 1.0]))
    out.sort(key=lambda t: t[0])
    return [(cost(p0, 80.0), p0) for _, _, p0 in out[:keep]]


def _simplex(x: np.ndarray) -> np.ndarray:
    steps = np.array([0.03 * x[0], 0.02, 8.0, 8.0])
    sim = [x]
    for i in range(4):
        y = x.copy()
        y[i] += steps[i]
        sim.append(y)
    return np.array(sim)


def draw_overlay(page: np.ndarray, pattern: FlatPattern, a: Alignment, label: str = "") -> np.ndarray:
    """Pattern drawn over the (faded) rectified page: cut lines red, bends green, with a caption."""
    img = cv2.addWeighted(page, 0.55, np.full_like(page, 255), 0.45, 0)
    polys = pattern_polylines(pattern)
    for color, key, thick in (((0, 0, 230), "cut", 2), ((0, 150, 0), "bend", 2)):
        for poly in polys[key]:
            pts = np.round(a.apply(poly) * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, color, thick, cv2.LINE_AA, shift=4)
    cap = f"{label}  fit: median gap {a.residual_mm:.1f} mm, {100 * a.inlier_frac:.0f}% of outline on ink"
    if a.aspect != 1.0 or a.shear != 0.0:
        cap += f", aspect x{a.aspect:.2f}, shear {a.shear:+.2f}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (255, 255, 255), -1)
    cv2.putText(img, cap, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "red = cut, green = bend", (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 160), 1, cv2.LINE_AA)
    return img


def _write_jpg(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RealDataError(f"could not encode {path.name}")
    buf.tofile(str(path))


def write_overlay(photo: Path, pattern: FlatPattern, out: Path, label: str, *, px_per_mm: float | None = None,
                  rotation_deg: float | None = None, search: bool = False) -> Alignment:
    """Rectify the photo, fit the pattern onto it and write the overlay JPEG. Returns the alignment."""
    pre = preprocess(_read_image(photo))
    a = fit_alignment(pattern, pre.mask, px_per_mm=px_per_mm, rotation_deg=rotation_deg, search=search)
    _write_jpg(out, draw_overlay(pre.page, pattern, a, label))
    return a


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

DRAFT_META = "draft_meta.json"
BRIEFS_DIR = "briefs"  # under the data root
# A card-drawn sketch is "labelled" only if the outline lines up with the drawing: at least this share of it
# lies on ink and its median gap to the ink is small. Measured on synthetic photos: the right card gives 0.84-1.0 on
# ink with a gap of 0.0 mm; a wrong card gives 0.44-0.64 and a gap of 6-7 mm (hand drawings will be looser; adjust
# these if good drawings get "mismatch").
BRIEF_MIN_ON_INK = 0.6
BRIEF_MIN_GAP_MM = 3.0
ASPECT_LIMITS = (0.80, 1.25)  # card sketches: how much taller/wider than the card the drawing may be
MAX_SHEAR = 0.10
BRIEF_GAP_FRAC = 0.03  # of the part's longer side


def add_sketch(root: str | Path, photos: list[str | Path], sketch_id: str, *, width_mm: float | None = None,
               height_mm: float | None = None, thickness: float = 1.0, pen: str = "pen", paper: str = "plain",
               has_dimensions: bool = True, notes: str = "", drawn_by: str | None = None,
               brief: str | None = None, briefs_dir: str | Path | None = None, accept_card: bool = False,
               log=print) -> Entry:
    """Copy photos into ``<root>/<id>/``, make a draft DXF from the first readable one and index the sketch.

    With ``brief`` ("b007"): the sketch was drawn from that printed card (see ``make_briefs``), so its
    ``truth.dxf`` is copied in from the card, thickness / size / dimensions come from the card, and the truth
    is validated against the photo straight away (status "labelled" if it lines up, else "mismatch").
    """
    root = Path(root)
    bdir = None
    if accept_card and not brief:
        raise RealDataError("--accept-card only applies to a sketch drawn from a card: give --brief bNNN")
    if brief:
        bdir = Path(briefs_dir) if briefs_dir else root / BRIEFS_DIR
        bdir = bdir / brief
        if not _ID_RE.match(brief) or not (bdir / "truth.dxf").is_file() or not (bdir / "brief.json").is_file():
            raise RealDataError(f"brief '{brief}' not found in {bdir.parent} (make cards with: brief --n 30)")
        info = json.loads((bdir / "brief.json").read_text(encoding="utf-8"))
        thickness = float(info["thickness"])
        has_dimensions = bool(info["has_dimensions"])
        width_mm = width_mm or float(info["width_mm"])
        height_mm = height_mm or float(info["height_mm"])
        notes = notes or f"drawn from card {brief}"
    entries = load_index(root)
    if any(e.id == sketch_id for e in entries):
        raise RealDataError(f"id '{sketch_id}' is already in the index; pick another id")
    new = {"id": sketch_id, "photos": [f"{sketch_id}/photo_{i + 1}.jpg" for i in range(len(photos))],
           "truth": f"{sketch_id}/truth.dxf", "thickness": thickness, "pen": pen, "paper": paper,
           "has_dimensions": has_dimensions, "notes": notes, "status": "draft"}
    if drawn_by:
        new["drawn_by"] = drawn_by
    if brief:
        new["brief"] = brief
    new["split"] = assign_split(sketch_id)
    problems = validate_entry_dict(new)
    if not photos:
        problems.append("give at least one photo")
    for p in photos:
        if not Path(p).is_file():
            problems.append(f"photo not found: {p}")
        elif Path(p).suffix.lower() not in _PHOTO_EXT:
            problems.append(f"{p}: not an image file type ({', '.join(sorted(_PHOTO_EXT))})")
    if problems:
        raise RealDataError("; ".join(problems))
    folder = root / sketch_id
    if folder.exists():
        raise RealDataError(f"{folder} already exists but '{sketch_id}' is not in the index; move it away or pick another id")

    folder.mkdir(parents=True)
    try:
        names = []
        for i, src in enumerate(photos):
            img = _read_image(Path(src))
            dst = folder / f"photo_{i + 1}.jpg"
            if Path(src).suffix.lower() in (".jpg", ".jpeg"):
                shutil.copyfile(src, dst)  # keep the original bytes (EXIF etc.)
            else:
                _write_jpg(dst, img)
            names.append(dst.name)
        entry = entry_from_dict({**new, "photos": [f"{sketch_id}/{n}" for n in names]})

        opts = ReconstructOptions(width_mm=width_mm, height_mm=height_mm, thickness=thickness)
        made = False
        with tempfile.TemporaryDirectory() as tmp:
            for n in names:
                try:
                    r = convert_detailed(folder / n, opts, tmp)
                except (PaperNotFound, FileNotFoundError) as e:
                    log(f"warning: {n}: could not use this photo ({e})")
                    continue
                if r.pattern is None:
                    log(f"warning: {n}: no draft could be built ({'; '.join(r.warnings)})")
                    continue
                shutil.copyfile(r.out / "part.dxf", folder / "draft.dxf")
                a = fit_alignment(r.pattern, r.pre.mask, px_per_mm=r.rec.px_per_mm, rotation_deg=r.rec.rotation_deg)
                _write_jpg(folder / "draft_check.jpg", draw_overlay(r.pre.page, r.pattern, a, "DRAFT"))
                (folder / DRAFT_META).write_text(json.dumps(
                    {"photo": n, "px_per_mm": r.rec.px_per_mm, "rotation_deg": r.rec.rotation_deg}, indent=2) + "\n",
                    encoding="utf-8")
                for w in r.warnings:
                    log(f"warning: {w}")
                made = True
                break
        if bdir is not None:
            shutil.copyfile(bdir / "truth.dxf", folder / "truth.dxf")
        if not made:
            log("No draft DXF could be made. The photos are saved: either retake the photo (see docs/real_data.md) or "
                f"draw {entry.truth} from scratch in your CAD program using the layers CUT / BEND_UP / BEND_DOWN / BEND_NOTES.")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    save_index(entries + [entry], root)
    if bdir is not None:
        rep = validate_ids(root, [sketch_id], accept_card=accept_card)[0]
        for line in _fmt_report(rep).splitlines():
            log(line)
        entry = next(e for e in load_index(root) if e.id == sketch_id)
        if entry.status == "mismatch":
            log(f"The drawing does not line up with card {brief} (see truth_overlay.jpg). You probably drew it "
                f"differently from the card: correct {root / sketch_id / 'truth.dxf'} as in docs/real_data.md "
                f"step 2 (or retake the photo), then run: validate {sketch_id}")
        elif entry.status == "draft":
            log("The page could not be read in the photos, so the truth could not be checked: retake the photo "
                f"(docs/real_data.md section 2), then run: validate {sketch_id}")
    return entry


@dataclass
class ValidationReport:
    id: str
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)
    alignment: Alignment | None = None


def validate_entry(root: str | Path, entry: Entry, *, write_overlays: bool = True) -> ValidationReport:
    """Check ``truth.dxf`` of one entry. Does not touch the index (see ``validate_ids``)."""
    root = Path(root)
    rep = ValidationReport(entry.id, False)
    truth = root / entry.truth
    if not truth.is_file():
        rep.errors.append(f"{entry.truth} does not exist yet: open draft.dxf in a CAD program, correct it and save it "
                          f"as {truth.name} in {truth.parent}")
        return rep
    try:
        pattern, warns = _load_pattern(truth, entry.thickness)
    except RealDataError as e:
        rep.errors.append(str(e))
        return rep
    rep.warnings += [w for w in warns if not w.startswith("validate:")]
    problems = pattern.validate()
    if problems:
        rep.errors += [f"not a valid flat pattern: {p}" for p in problems]
        return rep
    rep.info = describe(pattern)
    if abs(pattern.thickness - entry.thickness) > 1e-6:
        rep.warnings.append(f"thickness in the DXF ({pattern.thickness:g} mm) differs from the index "
                            f"({entry.thickness:g} mm)")
    if rep.info["bends"] == 0:
        rep.warnings.append("no bend lines in the truth (fine for a flat plate; otherwise they are on the wrong layer)")
    if not write_overlays:
        rep.ok = True
        return rep

    # which photo, and what we know about how the draft was built
    meta = {}
    mp = root / entry.id / DRAFT_META
    if mp.is_file():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    cand = [meta.get("photo")] if meta.get("photo") else []
    cand += [Path(p).name for p in entry.photos if Path(p).name not in cand]
    for name in cand:
        photo = root / entry.id / name
        if not photo.is_file():
            continue
        try:
            rep.alignment = write_overlay(photo, pattern, root / entry.id / "truth_overlay.jpg",
                                          f"TRUTH ({entry.id})", px_per_mm=meta.get("px_per_mm"),
                                          rotation_deg=meta.get("rotation_deg"), search=bool(entry.brief))
            break
        except PaperNotFound as e:
            rep.warnings.append(f"{name}: page not found, no overlay from this photo ({e})")
        except (FileNotFoundError, RealDataError) as e:
            rep.warnings.append(f"{name}: no overlay ({e})")
    else:
        rep.warnings.append("truth_overlay.jpg was not written (no usable photo)")
    a = rep.alignment
    if a is not None:
        rep.info["fit_gap_mm"] = a.residual_mm
        rep.info["fit_on_ink"] = a.inlier_frac
        if entry.brief:
            rep.info["fit_aspect"], rep.info["fit_shear"] = a.aspect, a.shear
        if a.inlier_frac < 0.5:
            rep.warnings.append(f"only {100 * a.inlier_frac:.0f}% of the outline lies on the drawn lines: open "
                                "truth_overlay.jpg and look for a wrong dimension, a missing feature or a shifted part")
    rep.ok = True
    return rep


def _brief_fit_ok(rep: ValidationReport) -> bool:
    """A card-drawn sketch lines up with its card's truth: most of the outline on ink and a small median gap."""
    a = rep.alignment
    if a is None:
        return False
    size = max(rep.info.get("width_mm", 0.0), rep.info.get("height_mm", 0.0))
    return a.inlier_frac >= BRIEF_MIN_ON_INK and a.residual_mm <= max(BRIEF_MIN_GAP_MM, BRIEF_GAP_FRAC * size)


def validate_ids(root: str | Path, ids: list[str] | None = None, *, mark_verified: bool = False,
                 accept_card: bool = False) -> list[ValidationReport]:
    """Validate the given entries (all that have a truth.dxf if None) and update their status."""
    root = Path(root)
    entries = load_index(root)
    by_id = {e.id: e for e in entries}
    if accept_card:
        if not ids:
            raise RealDataError("--accept-card needs an explicit sketch id (you confirm one overlay at a time)")
        for i in ids:
            if i in by_id and not by_id[i].brief:
                raise RealDataError(f"{i}: --accept-card only applies to sketches drawn from a card (no 'brief' "
                                    "recorded); fix truth.dxf instead")
    if ids:
        for i in ids:
            if i not in by_id:
                raise RealDataError(f"no entry with id '{i}' (see 'list')")
        todo = [by_id[i] for i in ids]
    else:
        todo = entries
    reports = []
    for e in todo:
        if not ids and not (root / e.truth).is_file():
            continue
        rep = validate_entry(root, e)
        reports.append(rep)
        if rep.ok and e.brief and "fit_aspect" in rep.info:
            tag = f"[card fit: aspect x{rep.info['fit_aspect']:.2f}, shear {rep.info['fit_shear']:+.2f}]"
            e.notes = (re.sub(r"\s*\[card fit:[^\]]*\]", "", e.notes) + " " + tag).strip()
        if rep.ok and accept_card:
            if rep.alignment is None:
                raise RealDataError(f"{e.id}: no overlay could be made, so there is nothing to accept; retake the photo")
            a = rep.alignment
            e.accepted_by_user = True
            e.accept_reason = (f"same part as card {e.brief}, drawn freely; automatic fit gap {a.residual_mm:.1f} mm, "
                               f"on-ink {a.inlier_frac:.2f}")
            if e.status != "verified":
                e.status = "labelled"
            rep.warnings.append(f"accepted by you: {e.accept_reason}")
        elif rep.ok and e.brief and e.accepted_by_user:
            if mark_verified:
                e.status = "verified"  # accepted earlier: re-validating keeps the status
        elif rep.ok:
            if e.brief and not _brief_fit_ok(rep):
                # drawn from a card, so the card's truth is only trusted if it lines up with the drawing
                if rep.alignment is not None:
                    e.status = "mismatch"
                    rep.warnings.append(f"the drawing differs from card {e.brief}: status is 'mismatch'; correct "
                                        "truth.dxf (the card is only a draft of what you drew) and validate again")
                elif e.status != "verified":
                    e.status = "draft"
            elif mark_verified:
                e.status = "verified"
            elif e.status in ("draft", "mismatch"):
                e.status = "labelled"
    save_index(entries, root)
    return reports


def _fmt_report(r: ValidationReport) -> str:
    lines = [f"{r.id}: {'OK' if r.ok else 'FAILED'}"]
    if r.info:
        i = r.info
        lines.append(f"  {i['family']}, {i['width_mm']:.1f} x {i['height_mm']:.1f} mm, thickness {i['thickness']:g} mm")
        lines.append(f"  holes {i['holes']}, cutouts {i['cutouts']}, bends {i['bends']}, boundary arcs {i['arcs']}")
        if "fit_gap_mm" in i:
            lines.append(f"  overlay fit: median gap {i['fit_gap_mm']:.1f} mm, {100 * i['fit_on_ink']:.0f}% of outline "
                         "on ink (see truth_overlay.jpg)")
        if "fit_aspect" in i:
            lines.append(f"  card fit: aspect change x{i['fit_aspect']:.2f}, shear {i['fit_shear']:+.2f}")
    lines += [f"  error: {e}" for e in r.errors]
    lines += [f"  warning: {w}" for w in r.warnings]
    return "\n".join(lines)


def _table(entries: list[Entry]) -> str:
    rows = [("id", "status", "split", "brief", "photos", "pen", "paper", "dims", "t(mm)", "drawn_by")]
    rows += [(e.id, e.status + ("*" if e.accepted_by_user else ""), e.split, e.brief or "", str(len(e.photos)), e.pen, e.paper, "yes" if e.has_dimensions else "no",
              f"{e.thickness:g}", e.drawn_by or "") for e in entries]
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)


def compute_stats(root: str | Path) -> dict:
    """Counts of entries by status, pen, paper, dimensions, and (for entries with a truth) by shape and feature."""
    root = Path(root)
    entries = load_index(root)
    from collections import Counter

    st = {"total": len(entries), "status": Counter(e.status for e in entries), "pen": Counter(e.pen for e in entries),
          "paper": Counter(e.paper for e in entries),
          "dimensions": Counter("with dimensions" if e.has_dimensions else "no dimensions" for e in entries),
          "family": Counter(), "features": Counter(), "unlabelled": 0, "unreadable": []}
    for e in entries:
        if not (root / e.truth).is_file():
            st["unlabelled"] += 1
            continue
        try:
            p = load_truth(e, root)
        except RealDataError:
            st["unreadable"].append(e.id)
            continue
        st["family"][shape_family(p)] += 1
        for name, n in (("holes", len(p.holes)), ("cutouts", len(p.cutouts)), ("bends", len(p.bends)),
                        ("fillets/arcs", sum(isinstance(s, Arc) for s in p.boundary.segments))):
            if n:
                st["features"][name] += 1
    return st


def _fmt_stats(st: dict) -> str:
    def block(title, c):
        return f"{title}:\n" + ("\n".join(f"  {k:<22}{v}" for k, v in sorted(c.items())) or "  (none)")

    out = [f"{st['total']} sketches ({st['unlabelled']} without a truth.dxf yet)",
           block("status", st["status"]), block("pen", st["pen"]), block("paper", st["paper"]),
           block("dimensions", st["dimensions"]), block("shape family (sketches with truth)", st["family"]),
           block("sketches containing", st["features"])]
    if st["unreadable"]:
        out.append("truth.dxf unreadable: " + ", ".join(st["unreadable"]))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Briefs: printable part cards whose truth DXF already exists
# --------------------------------------------------------------------------- #

BRIEF_SEED_BASE = 50_000  # card number k uses seed 50000 + k; 50000-50999 is reserved for cards
BRIEF_MAX = 1000
# Shape cycle: card k uses entry k % 10. (name, outline weights, bend_side_probability or None = default)
_BRIEF_CYCLE: tuple[tuple[str, dict[str, float], float | None], ...] = (
    ("rectangle plate", {"rectangle": 1.0}, 0.0),
    ("rectangle with bends", {"rectangle": 1.0}, 0.9),
    ("L", {"L": 1.0}, None),
    ("T", {"T": 1.0}, None),
    ("U", {"U": 1.0}, None),
    ("notches", {"notches": 1.0}, None),
    ("tabs", {"tabs": 1.0}, None),
    ("L", {"L": 1.0}, 0.0),
    ("rectangle with bends", {"rectangle": 1.0}, 0.9),
    ("mixed", {"rectangle": 0.25, "L": 0.15, "T": 0.12, "U": 0.12, "notches": 0.18, "tabs": 0.18}, 0.9),
)
_DIM_KINDS = ("length", "diameter", "radius", "angle")


def brief_seed(number: int) -> int:
    if not 0 <= number < BRIEF_MAX:
        raise RealDataError(f"card number {number} is outside 0-{BRIEF_MAX - 1} (seeds 50000-50999 are reserved for cards)")
    return BRIEF_SEED_BASE + number


def brief_pattern(number: int) -> tuple[FlatPattern, dict]:
    """The deterministic part for card ``number`` and its brief dict (without the id)."""
    from .synthetic import GeneratorConfig, generate_pattern

    seed = brief_seed(number)
    name, shapes, bend_p = _BRIEF_CYCLE[number % len(_BRIEF_CYCLE)]
    with_dims = number % 4 != 3  # 3 cards in 4 carry dimensions to write
    over: dict = dict(shapes=dict(shapes), width_range=(60.0, 350.0), height_range=(50.0, 250.0),
                      thicknesses=(0.8, 1.0, 1.5, 2.0), max_holes=5)
    if bend_p is not None:
        over["bend_side_probability"] = bend_p
    if with_dims:
        over["annotation_density"] = (0.5, 1.0)
        cfg = GeneratorConfig.annotated(**over)
    else:
        cfg = GeneratorConfig.varied(**over)
    pattern = generate_pattern(np.random.default_rng([seed]), cfg)
    anns = [a for a in pattern.annotations]
    dims = [a for a in anns if a.kind in _DIM_KINDS]
    has_dims = bool(dims)
    d = describe(pattern)
    items = [{"kind": a.kind, "text": a.text, "value": float(a.value)} for a in anns] if has_dims else []
    brief = {"seed": seed, "number": number, "family": d["family"], "cycle": name, "thickness": pattern.thickness,
             "width_mm": round(d["width_mm"], 3), "height_mm": round(d["height_mm"], 3), "holes": d["holes"],
             "cutouts": d["cutouts"], "bends": d["bends"], "has_dimensions": has_dims, "dimensions": items}
    return pattern, brief


def _ann_points(a) -> list:
    pts = [a.text_anchor]
    if a.dim_line:
        pts += a.dim_line
    for e in a.ext_lines:
        pts += e
    if a.leader:
        pts += a.leader
    return pts


def render_card(pattern: FlatPattern, brief: dict, path: Path | None, pdf=None) -> None:
    """Draw the A4 reference card with matplotlib (PNG to ``path``, and/or a page of an open ``PdfPages``)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    show = brief["has_dimensions"]
    anns = pattern.annotations if show else []
    polys = pattern_polylines(pattern)
    pts = np.vstack(polys["cut"] + polys["bend"] + [np.array(_ann_points(a), float).reshape(-1, 2) for a in anns])
    lo, hi = pts.min(axis=0) - 8.0, pts.max(axis=0) + 8.0
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    fig.text(0.5, 0.965, f"Card {brief['id']}: COPY THIS BY HAND in your own style", ha="center", fontsize=16,
             fontweight="bold")
    fig.text(0.5, 0.943, "Do not trace or print-and-scan. Any pen or pencil, any paper, your own handwriting, "
             "as large as the page allows.", ha="center", fontsize=9.5)
    ax_w, ax_h = 0.88 * 8.27, 0.60 * 11.69
    ax = fig.add_axes([0.06, 0.30, 0.88, 0.60])
    ax.set_axis_off()
    ww, hh = hi - lo
    s_in = min(ax_w / ww, ax_h / hh)  # inches per mm
    cx, cy = (lo + hi) / 2
    ax.set_xlim(cx - ax_w / s_in / 2, cx + ax_w / s_in / 2)
    ax.set_ylim(cy - ax_h / s_in / 2, cy + ax_h / s_in / 2)
    pt_mm = s_in * 72.0
    for poly in polys["cut"]:
        ax.plot(poly[:, 0], poly[:, 1], color="black", lw=2.2, solid_capstyle="round")
    for poly in polys["bend"]:
        ax.plot(poly[:, 0], poly[:, 1], color="black", lw=1.8, dashes=(7, 4))
    for a in anns:
        col = "#1f3a8a"
        if a.dim_line:
            (x0, y0), (x1, y1) = a.dim_line
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="<->", color=col, lw=1.1,
                                                                          shrinkA=0, shrinkB=0))
        for (x0, y0), (x1, y1) in a.ext_lines:
            ax.plot([x0, x1], [y0, y1], color=col, lw=0.8)
        if a.leader:
            ld = np.array(a.leader, float)
            ax.plot(ld[:, 0], ld[:, 1], color=col, lw=1.0)
            ax.annotate("", xy=tuple(ld[-1]), xytext=tuple(ld[-2]), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0,
                                                                                    shrinkA=0, shrinkB=0))
        fs = float(np.clip(a.text_height * pt_mm * 1.45, 9.0, 17.0))
        # Cards are read by a person who copies them: every value is printed horizontally (a value rotated along a
        # short vertical dimension was unreadable on early cards). The person may still write it rotated.
        ax.text(a.text_anchor[0], a.text_anchor[1], a.text, rotation=0, ha="center", va="center",
                fontsize=fs, color=col, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    # text block
    lines = [f"Sheet thickness {brief['thickness']:g} mm. Overall size about {brief['width_mm']:.0f} x "
             f"{brief['height_mm']:.0f} mm (keep the proportions roughly right; the card is not to scale).",
             "Solid line = cut outline and holes.   Dashed line = bend."]
    if show:
        texts = [a.text for a in anns]
        lines.append("Write these on your drawing, next to the feature they belong to, as shown in blue:")
        lines.append("    " + "   |   ".join(texts))
    else:
        lines.append("Shape only: draw the outline, holes and bend lines. Do not write any dimensions.")
    fig.text(0.06, 0.26, "\n".join(_wrap(lines, 104)), ha="left", va="top", fontsize=10, linespacing=1.5)
    fig.text(0.5, 0.02, f"Sketch2CAD card {brief['id']} (seed {brief['seed']}). Photograph the finished drawing "
             "(docs/real_data.md section 2), then: add --brief " + brief["id"], ha="center", fontsize=8, color="#555")
    if path is not None:
        fig.savefig(path, dpi=150)
    if pdf is not None:
        pdf.savefig(fig)
    plt.close(fig)


def _wrap(lines: list[str], width: int) -> list[str]:
    import textwrap

    out: list[str] = []
    for ln in lines:
        indent = len(ln) - len(ln.lstrip())
        out += textwrap.wrap(ln, width, subsequent_indent=" " * indent) or [""]
    return out


def make_briefs(out: str | Path, n: int, start: int | None = None, log=print) -> list[str]:
    """Write ``n`` cards ``bNNN/{truth.dxf, card.png, brief.json}`` plus one printable PDF; return the ids.

    Never overwrites: ``start`` defaults to the number after the highest existing card, and an explicit
    ``start`` that collides with an existing card is an error.
    """
    from matplotlib.backends.backend_pdf import PdfPages

    from .dxf_export import save_dxf
    from .dxf_import import load_dxf

    out = Path(out)
    if n < 1:
        raise RealDataError("--n must be at least 1")
    existing = [int(m.group(1)) for p in (out.iterdir() if out.is_dir() else [])
                if (m := re.fullmatch(r"b(\d{3})", p.name))]
    if start is None:
        start = max(existing) + 1 if existing else 0
    nums = list(range(start, start + n))
    brief_seed(nums[0]), brief_seed(nums[-1])
    clash = [f"b{k:03d}" for k in nums if (out / f"b{k:03d}").exists()]
    if clash:
        raise RealDataError(f"{', '.join(clash)} already exist in {out}; cards are never overwritten (use a different --start)")
    out.mkdir(parents=True, exist_ok=True)
    ids = [f"b{k:03d}" for k in nums]
    pdf_path = out / f"briefs_{ids[0]}-{ids[-1]}.pdf"
    with PdfPages(pdf_path) as pdf:
        for k, bid in zip(nums, ids):
            pattern, brief = brief_pattern(k)
            brief = {"id": bid, **brief}
            d = out / bid
            d.mkdir()
            save_dxf(pattern, d / "truth.dxf", include_notes=True)
            problems = load_dxf(d / "truth.dxf").pattern.validate()
            if problems:  # pragma: no cover - the generator only makes valid parts
                shutil.rmtree(d)
                raise RealDataError(f"{bid}: generated truth does not validate: {problems}")
            render_card(pattern, brief, d / "card.png", pdf)
            (d / "brief.json").write_text(json.dumps(brief, indent=2) + "\n", encoding="utf-8")
            log(f"{bid}: {brief['cycle']}, {brief['width_mm']:.0f} x {brief['height_mm']:.0f} mm, t={brief['thickness']:g}, "
                f"{'with dimensions' if brief['has_dimensions'] else 'shape only'}")
    log(f"Printable sheet: {pdf_path}")
    return ids


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sketch2cad.real_data",
                                 description="Collect and label real photos of hand-drawn flat patterns.")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="data folder (default data/real)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="copy photos in, make a draft DXF, add an index entry")
    a.add_argument("photos", nargs="+")
    a.add_argument("--id", required=True, help="short unique name, e.g. s001")
    a.add_argument("--width-mm", type=float)
    a.add_argument("--height-mm", type=float)
    a.add_argument("--thickness", type=float, default=1.0)
    a.add_argument("--pen", choices=PENS, default="pen")
    a.add_argument("--paper", choices=PAPERS, default="plain")
    a.add_argument("--no-dimensions", action="store_true", help="the sketch has no written dimensions")
    a.add_argument("--notes", default="")
    a.add_argument("--drawn-by", default=None)
    a.add_argument("--brief", default=None, metavar="bNNN",
                   help="the card this was drawn from: truth, size, thickness and dimensions come from it")
    a.add_argument("--briefs-dir", default=None, help="where the cards are (default <root>/briefs)")
    a.add_argument("--accept-card", action="store_true", help="with --brief: accept the card's truth without the "
                   "automatic fit passing (only after looking at truth_overlay.jpg)")

    b = sub.add_parser("brief", help="make printable part cards (with their truth DXF already made)")
    b.add_argument("--n", type=int, default=30)
    b.add_argument("--out", default=None, help="default <root>/briefs")
    b.add_argument("--start", type=int, default=None, help="first card number (default: after the last existing)")

    v = sub.add_parser("validate", help="check truth.dxf, write truth_overlay.jpg, set status")
    v.add_argument("id", nargs="?")
    v.add_argument("--verified", action="store_true", help="after eyeballing the overlay, mark as verified")
    v.add_argument("--accept-card", action="store_true",
                   help="card sketches only: you looked at truth_overlay.jpg and it is the card's part, drawn freely "
                        "(or too faint for the automatic fit): set labelled and record the fit")

    sub.add_parser("list", help="table of sketches and statuses")
    sub.add_parser("stats", help="counts by shape family, pen, paper")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "add":
            e = add_sketch(args.root, args.photos, args.id, width_mm=args.width_mm, height_mm=args.height_mm,
                           thickness=args.thickness, pen=args.pen, paper=args.paper,
                           has_dimensions=not args.no_dimensions, notes=args.notes, drawn_by=args.drawn_by,
                           brief=args.brief, briefs_dir=args.briefs_dir, accept_card=args.accept_card,
                           log=lambda m: print(m))
            d = Path(args.root) / e.id
            print(f"Added '{e.id}' ({len(e.photos)} photo(s)), status {e.status}, split {e.split}.")
            if e.split == "test":
                print("This sketch is in the 'test' split: look at its overlay only to check the label, never to tune.")
            if e.brief:
                if e.status == "labelled":
                    print(f"Next: just look at {d / 'truth_overlay.jpg'}; if the lines sit on your drawing you are done.")
                return 0
            if (d / "draft.dxf").exists():
                print(f"Next: check {d / 'draft_check.jpg'}, correct {d / 'draft.dxf'} in a CAD program and save it as "
                      f"{d / 'truth.dxf'}, then run: validate {e.id}")
            return 0
        if args.cmd == "brief":
            ids = make_briefs(args.out or Path(args.root) / BRIEFS_DIR, args.n, args.start, log=print)
            print(f"{len(ids)} card(s) made ({ids[0]} to {ids[-1]}). Print the PDF, draw each card by hand, "
                  "photograph it, then: add photo.jpg --id sNNN --brief bNNN")
            return 0
        if args.cmd == "validate":
            reps = validate_ids(args.root, [args.id] if args.id else None, mark_verified=args.verified,
                               accept_card=args.accept_card)
            if not reps:
                print("nothing to validate: no entry has a truth.dxf yet")
                return 0
            for r in reps:
                print(_fmt_report(r))
            labelled = sum(r.ok for r in reps)
            print(f"{labelled}/{len(reps)} validated.")
            return 0 if all(r.ok for r in reps) else 1
        if args.cmd == "list":
            entries = load_index(args.root, check_files=False)
            print(_table(entries) if entries else "no sketches yet")
            return 0
        if args.cmd == "stats":
            print(_fmt_stats(compute_stats(args.root)))
            return 0
    except RealDataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
