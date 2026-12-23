"""WP11: constraint inference, least-squares solve and diagnostics (mm, CAD y-up).

This is the first stage that works in mm. It takes the pattern the reconstruction produced (built *without* the
0.5 mm grid, see ``ReconstructOptions.solve``) plus written dimensions (``dimensions.DimensionInput``) and
returns a refined :class:`~sketch2cad.geometry.FlatPattern` together with a :class:`SolveReport` that says what
was used, what was rejected and why.

Method
------
1. **Model.** Every coordinate of the pattern is a *slot* (boundary/cutout vertex x and y, arc centre and
   radius, hole centre and diameter, bend end points). A line within ``hv_deg`` (3 degrees) of horizontal or
   vertical *merges* the two slots it keeps equal, so horizontal/vertical is exact by construction (that is
   what a sketch kernel does); merged slots are one solver *parameter*. Everything else is a residual.
2. **Inferred constraints** (``infer``): horizontal / vertical (by merging), parallel and perpendicular for
   slanted lines, equal length (optional, soft), 45 degree chamfers, tangency at fillets, arc end points on
   their circle, collinear bends, bend end points on the outline.
3. **Dimensions -> constraints.** Each ``DimensionInput`` is matched to a model feature *by its anchors*
   (never by index): anchors are transformed into the model frame, and the nearest feature of the right type
   is taken only if that choice is unambiguous. Otherwise the dimension is reported ``unmatched``.
4. **Scale** comes from the dimensions: every hard length/diameter/radius implies ``value / drawn`` and the
   consensus (largest group agreeing within the tolerance) is the scale. With a fixed scale (``--width-mm``)
   each dimension is only checked against it. A dimension that disagrees with the drawing by more than
   ``max(15 %, abs_tol_mm)`` is *rejected and reported*, never fitted.
5. **Solve** with ``scipy.optimize.least_squares``: weak residuals keep every parameter at the drawn
   value, stiff residuals (weight 1000) hold the structure and the hard dimensions, ``20`` the soft inferred
   relations. Only ``reliability == "hard"`` dimensions become hard constraints.
6. **Diagnostics**: contradictory hard dimensions (the culprits are named; the member that disagrees most
   with the drawing is dropped only if that is decisive, otherwise all of them are left out), redundant
   dimensions (row in the span of the other rows of the Jacobian; implied value reported), insufficient
   constraint (null space of the Jacobian: which parameters no dimension or relation fixes, these keep the
   drawn geometry; also "no scale from any dimension").
7. **Candidates** (``reliability == "candidate"``) never become constraints. They are only *checked* against
   the solved geometry and *ranked* (which of value / alternatives agrees), and each use is reported.
8. **Tidy** (optional): parameters that nothing fixed are pulled onto the grid, then the arcs are made exactly
   closed. If the refined pattern fails ``validate()`` the drawn pattern is returned instead, with a warning.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .annotations import boundary_vertices
from .dimensions import DimensionInput
from .geometry import Arc, BendLine, FlatPattern, Hole, Line, Loop, Point

# --------------------------------------------------------------------------- #
# Data contracts
# --------------------------------------------------------------------------- #

W_OBS = 1.0  # keep a parameter at the drawn value (sigma = 1 mm)
W_STRUCT = 1000.0  # arc end points on the circle, tangency
W_INF = 20.0  # soft inferred relations
W_HARD = 1000.0  # hard dimensions
W_TIDY = 100.0  # grid tidy-up

KINDS = ("horizontal", "vertical", "parallel", "perpendicular", "equal_length", "tangent", "concentric",
         "distance", "radius", "diameter", "angle", "on_edge", "collinear", "on_circle", "equal_legs", "coord",
         "coord_diff")


@dataclass
class Constraint:
    """One relation on the solver parameters (architecture section 3).

    ``refs`` are parameter indices of the solver (see ``Model``), ``value`` the target (mm) where the kind
    has one, ``weight`` how stiff it is (hard dimensions and structure >> inferred >> observation).
    ``source`` is observation | structural | inferred | dimension | tidy. Kinds that are realised by merging
    parameters (horizontal, vertical, collinear) are recorded for the report with ``weight = inf`` and are
    not evaluated.
    """

    kind: str
    refs: tuple[int, ...]
    value: float | None = None
    weight: float = 1.0
    source: str = "inferred"
    id: str = ""
    note: str = ""


@dataclass
class SolveOptions:
    rel_tol: float = 0.15  # a dimension off by more than this fraction of its value disagrees with the drawing
    abs_tol_mm: float = 2.0  # ... or by more than this (whichever is larger); distances
    abs_tol_round_mm: float = 1.0  # same for diameters and radii (a fitted circle is measured more precisely)
    hv_deg: float = 3.0  # horizontal / vertical inference
    parallel_deg: float = 3.0
    equal_length_rel: float = 0.015  # equal length inferred when two lines are within this fraction
    equal_length: bool = False  # off: tuned on seeds 1000-1099 (hurt fully correct, 72 vs 75 %)
    hard_tol_mm: float = 0.05  # hard dimensions that cannot all hold within this are contradictory
    tidy_grid_mm: float | None = 0.5  # final optional tidy-up; None = off
    page_long_mm_range: tuple[float, float] = (50.0, 800.0)  # plausible page long side (scale sanity)
    match_tol_mm: float = 4.0  # anchor matching tolerance (also 3 % of the part size)
    min_equal_len_mm: float = 6.0
    stroke_mm: float | None = None  # pen width in DRAWN mm (detector stroke width / drawn px per mm); None = unknown
    # Reading guard (docs/solver.md, "Unreliable readings"): applies to inputs whose ``source`` is "wp10" only.
    reading_guard: bool = True
    half_step_guard: bool = True  # an integer reading the drawing places nearer v+0.5 is a possible lost ".5"


@dataclass
class Alignment:
    """Maps a ``pattern_mm`` frame into the model frame: ``(p - origin) * scale``."""

    scale: float = 1.0
    origin: tuple[float, float] = (0.0, 0.0)

    def apply(self, p) -> np.ndarray:
        return (np.asarray(p, float) - np.asarray(self.origin, float)) * self.scale


@dataclass
class PixelFrame:
    """Page px (y down) -> model mm, exactly as ``reconstruct`` mapped them (set in ``Reconstruction.frame``)."""

    centre: tuple[float, float]
    rot_deg: float
    x0: float
    y0: float
    ppm_x: float
    ppm_y: float

    def apply(self, p) -> np.ndarray:
        r = math.radians(-self.rot_deg)  # undo the page rotation about the page centre
        c = np.asarray(self.centre, float)
        v = np.asarray(p, float) - c
        q = np.array([v[0] * math.cos(r) - v[1] * math.sin(r), v[0] * math.sin(r) + v[1] * math.cos(r)]) + c
        return np.array([(q[0] - self.x0) / self.ppm_x, (-q[1] - self.y0) / self.ppm_y])


def align_by_bbox(truth: FlatPattern, drawn: FlatPattern) -> Alignment:
    """Alignment of a ground-truth pattern to a reconstruction: bounding-box corner to corner, scale from the
    extent ratio. A harness helper for ``pattern_mm`` inputs; the dimension *values* never enter it."""
    def box(p):
        pts = np.array([[q.x, q.y] for q in p.boundary.ordered_points(arc_samples=32)])
        return pts.min(axis=0), np.ptp(pts, axis=0)

    (lo_t, ext_t), (lo_d, ext_d) = box(truth), box(drawn)
    s = float(np.mean(ext_d / np.maximum(ext_t, 1e-9)))
    return Alignment(scale=s, origin=tuple(lo_t - lo_d / max(s, 1e-12)))


@dataclass
class DimReport:
    id: str
    kind: str
    value: float
    reliability: str
    status: str  # applied | applied_note | rejected_disagrees | rejected_conflict | suspect | unmatched |
    #              unsupported | checked | candidate_unused
    detail: str = ""
    implied: float | None = None  # redundant: what the other constraints imply
    redundant: bool = False
    culprits: list[str] = field(default_factory=list)
    candidate_use: str = ""  # check / rank outcome for candidates
    moved_mm: float | None = None  # applied: how far the written value is from the drawn one (mm, after scale)
    notice: str = ""  # something the user should know about an applied dimension
    suggestion: float | None = None  # suspect / disagreeing wp10 reading: the one variant that fits (never applied)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class SolveReport:
    dims: list[DimReport] = field(default_factory=list)
    scale: dict = field(default_factory=dict)  # k, source, n_used, verified
    contradictory: list[dict] = field(default_factory=list)
    redundant: list[dict] = field(default_factory=list)
    insufficient: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    solved: bool = False  # False: the drawn geometry was returned unrefined
    n_constraints: dict = field(default_factory=dict)

    def status(self, dim_id: str) -> str:
        for d in self.dims:
            if d.id == dim_id:
                return d.status
        return "absent"

    def flagged(self, dim_id: str, notice_mm: float = 1.0) -> bool:
        """True if the report tells the user something about this dimension (anything but a plain apply)."""
        for d in self.dims:
            if d.id == dim_id:
                return (d.status not in ("applied", "applied_note") or bool(d.culprits) or bool(d.candidate_use)
                        or bool(d.notice) or (d.moved_mm is not None and d.moved_mm > notice_mm))
        return False

    def classification(self) -> list[str]:
        out = []
        if self.contradictory:
            out.append("contradictory")
        if self.redundant:
            out.append("redundant")
        if self.insufficient.get("free_parameters", 0) or not self.scale.get("determined", False):
            out.append("insufficient")
        return out or ["well-constrained"]

    def to_dict(self) -> dict:
        return {"dims": [d.to_dict() for d in self.dims], "scale": self.scale, "contradictory": self.contradictory,
                "redundant": self.redundant, "insufficient": self.insufficient, "warnings": self.warnings,
                "solved": self.solved, "n_constraints": self.n_constraints,
                "classification": self.classification()}


@dataclass
class SolveResult:
    pattern: FlatPattern
    report: SolveReport
    constraints: list[Constraint] = field(default_factory=list)
    scale: float = 1.0  # factor applied to the drawn geometry (drawn mm -> true mm)


# --------------------------------------------------------------------------- #
# Model: slots, merging, parameters
# --------------------------------------------------------------------------- #


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.zeros(2)


def _is_slot_loop(loop: Loop) -> bool:
    segs = loop.segments
    return len(segs) == 4 and sum(isinstance(s, Arc) for s in segs) == 2


class Model:
    """Parameters (merged coordinate slots) of a pattern in the drawn frame, plus its features."""

    def __init__(self, pattern: FlatPattern, opt: SolveOptions):
        self.opt = opt
        self.pattern = pattern
        self.parent: list[int] = []
        self.vals: list[float] = []
        self.labels: list[str] = []
        self.loops: list[dict] = []
        self.holes: list[tuple[int, int, int]] = []
        self.bends: list[dict] = []
        self.passthrough: list[tuple[int, Loop]] = []  # (index in pattern.cutouts, loop)
        self.cons: list[Constraint] = []
        self._build()

    # ---- slots ---- #
    def slot(self, v: float, label: str) -> int:
        self.parent.append(len(self.parent))
        self.vals.append(float(v))
        self.labels.append(label)
        return len(self.parent) - 1

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def _pt(self, p, label) -> tuple[int, int]:
        return self.slot(p[0], label + " x"), self.slot(p[1], label + " y")

    # ---- build ---- #
    def _build(self) -> None:
        pat, opt = self.pattern, self.opt
        loops_src = [("boundary", -1, pat.boundary)]
        for j, c in enumerate(pat.cutouts):
            if _is_slot_loop(c) or len(c.segments) < 3:
                self.passthrough.append((j, c))
            else:
                loops_src.append(("cutout", j, c))
        for kind, j, loop in loops_src:
            tag = "boundary" if kind == "boundary" else f"cutout {j}"
            try:
                verts = boundary_vertices(loop)
            except ValueError:
                self.passthrough.append((j, loop))
                continue
            n = len(loop.segments)
            nodes = [self._pt((v.x, v.y), f"{tag} vertex {i}") for i, v in enumerate(verts)]
            segs = []
            for i, s in enumerate(loop.segments):
                a, b = nodes[i], nodes[(i + 1) % n]
                va, vb = verts[i], verts[(i + 1) % n]
                if isinstance(s, Line):
                    rev = s.start.distance_to(vb) < s.start.distance_to(va)
                    segs.append({"type": "line", "a": a, "b": b, "rev": rev, "orig": s})
                else:
                    cs = self._pt((s.center.x, s.center.y), f"{tag} arc {i} centre")
                    rs = self.slot(s.radius, f"{tag} arc {i} radius")
                    rev = s.start.distance_to(vb) < s.start.distance_to(va)
                    segs.append({"type": "arc", "a": a, "b": b, "c": cs, "r": rs, "rev": rev, "orig": s})
            self.loops.append({"kind": kind, "index": j, "segs": segs, "verts": verts})
        for i, h in enumerate(pat.holes):
            cx, cy = self._pt((h.center.x, h.center.y), f"hole {i} centre")
            self.holes.append((cx, cy, self.slot(h.diameter, f"hole {i} diameter")))
        for i, b in enumerate(pat.bends):
            p0 = self._pt((b.start.x, b.start.y), f"bend {i} start")
            p1 = self._pt((b.end.x, b.end.y), f"bend {i} end")
            self.bends.append({"p0": p0, "p1": p1, "orig": b})
        self._merge_axis_aligned()
        self._finalize()
        self._infer()

    def _ang(self, pa, pb) -> float:
        """Angle of the line pa->pb folded to [0, 90] from the x axis, in degrees."""
        d = np.array([self.vals[pb[0]] - self.vals[pa[0]], self.vals[pb[1]] - self.vals[pa[1]]])
        a = abs(math.degrees(math.atan2(d[1], d[0]))) % 180.0
        return a if a <= 90 else 180 - a

    def _merge_axis_aligned(self) -> None:
        """Horizontal / vertical lines (and bends) merge their shared coordinate; bend ends join outline edges."""
        tol = self.opt.hv_deg
        self._hv: list[tuple[str, tuple, tuple]] = []  # (kind, slotA, slotB) recorded as constraints later
        for L in self.loops:
            for s in L["segs"]:
                if s["type"] != "line":
                    continue
                a = self._ang(s["a"], s["b"])
                if a <= tol:
                    self.union(s["a"][1], s["b"][1])
                    self._hv.append(("horizontal", s["a"][1], s["b"][1]))
                elif abs(a - 90) <= tol:
                    self.union(s["a"][0], s["b"][0])
                    self._hv.append(("vertical", s["a"][0], s["b"][0]))
        for b in self.bends:
            a = self._ang(b["p0"], b["p1"])
            b["axis"] = "h" if a <= tol else ("v" if abs(a - 90) <= tol else "s")
            if b["axis"] == "h":
                self.union(b["p0"][1], b["p1"][1])
                self._hv.append(("horizontal", b["p0"][1], b["p1"][1]))
            elif b["axis"] == "v":
                self.union(b["p0"][0], b["p1"][0])
                self._hv.append(("vertical", b["p0"][0], b["p1"][0]))
        # bend ends on axis-aligned outline lines: share the line's coordinate
        outline = [s for s in self.loops[0]["segs"] if s["type"] == "line"] if self.loops else []
        self._bend_edge: list[tuple[dict, tuple, dict]] = []
        for b in self.bends:
            for end in ("p0", "p1"):
                p = np.array([self.vals[b[end][0]], self.vals[b[end][1]]])
                best, bd = None, 3.0
                for s in outline:
                    A = np.array([self.vals[s["a"][0]], self.vals[s["a"][1]]])
                    B = np.array([self.vals[s["b"][0]], self.vals[s["b"][1]]])
                    u = B - A
                    t = float(np.clip((p - A) @ u / max(u @ u, 1e-12), 0, 1))
                    d = float(np.hypot(*(p - (A + t * u))))
                    if d < bd:
                        best, bd = s, d
                if best is None:
                    continue
                ang = self._ang(best["a"], best["b"])
                if ang <= tol and b["axis"] != "h":
                    self.union(b[end][1], best["a"][1])
                elif abs(ang - 90) <= tol and b["axis"] != "v":
                    self.union(b[end][0], best["a"][0])
                else:
                    self._bend_edge.append((b, end, best))
        # collinear bends
        for i, b1 in enumerate(self.bends):
            for b2 in self.bends[i + 1:]:
                if b1["axis"] == b2["axis"] == "h" and abs(self.vals[b1["p0"][1]] - self.vals[b2["p0"][1]]) <= 1.0:
                    self.union(b1["p0"][1], b2["p0"][1])
                    self._hv.append(("collinear", b1["p0"][1], b2["p0"][1]))
                elif b1["axis"] == b2["axis"] == "v" and abs(self.vals[b1["p0"][0]] - self.vals[b2["p0"][0]]) <= 1.0:
                    self.union(b1["p0"][0], b2["p0"][0])
                    self._hv.append(("collinear", b1["p0"][0], b2["p0"][0]))

    def _finalize(self) -> None:
        roots: dict[int, int] = {}
        for s in range(len(self.parent)):
            roots.setdefault(self.find(s), len(roots))
        self.p_of = [roots[self.find(s)] for s in range(len(self.parent))]
        n = len(roots)
        acc = np.zeros(n)
        cnt = np.zeros(n)
        for s, p in enumerate(self.p_of):
            acc[p] += self.vals[s]
            cnt[p] += 1
        self.x0 = acc / cnt
        self.n = n
        self.p_labels: list[list[str]] = [[] for _ in range(n)]
        self.p_axis: list[str | None] = [None] * n
        for s, p in enumerate(self.p_of):
            self.p_labels[p].append(self.labels[s])
            if self.labels[s].endswith(" x"):
                self.p_axis[p] = "x"
            elif self.labels[s].endswith(" y"):
                self.p_axis[p] = "y"

    def P(self, slot: int) -> int:
        return self.p_of[slot]

    def Pp(self, pt: tuple[int, int]) -> tuple[int, int]:
        return self.p_of[pt[0]], self.p_of[pt[1]]

    def xy(self, pt, x=None) -> np.ndarray:
        x = self.x0 if x is None else x
        return np.array([x[self.p_of[pt[0]]], x[self.p_of[pt[1]]]])

    # ---- inference ---- #
    def _add(self, kind, refs, value=None, weight=W_INF, source="inferred", note=""):
        self.cons.append(Constraint(kind, tuple(int(r) for r in refs), value, weight, source,
                                    f"{source}{len(self.cons)}", note))

    def _infer(self) -> None:
        opt = self.opt
        for kind, a, b in self._hv:
            self._add(kind, (self.P(a), self.P(b)), None, math.inf, "inferred", "realised by merging parameters")
        lines: list[tuple[int, dict]] = []  # (loop idx, seg) of every line
        for li, L in enumerate(self.loops):
            segs = L["segs"]
            n = len(segs)
            for i, s in enumerate(segs):
                if s["type"] == "arc":
                    ca, cr = self.Pp(s["c"]), self.P(s["r"])
                    for end in ("a", "b"):
                        pe = self.Pp(s[end])
                        self._add("on_circle", (*pe, *ca, cr), None, W_STRUCT, "structural")
                    # tangency with neighbouring lines (observed to be tangent)
                    for end, nb_i, other in (("a", (i - 1) % n, "a"), ("b", (i + 1) % n, "b")):
                        nb = segs[nb_i]
                        if nb["type"] != "line":
                            continue
                        P_ = self.xy(s[end])
                        C_ = self.xy(s["c"])
                        # the neighbour's far end
                        near = nb["b"] if end == "a" else nb["a"]
                        far = nb["a"] if end == "a" else nb["b"]
                        u = _unit(self.xy(far) - self.xy(near))
                        rad = _unit(P_ - C_)
                        if abs(float(rad @ u)) <= math.sin(math.radians(8.0)):
                            self._add("tangent", (*self.Pp(s[end]), *ca, *self.Pp(near), *self.Pp(far)), None,
                                      W_STRUCT, "structural", f"{self.loops[li]['kind']} arc {i}")
                else:
                    lines.append((li, s))
        # relations between slanted lines of one loop
        def vec(s):
            return self.xy(s["b"]) - self.xy(s["a"])

        def slanted(s):
            a = self._ang(s["a"], s["b"])
            return a > opt.hv_deg and abs(a - 90) > opt.hv_deg

        for i, (la, sa) in enumerate(lines):
            for lb, sb in lines[i + 1:]:
                if la != lb:
                    continue
                ua, ub = vec(sa), vec(sb)
                na, nb_ = float(np.hypot(*ua)), float(np.hypot(*ub))
                if na < 1e-6 or nb_ < 1e-6:
                    continue
                cosang = abs(float(ua @ ub)) / (na * nb_)
                ang = math.degrees(math.acos(min(1.0, cosang)))
                refs = (*self.Pp(sa["a"]), *self.Pp(sa["b"]), *self.Pp(sb["a"]), *self.Pp(sb["b"]))
                if slanted(sa) and slanted(sb):
                    if ang <= opt.parallel_deg:
                        self._add("parallel", refs)
                    elif abs(ang - 90) <= opt.parallel_deg:
                        self._add("perpendicular", refs)
                if (opt.equal_length and min(na, nb_) >= opt.min_equal_len_mm
                        and abs(na - nb_) <= opt.equal_length_rel * max(na, nb_)):
                    self._add("equal_length", refs, None, W_INF * 0.5)
        for li, s in lines:
            if slanted(s):
                v = vec(s)
                if abs(abs(v[0]) - abs(v[1])) <= math.tan(math.radians(opt.hv_deg)) * max(abs(v[0]), abs(v[1])):
                    self._add("equal_legs", (*self.Pp(s["a"]), *self.Pp(s["b"])), None, W_INF, "inferred", "45 degree")
        for b, end, line in getattr(self, "_bend_edge", []):
            self._add("on_edge", (*self.Pp(b[end]), *self.Pp(line["a"]), *self.Pp(line["b"])), None, W_INF)
        for p in range(self.n):
            self.cons.append(Constraint("coord", (p,), float(self.x0[p]), W_OBS, "observation", f"obs{p}"))


# --------------------------------------------------------------------------- #
# Residuals
# --------------------------------------------------------------------------- #

_ARITY = {"coord": 1, "diameter": 1, "radius": 1, "coord_diff": 2, "distance": 4, "on_circle": 5, "tangent": 8,
          "parallel": 8, "perpendicular": 8, "equal_length": 8, "equal_legs": 4, "on_edge": 6}


class _Compiled:
    def __init__(self, cons: list[Constraint], weighted: bool = True):
        self.groups: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        by: dict[str, list[Constraint]] = {}
        for c in cons:
            k = "coord" if c.kind in ("diameter", "radius") else c.kind
            if k in _ARITY and math.isfinite(c.weight):
                by.setdefault(k, []).append(c)
        self.order: list[Constraint] = []
        for k, cs in by.items():
            idx = np.array([c.refs for c in cs], int).reshape(len(cs), _ARITY[k])
            val = np.array([c.value if c.value is not None else 0.0 for c in cs], float)
            w = np.array([c.weight if weighted else 1.0 for c in cs], float)
            self.groups[k] = (idx, val, w)
            self.order += cs

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = []
        for k, (idx, val, w) in self.groups.items():
            X = x[idx]
            if k == "coord":
                r = X[:, 0] - val
            elif k == "coord_diff":
                r = X[:, 0] - X[:, 1] - val
            elif k == "distance":
                r = np.hypot(X[:, 0] - X[:, 2], X[:, 1] - X[:, 3]) - val
            elif k == "on_circle":
                r = np.hypot(X[:, 0] - X[:, 2], X[:, 1] - X[:, 3]) - X[:, 4]
            elif k == "tangent":
                ux, uy = X[:, 6] - X[:, 4], X[:, 7] - X[:, 5]
                n = np.maximum(np.hypot(ux, uy), 1e-9)
                r = ((X[:, 0] - X[:, 2]) * ux + (X[:, 1] - X[:, 3]) * uy) / n
            elif k in ("parallel", "perpendicular", "equal_length"):
                ux, uy = X[:, 2] - X[:, 0], X[:, 3] - X[:, 1]
                vx, vy = X[:, 6] - X[:, 4], X[:, 7] - X[:, 5]
                nu, nv = np.hypot(ux, uy), np.hypot(vx, vy)
                m = np.maximum(np.maximum(nu, nv), 1e-9)
                if k == "parallel":
                    r = (ux * vy - uy * vx) / m
                elif k == "perpendicular":
                    r = (ux * vx + uy * vy) / m
                else:
                    r = nu - nv
            elif k == "equal_legs":
                r = np.abs(X[:, 2] - X[:, 0]) - np.abs(X[:, 3] - X[:, 1])
            elif k == "on_edge":
                ux, uy = X[:, 4] - X[:, 2], X[:, 5] - X[:, 3]
                n = np.maximum(np.hypot(ux, uy), 1e-9)
                r = ((X[:, 0] - X[:, 2]) * uy - (X[:, 1] - X[:, 3]) * ux) / n
            else:  # pragma: no cover
                raise KeyError(k)
            out.append(w * r)
        return np.concatenate(out) if out else np.zeros(0)

    def residual_of(self, x: np.ndarray, c: Constraint) -> float:
        """Unweighted residual of a single constraint."""
        cc = _Compiled([Constraint(c.kind, c.refs, c.value, 1.0, c.source)], weighted=True)
        return float(cc(x)[0])


def _solve(model: Model, cons: list[Constraint], x_init: np.ndarray) -> np.ndarray:
    comp = _Compiled(cons)
    res = least_squares(comp, x_init, method="trf", x_scale=1.0, xtol=1e-12, ftol=1e-12, gtol=1e-12,
                        max_nfev=200)
    return res.x


# --------------------------------------------------------------------------- #
# Dimension matching (by anchors)
# --------------------------------------------------------------------------- #


@dataclass
class _Term:
    """A matched dimension, ready to become a constraint."""

    dim: DimensionInput
    cons: Constraint | None = None
    measure: float = 0.0  # drawn value of the measured quantity (drawn mm, before scale)
    linear: bool = True  # length-like (informs the scale)
    detail: str = ""
    params: tuple[int, ...] = ()


class _Unmatched(Exception):
    pass


class _Matcher:
    def __init__(self, model: Model, frame: PixelFrame | None, align: Alignment | None):
        self.m = model
        self.frame = frame
        self.align = align or Alignment()
        pts = []
        for L in model.loops[:1]:
            for s in L["segs"]:
                pts.append(model.xy(s["a"]))
        P = np.array(pts) if pts else np.zeros((1, 2))
        self.diag = float(np.hypot(*np.ptp(P, axis=0)))
        self.tol = max(model.opt.match_tol_mm, 0.03 * self.diag)

    def to_model(self, dim: DimensionInput, p) -> np.ndarray:
        if dim.frame == "page_px":
            if self.frame is None:
                raise _Unmatched("page_px input but no pixel frame is known")
            return self.frame.apply(p)
        return self.align.apply(p)

    # ---- features ---- #
    def _outline_lines(self):
        m = self.m
        out = []
        if not m.loops:
            return out
        for i, s in enumerate(m.loops[0]["segs"]):
            if s["type"] != "line":
                continue
            A, B = m.xy(s["a"]), m.xy(s["b"])
            ang = m._ang(s["a"], s["b"])
            kind = "h" if ang <= m.opt.hv_deg else ("v" if abs(ang - 90) <= m.opt.hv_deg else "s")
            out.append({"i": i, "A": A, "B": B, "kind": kind, "s": s})
        return out

    def _unique(self, cands: list[tuple[float, object]], what: str):
        """cands: (distance, item). Take the nearest within tolerance if no other is comparably near."""
        cands = sorted(((d, i) for d, i in cands if d <= self.tol), key=lambda t: t[0])
        if not cands:
            raise _Unmatched(f"no {what} near the anchor")
        if len(cands) > 1:
            d1, d2 = cands[0][0], cands[1][0]
            if d2 <= max(2.0 * d1, d1 + 1.5):
                raise _Unmatched(f"ambiguous {what}: two candidates at {d1:.1f} and {d2:.1f} mm")
        return cands[0][1]

    def coord(self, dim, ref: dict, pts: list, axis: str) -> tuple[int, float, str]:
        """(parameter, drawn value, label) of the coordinate a ref contributes along ``axis``."""
        m = self.m
        ai = 0 if axis == "x" else 1
        P = [self.to_model(dim, p) for p in pts]
        if "boundary_segment" in ref:
            if len(P) < 2:
                raise _Unmatched("segment anchor missing")
            want = "v" if axis == "x" else "h"
            c0 = float(np.mean([p[ai] for p in P]))
            lo, hi = sorted(p[1 - ai] for p in P)
            cands = []
            for L in self._outline_lines():
                if L["kind"] != want:
                    continue
                cv = float((L["A"][ai] + L["B"][ai]) / 2)
                l0, l1 = sorted((L["A"][1 - ai], L["B"][1 - ai]))
                ov = min(hi, l1) - max(lo, l0)
                if ov < 0.2 * min(hi - lo, l1 - l0):
                    continue
                cands.append((abs(cv - c0), (L, cv)))
            # candidates on the same coordinate are the same constraint
            cands.sort(key=lambda t: t[0])
            if len(cands) > 1 and abs(cands[1][1][1] - cands[0][1][1]) <= 0.75:
                cands = [cands[0]] + [c for c in cands[2:]]
            L, cv = self._unique(cands, "outline edge")
            return m.P(L["s"]["a"][ai]), cv, f"outline edge {L['i']} ({axis}={cv:.1f})"
        if "hole" in ref:
            c = P[0]
            h = self._unique([(float(np.hypot(*(m.xy((hx, hy)) - c))), (hx, hy)) for hx, hy, _ in m.holes], "hole")
            return m.P(h[ai]), float(m.x0[m.P(h[ai])]), f"hole centre {axis}"
        if "vertex" in ref:
            c = P[0]
            nodes = [(float(np.hypot(*(m.xy(s["a"]) - c))), s["a"]) for s in m.loops[0]["segs"]] if m.loops else []
            n = self._unique(nodes, "vertex")
            return m.P(n[ai]), float(m.x0[m.P(n[ai])]), f"vertex {axis}"
        if "bend" in ref:
            if len(P) < 2:
                raise _Unmatched("bend anchor missing")
            want = "v" if axis == "x" else "h"
            c0 = float(np.mean([p[ai] for p in P]))
            cands = []
            for b in m.bends:
                if b["axis"] != want:
                    continue
                cv = float(m.x0[m.P(b["p0"][ai])])
                cands.append((abs(cv - c0), (b, cv)))
            b, cv = self._unique(cands, "bend line")
            return m.P(b["p0"][ai]), cv, f"bend line ({axis}={cv:.1f})"
        raise _Unmatched(f"unknown ref {ref!r}")

    def point(self, dim, ref: dict, pts: list) -> tuple[tuple[int, int], np.ndarray, str]:
        m = self.m
        if len(pts) != 1:
            raise _Unmatched("point ref needs one anchor point")
        c = self.to_model(dim, pts[0])
        if "hole" in ref:
            h = self._unique([(float(np.hypot(*(m.xy((hx, hy)) - c))), (hx, hy)) for hx, hy, _ in m.holes], "hole")
            return m.Pp(h), m.xy(h), "hole centre"
        if "vertex" in ref:
            nodes = [(float(np.hypot(*(m.xy(s["a"]) - c))), s["a"]) for s in m.loops[0]["segs"]] if m.loops else []
            n = self._unique(nodes, "vertex")
            return m.Pp(n), m.xy(n), "vertex"
        raise _Unmatched("aligned distance needs point refs")

    def match(self, dim: DimensionInput) -> _Term:
        m = self.m
        t = dim.target
        tt = t.get("type")
        if dim.kind in ("length",) and tt == "distance":
            a_ref, b_ref, axis = t["a"], t["b"], t.get("axis", "aligned")
            anc = dim.anchors or {}
            if not anc.get("a") or not anc.get("b"):
                raise _Unmatched("no anchors")
            if axis in ("x", "y"):
                pa, va, la = self.coord(dim, a_ref, anc["a"], axis)
                pb, vb, lb = self.coord(dim, b_ref, anc["b"], axis)
                if pa == pb:
                    raise _Unmatched("both refs resolve to the same coordinate")
                sign = 1.0 if va >= vb else -1.0
                if abs(va - vb) < 1e-6:
                    raise _Unmatched("drawn extent is zero")
                c = Constraint("coord_diff", (pa, pb), sign * dim.value, W_HARD, "dimension", dim.id)
                return _Term(dim, c, abs(va - vb), True, f"{la} to {lb}", (pa, pb))
            qa, xa, la = self.point(dim, a_ref, anc["a"])
            qb, xb, lb = self.point(dim, b_ref, anc["b"])
            c = Constraint("distance", (*qa, *qb), dim.value, W_HARD, "dimension", dim.id)
            return _Term(dim, c, float(np.hypot(*(xa - xb))), True, f"{la} to {lb} (aligned)", (*qa, *qb))
        if dim.kind == "diameter" and tt == "hole":
            c0 = self.to_model(dim, (dim.anchors.get("feature") or [None])[0]) if dim.anchors.get("feature") else None
            if c0 is None:
                raise _Unmatched("no anchors")
            h = self._unique([(float(np.hypot(*(m.xy((hx, hy)) - c0))), (hx, hy, d)) for hx, hy, d in m.holes], "hole")
            p = m.P(h[2])
            return _Term(dim, Constraint("diameter", (p,), dim.value, W_HARD, "dimension", dim.id),
                         float(m.x0[p]), True, "hole diameter", (p,))
        if dim.kind == "radius" and tt == "boundary_arc":
            if not dim.anchors.get("feature"):
                raise _Unmatched("no anchors")
            c0 = self.to_model(dim, dim.anchors["feature"][0])
            arcs = [(float(np.hypot(*(m.xy(s["c"]) - c0))), s) for s in (m.loops[0]["segs"] if m.loops else [])
                    if s["type"] == "arc"]
            s = self._unique(arcs, "arc")
            p = m.P(s["r"])
            return _Term(dim, Constraint("radius", (p,), dim.value, W_HARD, "dimension", dim.id),
                         float(m.x0[p]), True, "arc radius", (p,))
        if dim.kind == "bend_note" and tt == "bend":
            if not dim.anchors.get("feature"):
                raise _Unmatched("no anchors")
            P = [self.to_model(dim, p) for p in dim.anchors["feature"]]
            mid = np.mean(P, axis=0)
            cands = []
            for i, b in enumerate(m.bends):
                bm = (m.xy(b["p0"]) + m.xy(b["p1"])) / 2
                cands.append((float(np.hypot(*(bm - mid))), i))
            i = self._unique(cands, "bend line")
            return _Term(dim, None, 0.0, False, f"bend {i}", (i,))
        if dim.kind == "thickness" and tt == "part":
            return _Term(dim, None, 0.0, False, "part thickness")
        raise _Unmatched(f"unsupported dimension (kind {dim.kind!r}, target {tt!r})")


# --------------------------------------------------------------------------- #
# Scale
# --------------------------------------------------------------------------- #


def _tol(v: float, opt: SolveOptions, kind: str = "length") -> float:
    return max(opt.rel_tol * abs(v), opt.abs_tol_round_mm if kind in ("diameter", "radius") else opt.abs_tol_mm)


def _scale_stage(terms: list[_Term], opt: SolveOptions, fixed: bool, page_long_mm: float | None,
                 report: SolveReport) -> tuple[float, set[str]]:
    """Scale factor (drawn mm -> true mm) and the ids of dimensions that agree with the drawing at that scale."""
    lin = [t for t in terms if t.linear and t.measure > 1e-6]
    sc = report.scale
    if fixed:
        sc.update(k=1.0, source="given scale (--width-mm)", determined=True, verified=True, n_used=0)
        return 1.0, {t.dim.id for t in lin if abs(t.dim.value - t.measure) <= _tol(t.dim.value, opt, t.dim.kind)}
    if not lin:
        sc.update(k=1.0, source="fallback (no length dimension)", determined=False, verified=False, n_used=0)
        report.warnings.append("No dimension fixes the scale: the fallback scale (page assumed A4 or --width-mm) is used.")
        return 1.0, set()
    rho = np.array([t.dim.value / t.measure for t in lin])
    lo, hi = opt.page_long_mm_range
    best = None
    for r in rho:
        inl = [t for t in lin if abs(t.dim.value - r * t.measure) <= _tol(t.dim.value, opt, t.dim.kind)]
        plaus = page_long_mm is None or lo <= r * page_long_mm <= hi
        key = (len(inl), plaus, -sum(abs(math.log(t.dim.value / (r * t.measure))) for t in inl))
        if best is None or key > best[0]:
            best = (key, r, inl, plaus)
    _, r, inl, plaus = best
    for _ in range(3):  # least squares on the absolute error (drawing noise does not grow with length)
        k = float(sum(t.dim.value * t.measure for t in inl) / sum(t.measure ** 2 for t in inl))
        inl = [t for t in lin if abs(t.dim.value - k * t.measure) <= _tol(t.dim.value, opt, t.dim.kind)] or inl
    ids = {t.dim.id for t in inl}
    if len(inl) < 2 and len(lin) >= 2 and len({round(float(x), 3) for x in rho}) > 1:
        # no two dimensions agree on a scale: take none of them unless one is the only plausible
        plausible = [t for t in lin if page_long_mm is None or lo <= (t.dim.value / t.measure) * page_long_mm <= hi]
        if len(plausible) != 1:
            sc.update(k=1.0, source="fallback (dimensions disagree)", determined=False, verified=False, n_used=0)
            report.warnings.append("The dimensions imply different scales and none agrees with another: no dimension "
                                   "was used to set the scale.")
            return 1.0, set()
        k = plausible[0].dim.value / plausible[0].measure
        ids = {plausible[0].dim.id}
    if page_long_mm is not None and not (lo <= k * page_long_mm <= hi):
        sc.update(k=1.0, source="fallback (implied page size implausible)", determined=False, verified=False,
                  n_used=0, rejected_k=k)
        report.warnings.append(f"The scale implied by the dimensions ({k:.3g}x the drawing) would make the page "
                               f"{k * page_long_mm:.0f} mm long (plausible: {lo:g}-{hi:g} mm): not applied.")
        return 1.0, set()
    sc.update(k=k, source="dimensions", determined=True, verified=len(ids) >= 2, n_used=len(ids),
              used_ids=sorted(ids))
    if len(ids) < 2:
        report.warnings.append("The scale rests on a single dimension and cannot be cross-checked.")
    return k, ids


# --------------------------------------------------------------------------- #
# Unreliable readings (lost decimal point, dropped or extra digit)
# --------------------------------------------------------------------------- #

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_GUARDED_KINDS = ("length", "diameter", "radius")


def _sigma_mm(opt: SolveOptions, k: float) -> float:
    """One standard deviation (true mm) of the drawing's own measurement of a distance.

    Each of the two edges that bound a measured distance is located to within half a pen width (sigma =
    stroke / 2 per edge, uniform across the ink), so a distance has sigma = stroke * sqrt(2) / 2. ``stroke_mm`` is in
    drawn mm, hence the factor ``k`` (drawn -> true). With an unknown stroke the grid step of the reconstruction is
    the only resolution we know (``tidy_grid_mm``, 0.5 mm)."""
    if opt.stroke_mm and opt.stroke_mm > 0:
        return float(opt.stroke_mm) * max(k, 1e-9) * math.sqrt(0.5)
    return float(opt.tidy_grid_mm or 0.5)


def _reading_text(d: DimensionInput) -> str:
    """The written number as read: the token of ``d.text`` equal to the value, else the value itself."""
    for tok in _NUM.findall(d.text or ""):
        tok = tok.replace(",", ".")
        try:
            if abs(float(tok) - d.value) < 1e-9:
                return tok
        except ValueError:
            pass
    return f"{d.value:g}"


def _variants(text: str, value: float, alternatives) -> dict[float, tuple[str, bool]]:
    """Values the text could have been before a typical reading error: ``{value: (what, from WP10's own alternatives)}``.

    * lost decimal point with its digit ("146.5" read "146"): value + 0.5 (the half step is what sheet-metal drawings use);
    * lost point only ("146.5" read "1465"): the point inserted at every position;
    * dropped digit ("149" read "14"): one digit (0-9) inserted at every position;
    * extra digit: each digit deleted.
    """
    out: dict[float, tuple[str, bool]] = {}

    def add(w: float, what: str, alt: bool = False) -> None:
        if w > 0 and abs(w - value) > 1e-9:
            out.setdefault(round(float(w), 4), (what, alt))

    def parse(t: str):
        if not t or t.startswith(".") or t.endswith(".") or t.count(".") > 1:
            return None
        if len(t) > 1 and t[0] == "0" and t[1] != ".":
            return None
        try:
            return float(t)
        except ValueError:
            return None

    digits = text.replace(".", "")
    if "." not in text:
        add(value + 0.5, "lost decimal (.5)")
        if digits.isdigit():
            for j in range(1, len(digits)):
                add(int(digits) / 10 ** j, "lost decimal point")
    for i, ch in enumerate(text):
        if ch.isdigit():
            w = parse(text[:i] + text[i + 1:])
            if w is not None:
                add(w, "extra digit")
    for i in range(len(text) + 1):
        for dg in "0123456789":
            w = parse(text[:i] + dg + text[i:])
            if w is not None:
                add(w, "dropped digit")
    for a in alternatives or []:
        add(float(a), "WP10 alternative", True)
    return out


def _assess_reading(t: "_Term", k: float, opt: SolveOptions) -> dict | None:
    """Is a hard WP10 reading suspect given what the drawing shows? ``None`` = no objection.

    Suspect when (a) a variant of the text fits the drawing (within 2 sigma) and fits better than the reading by more
    than 1 sigma (zero margin for a variant WP10 itself lists as an alternative), or (b) the reading is an integer and the drawing
    puts it nearer v + 0.5 than v (a lost ".5" cannot be excluded). A ``suggestion`` is given only when exactly one
    variant fits the drawing within 2 sigma."""
    d = t.dim
    if (not opt.reading_guard or d.source != "wp10" or d.kind not in _GUARDED_KINDS or t.cons is None
            or t.measure <= 1e-6):
        return None
    sigma = _sigma_mm(opt, k)
    u = 2.0 * sigma
    m = k * t.measure
    v = float(d.value)
    ev = abs(v - m)
    text = _reading_text(d)
    var = _variants(text, v, d.alternatives)
    near = sorted((abs(w - m), w, what, alt) for w, (what, alt) in var.items() if abs(w - m) <= u)
    better = [x for x in near if x[0] < ev - (0.0 if x[3] else sigma)]
    half = (opt.half_step_guard and "." not in text and round(v + 0.5, 4) in var and (m - v) > 0.25
            and abs(v + 0.5 - m) <= u)
    if not better and not half:
        return None
    why = better[0][2] if better else "lost decimal (.5)"
    return {"suggestion": float(near[0][1]) if len(near) == 1 else None, "why": why, "drawn": float(m),
            "sigma": sigma, "text": text}


def _variant_hint(t: "_Term", k: float, opt: SolveOptions) -> dict | None:
    """For a WP10 reading that already disagrees with the drawing: the single text variant that fits it, if any."""
    d = t.dim
    if not opt.reading_guard or d.source != "wp10" or d.kind not in _GUARDED_KINDS or t.cons is None or t.measure <= 1e-6:
        return None
    sigma = _sigma_mm(opt, k)
    m = k * t.measure
    text = _reading_text(d)
    near = sorted((abs(w - m), w, what) for w, (what, _a) in _variants(text, float(d.value), d.alternatives).items()
                  if abs(w - m) <= 2.0 * sigma)
    if len(near) != 1:
        return None
    return {"suggestion": float(near[0][1]), "why": near[0][2]}


# --------------------------------------------------------------------------- #
# Output pattern
# --------------------------------------------------------------------------- #


def _arc_angles(c: np.ndarray, p: np.ndarray) -> float:
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0])) % 360.0


def _build_pattern(model: Model, x: np.ndarray, k: float, pat0: FlatPattern, note: dict, opt: SolveOptions,
                   tidy_slots: bool) -> FlatPattern:
    """Rebuild a FlatPattern from parameters ``x`` (already in true mm). Raises ValueError if it cannot."""
    from .reconstruct import _bend_chord  # local import: reconstruct imports solve

    xy = model.xy
    # arcs: make end points exactly lie on the circle by moving the shared node radially
    nodes = {}
    for L in model.loops:
        for s in L["segs"]:
            for e in ("a", "b"):
                nodes.setdefault(s[e], xy(s[e], x).copy())
    for L in model.loops:
        for s in L["segs"]:
            if s["type"] != "arc":
                continue
            c = xy(s["c"], x)
            r = float(x[model.P(s["r"])])
            if r <= 1e-6:
                raise ValueError("degenerate arc")
            s["_r"] = r
            for e in ("a", "b"):
                p = xy(s[e], x)
                d = p - c
                nodes[s[e]] = c + d / max(float(np.hypot(*d)), 1e-12) * r

    def pt(slot_pair) -> Point:
        q = nodes.get(slot_pair)
        q = xy(slot_pair, x) if q is None else q
        return Point(float(q[0]), float(q[1]))

    loops_out: dict[tuple[str, int], Loop] = {}
    for L in model.loops:
        segs = []
        for s in L["segs"]:
            a, b = pt(s["a"]), pt(s["b"])
            if s["type"] == "line":
                segs.append(Line(b, a) if s["rev"] else Line(a, b))
            else:
                c = xy(s["c"], x)
                pS, pE = (b, a) if s["rev"] else (a, b)
                arc = Arc(Point(float(c[0]), float(c[1])), float(s["_r"]),
                          _arc_angles(c, (pS.x, pS.y)), _arc_angles(c, (pE.x, pE.y)))
                if abs(arc.sweep - s["orig"].sweep) > 45.0:
                    raise ValueError("arc sweep changed")
                segs.append(arc)
        loops_out[(L["kind"], L["index"])] = Loop(segs)
    boundary = loops_out[("boundary", -1)]
    cutouts = list(pat0.cutouts)
    for (kind, j), loop in loops_out.items():
        if kind == "cutout":
            cutouts[j] = loop
    scaled_pass = {}
    for j, loop in model.passthrough:
        if j >= 0:
            scaled_pass[j] = _scale_loop(loop, k, tidy_slots, opt)
    for j, loop in scaled_pass.items():
        cutouts[j] = loop
    holes = []
    for i, (cx, cy, d) in enumerate(model.holes):
        holes.append(Hole(Point(float(x[model.P(cx)]), float(x[model.P(cy)])), float(x[model.P(d)])))
    bends = []
    for i, b in enumerate(model.bends):
        p0, p1 = xy(b["p0"], x), xy(b["p1"], x)
        chord = _bend_chord(p0, p1, boundary)
        if chord is None:
            raise ValueError(f"bend {i} no longer crosses the outline")
        o = b["orig"]
        n = note.get(i, {})
        bends.append(BendLine(Point(float(chord[0][0]), float(chord[0][1])),
                              Point(float(chord[1][0]), float(chord[1][1])),
                              n.get("direction", o.direction), float(n.get("angle", o.angle)),
                              float(n.get("inner_radius", o.inner_radius))))
    out = FlatPattern(boundary=boundary, thickness=float(note.get("thickness", pat0.thickness)), holes=holes,
                      cutouts=cutouts, bends=bends, material=pat0.material, metadata=dict(pat0.metadata))
    return out


def _scale_loop(loop: Loop, k: float, tidy: bool, opt: SolveOptions) -> Loop:
    """Scale a pass-through loop (a slot) by ``k``; with tidy, re-round centre, length and width to the grid."""
    from .synthetic import obround_slot

    arcs = [s for s in loop.segments if isinstance(s, Arc)]
    if len(loop.segments) == 4 and len(arcs) == 2:
        c0, c1, r = arcs[0].center, arcs[1].center, arcs[0].radius * k
        cx, cy = k * (c0.x + c1.x) / 2, k * (c0.y + c1.y) / 2
        length, width = k * c0.distance_to(c1) + 2 * r, 2 * r
        vertical = abs(c1.y - c0.y) > abs(c1.x - c0.x)
        g = opt.tidy_grid_mm
        if tidy and g:
            cx, cy = round(cx / g) * g, round(cy / g) * g
            length, width = round(length / g) * g, round(width / g) * g
            if width <= 0 or length <= width:
                length, width = k * c0.distance_to(c1) + 2 * r, 2 * r
        return obround_slot(Point(cx, cy), length, width, vertical)
    segs = []
    for s in loop.segments:
        if isinstance(s, Line):
            segs.append(Line(Point(s.start.x * k, s.start.y * k), Point(s.end.x * k, s.end.y * k)))
        else:
            segs.append(Arc(Point(s.center.x * k, s.center.y * k), s.radius * k, s.start_angle, s.end_angle))
    return Loop(segs)


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #


def _jacobian(comp: _Compiled, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    n = len(x)
    cols = []
    for j in range(n):
        d = np.zeros(n)
        d[j] = eps
        cols.append((comp(x + d) - comp(x - d)) / (2 * eps))
    return np.array(cols).T


def _rank(J: np.ndarray, rcond: float = 1e-5) -> int:
    if J.size == 0:
        return 0
    s = np.linalg.svd(J, compute_uv=False)
    return int((s > rcond * max(s[0], 1e-12)).sum())


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #


def solve_pattern(pattern: FlatPattern, dims: list[DimensionInput] | None, options: SolveOptions | None = None,
                  *, frame: PixelFrame | None = None, align: Alignment | None = None, scale_given: bool = False,
                  page_long_mm: float | None = None) -> SolveResult:
    """Refine ``pattern`` (mm, drawn scale, built without grid rounding) using ``dims``.

    ``frame`` maps ``page_px`` inputs into the pattern's frame, ``align`` maps ``pattern_mm`` inputs. With
    ``scale_given`` the pattern already is in true mm (the user typed a width): the scale stage then only checks.
    ``page_long_mm`` (page long side in drawn mm) enables the plausibility check of a dimension-derived scale.
    Never raises on bad dimensions; returns the drawn pattern with a warning if the refined one is invalid.
    """
    opt = options or SolveOptions()
    dims = list(dims or [])
    report = SolveReport()
    try:
        model = Model(pattern, opt)
    except Exception as e:  # no solvable model: give the drawn pattern back untouched
        report.warnings.append(f"Solver skipped: could not model the pattern ({type(e).__name__}: {e}).")
        for d in dims:
            report.dims.append(DimReport(d.id, d.kind, d.value, d.reliability, "unmatched", "no model"))
        return SolveResult(pattern, report, [], 1.0)
    if not model.loops or model.loops[0]["kind"] != "boundary":
        report.warnings.append("Solver skipped: the outline could not be modelled.")
        for d in dims:
            report.dims.append(DimReport(d.id, d.kind, d.value, d.reliability, "unmatched", "no model"))
        return SolveResult(pattern, report, [], 1.0)
    matcher = _Matcher(model, frame, align)

    # 1. match dimensions to features
    terms: dict[str, _Term] = {}
    drep: dict[str, DimReport] = {}
    for d in dims:
        rep = DimReport(d.id, d.kind, float(d.value), d.reliability, "unmatched")
        drep[d.id] = rep
        try:
            terms[d.id] = matcher.match(d)
        except _Unmatched as e:
            rep.status = "unsupported" if str(e).startswith("unsupported") else "unmatched"
            rep.detail = str(e)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            rep.status = "unmatched"
            rep.detail = f"malformed input ({type(e).__name__}: {e})"
    hard = [t for t in terms.values() if t.dim.reliability == "hard"]
    cand = [t for t in terms.values() if t.dim.reliability == "candidate"]

    # 2./3. scale, solve and conflict analysis. If dimensions are dropped as contradictory the scale is
    # re-estimated without them (they must not leave a trace in it) and the fit is repeated.
    lin_all = [t for t in hard if t.cons is not None]
    gone: dict[str, tuple[str, list[str]]] = {}  # dropped id -> (why, other culprits)

    def fit(pool: list[_Term]):
        rep0 = SolveReport()
        k, agree = _scale_stage(pool, opt, scale_given, page_long_mm, rep0)
        x_obs = model.x0 * k
        base = []
        for c in model.cons:
            if c.kind == "coord":
                base.append(Constraint("coord", c.refs, float(x_obs[c.refs[0]]), c.weight, c.source, c.id))
            else:
                base.append(c)
        active = [t for t in pool if t.dim.id in agree]
        x = _solve(model, base + [t.cons for t in active], x_obs)
        events = []
        for _ in range(len(active) + 2):
            comp = _Compiled([t.cons for t in active], weighted=False)
            resid = {t.dim.id: abs(comp.residual_of(x, t.cons)) for t in active}
            bad = [t for t in active if resid[t.dim.id] > opt.hard_tol_mm]
            if not bad:
                break
            resolvers = []
            for t in bad:
                rest = [u for u in active if u is not t]
                x2 = _solve(model, base + [u.cons for u in rest], x_obs)
                comp2 = _Compiled([u.cons for u in rest], weighted=False)
                if all(abs(comp2.residual_of(x2, u.cons)) <= opt.hard_tol_mm for u in rest):
                    resolvers.append(t)
            group = resolvers or bad
            names = [t.dim.id for t in bad]

            def disagreement(t):
                return abs(t.dim.value - k * t.measure) / max(abs(t.dim.value), 1.0)

            ranked = sorted(group, key=disagreement, reverse=True)
            if resolvers and (len(ranked) == 1 or disagreement(ranked[0]) >= 1.5 * disagreement(ranked[1])
                              and disagreement(ranked[0]) > 0.02):
                drop = [ranked[0]]
                why = "disagrees most with the drawing"
            elif resolvers:
                drop = list(group)
                why = "which one is wrong cannot be told; none was applied"
            else:
                drop = [max(bad, key=lambda t: resid[t.dim.id])]
                why = "largest residual"
            events.append((names, drop, why))
            active = [t for t in active if t not in drop]
            x = _solve(model, base + [t.cons for t in active], x_obs)
        return k, agree, base, x_obs, active, x, events, rep0

    pool = list(lin_all)
    all_events: list = []
    suspects: dict[str, dict] = {}
    n_conflict_rounds = 0
    for _round in range(8):
        k, agree, base, x_obs, active, x, events, rep0 = fit(pool)
        all_events += events
        newly = [t for _n, drop, _w in events for t in drop]
        sus = []
        for t in pool:  # unreliable readings: judged at the scale of this fit, removed, then refit
            if t.dim.id in agree and t not in newly:
                a = _assess_reading(t, k, opt)
                if a is not None:
                    suspects[t.dim.id] = a
                    sus.append(t)
        if newly:
            n_conflict_rounds += 1
        if (not newly or scale_given or n_conflict_rounds >= 3) and not sus:
            break
        pool = [t for t in pool if t not in newly and t not in sus]
    for names, drop, why in all_events:
        for t in drop:
            gone[t.dim.id] = (why, [n for n in names if n != t.dim.id])
    report.scale = rep0.scale
    report.warnings.extend(rep0.warnings)
    for names, drop, why in all_events:
        report.contradictory.append({"culprits": names, "dropped": [t.dim.id for t in drop],
                                     "detail": f"hard dimensions {names} cannot all hold within "
                                               f"{opt.hard_tol_mm:g} mm ({why})"})
    for t in hard:
        rep = drep[t.dim.id]
        if t.cons is None:
            rep.status = "applied_note"
            rep.detail = t.detail
        elif t.dim.id in gone:
            why, others = gone[t.dim.id]
            rep.status = "rejected_conflict"
            rep.culprits = others
            rep.detail = f"{t.detail}: conflicts with {others}; {why}"
        elif t.dim.id in suspects:
            a = suspects[t.dim.id]
            rep.status = "suspect"
            rep.suggestion = a["suggestion"]
            rep.detail = (f"{t.detail}: read {a['text']!r} ({t.dim.value:g}) but the drawing shows {a['drawn']:.1f} "
                          f"(1 sigma {a['sigma']:.2f} mm); possible {a['why']}")
            if a["suggestion"] is not None:
                rep.detail += f"; {a['suggestion']:g} fits the drawing better (suggestion only)"
            rep.detail += "; not applied, drawn geometry kept"
        elif t.dim.id not in agree:
            rep.status = "rejected_disagrees"
            rep.detail = (f"{t.detail}: written {t.dim.value:g} but the drawing shows {k * t.measure:.1f} "
                          f"(tolerance {_tol(t.dim.value, opt, t.dim.kind):.1f}); not applied, drawn geometry kept")
            a = _assess_reading(t, k, opt) or _variant_hint(t, k, opt)
            if a is not None and a["suggestion"] is not None:  # a decimal point / digit error explains the mismatch
                rep.suggestion = a["suggestion"]
                rep.detail += f"; possible {a['why']}: {a['suggestion']:g} fits the drawing (suggestion only)"
    for names, drop, why in all_events:
        for u in active:
            if u.dim.id in names:
                drep[u.dim.id].culprits = [n for n in names if n != u.dim.id]
    for t in active:
        rep = drep[t.dim.id]
        rep.status = "applied"
        rep.detail = t.detail
        rep.moved_mm = float(abs(t.dim.value - k * t.measure))
        # a value that moves the drawing by more than one sigma of the drawing's own measurement is reported
        if rep.moved_mm > 1.0 or (opt.reading_guard and opt.stroke_mm and rep.moved_mm > _sigma_mm(opt, k)):
            rep.detail += f" (moves the drawn geometry by {rep.moved_mm:.1f} mm)"
            rep.notice = f"moves the drawn geometry by {rep.moved_mm:.1f} mm"
        if report.scale.get("source") == "dimensions" and not report.scale.get("verified") and len(active) and \
                t.dim.id in report.scale.get("used_ids", ()):
            rep.notice = (rep.notice + "; " if rep.notice else "") + "sole source of the scale (cannot be cross-checked)"
    report.n_constraints = {"parameters": model.n, "inferred": sum(1 for c in model.cons if c.source in ("inferred", "structural")),
                            "dimensions_applied": len(active)}

    # 4. diagnostics: rank, redundancy, free parameters
    geom = [c for c in model.cons if c.source in ("structural", "inferred") and c.kind != "equal_length"
            and math.isfinite(c.weight)]
    pin = model.P(model.loops[0]["segs"][0]["a"][0]), model.P(model.loops[0]["segs"][0]["a"][1])
    gauge = [Constraint("coord", (pin[0],), float(x[pin[0]]), 1.0), Constraint("coord", (pin[1],), float(x[pin[1]]), 1.0)]
    rows_base = geom + gauge
    Jfull = _jacobian(_Compiled(rows_base + [t.cons for t in active], weighted=False), x)
    r_full = _rank(Jfull)
    for t in active:
        rest = [u.cons for u in active if u is not t]
        Jr = _jacobian(_Compiled(rows_base + rest, weighted=False), x)
        if _rank(Jr) == r_full:
            x2 = _solve(model, base + rest, x_obs)
            implied = _measure(t, x2, model)
            drep[t.dim.id].redundant = True
            drep[t.dim.id].implied = implied
            report.redundant.append({"id": t.dim.id, "implied": float(implied), "written": float(t.dim.value),
                                     "consistent": bool(abs(implied - t.dim.value) <= opt.hard_tol_mm)})
    _, s_, Vt = np.linalg.svd(Jfull, full_matrices=True)
    rk = int((s_ > 1e-5 * max(s_[0], 1e-12)).sum()) if len(s_) else 0
    N = Vt[rk:]
    free = [j for j in range(model.n) if N.shape[0] and float(np.sum(N[:, j] ** 2)) > 1e-4]
    kinds: dict[str, int] = {}
    for j in free:
        lab = model.p_labels[j][0]
        key = "hole diameter" if lab.endswith("diameter") else "arc radius" if lab.endswith("radius") else (
            "vertex" if "vertex" in lab else "bend" if lab.startswith("bend") else "hole centre" if lab.startswith("hole")
            else "arc centre")
        kinds[key] = kinds.get(key, 0) + 1
    report.insufficient = {"free_parameters": len(free), "of": model.n, "by_kind": kinds,
                           "features": [model.p_labels[j][0] for j in free[:40]],
                           "fallback": "free parameters keep the drawn geometry (then the grid tidy-up)"}
    report.scale["determined"] = bool(report.scale.get("determined", False))

    # 5. candidates: check and rank only; never constraints
    solved_pat = None
    for t in cand:
        rep = drep[t.dim.id]
        if t.cons is None:
            rep.status = "candidate_unused"
            rep.detail = "candidate bend/thickness note not applied"
            rep.candidate_use = "not applied (candidate)"
            continue
        meas = _measure(t, x, model)
        options_ = [t.dim.value] + [float(a) for a in t.dim.alternatives]
        ok = [v for v in options_ if abs(v - meas) <= _tol(v, opt, t.dim.kind)]
        rep.status = "checked"
        if len(ok) == 1 and ok[0] == t.dim.value:
            rep.candidate_use = f"checked: {t.dim.value:g} agrees with the solved geometry ({meas:.2f}); not applied"
        elif len(ok) == 1:
            rep.candidate_use = (f"ranked: of {options_} only {ok[0]:g} agrees with the solved geometry "
                                 f"({meas:.2f}); not applied")
        elif len(ok) == 0:
            rep.candidate_use = f"checked: none of {options_} agrees with the solved geometry ({meas:.2f}); not applied"
        else:
            rep.candidate_use = f"checked: several of {options_} agree ({meas:.2f}); not applied"
        rep.detail = t.detail

    # 6. tidy and build (origin at the outline's bottom-left, as reconstruct does)
    note = _notes(active, active, terms, hard)
    def exact(v: np.ndarray) -> np.ndarray:
        v = v.copy()
        for t in active:  # a dimension that holds within tolerance is written exactly (no solver round-off)
            if t.cons.kind in ("diameter", "radius"):
                v[t.cons.refs[0]] = t.cons.value
        return v

    x = exact(x)
    x = _recentre(model, x, k, pattern, note, opt)
    tidy = opt.tidy_grid_mm
    final = None
    attempts = ([True] if tidy else []) + [False]
    for do_tidy in attempts:
        xt = x
        if do_tidy:
            touched = {p for t in active for p in t.params}
            tc = [c for c in base if not (c.kind == "coord" and c.refs[0] not in touched)]
            tc += [Constraint("coord", (p,), round(float(x[p]) / tidy) * tidy, W_TIDY, "tidy")
                   for p in range(model.n) if p not in touched]
            xt = exact(_solve(model, tc + [t.cons for t in active], x))
        try:
            cand_pat = _build_pattern(model, xt, k, pattern, note, opt, do_tidy)
            problems = cand_pat.validate()
        except ValueError as e:
            problems = [str(e)]
            cand_pat = None
        if cand_pat is not None and not problems:
            final = cand_pat
            break
        report.warnings.append(f"Refined pattern{' (tidied)' if do_tidy else ''} was invalid: {problems[0]}")
    if final is None:
        report.warnings.append("The solver output was invalid; the drawn geometry is returned unrefined.")
        report.solved = False
        report.dims = [drep[d.id] for d in dims]
        return SolveResult(pattern, report, model.cons, 1.0)
    report.solved = True
    report.dims = [drep[d.id] for d in dims]
    # dimension values of tidy-rounded free parameters never override an applied dimension (they are pinned)
    return SolveResult(final, report, model.cons + [t.cons for t in active], k)


def _notes(use, active, terms, hard) -> dict:
    """Bend notes (by bend index) and thickness from hard inputs, to be written into the output."""
    note: dict = {}
    for t in hard:
        d = t.dim
        if t.cons is not None:
            continue
        if d.kind == "thickness":
            note["thickness"] = float(d.value)
        elif d.kind == "bend_note" and t.params:
            e = {}
            if d.extra.get("direction") in ("up", "down"):
                e["direction"] = d.extra["direction"]
            if d.extra.get("angle") is not None:
                e["angle"] = float(d.extra["angle"])
            elif d.value and 0 < d.value <= 180:
                e["angle"] = float(d.value)
            if d.extra.get("inner_radius") is not None:
                e["inner_radius"] = float(d.extra["inner_radius"])
            note[t.params[0]] = e
    return note


def _measure(t: _Term, x: np.ndarray, model: Model) -> float:
    """The quantity a term measures, evaluated at the solved parameters."""
    c = t.cons
    if c.kind == "coord_diff":
        return abs(x[c.refs[0]] - x[c.refs[1]])
    if c.kind == "distance":
        return float(np.hypot(x[c.refs[0]] - x[c.refs[2]], x[c.refs[1]] - x[c.refs[3]]))
    return float(x[c.refs[0]])


def _recentre(model: Model, x: np.ndarray, k: float, pat0: FlatPattern, note: dict, opt: SolveOptions) -> np.ndarray:
    """Translate the solution so the outline's bounding box starts at the origin (as ``reconstruct`` does)."""
    from .reconstruct import _segments_bbox

    try:
        pat = _build_pattern(model, x, k, pat0, note, opt, False)
    except ValueError:
        return x
    x0_, _, y0_, _ = _segments_bbox(pat.boundary.segments)
    out = x.copy()
    for p, ax in enumerate(model.p_axis):
        if ax == "x":
            out[p] -= x0_
        elif ax == "y":
            out[p] -= y0_
    return out
