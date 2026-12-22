"""Planar sketch graph: turn detected strokes into closed outlines.

Input: ``Detections`` in page pixels (y down). Output: a ``SketchGraph`` with

* ``nodes`` / ``edges``  snapped corners and the lines/arcs between them;
* ``outer``              the outer loop, oriented counter-clockwise in the CAD
                         sense (see below);
* ``inner``              traced inner loops (rectangular cutouts, ...),
                         oriented clockwise;
* ``bends``              bend lines with their ends snapped onto outer edges;
* ``circles`` / ``slots``  holes and slots, passed through untouched (they are
                         detected as primitives, not traced);
* ``dangling``           edges that belong to no closed loop;
* ``warnings``.

Orientation convention
----------------------
Coordinates are page pixels with y pointing DOWN. "Counter-clockwise in the
CAD sense" means counter-clockwise as the page is *seen* (equivalently, counter-
clockwise after flipping y to a y-up CAD frame). With y down, the plain
shoelace sum ``sum(x_i*y_{i+1} - x_{i+1}*y_i)/2`` is therefore NEGATIVE for the
outer loop and POSITIVE for inner loops. ``SketchGraph.loop_area`` returns the
CAD-signed area (positive = counter-clockwise), i.e. minus the page shoelace.
A loop is a list of ``(edge_id, reversed)``; ``reversed=False`` walks the edge
from ``node_a`` to ``node_b``.

Method (all tolerances scale with the stroke width ``w``):

1. **Endpoint snapping.** Endpoints closer than ``snap_tol`` (default 1.5 w) are
   clustered with union-find. A two-ended cluster of two lines is moved to the
   intersection of the supporting lines when that move is short.
2. **Corner repair.** Hand-drawn corners overshoot or stop short, so two ends
   that did not snap are paired greedily (cheapest first) when the supporting
   lines (or a line and a circle) intersect within ``extend_tol`` of both ends
   and the lines differ by more than 20 degrees; both ends move to the
   intersection. This also trims overshoot. Near-collinear (or tangent, as at a
   fillet) pairs are joined at the midpoint of the gap.
3. **T-junctions.** A still-free end that lies within ``snap_tol`` of another
   edge's interior, or whose own line reaches that edge within ``extend_tol``,
   is attached to it and the host edge is split at that point.
4. **Cleaning.** Zero-length and duplicate edges are dropped; degree-1 spurs are
   pruned repeatedly (reported as dangling); two lines meeting at a degree-2
   node within 10 degrees of straight are merged into one edge (this undoes a
   stroke that was drawn in two pieces).
5. **Face tracing.** A half-edge (DCEL) structure is built with the half-edges
   at each node sorted by angle (arcs use their tangent at the node). Following
   "next = first clockwise from the twin" traces every face boundary; arcs are
   sampled for the signed areas. Each connected component has exactly one
   boundary cycle with negative (y-up) area: its outer boundary. The outer
   boundary of the component with the largest area is the outer loop (reversed
   to run counter-clockwise); outer boundaries of other components lying inside
   it are the inner loops. Edges seen on both sides of the same cycle (bridges)
   are dangling, as are edges of the outer component not on its outer boundary
   (internal chords) and components outside the outer loop; each of the last
   two also raises a warning.
6. **Bends.** Each bend line is extended or trimmed at both ends to the nearest
   crossing with an outer-loop edge along its own line; the two edge ids are
   recorded.
7. If nothing closes, bend lines are tried one at a time as a missing outline
   edge (detectors sometimes classify an outline edge as a bend line).
8. Holes and slots whose centre is outside the outer loop raise a warning.

``draw_graph`` renders the result for visual checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import Detections
from .primitives import ArcSegment, Circle, Segment, Slot

_CORNER_MIN_ANGLE = 20.0  # deg: below this two strokes count as collinear / tangent
_MERGE_MAX_ANGLE = 10.0  # deg: deg-2 node merge threshold


# --------------------------------------------------------------------------- #
# Data structure
# --------------------------------------------------------------------------- #

def _arc_points(arc: ArcSegment, step_deg: float = 8.0) -> np.ndarray:
    sweep = arc.sweep_deg
    n = max(3, int(math.ceil(sweep / step_deg)) + 1)
    a = np.radians(arc.start_deg + sweep * np.linspace(0.0, 1.0, n))
    return np.column_stack((arc.center[0] + arc.radius * np.cos(a), arc.center[1] + arc.radius * np.sin(a)))


def _geom_to_dict(g: Segment | ArcSegment) -> dict:
    if isinstance(g, ArcSegment):
        return {"type": "arc", "center": list(g.center), "radius": g.radius,
                "start_deg": g.start_deg, "end_deg": g.end_deg}
    return {"type": "line", "p0": list(g.p0), "p1": list(g.p1)}


def _geom_from_dict(d: dict) -> Segment | ArcSegment:
    if d["type"] == "arc":
        return ArcSegment(tuple(d["center"]), float(d["radius"]), float(d["start_deg"]), float(d["end_deg"]))
    return Segment(tuple(d["p0"]), tuple(d["p1"]))


@dataclass
class Node:
    id: int
    xy: tuple[float, float]


@dataclass
class Edge:
    id: int
    kind: str  # 'line' | 'arc'
    node_a: int
    node_b: int
    geometry: Segment | ArcSegment  # runs node_a -> node_b (arcs: increasing page angle)
    role: str = "cut"


@dataclass
class BendAttachment:
    segment: Segment  # ends snapped onto the outer loop
    edge_a: int | None  # outer-loop edge hit by segment.p0 (None if none found)
    edge_b: int | None


Loop = list  # list[tuple[int, bool]]: (edge_id, reversed)


@dataclass
class SketchGraph:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    outer: list[tuple[int, bool]] = field(default_factory=list)
    inner: list[list[tuple[int, bool]]] = field(default_factory=list)
    bends: list[BendAttachment] = field(default_factory=list)
    circles: list[Circle] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    dangling: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # ---- geometry helpers ------------------------------------------------- #

    def edge_points(self, edge_id: int, reversed_: bool = False) -> np.ndarray:
        """Edge as a polyline (arcs sampled), in traversal direction."""
        g = self.edges[edge_id].geometry
        pts = _arc_points(g) if isinstance(g, ArcSegment) else np.array([g.p0, g.p1], float)
        return pts[::-1] if reversed_ else pts

    def loop_points(self, loop: list[tuple[int, bool]]) -> np.ndarray:
        """Closed loop as a polygon (first point not repeated)."""
        parts = [self.edge_points(e, r)[:-1] for e, r in loop]
        return np.concatenate(parts) if parts else np.zeros((0, 2))

    def loop_area(self, loop: list[tuple[int, bool]]) -> float:
        """CAD-signed area in px^2: positive when counter-clockwise as seen on the page."""
        p = self.loop_points(loop)
        if len(p) < 3:
            return 0.0
        q = np.roll(p, -1, axis=0)
        return -0.5 * float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))

    # ---- serialisation ---------------------------------------------------- #

    def to_dict(self) -> dict:
        return {
            "nodes": [{"id": n.id, "xy": list(n.xy)} for n in self.nodes],
            "edges": [{"id": e.id, "kind": e.kind, "node_a": e.node_a, "node_b": e.node_b,
                       "geometry": _geom_to_dict(e.geometry), "role": e.role} for e in self.edges],
            "outer": [[e, bool(r)] for e, r in self.outer],
            "inner": [[[e, bool(r)] for e, r in loop] for loop in self.inner],
            "bends": [{"segment": _geom_to_dict(b.segment), "edge_a": b.edge_a, "edge_b": b.edge_b}
                      for b in self.bends],
            "circles": [{"center": list(c.center), "radius": c.radius} for c in self.circles],
            "slots": [{"center": list(s.center), "length": s.length, "width": s.width,
                       "angle_deg": s.angle_deg} for s in self.slots],
            "dangling": list(self.dangling),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, d: dict) -> SketchGraph:
        return cls(
            nodes=[Node(n["id"], tuple(n["xy"])) for n in d["nodes"]],
            edges=[Edge(e["id"], e["kind"], e["node_a"], e["node_b"], _geom_from_dict(e["geometry"]),
                        e.get("role", "cut")) for e in d["edges"]],
            outer=[(e, bool(r)) for e, r in d["outer"]],
            inner=[[(e, bool(r)) for e, r in loop] for loop in d["inner"]],
            bends=[BendAttachment(_geom_from_dict(b["segment"]), b["edge_a"], b["edge_b"]) for b in d["bends"]],
            circles=[Circle(tuple(c["center"]), c["radius"]) for c in d["circles"]],
            slots=[Slot(tuple(s["center"]), s["length"], s["width"], s["angle_deg"]) for s in d["slots"]],
            dangling=list(d["dangling"]),
            warnings=list(d["warnings"]),
        )


# --------------------------------------------------------------------------- #
# Small geometry helpers
# --------------------------------------------------------------------------- #


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _line_line(a: np.ndarray, da: np.ndarray, b: np.ndarray, db: np.ndarray):
    """Intersection of two infinite lines (point+direction); returns (point, s along a, u along b) or None."""
    c = _cross(da, db)
    if abs(c) < 1e-9:
        return None
    ba = b - a
    s = _cross(ba, db) / c
    u = _cross(ba, da) / c
    return a + s * da, s, u


def _line_circle(p: np.ndarray, d: np.ndarray, c: np.ndarray, r: float) -> list[tuple[np.ndarray, float]]:
    f = p - c
    bq = float(f @ d)
    disc = bq * bq - (float(f @ f) - r * r)
    if disc < 0:
        return []
    sq = math.sqrt(disc)
    return [(p + s * d, s) for s in (-bq - sq, -bq + sq)]


def _ang(p: np.ndarray, c: np.ndarray) -> float:
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0])) % 360.0


def _undirected_angle(da: np.ndarray, db: np.ndarray) -> float:
    return math.degrees(math.asin(min(1.0, abs(_cross(da, db)))))


class _UF:
    def __init__(self) -> None:
        self.p: list[int] = []

    def add(self) -> int:
        self.p.append(len(self.p))
        return len(self.p) - 1

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# --------------------------------------------------------------------------- #
# Stage 1-3: snapping, corner repair, T-junctions
# --------------------------------------------------------------------------- #


class _Prim:
    __slots__ = ("kind", "ends", "center", "radius")

    def __init__(self, kind: str, ends: list[int], center=None, radius: float = 0.0):
        self.kind, self.ends, self.center, self.radius = kind, ends, center, radius


class _Snapper:
    def __init__(self, snap: float, ext: float):
        self.snap, self.ext = snap, ext
        self.prims: list[_Prim] = []
        self.pos: list[np.ndarray] = []
        self.uf = _UF()

    # -- construction -- #
    def new_end(self, p) -> int:
        self.pos.append(np.asarray(p, float))
        return self.uf.add()

    def add_line(self, s: Segment) -> None:
        self.prims.append(_Prim("line", [self.new_end(s.p0), self.new_end(s.p1)]))

    def add_arc(self, a: ArcSegment) -> None:
        self.prims.append(_Prim("arc", [self.new_end(a.p0), self.new_end(a.p1)], np.array(a.center, float), a.radius))

    # -- queries -- #
    def p(self, pi: int, k: int) -> np.ndarray:
        return self.pos[self.prims[pi].ends[k]]

    def tangent(self, pi: int, k: int) -> np.ndarray:
        """Unit direction of the supporting line at end k (sign arbitrary)."""
        P = self.prims[pi]
        if P.kind == "line":
            return _unit(self.p(pi, 1) - self.p(pi, 0))
        a = math.radians(_ang(self.p(pi, k), P.center))
        return np.array([-math.sin(a), math.cos(a)])

    def length(self, pi: int) -> float:
        P = self.prims[pi]
        if P.kind == "line":
            return float(np.hypot(*(self.p(pi, 1) - self.p(pi, 0))))
        return math.radians((_ang(self.p(pi, 1), P.center) - _ang(self.p(pi, 0), P.center)) % 360.0) * P.radius

    def reach(self, pi: int) -> float:
        """How far an end of stroke ``pi`` may move to meet a neighbour. A long stroke that stops short
        of a corner (detectors drop the ink around a bend line, leaving gaps of several percent of the
        drawing) may close a longer gap than a short one."""
        return max(self.ext, 0.2 * self.length(pi))

    def outward(self, pi: int, k: int) -> np.ndarray:
        t = self.tangent(pi, k)
        return t if k == 1 else -t

    # -- corner point for two ends of different prims -- #
    def corner_point(self, pi: int, ka: int, pj: int, kb: int):
        a, b = self.p(pi, ka), self.p(pj, kb)
        Ea, Eb = self.reach(pi), self.reach(pj)
        Pa, Pb = self.prims[pi], self.prims[pj]
        ta, tb = self.tangent(pi, ka), self.tangent(pj, kb)
        gap = float(np.hypot(*(a - b)))
        if _undirected_angle(ta, tb) > _CORNER_MIN_ANGLE:
            cands: list[np.ndarray] = []
            if Pa.kind == "line" and Pb.kind == "line":
                r = _line_line(a, ta, b, tb)
                if r is not None:
                    cands = [r[0]]
            elif Pa.kind == "line" or Pb.kind == "line":
                if Pa.kind == "line":
                    lp, ld, arc = a, ta, Pb
                else:
                    lp, ld, arc = b, tb, Pa
                cands = [q for q, _ in _line_circle(lp, ld, arc.center, arc.radius)]
            else:
                cands = [(a + b) / 2]
            best, bc = None, None
            for X in cands:
                da_, db_ = float(np.hypot(*(X - a))), float(np.hypot(*(X - b)))
                if da_ <= Ea and db_ <= Eb and (bc is None or da_ + db_ < bc):
                    best, bc = X, da_ + db_
            if best is not None:
                return best, bc
            return None
        E = max(self.ext, 0.15 * min(self.length(pi), self.length(pj)))
        if gap > E:
            return None
        if Pa.kind == "line" and Pb.kind == "line":
            if abs(_cross(b - a, ta)) > 0.5 * self.ext or abs(_cross(a - b, tb)) > 0.5 * self.ext:
                return None
        return (a + b) / 2, gap

    # -- phases -- #
    def cluster_sizes(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for i in range(len(self.pos)):
            r = self.uf.find(i)
            out[r] = out.get(r, 0) + 1
        return out

    def snap_ends(self) -> None:
        owner = {}
        for pi, P in enumerate(self.prims):
            for k in (0, 1):
                owner[P.ends[k]] = (pi, k)
        ids = list(owner)
        if len(ids) < 2:
            return
        xy = np.array([self.pos[i] for i in ids])
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        def cost(ii: int, jj: int) -> float:
            # Prefer pairs whose supporting lines meet near the ends: a short chamfer or fillet must not
            # be skipped because the two long edges beside it happen to end a few pixels apart.
            r = self.corner_point(*owner[ids[ii]], *owner[ids[jj]])
            return r[1] if r is not None else 2.0 * d[ii, jj]

        pairs = sorted((cost(ii, jj), ii, jj) for ii in range(len(ids)) for jj in range(ii + 1, len(ids))
                       if d[ii, jj] <= self.snap and owner[ids[ii]][0] != owner[ids[jj]][0])
        prims_in: dict[int, set[int]] = {}  # cluster root -> prims it already holds
        for i in ids:
            prims_in[i] = {owner[i][0]}
        for _, ii, jj in pairs:  # closest first; never merge the two ends of one stroke
            ra, rb = self.uf.find(ids[ii]), self.uf.find(ids[jj])
            if ra == rb or prims_in[ra] & prims_in[rb]:
                continue
            self.uf.union(ra, rb)
            root = self.uf.find(ra)
            prims_in[root] = prims_in[ra] | prims_in[rb]
        groups: dict[int, list[int]] = {}
        for i in ids:
            groups.setdefault(self.uf.find(i), []).append(i)
        for members in groups.values():
            if len(members) < 2:
                continue
            mean = np.mean([self.pos[i] for i in members], axis=0)
            target = mean
            if len(members) == 2:
                (pi, ka), (pj, kb) = owner[members[0]], owner[members[1]]
                r = self.corner_point(pi, ka, pj, kb)
                if r is not None and float(np.hypot(*(r[0] - mean))) <= self.reach(pi):
                    target = r[0]
            for i in members:
                self.pos[i] = target.copy()

    def repair_corners(self) -> None:
        sizes = self.cluster_sizes()
        free = [(pi, k) for pi, P in enumerate(self.prims) for k in (0, 1)
                if sizes[self.uf.find(P.ends[k])] == 1]
        cands = []
        for x in range(len(free)):
            for y in range(x + 1, len(free)):
                (pi, ka), (pj, kb) = free[x], free[y]
                if pi == pj:
                    continue
                r = self.corner_point(pi, ka, pj, kb)
                if r is not None:
                    cands.append((r[1], x, y, r[0]))
        cands.sort(key=lambda c: c[0])
        used: set[int] = set()
        for _, x, y, X in cands:
            if x in used or y in used:
                continue
            used.update((x, y))
            ea, eb = self.prims[free[x][0]].ends[free[x][1]], self.prims[free[y][0]].ends[free[y][1]]
            self.pos[ea], self.pos[eb] = X.copy(), X.copy()
            self.uf.union(ea, eb)

    def _host_point(self, pi: int, k: int, hi: int):
        """Best attachment point of free end (pi, k) on host prim hi, or None. Returns (Y, dist)."""
        e = self.p(pi, k)
        H = self.prims[hi]
        P = self.prims[pi]
        best = None
        h0, h1 = self.p(hi, 0), self.p(hi, 1)
        if H.kind == "line":
            hd = h1 - h0
            hl = float(np.hypot(*hd))
            if hl < 1e-9:
                return None
            hu = hd / hl
            t = float((e - h0) @ hu)
            if 0.0 < t < hl:
                dist = abs(_cross(e - h0, hu))
                if dist <= self.snap:
                    best = (h0 + t * hu, dist)
            if P.kind == "line":
                r = _line_line(e, self.outward(pi, k), h0, hu)
                if r is not None and _undirected_angle(self.outward(pi, k), hu) > _CORNER_MIN_ANGLE:
                    Y, s, u = r
                    if abs(s) <= self.reach(pi) and -self.snap <= u <= hl + self.snap:
                        if best is None or abs(s) < best[1]:
                            best = (Y, abs(s))
        else:
            c, rad = H.center, H.radius
            a0, a1 = _ang(h0, c), _ang(h1, c)
            sweep = (a1 - a0) % 360.0
            tol_deg = math.degrees(self.snap / max(rad, 1e-9))

            def in_arc(pt):
                dd = (_ang(pt, c) - a0) % 360.0
                return dd <= sweep + tol_deg or dd >= 360.0 - tol_deg

            vec = e - c
            dist = abs(float(np.hypot(*vec)) - rad)
            if dist <= self.snap and in_arc(e) and float(np.hypot(*vec)) > 1e-9:
                best = (c + rad * _unit(vec), dist)
            if P.kind == "line":
                u_dir = self.outward(pi, k)
                for Y, s in _line_circle(e, u_dir, c, rad):
                    if abs(s) <= self.reach(pi) and in_arc(Y) and _undirected_angle(u_dir, _unit(Y - c)) < 70 \
                            and (best is None or abs(s) < best[1]):
                        best = (Y, abs(s))
        if best is None:
            return None
        return best

    def attach_t_junctions(self) -> None:
        sizes = self.cluster_sizes()
        free = [(pi, k) for pi, P in enumerate(self.prims) for k in (0, 1)
                if sizes[self.uf.find(P.ends[k])] == 1]
        for pi, k in free:
            eid = self.prims[pi].ends[k]
            if sum(1 for j in range(len(self.pos)) if self.uf.find(j) == self.uf.find(eid)) != 1:
                continue
            best = None
            for hi in range(len(self.prims)):
                if hi == pi:
                    continue
                r = self._host_point(pi, k, hi)
                if r is not None and (best is None or r[1] < best[2]):
                    best = (hi, r[0], r[1])
            if best is None:
                continue
            hi, Y, _ = best
            H = self.prims[hi]
            for kk in (0, 1):  # near a host end: join that node instead of splitting
                if float(np.hypot(*(Y - self.p(hi, kk)))) <= self.snap:
                    self.pos[eid] = self.p(hi, kk).copy()
                    self.uf.union(eid, H.ends[kk])
                    break
            else:
                na, nb = self.new_end(Y), self.new_end(Y)
                H2 = _Prim(H.kind, [nb, H.ends[1]], H.center, H.radius)
                H.ends[1] = na
                self.uf.union(na, nb)
                self.prims.append(H2)
                self.pos[eid] = Y.copy()
                self.uf.union(eid, na)


# --------------------------------------------------------------------------- #
# Stage 4-5: cleaning, tracing
# --------------------------------------------------------------------------- #


class _E:
    __slots__ = ("id", "kind", "na", "nb", "geom", "center", "radius")

    def __init__(self, id_, kind, na, nb, geom, center=None, radius=0.0):
        self.id, self.kind, self.na, self.nb, self.geom, self.center, self.radius = id_, kind, na, nb, geom, center, radius


def _make_geom(kind: str, pa: np.ndarray, pb: np.ndarray, center, radius):
    if kind == "line":
        return Segment((float(pa[0]), float(pa[1])), (float(pb[0]), float(pb[1])))
    return ArcSegment((float(center[0]), float(center[1])), float(radius), _ang(pa, center), _ang(pb, center))


def _half_points(e: _E, rev: bool) -> np.ndarray:
    g = e.geom
    pts = _arc_points(g) if e.kind == "arc" else np.array([g.p0, g.p1], float)
    return pts[::-1] if rev else pts


def _half_angle(e: _E, rev: bool) -> float:
    """y-up angle of the half-edge's departure direction."""
    g = e.geom
    if e.kind == "line":
        d = np.subtract(g.p1, g.p0) if not rev else np.subtract(g.p0, g.p1)
    else:
        if not rev:
            a = math.radians(g.start_deg)
            d = np.array([-math.sin(a), math.cos(a)])
        else:
            a = math.radians(g.end_deg)
            d = np.array([math.sin(a), -math.cos(a)])
    return math.atan2(-d[1], d[0])


def _trace_cycles(edges: dict[int, _E]) -> list[list[tuple[int, bool]]]:
    outs: dict[int, list[tuple[float, tuple[int, bool]]]] = {}
    for e in edges.values():
        outs.setdefault(e.na, []).append((_half_angle(e, False), (e.id, False)))
        outs.setdefault(e.nb, []).append((_half_angle(e, True), (e.id, True)))
    index: dict[tuple[int, bool], tuple[int, int]] = {}
    for n, lst in outs.items():
        lst.sort(key=lambda t: t[0])
        for i, (_, h) in enumerate(lst):
            index[h] = (n, i)
    seen: set[tuple[int, bool]] = set()
    cycles = []
    for h0 in index:
        if h0 in seen:
            continue
        cyc, h = [], h0
        while h not in seen:
            seen.add(h)
            cyc.append(h)
            e = edges[h[0]]
            v = e.nb if not h[1] else e.na
            lst = outs[v]
            _, i = index[(h[0], not h[1])]
            h = lst[(i - 1) % len(lst)][1]
        cycles.append(cyc)
    return cycles


def _cycle_area(edges: dict[int, _E], cyc: list[tuple[int, bool]]) -> float:
    """CAD-signed (y-up) area: positive for bounded faces."""
    p = np.concatenate([_half_points(edges[e], r)[:-1] for e, r in cyc])
    q = np.roll(p, -1, axis=0)
    return -0.5 * float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def _point_in_polygon(pt, poly: np.ndarray) -> bool:
    x, y = pt
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = poly[i][0], poly[i][1], poly[j][0], poly[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _prune_and_merge(edges: dict[int, _E], pos: dict[int, np.ndarray], snap: float, dangling: list[int]) -> None:
    """Remove spurs (degree-1 chains) and merge near-straight deg-2 line pairs. In place."""
    changed = True
    while changed:
        changed = False
        deg: dict[int, int] = {}
        for e in edges.values():
            deg[e.na] = deg.get(e.na, 0) + 1
            deg[e.nb] = deg.get(e.nb, 0) + 1
        leaf = [e for e in edges.values() if deg[e.na] == 1 or deg[e.nb] == 1]
        if leaf:
            for e in leaf:
                dangling.append(e.id)
                del edges[e.id]
            changed = True
            continue
        at: dict[int, list[_E]] = {}
        for e in edges.values():
            at.setdefault(e.na, []).append(e)
            at.setdefault(e.nb, []).append(e)
        for n, lst in at.items():
            if len(lst) != 2 or lst[0].id == lst[1].id:
                continue
            e1, e2 = lst
            if e1.kind != "line" or e2.kind != "line":
                continue
            f1 = e1.nb if e1.na == n else e1.na
            f2 = e2.nb if e2.na == n else e2.na
            if f1 == f2:
                continue
            d1 = _unit(pos[n] - pos[f1])
            d2 = _unit(pos[f2] - pos[n])
            if _undirected_angle(d1, d2) > _MERGE_MAX_ANGLE or float(d1 @ d2) < 0:
                continue
            if abs(_cross(pos[n] - pos[f1], _unit(pos[f2] - pos[f1]))) > 2.5 * snap:
                continue
            e1.na, e1.nb = f1, f2
            e1.geom = _make_geom("line", pos[f1], pos[f2], None, 0)
            del edges[e2.id]
            changed = True
            break


# --------------------------------------------------------------------------- #
# Bends
# --------------------------------------------------------------------------- #


def _attach_bend(seg: Segment, outer: list[tuple[int, bool]], graph: SketchGraph, tol: float, max_reach: float):
    p0, p1 = np.array(seg.p0, float), np.array(seg.p1, float)
    L = float(np.hypot(*(p1 - p0)))
    if L < 1e-9:
        return seg, None, None
    d = (p1 - p0) / L
    hits: list[tuple[float, int]] = []
    for eid, _ in outer:
        g = graph.edges[eid].geometry
        if isinstance(g, ArcSegment):
            c = np.array(g.center)
            for Y, s in _line_circle(p0, d, c, g.radius):
                dd = (_ang(Y, c) - g.start_deg) % 360.0
                td = math.degrees(tol / max(g.radius, 1e-9))
                if dd <= g.sweep_deg + td or dd >= 360.0 - td:
                    hits.append((s, eid))
        else:
            q0, q1 = np.array(g.p0), np.array(g.p1)
            ql = float(np.hypot(*(q1 - q0)))
            if ql < 1e-9:
                continue
            r = _line_line(p0, d, q0, (q1 - q0) / ql)
            if r is None or _undirected_angle(d, (q1 - q0) / ql) < 5.0:
                continue
            _, s, u = r
            if -tol <= u <= ql + tol:
                hits.append((s, eid))
    if not hits:
        return seg, None, None
    h0 = min(hits, key=lambda h: abs(h[0]))
    h1 = min(hits, key=lambda h: abs(h[0] - L))
    if abs(h0[0]) > max_reach:
        h0 = None
    if abs(h1[0] - L) > max_reach:
        h1 = None
    if h0 is not None and h1 is not None and abs(h0[0] - h1[0]) < 1e-6:
        # a single crossing: give it to whichever end is closer
        if abs(h0[0]) <= abs(h0[0] - L):
            h1 = None
        else:
            h0 = None
    q0 = p0 + h0[0] * d if h0 else p0
    q1 = p0 + h1[0] * d if h1 else p1
    return Segment((float(q0[0]), float(q0[1])), (float(q1[0]), float(q1[1]))), (h0[1] if h0 else None), (h1[1] if h1 else None)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def build_graph(det: Detections, *, snap_tol: float | None = None, extend_tol: float | None = None) -> SketchGraph:
    """Build the planar sketch graph from detections (see module docstring).

    If no outline closes and there are bend lines, each bend line is tried in turn as a missing outline
    edge (a dashed or faint outline edge can be classified as a bend line); the first promotion that
    closes an outline is kept and reported in ``warnings``.
    """
    graph = _build_graph(det, snap_tol, extend_tol)
    if graph.outer or not det.bend_lines:
        return graph
    for i, b in enumerate(det.bend_lines):
        trial = Detections(
            cut_lines=[*det.cut_lines, b], bend_lines=[x for j, x in enumerate(det.bend_lines) if j != i],
            holes=det.holes, slots=det.slots, arcs=det.arcs, stroke_width=det.stroke_width,
            drawing_size=det.drawing_size)
        g2 = _build_graph(trial, snap_tol, extend_tol)
        if g2.outer:
            g2.warnings.append(f"bend line {i} was used as a missing outline edge")
            return g2
    return graph


def _build_graph(det: Detections, snap_tol: float | None, extend_tol: float | None) -> SketchGraph:
    graph = SketchGraph(circles=list(det.holes), slots=list(det.slots))
    cut = [s for s in det.cut_lines if s.length > 1e-6]
    arcs = list(det.arcs)

    pts = [np.array(p) for s in cut for p in (s.p0, s.p1)] + [np.array(p) for a in arcs for p in (a.p0, a.p1)]
    if pts:
        P = np.array(pts)
        bbox = float(np.hypot(*(P.max(axis=0) - P.min(axis=0))))
    else:
        bbox = 0.0
    size = det.drawing_size if det.drawing_size > 0 else bbox
    w = det.stroke_width if det.stroke_width > 0 else max(2.0, 0.006 * size)
    snap = float(snap_tol) if snap_tol is not None else 1.5 * w
    ext = float(extend_tol) if extend_tol is not None else max(4.0 * w, 0.03 * size)

    if not cut and not arcs:
        graph.warnings.append("no cut geometry detected")
        _finish_features(graph, [])
        return graph

    sn = _Snapper(snap, ext)
    for s in cut:
        if s.length >= 0.5 * w:
            sn.add_line(s)
    for a in arcs:
        sn.add_arc(a)
    sn.snap_ends()
    sn.repair_corners()
    sn.attach_t_junctions()

    # ---- nodes ---- #
    root_node: dict[int, int] = {}
    members: dict[int, list[int]] = {}
    for i in range(len(sn.pos)):
        members.setdefault(sn.uf.find(i), []).append(i)
    node_pos: dict[int, np.ndarray] = {}
    for r, m in members.items():
        root_node[r] = len(root_node)
        node_pos[root_node[r]] = np.mean([sn.pos[i] for i in m], axis=0)

    # ---- edges (drop degenerate and duplicate) ---- #
    edges: dict[int, _E] = {}
    seen_pairs: list[_E] = []
    for P_ in sn.prims:
        na, nb = root_node[sn.uf.find(P_.ends[0])], root_node[sn.uf.find(P_.ends[1])]
        if na == nb:
            continue
        dup = False
        for o in seen_pairs:
            if {o.na, o.nb} == {na, nb} and o.kind == P_.kind:
                if o.kind == "line" or (float(np.hypot(*(o.center - P_.center))) <= snap and abs(o.radius - P_.radius) <= snap):
                    dup = True
                    break
        if dup:
            continue
        e = _E(len(edges), P_.kind, na, nb, _make_geom(P_.kind, node_pos[na], node_pos[nb], P_.center, P_.radius),
               P_.center, P_.radius)
        edges[e.id] = e
        seen_pairs.append(e)

    all_ids = set(edges)
    dangling: list[int] = []

    # ---- prune / merge / bridges / faces; repeat while internal chords are removed ---- #
    n_internal = outside_total = 0
    while True:
        while True:
            _prune_and_merge(edges, node_pos, snap, dangling)
            cycles = _trace_cycles(edges) if edges else []
            bridges = {eid for cyc in cycles for eid in {e for e, _ in cyc}
                       if sum(1 for e, _ in cyc if e == eid) == 2}
            if not bridges:
                break
            for eid in bridges:
                dangling.append(eid)
                del edges[eid]

        comp = _UF()
        cid = {n: comp.add() for n in node_pos}
        for e in edges.values():
            comp.union(cid[e.na], cid[e.nb])
        outer_cycles: dict[int, tuple[float, list[tuple[int, bool]]]] = {}
        for cyc in cycles:
            area = _cycle_area(edges, cyc)
            if area < 0:
                c = comp.find(cid[edges[cyc[0][0]].na if not cyc[0][1] else edges[cyc[0][0]].nb])
                if c not in outer_cycles or area < outer_cycles[c][0]:
                    outer_cycles[c] = (area, cyc)

        inner_cycles: list[list[tuple[int, bool]]] = []
        outer_cyc: list[tuple[int, bool]] = []
        if not outer_cycles:
            break
        main_c = min(outer_cycles, key=lambda c: outer_cycles[c][0])
        outer_cyc = [(e, not r) for e, r in reversed(outer_cycles[main_c][1])]
        outer_poly = np.concatenate([_half_points(edges[e], r)[:-1] for e, r in outer_cyc])
        kept_ids = {e for e, _ in outer_cyc}
        outside = 0
        for c, (_, cyc) in outer_cycles.items():
            if c == main_c:
                continue
            n0 = edges[cyc[0][0]].na
            if _point_in_polygon(tuple(node_pos[n0]), outer_poly):
                inner_cycles.append(cyc)
                kept_ids |= {e for e, _ in cyc}
            else:
                outside += 1
        outside_total += outside
        extra = set(edges) - kept_ids
        if not extra:
            break
        # Edges on no outline (internal chords, e.g. a bend line detected as solid, or shapes outside the
        # outer loop) are dangling. Removing them can leave a straight pair at a node, so go round again.
        n_internal += len(extra)
        dangling.extend(sorted(extra))
        for eid in extra:
            del edges[eid]
    if outside_total:
        graph.warnings.append(f"{outside_total} closed shape(s) lie outside the outer loop; ignored")
    if n_internal:
        graph.warnings.append(f"{n_internal} edge(s) not on any outline; reported as dangling")
    if not outer_cycles:
        graph.warnings.append("outline is not closed: no closed loop found")
        dangling.extend(sorted(edges))
        edges.clear()

    # ---- finalise ids ---- #
    keep_ids = sorted(set(edges) | set(dangling))
    # dangling edges that were deleted from `edges` still need geometry: recover from the first build
    final_edges: dict[int, _E] = {}
    for e in seen_pairs:
        if e.id in keep_ids:
            final_edges[e.id] = e
    new_id = {old: i for i, old in enumerate(sorted(final_edges))}
    used_nodes = sorted({n for e in final_edges.values() for n in (e.na, e.nb)})
    new_node = {old: i for i, old in enumerate(used_nodes)}
    graph.nodes = [Node(new_node[n], (float(node_pos[n][0]), float(node_pos[n][1]))) for n in used_nodes]
    for old in sorted(final_edges):
        e = final_edges[old]
        graph.edges.append(Edge(new_id[old], e.kind, new_node[e.na], new_node[e.nb], e.geom))
    graph.outer = [(new_id[e], r) for e, r in outer_cyc]
    graph.inner = [[(new_id[e], r) for e, r in cyc] for cyc in inner_cycles]
    graph.dangling = sorted({new_id[e] for e in dangling if e in new_id})

    # ---- bends and features ---- #
    reach = max(0.5 * size, 10 * w)
    for b in det.bend_lines:
        if graph.outer:
            seg, ea, eb = _attach_bend(b, graph.outer, graph, snap, reach)
            if ea is None and eb is None:
                graph.warnings.append("a bend line crosses no outline edge")
        else:
            seg, ea, eb = b, None, None
        graph.bends.append(BendAttachment(seg, ea, eb))
    _finish_features(graph, graph.outer)
    return graph


def _finish_features(graph: SketchGraph, outer) -> None:
    if not outer:
        return
    poly = graph.loop_points(outer)
    for i, c in enumerate(graph.circles):
        if not _point_in_polygon(c.center, poly):
            graph.warnings.append(f"hole {i} lies outside the outer loop")
    for i, s in enumerate(graph.slots):
        if not _point_in_polygon(s.center, poly):
            graph.warnings.append(f"slot {i} lies outside the outer loop")


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #


def draw_graph(page: np.ndarray, graph: SketchGraph) -> np.ndarray:
    """Overlay: outer loop blue, inner loops magenta, dangling red, bends green, nodes yellow dots."""
    vis = page.copy() if page.ndim == 3 else cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    t = max(2, int(round(min(vis.shape[:2]) / 250)))

    def poly(eid: int) -> np.ndarray:
        return np.round(graph.edge_points(eid)).astype(np.int32).reshape(-1, 1, 2)

    for loop, colour in [(graph.outer, (200, 110, 0))] + [(lp, (200, 0, 200)) for lp in graph.inner]:
        for eid, _ in loop:
            cv2.polylines(vis, [poly(eid)], False, colour, t, cv2.LINE_AA)
    for eid in graph.dangling:
        cv2.polylines(vis, [poly(eid)], False, (0, 0, 230), t, cv2.LINE_AA)
    for b in graph.bends:
        cv2.line(vis, tuple(int(round(v)) for v in b.segment.p0), tuple(int(round(v)) for v in b.segment.p1),
                 (0, 170, 0), t, cv2.LINE_AA)
    for c in graph.circles:
        cv2.circle(vis, (int(round(c.center[0])), int(round(c.center[1]))), int(round(c.radius)),
                   (150, 150, 0), t, cv2.LINE_AA)
    for s in graph.slots:
        box = cv2.boxPoints(((s.center[0], s.center[1]), (s.length, s.width), s.angle_deg))
        cv2.polylines(vis, [box.astype(np.int32)], True, (150, 150, 0), t, cv2.LINE_AA)
    for n in graph.nodes:
        cv2.circle(vis, (int(round(n.xy[0])), int(round(n.xy[1]))), t + 2, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(round(n.xy[0])), int(round(n.xy[1]))), t + 2, (0, 0, 0), 1, cv2.LINE_AA)
    return vis
