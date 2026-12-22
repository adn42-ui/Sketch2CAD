"""Read a DXF back into a FlatPattern (the inverse of dxf_export).

Purpose
-------
Labelling real photos: run ``convert`` on a photo, fix the resulting DXF by
hand in any CAD program, then import it here to get ground-truth JSON. So the
importer must read our own DXFs exactly *and* tolerate files re-saved or
edited by other CAD programs.

Method
------
1. **Units.** ``$INSUNITS`` is honoured (mm, cm, m, inch, feet, ...) and all
   coordinates are converted to mm. Unitless (0) is taken as mm with a warning.
2. **Entities.** The modelspace is walked; ``INSERT`` blocks are exploded
   (recursively) and their contents processed. Layer names are matched
   case-insensitively. Entities on layers other than ``CUT``, ``BEND_UP``,
   ``BEND_DOWN`` and ``BEND_NOTES`` are ignored, with one summary warning.
3. **CUT layer.** ``LINE``, ``ARC``, ``CIRCLE``, ``LWPOLYLINE`` and 2D
   ``POLYLINE`` (bulges become arcs; a closed flag adds the closing piece) are
   read. ``SPLINE`` and ``ELLIPSE`` are NOT approximated: they are skipped
   with a warning (the part will then usually show up as an unclosed chain).
   Entities mirrored through an extrusion vector of (0, 0, -1) are handled;
   any other extrusion is skipped with a warning.
4. **Chaining.** Line/arc pieces are joined into closed loops: endpoints
   within ``tol`` mm are clustered into nodes (so gaps of a few microns and
   pieces drawn in either direction are fine), exact duplicate pieces are
   dropped, and each connected group is walked. A group is a loop only if every
   node touches exactly two piece ends; otherwise the group is reported in a
   warning and skipped. Line endpoints are snapped to their node so loops close
   exactly. A node that has an arc end takes that end as its position, so lines
   snap exactly onto arcs; any other arc end at the node keeps its centre and
   radius and has its end angle moved onto the node (exact for tangent arcs; a
   warning is given if a residual above 1e-4 mm remains).
5. **Roles.** Loops are normalised to counter-clockwise order. The largest-area
   loop is the boundary; the other loops inside it are cutouts. ``CIRCLE``
   entities are holes (those outside the boundary are dropped with a warning).
   A one-piece full-circle loop therefore comes back as a hole.
6. **Bends.** A ``LINE`` (or 2-vertex polyline) on ``BEND_UP`` / ``BEND_DOWN``
   gives a BendLine whose direction comes from the layer. Angle and inner
   radius come from the nearest not-yet-used ``BEND_NOTES`` TEXT/MTEXT that
   parses like the exported "UP 90° R1.5" (variants such as "UP 90 R1.5",
   "DN", "DOWN" and the "%%d" degree code are accepted). A note only matches a
   bend within max(15 mm, half the bend length) of the line (TEXT position is
   its alignment point, MTEXT its insert point). A missing note gives
   90 degrees and radius = thickness, with a warning. Note radii are in drawing
   units, so they are scaled to mm like the geometry.
7. **Thickness.** Taken from the ``SKETCH2CAD_THICKNESS`` header custom
   property written by dxf_export; the ``thickness`` argument (mm), if given,
   takes precedence. If neither exists a ValueError is raised.
8. The result is checked with ``FlatPattern.validate`` and any problems are
   added to the warnings.

Unsupported: SPLINE/ELLIPSE, non-uniformly scaled block inserts, 3D
polylines, a drawing with no closed outline at all (raises DxfImportError).

CLI: ``python -m sketch2cad.dxf_import file.dxf [--thickness T] [--out label.json]``
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import ezdxf
from ezdxf.document import Drawing

from .dxf_export import BEND_LAYERS, CUT_LAYER, NOTES_LAYER, SCHEMA_VAR, THICKNESS_VAR
from .geometry import SCHEMA_VERSION, SUPPORTED_SCHEMAS, Arc, BendLine, FlatPattern, Hole, Line, Loop, Point

_BEND_DIRECTIONS = {name.upper(): d for d, name in BEND_LAYERS.items()}
#: A note matches a bend only within max(this, half the bend length) of the bend line.
NOTE_MAX_DISTANCE_MM = 15.0
_KNOWN_LAYERS = {CUT_LAYER.upper(), NOTES_LAYER.upper(), *_BEND_DIRECTIONS}


class DxfImportError(ValueError):
    """The DXF cannot be turned into a flat pattern."""

    def __init__(self, message: str, warnings: list[str] | None = None):
        super().__init__(message)
        self.warnings = warnings or []


@dataclass
class ImportResult:
    pattern: FlatPattern
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Entity extraction
# --------------------------------------------------------------------------- #


def _iter_entities(entities, depth: int = 0):
    """Yield entities, exploding INSERTs recursively."""
    for e in entities:
        if e.dxftype() == "INSERT":
            if depth >= 8:
                continue
            try:
                virtual = list(e.virtual_entities())
            except Exception:  # noqa: BLE001 - malformed block; skip it
                continue
            yield from _iter_entities(virtual, depth + 1)
        else:
            yield e


def _mirror(e) -> int | None:
    """+1 if the entity's OCS equals WCS, -1 if mirrored in x, None if unsupported."""
    ext = e.dxf.get("extrusion", (0, 0, 1))
    if abs(ext[0]) < 1e-9 and abs(ext[1]) < 1e-9:
        return 1 if ext[2] > 0 else -1
    return None


def _arc_from_3pts(p0, pm, p1) -> Arc | None:
    """CCW Arc through three points (start, middle, end of a swept arc)."""
    ax, ay = p0
    bx, by = pm
    cx, cy = p1
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)  # >0: p0->pm->p1 turns left (CCW)
    a0 = math.degrees(math.atan2(ay - uy, ax - ux))
    a1 = math.degrees(math.atan2(cy - uy, cx - ux))
    if cross > 0:
        return Arc(Point(ux, uy), r, a0 % 360, a1 % 360)
    return Arc(Point(ux, uy), r, a1 % 360, a0 % 360)


def _bulge_arc(p1, p2, bulge: float) -> Arc | None:
    """Arc for a polyline vertex pair with a bulge (stored CCW)."""
    d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if d < 1e-12:
        return None
    theta = 4 * math.atan(bulge)  # signed sweep, + = CCW
    h = (d / 2) / math.tan(theta / 2)
    mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    nx, ny = -(p2[1] - p1[1]) / d, (p2[0] - p1[0]) / d  # left normal
    cx, cy = mx + nx * h, my + ny * h
    r = math.hypot(p1[0] - cx, p1[1] - cy)
    a1 = math.degrees(math.atan2(p1[1] - cy, p1[0] - cx)) % 360
    a2 = math.degrees(math.atan2(p2[1] - cy, p2[0] - cx)) % 360
    return Arc(Point(cx, cy), r, a1, a2) if bulge > 0 else Arc(Point(cx, cy), r, a2, a1)


def _polyline_vertices(e):
    """(x, y, bulge) tuples and the closed flag, or None if unsupported."""
    if e.dxftype() == "LWPOLYLINE":
        return [(x, y, b) for x, y, b in e.get_points("xyb")], bool(e.closed)
    if e.is_2d_polyline:
        return [(v.dxf.location.x, v.dxf.location.y, v.dxf.get("bulge", 0.0)) for v in e.vertices], bool(e.is_closed)
    return None


def _segments_of(e, scale: float, warn) -> tuple[list, list]:
    """Return (segments, circles) in mm for one CUT-layer entity.

    segments: Line/Arc objects; circles: (cx, cy, radius).
    """
    t = e.dxftype()
    if t == "LINE":
        s, f = e.dxf.start, e.dxf.end
        return [Line(Point(s.x * scale, s.y * scale), Point(f.x * scale, f.y * scale))], []
    if t in ("ARC", "CIRCLE", "LWPOLYLINE", "POLYLINE"):
        m = _mirror(e)
        if m is None:
            warn(f"{t} with a tilted extrusion vector skipped")
            return [], []
        mx = -1.0 if m < 0 else 1.0
    else:
        warn(f"{t} on the CUT layer skipped (unsupported entity type)")
        return [], []

    if t == "CIRCLE":
        c = e.dxf.center
        return [], [(c.x * mx * scale, c.y * scale, e.dxf.radius * scale)]
    if t == "ARC":
        c, r = e.dxf.center, e.dxf.radius * scale
        a0, a1 = e.dxf.start_angle, e.dxf.end_angle
        if m < 0:  # mirrored in x: angle -> 180 - angle and orientation flips
            a0, a1 = (180 - a1) % 360, (180 - a0) % 360
        if (a1 - a0) % 360 < 1e-9:
            return [], [(c.x * mx * scale, c.y * scale, r)]
        return [Arc(Point(c.x * mx * scale, c.y * scale), r, a0 % 360, a1 % 360)], []

    parsed = _polyline_vertices(e)
    if parsed is None:
        warn(f"{t} (not 2D) skipped")
        return [], []
    verts, closed = parsed
    pts = [(x * mx * scale, y * scale, b * m) for x, y, b in verts]
    n = len(pts)
    segs: list = []
    for i in range(n if closed else n - 1):
        a, b = pts[i], pts[(i + 1) % n]
        if math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-12:
            continue
        if abs(a[2]) > 1e-12:
            arc = _bulge_arc(a, b, a[2])
            if arc is not None:
                segs.append(arc)
        else:
            segs.append(Line(Point(a[0], a[1]), Point(b[0], b[1])))
    return segs, []


# --------------------------------------------------------------------------- #
# Chaining
# --------------------------------------------------------------------------- #


def _ends(seg) -> tuple[Point, Point]:
    return seg.start, seg.end


def _describe(seg) -> str:
    if isinstance(seg, Line):
        return f"line ({seg.start.x:.3f},{seg.start.y:.3f})-({seg.end.x:.3f},{seg.end.y:.3f})"
    return f"arc c=({seg.center.x:.3f},{seg.center.y:.3f}) r={seg.radius:.3f}"


def _same_piece(a, b, tol: float) -> bool:
    if isinstance(a, Line) and isinstance(b, Line):
        return (a.start.distance_to(b.start) <= tol and a.end.distance_to(b.end) <= tol) or (
            a.start.distance_to(b.end) <= tol and a.end.distance_to(b.start) <= tol
        )
    if isinstance(a, Arc) and isinstance(b, Arc):
        return (
            a.center.distance_to(b.center) <= tol
            and abs(a.radius - b.radius) <= tol
            and a.start.distance_to(b.start) <= tol
            and a.end.distance_to(b.end) <= tol
        )
    return False


def _chain(pieces: list, tol: float, warn) -> list[Loop]:
    """Join pieces into closed loops (counter-clockwise); warn about the rest."""
    # Drop zero-length lines and exact duplicates.
    clean: list = []
    for p in pieces:
        if isinstance(p, Line) and p.length <= tol:
            continue
        if any(_same_piece(p, q, tol) for q in clean):
            continue
        clean.append(p)

    # Cluster endpoints into nodes.
    nodes: list[list[Point]] = []  # members of each node

    def node_of(pt: Point) -> int:
        for i, members in enumerate(nodes):
            if members[0].distance_to(pt) <= tol:
                members.append(pt)
                return i
        nodes.append([pt])
        return len(nodes) - 1

    ends = [(node_of(s), node_of(e)) for s, e in map(_ends, clean)]
    # Node position: an arc end if the node has one (lines snap exactly onto
    # arcs), else the mean of its members.
    node_pt: list[Point] = []
    for n, m in enumerate(nodes):
        arc_end = next(
            (
                (seg.start, seg.end)[k]
                for i, seg in enumerate(clean)
                if isinstance(seg, Arc)
                for k in (0, 1)
                if ends[i][k] == n
            ),
            None,
        )
        node_pt.append(arc_end or Point(sum(p.x for p in m) / len(m), sum(p.y for p in m) / len(m)))
    # Arc ends that differ from their node: keep centre and radius, move the
    # end angle onto the node (exact for tangent arcs; otherwise a small radial
    # residual remains and is reported when above 1e-4 mm).
    for i, seg in enumerate(clean):
        if not isinstance(seg, Arc):
            continue
        a0, a1 = seg.start_angle, seg.end_angle
        for k in (0, 1):
            q = node_pt[ends[i][k]]
            if q.distance_to((seg.start, seg.end)[k]) > 1e-9:
                ang = math.degrees(math.atan2(q.y - seg.center.y, q.x - seg.center.x)) % 360
                if k == 0:
                    a0 = ang
                else:
                    a1 = ang
        if (a0, a1) != (seg.start_angle, seg.end_angle):
            new_arc = Arc(seg.center, seg.radius, a0, a1)
            for k in (0, 1):
                resid = node_pt[ends[i][k]].distance_to((new_arc.start, new_arc.end)[k])
                if resid > 1e-4:
                    warn(
                        f"{_describe(new_arc)}: end is {resid:.4f} mm off the joint it should meet "
                        "(arc radii do not agree); loop may not close exactly"
                    )
            clean[i] = new_arc

    # Connected components of pieces via shared nodes.
    parent = list(range(len(clean)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_node: dict[int, list[int]] = {}
    for i, (a, b) in enumerate(ends):
        by_node.setdefault(a, []).append(i)
        by_node.setdefault(b, []).append(i)
    for members in by_node.values():
        for j in members[1:]:
            parent[find(j)] = find(members[0])
    groups: dict[int, list[int]] = {}
    for i in range(len(clean)):
        groups.setdefault(find(i), []).append(i)

    loops: list[Loop] = []
    for idxs in groups.values():
        degree = Counter()
        for i in idxs:
            degree[ends[i][0]] += 1
            degree[ends[i][1]] += 1
        if any(d != 2 for d in degree.values()):
            shown = "; ".join(_describe(clean[i]) for i in idxs[:4])
            more = f" (+{len(idxs) - 4} more)" if len(idxs) > 4 else ""
            bad = [node_pt[n] for n, d in degree.items() if d != 2]
            where = ", ".join(f"({p.x:.3f},{p.y:.3f})" for p in bad[:3])
            warn(
                f"{len(idxs)} CUT piece(s) do not form a closed loop (open or branching ends at {where}): "
                f"{shown}{more}"
            )
            continue
        loops.append(_walk(clean, ends, node_pt, idxs))
    return loops


def _walk(clean, ends, node_pt, idxs) -> Loop:
    remaining = set(idxs)
    first = idxs[0]
    remaining.discard(first)
    start_node, cur_node = ends[first]
    walk = [(first, False)]  # (piece index, reversed?)
    while remaining:
        nxt = next(j for j in sorted(remaining) if cur_node in ends[j])
        remaining.discard(nxt)
        a, b = ends[nxt]
        if a == cur_node:
            walk.append((nxt, False))
            cur_node = b
        else:
            walk.append((nxt, True))
            cur_node = a
    # Orientation via the shoelace area of the sampled outline.
    poly: list[Point] = []
    for i, rev in walk:
        seg = clean[i]
        pts = seg.sample(2 if isinstance(seg, Line) else 24)
        poly.extend((pts[::-1] if rev else pts)[:-1])
    ccw = _signed_area(poly) >= 0
    if not ccw:
        walk = [(i, not rev) for i, rev in reversed(walk)]

    segs = []
    for i, rev in walk:
        seg = clean[i]
        if isinstance(seg, Line):
            a, b = ends[i]
            s, e = (node_pt[b], node_pt[a]) if rev else (node_pt[a], node_pt[b])
            segs.append(Line(s, e))
        else:
            segs.append(seg)
    return Loop(segs)


def _signed_area(poly: list[Point]) -> float:
    return 0.5 * sum(
        poly[i].x * poly[(i + 1) % len(poly)].y - poly[(i + 1) % len(poly)].x * poly[i].y
        for i in range(len(poly))
    )


def _loop_area(loop: Loop) -> float:
    return abs(_signed_area(loop.ordered_points(arc_samples=32, tol=1e-2)))


# --------------------------------------------------------------------------- #
# Bend notes
# --------------------------------------------------------------------------- #

_NOTE_RE = re.compile(
    r"(?:\b(UP|DOWN|DN)\b)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:°|deg(?:rees?)?|d\b)?\s*[,;]?\s*(?:IR|R)\s*=?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_bend_note(text: str) -> tuple[str | None, float, float] | None:
    """Parse "UP 90° R1.5" and variants into (direction or None, angle, radius)."""
    text = text.replace("%%d", "°").replace("%%D", "°").replace("\\U+00B0", "°")
    m = _NOTE_RE.search(text)
    if not m:
        return None
    word = m.group(1)
    direction = None if word is None else ("down" if word.upper() in ("DOWN", "DN") else "up")
    return direction, float(m.group(2)), float(m.group(3))


def _note_text(e) -> str:
    if e.dxftype() == "MTEXT":
        return e.plain_text()
    return e.dxf.text


# --------------------------------------------------------------------------- #
# Main entry points
# --------------------------------------------------------------------------- #


def _point_segment_distance(p, a, b) -> float:
    return Line(Point(*a), Point(*b)).distance_to_point(Point(*p))


def from_dxf(doc: Drawing, *, thickness: float | None = None, tol: float = 0.01) -> ImportResult:
    """Build a FlatPattern from an in-memory ezdxf document."""
    warnings: list[str] = []
    seen: set[str] = set()

    def warn(msg: str) -> None:
        warnings.append(msg)

    def warn_once(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            warnings.append(msg)

    # ---- units ------------------------------------------------------------- #
    insunits = int(doc.header.get("$INSUNITS", 0) or 0)
    if insunits == 0:
        scale = 1.0
        warn("DXF is unitless ($INSUNITS=0); assuming millimetres")
    else:
        try:
            scale = float(ezdxf.units.conversion_factor(insunits, ezdxf.units.MM))
        except Exception:  # noqa: BLE001
            raise DxfImportError(f"unsupported $INSUNITS value {insunits}", warnings) from None

    # ---- thickness --------------------------------------------------------- #
    props = doc.header.custom_vars
    header_t = props.get(THICKNESS_VAR)
    header_schema = props.get(SCHEMA_VAR)
    if header_schema is not None and header_schema not in SUPPORTED_SCHEMAS:
        warn(f"DXF was written with schema {header_schema!r}, importer is {SCHEMA_VERSION!r}")
    if thickness is not None:
        if header_t is not None and abs(float(header_t) - thickness) > 1e-9:
            warn(f"thickness argument {thickness:g} overrides the value {header_t} stored in the DXF header")
        used_thickness = float(thickness)
    elif header_t is not None:
        try:
            used_thickness = float(header_t)
        except ValueError:
            raise DxfImportError(f"bad {THICKNESS_VAR} header value {header_t!r}; pass thickness=", warnings) from None
    else:
        raise ValueError(
            "no thickness available: the DXF has no SKETCH2CAD_THICKNESS header property "
            "(it was probably re-saved by a CAD program); pass thickness= (mm) or --thickness"
        )

    # ---- collect entities -------------------------------------------------- #
    pieces: list = []
    circles: list[tuple[float, float, float]] = []
    bend_lines: list[tuple[str, tuple, tuple]] = []  # direction, start, end (mm)
    notes: list[tuple[tuple[float, float], str]] = []
    ignored: Counter = Counter()

    for e in _iter_entities(doc.modelspace()):
        layer = e.dxf.get("layer", "0").upper()
        t = e.dxftype()
        if layer not in _KNOWN_LAYERS:
            ignored[layer] += 1
            continue
        if layer == CUT_LAYER.upper():
            segs, circs = _segments_of(e, scale, lambda m: warn_once(m))
            pieces.extend(segs)
            circles.extend(circs)
        elif layer in _BEND_DIRECTIONS:
            if t == "LINE":
                a, b = e.dxf.start, e.dxf.end
                bend_lines.append((_BEND_DIRECTIONS[layer], (a.x * scale, a.y * scale), (b.x * scale, b.y * scale)))
            elif t in ("LWPOLYLINE", "POLYLINE"):
                parsed = _polyline_vertices(e)
                if parsed and len(parsed[0]) == 2 and not parsed[1] and _mirror(e) == 1:
                    (x0, y0, _), (x1, y1, _) = parsed[0]
                    bend_lines.append((_BEND_DIRECTIONS[layer], (x0 * scale, y0 * scale), (x1 * scale, y1 * scale)))
                else:
                    warn_once(f"{t} on {layer} skipped: a bend must be a LINE or a 2-vertex polyline")
            else:
                warn_once(f"{t} on {layer} skipped: a bend must be a LINE")
        else:  # notes layer
            if t in ("TEXT", "MTEXT"):
                ins = e.get_placement()[1] if t == "TEXT" else e.dxf.insert
                notes.append(((ins.x * scale, ins.y * scale), _note_text(e)))
            else:
                ignored[layer] += 1

    if ignored:
        summary = ", ".join(f"{n} on layer {name!r}" for name, n in sorted(ignored.items()))
        warnings.append(f"ignored entities outside the CUT/BEND layers: {summary}")

    # ---- loops ------------------------------------------------------------- #
    loops = _chain(pieces, tol, warn)
    # Near-full arcs left over as single pieces are not loops; chain() reports them.
    if not loops:
        raise DxfImportError("no closed outline found on the CUT layer", warnings)

    areas = [_loop_area(lp) for lp in loops]
    order = sorted(range(len(loops)), key=lambda i: -areas[i])
    boundary = loops[order[0]]
    cutouts: list[Loop] = []
    for i in order[1:]:
        verts = loops[i].ordered_points(arc_samples=8, tol=max(tol * 2, 1e-3))
        inside = sum(boundary.contains(p) for p in verts)
        if inside * 2 > len(verts):
            cutouts.append(loops[i])
        else:
            warn(f"closed loop of area {areas[i]:.2f} mm^2 lies outside the boundary and was dropped")

    holes: list[Hole] = []
    for cx, cy, r in circles:
        c = Point(cx, cy)
        if boundary.contains(c):
            holes.append(Hole(c, 2 * r))
        else:
            warn(f"circle at ({cx:.3f},{cy:.3f}) lies outside the boundary and was dropped")

    # ---- bends ------------------------------------------------------------- #
    parsed_notes = []
    for pos, text in notes:
        info = parse_bend_note(text)
        if info is None:
            warn_once(f"BEND_NOTES text {text!r} does not look like a bend note; ignored")
        else:
            parsed_notes.append((pos, info))

    # Greedy global nearest assignment of notes to bends.
    pairs = sorted(
        (d, bi, ni)
        for bi, (_, a, b) in enumerate(bend_lines)
        for ni, (pos, _) in enumerate(parsed_notes)
        for d in [_point_segment_distance(pos, a, b)]
        if d <= max(NOTE_MAX_DISTANCE_MM, 0.5 * math.hypot(b[0] - a[0], b[1] - a[1]))
    )
    assigned: dict[int, int] = {}
    used_notes: set[int] = set()
    for _, bi, ni in pairs:
        if bi not in assigned and ni not in used_notes:
            assigned[bi] = ni
            used_notes.add(ni)

    bends: list[BendLine] = []
    for bi, (direction, a, b) in enumerate(bend_lines):
        if bi in assigned:
            note_dir, angle, radius = parsed_notes[assigned[bi]][1]
            radius *= scale
            if note_dir is not None and note_dir != direction:
                warn(
                    f"bend at ({a[0]:.2f},{a[1]:.2f}) is on layer {direction.upper()} but its note says "
                    f"{note_dir.upper()}; the layer wins"
                )
        else:
            angle, radius = 90.0, used_thickness
            warn(f"bend at ({a[0]:.2f},{a[1]:.2f}) has no BEND_NOTES text; assumed 90 deg, R{radius:g}")
        bends.append(BendLine(Point(*a), Point(*b), direction, angle, radius))
    unused = len(parsed_notes) - len(used_notes)
    if unused > 0:
        warn(f"{unused} bend note(s) were not matched to a bend line")

    pattern = FlatPattern(
        boundary=boundary,
        thickness=used_thickness,
        holes=holes,
        cutouts=cutouts,
        bends=bends,
        metadata={"source": "dxf_import"},
    )
    for problem in pattern.validate():
        warn(f"validate: {problem}")
    return ImportResult(pattern, warnings)


def load_dxf(path: str | Path, *, thickness: float | None = None, tol: float = 0.01) -> ImportResult:
    """Read a DXF file into a FlatPattern.

    ``thickness`` (mm) overrides the thickness stored in the DXF header; it is
    required when the file has none. ``tol`` (mm) is the endpoint-matching
    tolerance used when chaining pieces into loops.
    """
    path = Path(path)
    try:
        doc = ezdxf.readfile(str(path))
    except ezdxf.DXFError as e:
        # Tolerate slightly damaged files (common for hand-edited DXFs).
        try:
            from ezdxf import recover

            doc, _auditor = recover.readfile(str(path))
        except Exception:  # noqa: BLE001
            raise DxfImportError(f"cannot read {path}: {e}") from e
    result = from_dxf(doc, thickness=thickness, tol=tol)
    result.pattern.metadata["file"] = path.name
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Import a DXF as ground-truth JSON.")
    ap.add_argument("dxf", type=Path)
    ap.add_argument("--thickness", type=float, default=None, help="sheet thickness in mm (if not in the DXF)")
    ap.add_argument("--tol", type=float, default=0.01, help="endpoint matching tolerance in mm")
    ap.add_argument("--out", type=Path, default=None, help="write ground-truth JSON here")
    args = ap.parse_args(argv)
    try:
        result = load_dxf(args.dxf, thickness=args.thickness, tol=args.tol)
    except DxfImportError as e:
        for w in e.warnings:
            print(f"warning: {w}", file=sys.stderr)
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for w in result.warnings:
        print(f"warning: {w}")
    p = result.pattern
    print(
        f"imported: {len(p.boundary.segments)} boundary segments, {len(p.holes)} holes, "
        f"{len(p.cutouts)} cutouts, {len(p.bends)} bends, thickness {p.thickness:g} mm"
    )
    if args.out:
        p.to_json(args.out)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
