"""Tests for the planar sketch graph (graph.py)."""

import math

import numpy as np
import pytest

from sketch2cad.bench_detect import PageFrame, ground_truth_in_page
from sketch2cad.detect import ArcSegment, Detections, Segment
from sketch2cad.geometry import Arc, FlatPattern
from sketch2cad.graph import SketchGraph, build_graph, draw_graph
from sketch2cad.render import make_render_info
from sketch2cad.synthetic import GeneratorConfig, generate_pattern

W = 6.0  # stroke width used by the hand-made drawings


# --------------------------------------------------------------------------- #
# Builders (page pixels, y down)
# --------------------------------------------------------------------------- #


def _det(lines=(), arcs=(), bends=()):
    pts = [p for s in lines for p in (s.p0, s.p1)] + [p for a in arcs for p in (a.p0, a.p1)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    d = Detections(cut_lines=list(lines), arcs=list(arcs), bend_lines=list(bends), stroke_width=W,
                   drawing_size=math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    return d


def _polygon(verts):
    return [Segment(tuple(verts[i]), tuple(verts[(i + 1) % len(verts)])) for i in range(len(verts))]


def _poly_area(verts):
    v = np.array(verts, float)
    return abs(0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))


def _arc_between(center, a, b):
    ang_a = math.degrees(math.atan2(a[1] - center[1], a[0] - center[0])) % 360
    ang_b = math.degrees(math.atan2(b[1] - center[1], b[0] - center[0])) % 360
    r = math.dist(center, a)
    if (ang_b - ang_a) % 360 > 180:
        ang_a, ang_b = ang_b, ang_a
    return ArcSegment(tuple(center), r, ang_a, ang_b)


def _rounded(verts, r):
    """Lines + tangent arcs for a convex polygon with every corner filleted (radius r)."""
    n = len(verts)
    v = [np.array(p, float) for p in verts]
    lines, arcs, ends = [], [], []
    for i in range(n):
        p, c, q = v[i - 1], v[i], v[(i + 1) % n]
        din, dout = (c - p) / np.linalg.norm(c - p), (q - c) / np.linalg.norm(q - c)
        half = math.acos(float(-din @ dout)) / 2
        t = r / math.tan(half)
        t1, t2 = c - din * t, c + dout * t
        bis = (-din + dout)
        bis = bis / np.linalg.norm(bis)
        center = c + bis * (r / math.sin(half))
        ends.append((t1, t2))
        arcs.append(_arc_between(center, t1, t2))
    for i in range(n):
        lines.append(Segment(tuple(ends[i - 1][1]), tuple(ends[i][0])))
    return lines, arcs


def _chamfered(verts, c):
    n = len(verts)
    v = [np.array(p, float) for p in verts]
    out = []
    for i in range(n):
        p, cur, q = v[i - 1], v[i], v[(i + 1) % n]
        d1, d2 = (cur - p) / np.linalg.norm(cur - p), (q - cur) / np.linalg.norm(q - cur)
        out += [tuple(cur - d1 * c), tuple(cur + d2 * c)]
    return out  # polygon with 2n vertices


RECT = [(100, 100), (500, 100), (500, 400), (100, 400)]
L_SHAPE = [(100, 100), (500, 100), (500, 250), (250, 250), (250, 450), (100, 450)]
T_SHAPE = [(100, 100), (500, 100), (500, 250), (350, 250), (350, 450), (250, 450), (250, 250), (100, 250)]
U_SHAPE = [(100, 100), (200, 100), (200, 300), (400, 300), (400, 100), (500, 100), (500, 400), (100, 400)]
NOTCH = [(100, 100), (250, 100), (250, 180), (350, 180), (350, 100), (500, 100), (500, 400), (100, 400)]
CH_POLY = _chamfered(RECT, 40)
ROUND_RECT = (RECT, 40)


def _cases():
    """name -> (Detections, n_outer_edges, n_inner_loops, outer_area_px2)"""
    cases = {}
    for name, verts in [("rect", RECT), ("L", L_SHAPE), ("T", T_SHAPE), ("U", U_SHAPE), ("notch", NOTCH)]:
        cases[name] = (_det(_polygon(verts)), len(verts), 0, _poly_area(verts))
    cases["chamfer"] = (_det(_polygon(CH_POLY)), 8, 0, _poly_area(CH_POLY))
    lines, arcs = _rounded(RECT, 40)
    cases["fillet"] = (_det(lines, arcs), 8, 0, 400 * 300 - (4 - math.pi) * 40 ** 2)
    cut = [(200, 180), (350, 180), (350, 300), (200, 300)]
    cases["cutout"] = (_det(_polygon(RECT) + _polygon(cut)), 4, 1, 400 * 300)
    return cases


CASES = _cases()


def _check(g: SketchGraph, n_outer, n_inner, area, rel=0.005):
    assert len(g.outer) == n_outer, g.warnings
    assert len(g.inner) == n_inner
    # orientation: outer CCW in the CAD sense (positive), inner clockwise (negative)
    assert g.loop_area(g.outer) > 0
    assert g.loop_area(g.outer) == pytest.approx(area, rel=rel)
    for loop in g.inner:
        assert g.loop_area(loop) < 0
    # loops are chains of edges that share nodes
    for loop in [g.outer, *g.inner]:
        for (e1, r1), (e2, r2) in zip(loop, loop[1:] + loop[:1]):
            end1 = g.edges[e1].node_a if r1 else g.edges[e1].node_b
            start2 = g.edges[e2].node_b if r2 else g.edges[e2].node_a
            assert end1 == start2


@pytest.mark.parametrize("name", list(CASES))
def test_exact_shapes(name):
    det, n_outer, n_inner, area = CASES[name]
    g = build_graph(det)
    _check(g, n_outer, n_inner, area)
    assert g.dangling == []
    assert not g.warnings
    # vertex count equals edge count on each loop
    assert len(g.nodes) == len(g.edges)  # one cycle per loop, no spurs
    if name == "cutout":
        assert len(g.nodes) == 8


def test_bend_across_leg_attaches_to_outer_edges():
    # horizontal bend across the vertical leg of the L (y=350, x from 250 to 100)
    bend = Segment((150, 350), (200, 350))  # short: must be stretched to the leg edges
    det = _det(_polygon(L_SHAPE), bends=[bend])
    g = build_graph(det)
    _check(g, 6, 0, _poly_area(L_SHAPE))
    ba = g.bends[0]
    assert ba.edge_a is not None and ba.edge_b is not None and ba.edge_a != ba.edge_b
    xs = sorted([ba.segment.p0[0], ba.segment.p1[0]])
    assert xs[0] == pytest.approx(100, abs=1e-6) and xs[1] == pytest.approx(250, abs=1e-6)
    assert ba.segment.p0[1] == pytest.approx(350) and ba.segment.p1[1] == pytest.approx(350)
    # attached edges are the two vertical leg edges
    for eid in (ba.edge_a, ba.edge_b):
        e = g.edges[eid].geometry
        assert e.p0[0] == pytest.approx(e.p1[0])


def test_holes_and_slots_pass_through_and_outside_warns():
    from sketch2cad.detect import Circle, Slot
    det = _det(_polygon(RECT))
    det.holes = [Circle((300, 250), 10), Circle((900, 900), 10)]
    det.slots = [Slot((200, 200), 60, 10, 0.0)]
    g = build_graph(det)
    assert len(g.circles) == 2 and len(g.slots) == 1 and not g.inner
    assert any("hole 1" in w for w in g.warnings)


def test_serialisation_roundtrip():
    det, *_ = CASES["fillet"]
    det.bend_lines = [Segment((300, 80), (300, 420))]
    g = build_graph(det)
    g2 = SketchGraph.from_dict(g.to_dict())
    assert g2.to_dict() == g.to_dict()
    assert len(g2.outer) == 8


def test_draw_graph_runs():
    det, *_ = CASES["cutout"]
    img = draw_graph(np.full((600, 700, 3), 255, np.uint8), build_graph(det))
    assert img.shape == (600, 700, 3) and (img != 255).any()


# --------------------------------------------------------------------------- #
# Hand-drawing defects
# --------------------------------------------------------------------------- #


def _jitter_pt(rng, p, radius):
    a, r = rng.uniform(0, 2 * math.pi), radius * math.sqrt(rng.uniform())
    return (p[0] + r * math.cos(a), p[1] + r * math.sin(a))


def _defect(det: Detections, rng, jitter=1.0 * W, extend=2.5 * W):
    """Jitter every end by up to ``jitter`` and slide line ends along the line by +-``extend``."""
    lines = []
    for s in det.cut_lines:
        d = np.subtract(s.p1, s.p0) / s.length
        p0 = np.array(s.p0) + d * rng.uniform(-extend, extend)
        p1 = np.array(s.p1) + d * rng.uniform(-extend, extend)
        lines.append(Segment(_jitter_pt(rng, p0, jitter), _jitter_pt(rng, p1, jitter)))
    arcs = []
    for a in det.arcs:
        da = math.degrees(jitter / a.radius)
        arcs.append(ArcSegment(a.center, a.radius, (a.start_deg + rng.uniform(-da, da)) % 360,
                               (a.end_deg + rng.uniform(-da, da)) % 360))
    out = Detections(cut_lines=lines, arcs=arcs, bend_lines=list(det.bend_lines), stroke_width=det.stroke_width,
                     drawing_size=det.drawing_size)
    return out


def _split_longest(det: Detections, rng):
    i = max(range(len(det.cut_lines)), key=lambda k: det.cut_lines[k].length)
    s = det.cut_lines[i]
    d = np.subtract(s.p1, s.p0) / s.length
    m = np.array(s.p0) + d * s.length * rng.uniform(0.35, 0.65)
    gap = rng.uniform(-2.0 * W, 2.0 * W)  # negative: the pieces overlap
    a = Segment(s.p0, tuple(m - d * gap / 2))
    b = Segment(tuple(m + d * gap / 2), s.p1)
    det.cut_lines[i:i + 1] = [a, b]


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("trial", range(4))
def test_defective_shapes_have_same_topology(name, trial):
    det0, n_outer, n_inner, area = CASES[name]
    rng = np.random.default_rng([42, trial, len(name)])
    det = _defect(det0, rng)
    _split_longest(det, rng)
    # a stray stroke floating well inside the part, away from every edge
    stray = Segment((310, 330), (310, 362)) if name != "cutout" else Segment((420, 340), (450, 340))
    if name in ("L", "T"):
        stray = Segment((150, 160), (180, 160))
    if name == "U":
        stray = Segment((250, 340), (250, 370))
    det.cut_lines.append(stray)
    g = build_graph(det)
    _check(g, n_outer, n_inner, area, rel=0.03)
    assert len(g.dangling) >= 1
    assert any(
        min(math.dist(g.edges[d].geometry.p0, stray.p0) + math.dist(g.edges[d].geometry.p1, stray.p1),
            math.dist(g.edges[d].geometry.p0, stray.p1) + math.dist(g.edges[d].geometry.p1, stray.p0)) < 1e-6
        for d in g.dangling
    ), "stray stroke not reported as dangling"
    assert len(g.dangling) == 1


def test_t_junction_splits_host_edge():
    # the top edge overshoots the right edge by far more than the corner tolerance, so the
    # right edge ends on the interior of the top edge: a T-junction with a dangling stub
    lines = [Segment((100, 100), (700, 100)), Segment((500, 100), (500, 400)),
             Segment((500, 400), (100, 400)), Segment((100, 400), (100, 100))]
    g = build_graph(_det(lines))
    _check(g, 4, 0, 400 * 300)
    assert len(g.dangling) == 1
    stub = g.edges[g.dangling[0]].geometry
    assert math.dist(stub.p0, stub.p1) == pytest.approx(200, abs=2)


def test_open_outline_is_reported_not_closed():
    lines = _polygon(RECT)[:3]  # a missing side, far wider than the tolerance
    g = build_graph(_det(lines))
    assert g.outer == [] and any("not closed" in w for w in g.warnings)
    assert len(g.dangling) == 3


# --------------------------------------------------------------------------- #
# Ground-truth derived (the key acceptance test)
# --------------------------------------------------------------------------- #

N_GT = 200
JITTER_PX = 4.0
STRETCH_PX = 8.0
MIN_EDGE_PX = 24.0


def _loop_polygon(loop) -> np.ndarray:
    return np.array([[p.x, p.y] for p in loop.ordered_points(arc_samples=64)])


def _gt_to_detections(pattern: FlatPattern, frame: PageFrame):
    gt = ground_truth_in_page(pattern, frame)  # boundary lines/arcs, bends, holes, slots
    for loop in pattern.cutouts:
        arcs = [s for s in loop.segments if isinstance(s, Arc)]
        if len(arcs) == 2:
            continue  # obround slot: already a Slot
        for seg in loop.segments:
            if isinstance(seg, Arc):
                gt.arcs.append(ArcSegment(frame.px(seg.center.x, seg.center.y), seg.radius * frame.px_per_mm,
                                          (-seg.end_angle) % 360.0, (-seg.start_angle) % 360.0))
            else:
                gt.cut_lines.append(Segment(frame.px(seg.start.x, seg.start.y), frame.px(seg.end.x, seg.end.y)))
    return gt


def _perturb(det: Detections, rng) -> Detections:
    """Endpoint jitter and end stretch/shrink, each capped at 25% of the stroke's own length.

    A stroke shorter than a few stroke widths cannot be detected at all, so the noise on a short
    chamfer or fillet scales down with it; long edges get the full +-JITTER_PX / +-STRETCH_PX.
    """
    lines = []
    for s in det.cut_lines:
        d = np.subtract(s.p1, s.p0) / s.length
        st, jt = min(STRETCH_PX, 0.25 * s.length), min(JITTER_PX, 0.25 * s.length)
        p0 = np.array(s.p0) + d * rng.uniform(-st, st)
        p1 = np.array(s.p1) + d * rng.uniform(-st, st)
        lines.append(Segment(tuple(p0 + rng.uniform(-jt, jt, 2)), tuple(p1 + rng.uniform(-jt, jt, 2))))
    arcs = []
    for a in det.arcs:
        da = min(math.degrees(JITTER_PX / a.radius), 0.2 * a.sweep_deg)
        arcs.append(ArcSegment(a.center, a.radius, (a.start_deg + rng.uniform(-da, da)) % 360,
                               (a.end_deg + rng.uniform(-da, da)) % 360))
    return Detections(cut_lines=lines, arcs=arcs, bend_lines=list(det.bend_lines), holes=list(det.holes),
                      slots=list(det.slots), stroke_width=6.0, drawing_size=det.drawing_size)


def _min_edge_px(pattern: FlatPattern, px_per_mm: float) -> float:
    """Shortest traced edge (line length or arc length) in pixels, over outline and rectangular cutouts."""
    m = math.inf
    for lp in [pattern.boundary, *pattern.cutouts]:
        if len(lp.segments) == 4 and sum(isinstance(s, Arc) for s in lp.segments) == 2:
            continue  # obround slot: passed through, not traced
        for s in lp.segments:
            m = min(m, s.radius * math.radians(s.sweep) if isinstance(s, Arc) else s.length)
    return m * px_per_mm


# (pixels per mm, area tolerance). The stroke is 6 px wide, ends jitter by 4 px and slide by 8 px.
# At 12 px/mm that is a 0.5 mm pen, 0.33 mm jitter: the normal case. At 4 px/mm (a small page) the
# same noise is 3x larger in mm, so a 1 % outline-area tolerance is meaningless on small parts and
# only the topology is held to the strict standard.
@pytest.mark.parametrize("px_per_mm,area_tol", [(12.0, 0.01), (4.0, 0.04)])
def test_ground_truth_derived_loops_recovered(px_per_mm, area_tol):
    """Key acceptance test: 100% exact outer edge count, inner loop count and outline area.

    Strokes shorter than MIN_EDGE_PX (4 stroke widths) are not asked for: a 1 mm chamfer drawn
    with a 6 px pen and 8 px end errors is not recoverable by any method, and a detector would
    not report it either. The skipped patterns are only the ones with such a feature.
    """
    cfg = GeneratorConfig.varied()
    failures, tested = [], 0
    for i in range(N_GT):
        rng = np.random.default_rng([3000, i])
        pattern = generate_pattern(rng, cfg)
        if _min_edge_px(pattern, px_per_mm) < MIN_EDGE_PX:
            continue
        tested += 1
        info = make_render_info(pattern, px_per_mm, margin_mm=20.0)
        frame = PageFrame(info, 1.0, 1.0)
        det = _gt_to_detections(pattern, frame)
        outer_px = np.array([frame.px(p.x, p.y) for p in pattern.boundary.ordered_points(arc_samples=64)])
        x, y = outer_px[:, 0], outer_px[:, 1]
        true_area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        det.drawing_size = float(math.hypot(np.ptp(x), np.ptp(y)))
        det = _perturb(det, np.random.default_rng([3001, i]))
        g = build_graph(det)
        n_outer = len(pattern.boundary.segments)
        n_inner = sum(1 for lp in pattern.cutouts if sum(isinstance(s, Arc) for s in lp.segments) != 2)
        ok = (len(g.outer) == n_outer and len(g.inner) == n_inner
              and abs(g.loop_area(g.outer) - true_area) <= area_tol * true_area)
        if not ok:
            failures.append((i, n_outer, len(g.outer), n_inner, len(g.inner),
                             g.loop_area(g.outer) / true_area if g.outer else None))
    assert tested >= 50
    assert not failures, f"{len(failures)}/{tested} failed: {failures[:10]}"


# --------------------------------------------------------------------------- #
# Detector artefacts the graph is expected to absorb
# --------------------------------------------------------------------------- #


def test_internal_chord_does_not_split_outline_edges():
    # a bend line mis-detected as a solid cut line, running edge to edge
    lines = _polygon(RECT) + [Segment((300, 100), (301, 400))]
    g = build_graph(_det(lines))
    _check(g, 4, 0, 400 * 300)
    assert len(g.dangling) == 1 and any("not on any outline" in w for w in g.warnings)


def test_bend_line_on_missing_outline_edge_closes_the_outline():
    # the bottom edge was classified as a bend line
    lines = _polygon(RECT)[:2] + _polygon(RECT)[3:]
    lines = [s for s in _polygon(RECT) if s.p0[1] != 400 or s.p1[1] != 400]
    det = _det(lines, bends=[Segment((100, 401), (500, 399))])
    g = build_graph(det)
    _check(g, 4, 0, 400 * 300)
    assert not g.bends and any("missing outline edge" in w for w in g.warnings)


def test_long_edges_close_large_gaps_left_around_bend_lines():
    # detectors drop ink near a bend's ends: the sides stop 45 px short of the bottom edge
    lines = [Segment((100, 100), (500, 100)), Segment((100, 400), (500, 400)),
             Segment((100, 100), (100, 355)), Segment((500, 100), (500, 355))]
    g = build_graph(_det(lines))
    _check(g, 4, 0, 400 * 300, rel=0.03)
