"""Tables and example images for ``failure_analysis.py`` (reads the cache written by ``run``).

``report`` writes every table either to stdout or into a markdown document, replacing the text between
``<!-- tables:NAME -->`` and ``<!-- /tables:NAME -->`` markers, so the hand-written narrative around the tables
survives regeneration.
"""

from __future__ import annotations

import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Fix groups for the "ranked fixes" table: group name -> detection categories it would repair.
FIX_GROUPS = {
    "Hole size measurement": {"hole size wrong"},
    "Rectangular cutouts recognised as cutouts (not slot / hole; all edges found)":
        {"rectangular cutout read as slot", "rectangular cutout read as hole", "missed cutout edge"},
    "Chamfer / arc (fillet) typing and arc fit":
        {"chamfer reported as arc", "arc reported as chamfer", "arc found with wrong radius or sweep", "missed arc",
         "spurious arc", "sub-drawable corner kept as chamfer"},
    "Outline edges not missed or broken": {"missed outline edge", "outline edge partly detected"},
    "Spurious lines removed": {"spurious line"},
    "Holes found, no false holes": {"missed hole", "false hole"},
    "Slots found, no false slots": {"missed slot", "false slot", "slot size or position wrong"},
    "Bends found, not read as cut lines": {"dashed bend read as cut", "missed bend", "false bend", "bend truncated"},
}


def load(cache: str) -> list[dict]:
    with open(cache, "rb") as f:
        return pickle.load(f)


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "-"


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _len_bin(s: float) -> str:
    if s < 5:
        return "under 5 stroke widths"
    if s < 10:
        return "5 to 10 stroke widths"
    if s < 20:
        return "10 to 20 stroke widths"
    return "over 20 stroke widths"


STAGE_NAME = {"preprocess": "1 Preprocess", "detection": "2 Detection", "graph": "3 Graph", "recon": "4 Reconstruct / 5 Metric"}


def _stage_of(prim: str) -> str:
    if prim.startswith("preprocess"):
        return "1 Preprocess"
    if prim.startswith("graph"):
        return "3 Graph"
    if prim.startswith(("reconstruct", "undetermined")):
        return "4 Reconstruct"
    if prim.startswith("metric"):
        return "5 Metric artefact"
    return "2 Detection"


def tables(rows: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    N = len(rows)
    fails = [r for r in rows if not r["fc"]]
    F = len(fails)
    ok = [r for r in rows if r["fc"]]

    # --- overview ---
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r["fc"])
    cons = defaultdict(list)
    for r in rows:
        cons[r["seed"]].append(bool(r.get("fc_consistent")))
    out["overview"] = _table(["seed", "drawings", "fully correct", "rate", "rate with the consistent outline test"],
                             [[s, len(v), sum(v), _pct(sum(v), len(v)), _pct(sum(cons[s]), len(v))] for s, v in sorted(by_seed.items())]
                             + [["both", N, len(ok), _pct(len(ok), N), _pct(sum(sum(v) for v in cons.values()), N)]])

    # --- primary cause ---
    prim = Counter(r["primary"] for r in fails)
    sole = Counter(r["primary"] for r in fails if not r.get("compound", False))
    stage_cnt = Counter(_stage_of(r["primary"]) for r in fails)
    body = []
    for stage in ("1 Preprocess", "2 Detection", "3 Graph", "4 Reconstruct", "5 Metric artefact"):
        body.append([f"**{stage}**", f"**{stage_cnt[stage]}**", f"**{_pct(stage_cnt[stage], F)}**", f"**{_pct(stage_cnt[stage], N)}**", ""])
        for cat, k in sorted(((c, k) for c, k in prim.items() if _stage_of(c) == stage), key=lambda t: -t[1]):
            body.append([f"&nbsp;&nbsp;{cat}", k, _pct(k, F), _pct(k, N), sole[cat]])
    out["primary"] = _table(["first-failing cause", "drawings", "% of failures", "% of all", "of which sole cause"], body)

    # missed outline edge by length
    miss = [r for r in fails if r["primary"] == "missed outline edge"]
    if miss:
        c = Counter(_len_bin(r.get("primary_size", 0)) for r in miss)
        out["miss_len"] = _table(["missed outline edge, length", "drawings"],
                                 [[k, c[k]] for k in ("under 5 stroke widths", "5 to 10 stroke widths", "10 to 20 stroke widths",
                                                       "over 20 stroke widths")])
    mo = [r for r in fails if r["primary"] == "missed outline edge"]
    if mo:
        ch = sum("chamfer" in r.get("primary_detail", "") for r in mo)
        out["miss_kind"] = _table(["missed outline edge, kind", "drawings"],
                                  [["short straight edge (notch / tab / step)", len(mo) - ch], ["chamfer", ch]])
    # graph stage: outer loop did not close although every outline edge was detected
    fb = [r for r in fails if r.get("fallback")]
    nofb_outline = [r for r in fb if not any(d[0] in ("missed outline edge", "outline edge partly detected", "arc reported as chamfer",
                                                      "chamfer reported as arc", "missed arc", "arc found with wrong radius or sweep",
                                                      "spurious line", "spurious arc") for d in r["diffs"])]
    out["graph"] = _table(["graph stage", "failing drawings"],
                          [["convex-hull fallback used (outer loop did not close)", len(fb)],
                           ["  of which with no outline-edge / arc / spurious-line difference found", len(nofb_outline)],
                           ["reconstruction returned no pattern at all", sum(not r["ok"] for r in rows)]])
    # rectangles inside the varied set
    rect = [r for r in rows if r["family"] == "rectangle"]
    def rg(r):
        k = (r["n_fillets"] + r["n_chamfers"] > 0, r["n_cutouts"] > 0)
        return {(False, False): "plain: sharp corners, no cutout", (True, False): "corner chamfer/fillet only",
                (False, True): "rectangular cutout only", (True, True): "chamfer/fillet and cutout"}[k]
    g = defaultdict(list)
    for r in rect:
        g[rg(r)].append(r)
    out["rect"] = _table(["rectangles in the varied set", "drawings", "fully correct", "of which with holes+slots+bends >= 4"],
                         [[k, len(v), _pct(sum(r["fc"] for r in v), len(v)),
                           sum(1 for r in v if r["n_holes"] + r["n_slots"] + r["n_bends"] >= 4)]
                          for k, v in sorted(g.items())])
    # --- secondary ---
    sec = Counter()
    for r in fails:
        for c in set(r["secondary"]):
            sec[c] += 1
    recon_flags = Counter()
    for r in fails:
        if r.get("fallback"):
            recon_flags["convex-hull fallback used"] += 1
        if any("smaller than" in w for w in r.get("warnings", [])):
            recon_flags["corner feature(s) dropped as too small (threshold)"] += 1
        if any("dropped" in w.lower() for w in r.get("warnings", [])):
            recon_flags["a feature dropped as invalid"] += 1
    sec_rows = [[c, k, _pct(k, F)] for c, k in sorted(sec.items(), key=lambda t: -t[1])]
    art = sum(1 for r in fails if r.get("ladder") and not r["ladder"].get("gt all (0 px)", True))
    sec_rows.append(["(metric) would still fail with perfect detections: corner feature below the drawable threshold", art, _pct(art, F)])
    sec_rows += [[f"(reconstruct) {c}", k, _pct(k, F)] for c, k in recon_flags.most_common()]
    out["secondary"] = _table(["secondary cause present (not the primary one)", "failing drawings", "% of failures"], sec_rows)

    # --- failed clauses ---
    cl = Counter(c for r in fails for c in set(r.get("clauses", [])))
    out["clauses"] = _table(["part of 'fully correct' that fails", "failing drawings", "% of failures"],
                            [[c, k, _pct(k, F)] for c, k in sorted(cl.items(), key=lambda t: -t[1])])

    # --- ladder ---
    keys = list(rows[0]["ladder"].keys()) if "ladder" in rows[0] else []
    lad = [r for r in rows if "ladder" in r]
    ladder_rows = []
    for k in keys:
        v = sum(r["ladder"][k] for r in lad)
        vc = sum(bool(r["ladder_consistent"][k]) for r in lad)
        ladder_rows.append([k, v, _pct(v, N), _pct(vc, N)])
    out["ladder"] = _table(["detections replaced by ground truth", "fully correct", f"rate (of {N})",
                            "rate with the consistent outline test"], ladder_rows)

    # --- breakdowns ---
    def breakdown(title: str, keyf, order=None):
        g = defaultdict(list)
        for r in rows:
            g[keyf(r)].append(r)
        keys_ = order or sorted(g)
        body = []
        for k in keys_:
            if k not in g:
                continue
            rs = g[k]
            f = [r for r in rs if not r["fc"]]
            top = Counter(r["primary"].split(":")[0] if r["primary"].startswith("detection precision") else r["primary"] for r in f)
            tops = "; ".join(f"{c} ({n})" for c, n in top.most_common(2))
            nd = np.mean([len(r.get("diffs", [])) for r in rs])
            body.append([k, len(rs), _pct(sum(r["fc"] for r in rs), len(rs)), f"{nd:.1f}", tops])
        return _table([title, "drawings", "fully correct", "mean detection diffs per drawing", "top two first-failing causes"], body)

    out["by_family"] = breakdown("outline family", lambda r: r["family"], ["rectangle", "L", "T", "U", "notches", "tabs"])
    out["by_ink"] = breakdown("ink", lambda r: r["ink"], ["pencil", "pen", "marker"])

    def sbin(r):
        s = r.get("stroke_mm_det", r["stroke_mm"])
        return "under 0.9 mm" if s < 0.9 else "0.9 to 1.2 mm" if s < 1.2 else "1.2 to 1.5 mm" if s < 1.5 else "1.5 to 1.8 mm" if s < 1.8 else "over 1.8 mm"

    out["by_stroke"] = breakdown("stroke width (measured on the page)", sbin,
                                 ["under 0.9 mm", "0.9 to 1.2 mm", "1.2 to 1.5 mm", "1.5 to 1.8 mm", "over 1.8 mm"])

    def pbin(r):
        p = r.get("px_per_mm", 0)
        return "under 5 px/mm" if p < 5 else "5 to 6 px/mm" if p < 6 else "6 to 7 px/mm" if p < 7 else "over 7 px/mm"

    out["by_scale"] = breakdown("page scale (rectified page, px per mm of drawing)", pbin, ["under 5 px/mm", "5 to 6 px/mm", "6 to 7 px/mm", "over 7 px/mm"])

    def nfeat(r):
        k = r["n_holes"] + r["n_slots"] + r["n_bends"] + r["n_cutouts"]
        return "0-2 features" if k <= 2 else "3-4 features" if k <= 4 else "5-6 features" if k <= 6 else "7 or more features"

    out["by_features"] = breakdown("holes + slots + bends + cutouts in the drawing", nfeat,
                                   ["0-2 features", "3-4 features", "5-6 features", "7 or more features"])

    # --- ranked fixes ---
    rep = [r for r in fails if r.get("repair")]
    fix_rows = []
    for name, cats in FIX_GROUPS.items():
        alone = sum(1 for r in rep if all(c in cats for c, _, _ in r["repair"]))
        needs = sum(1 for r in rep if any(c in cats for c, _, _ in r["repair"]))
        fix_rows.append((alone, needs, name))
    fix_rows.sort(reverse=True)
    out["fixes"] = _table(["fix (done perfectly)", "drawings turned correct by this fix alone", "drawings that need this fix (among others)"],
                          [[n, a, nd] for a, nd, n in fix_rows])
    # greedy cumulative
    remaining = list(rep)
    done: set[str] = set()
    cum_rows = []
    cum = len(ok)
    for _ in range(len(FIX_GROUPS)):
        best = None
        for name, cats in FIX_GROUPS.items():
            if name in done:
                continue
            prev = set().union(set(), *(FIX_GROUPS[d] for d in done))
            new = prev | cats
            gain = sum(1 for r in remaining if all(c in new for c, _, _ in r["repair"])) - \
                sum(1 for r in remaining if all(c in prev for c, _, _ in r["repair"]))
            if best is None or gain > best[0]:
                best = (gain, name)
        if best is None:
            break
        done.add(best[1])
        cum += best[0]
        cum_rows.append([best[1], f"+{best[0]}", cum, _pct(cum, N)])
    out["fixes_cum"] = _table(["fix added (greedy order)", "extra drawings correct", "fully correct after", "rate"], cum_rows)
    return out


def write_tables(tabs: dict[str, str], doc: str | None):
    if not doc:
        for k, v in tabs.items():
            print(f"\n<!-- tables:{k} -->\n{v}\n<!-- /tables:{k} -->")
        return
    p = Path(doc)
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    for k, v in tabs.items():
        pat = re.compile(rf"(<!-- tables:{k} -->).*?(<!-- /tables:{k} -->)", re.S)
        if pat.search(text):
            text = pat.sub(lambda m: m.group(1) + "\n" + v + "\n" + m.group(2), text)
        else:
            print(f"(no marker for {k} in {doc})")
    p.write_text(text, encoding="utf-8")


def cmd_report(a):
    tabs = tables(load(a.cache))
    if a.cache2 and Path(a.cache2).exists():
        t2 = tables(load(a.cache2))
        for k in ("overview", "primary", "ladder", "fixes", "fixes_cum"):
            tabs[k + "_c"] = t2[k]
    write_tables(tabs, a.doc)


def cmd_examples(a):
    from failure_examples import make_examples
    make_examples(load(a.cache), a.out_dir, a.max)


def add_report_commands(sub):
    r = sub.add_parser("report")
    r.add_argument("--cache", default="outputs/fa_cache.pkl")
    r.add_argument("--cache2", default="outputs/fa_cache_consistent.pkl", help="run with --metric consistent (optional)")
    r.add_argument("--doc", default=None, help="markdown file with <!-- tables:NAME --> markers to fill; default: print")
    r.set_defaults(fn=cmd_report)
    e = sub.add_parser("examples")
    e.add_argument("--cache", default="outputs/fa_cache.pkl")
    e.add_argument("--out-dir", default="docs/examples/failures")
    e.add_argument("--max", type=int, default=9)
    e.set_defaults(fn=cmd_examples)
