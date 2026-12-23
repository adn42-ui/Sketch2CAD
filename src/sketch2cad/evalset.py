"""Frozen synthetic final-test set.

The synthetic benchmarks draw every sample from ``np.random.default_rng([seed, i])``, so a sample is
fully determined by (code, seed, i). This module defines the reserved final-test seed blocks and a
manifest that pins them down:

* the ground-truth pattern of every sample is stored as JSON (``data/eval/<version>/patterns/``), so
  the ground truth survives later generator changes;
* the SHA-256 of every ground-truth pattern and of every rendered photo is stored in
  ``data/eval/<version>/manifest.json``, together with the commit that produced them. ``verify``
  regenerates the samples and compares. Any code change that alters the test data is caught, and
  the set must then be re-frozen under a new version, never silently.

Rules (see docs/EVALUATION_LOG.md):

* seeds >= ``RESERVED_MIN`` are the final test. The benchmarks refuse them unless given
  ``--final-test`` (see :func:`check_seed`);
* the final test is run only at milestones, the result is logged, and nothing is tuned on it.

Command line::

    python -m sketch2cad.evalset freeze  [--version test_v1]   # once; writes the manifest
    python -m sketch2cad.evalset verify  [--version test_v1] [--all]
    python -m sketch2cad.evalset list    [--version test_v1]

Freezing and verifying only GENERATE samples. They never run detection or score anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .augment import augment_pattern
from .camera import photograph
from .render import make_render_info
from .sketchify import sketchify
from .synthetic import GeneratorConfig, generate_pattern

RESERVED_MIN = 900_000
ROOT = Path(__file__).resolve().parents[2] / "data" / "eval"


@dataclass(frozen=True)
class Block:
    name: str
    seed: int
    n: int
    config: str  # classic | varied | annotated
    render: str  # "bench": 4 px/mm sketch + photo (bench_detect/graph/reconstruct); "ink": bench_ink path
    used_by: str


BLOCKS = (
    Block("classic", 900_000, 200, "classic", "bench", "bench_detect / bench_graph / bench_reconstruct --shapes classic"),
    Block("varied", 900_100, 200, "varied", "bench", "bench_detect / bench_graph / bench_reconstruct --shapes varied"),
    Block("annotated", 900_200, 100, "annotated", "bench", "bench_detect --shapes annotated"),
    Block("annotated_ink", 900_300, 100, "annotated", "ink", "bench_ink"),
)


def check_seed(seed: int, final_test: bool) -> None:
    """Refuse reserved final-test seeds unless explicitly requested (call from every benchmark)."""
    if seed >= RESERVED_MIN and not final_test:
        raise SystemExit(f"seed {seed} is in the reserved final-test range (>= {RESERVED_MIN}). Use it only at a "
                         "milestone, with --final-test, and log the result in docs/EVALUATION_LOG.md.")
    if final_test and seed not in {b.seed for b in BLOCKS}:
        raise SystemExit(f"--final-test given but seed {seed} is not a frozen block: "
                         + ", ".join(f"{b.name}={b.seed}" for b in BLOCKS))


def check_real_split(split: str | None, final_test: bool) -> None:
    """Refuse the real-photo "test" split unless explicitly requested (call from every real-data benchmark).

    Use ``real_data.load_index(root, split="dev")`` for tuning; ``split="test"`` only at a milestone, with
    ``--final-test``, logged in docs/EVALUATION_LOG.md.
    """
    from .real_data import RealDataError, check_real_split as _check

    try:
        _check(split, final_test)
    except RealDataError as e:
        raise SystemExit(str(e)) from e


def _config(name: str):
    return {"classic": None, "varied": GeneratorConfig.varied(), "annotated": GeneratorConfig.annotated()}[name]


def generate(block: Block, i: int):
    """(pattern, photo) exactly as the benchmark named in ``block.used_by`` generates sample i."""
    rng = np.random.default_rng([block.seed, i])
    pattern = generate_pattern(rng, _config(block.config))
    if block.render == "bench":
        info = make_render_info(pattern, 4.0, margin_mm=float(rng.uniform(15, 40)))
        sketch, _ = sketchify(pattern, info, rng)
        photo, _, _ = photograph(sketch, rng)
    else:
        ppm = float(rng.uniform(4.0, 10.0))
        _, photo, *_ = augment_pattern(pattern, rng, ppm, return_labels=True)
    return pattern, photo


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pattern_bytes(pattern) -> bytes:
    return json.dumps(pattern.to_dict(), sort_keys=True, separators=(",", ":")).encode()


def photo_hash(photo: np.ndarray) -> str:
    return _sha(np.ascontiguousarray(photo).tobytes() + str(photo.shape).encode())


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT.parents[1], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def freeze(version: str) -> Path:
    out = ROOT / version
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out / 'manifest.json'} already exists: a frozen set is never overwritten. "
                         "Freeze a new version instead.")
    (out / "patterns").mkdir(parents=True, exist_ok=True)
    manifest = {"version": version, "commit": _commit(), "reserved_min_seed": RESERVED_MIN, "blocks": []}
    for b in BLOCKS:
        samples = []
        for i in range(b.n):
            pattern, photo = generate(b, i)
            pb = pattern_bytes(pattern)
            (out / "patterns" / f"{b.name}_{i:03d}.json").write_bytes(pb)
            samples.append({"i": i, "pattern_sha256": _sha(pb), "photo_sha256": photo_hash(photo)})
        manifest["blocks"].append({**b.__dict__, "samples": samples})
        print(f"{b.name}: {b.n} samples frozen (seed {b.seed})", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return out


def load_manifest(version: str) -> dict:
    return json.loads((ROOT / version / "manifest.json").read_text(encoding="utf-8"))


def verify(version: str, every: int = 10) -> list[str]:
    """Regenerate every ``every``-th sample (1 = all) and compare hashes. Returns the mismatches."""
    m = load_manifest(version)
    bad: list[str] = []
    for bd in m["blocks"]:
        b = Block(**{k: bd[k] for k in Block.__dataclass_fields__})
        for s in bd["samples"][::every]:
            pattern, photo = generate(b, s["i"])
            stored = (ROOT / version / "patterns" / f"{b.name}_{s['i']:03d}.json").read_bytes()
            if _sha(pattern_bytes(pattern)) != s["pattern_sha256"] or _sha(stored) != s["pattern_sha256"]:
                bad.append(f"{b.name}[{s['i']}]: pattern changed")
            elif photo_hash(photo) != s["photo_sha256"]:
                bad.append(f"{b.name}[{s['i']}]: rendered photo changed")
    return bad


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Frozen synthetic final-test set.")
    ap.add_argument("command", choices=("freeze", "verify", "list"))
    ap.add_argument("--version", default="test_v1")
    ap.add_argument("--all", action="store_true", help="verify every sample (default: every 10th)")
    a = ap.parse_args(argv)
    if a.command == "freeze":
        print(f"frozen in {freeze(a.version)}")
    elif a.command == "list":
        m = load_manifest(a.version)
        print(f"{m['version']} (commit {m['commit'][:10]})")
        for b in m["blocks"]:
            print(f"  {b['name']:14s} seed {b['seed']}  n={b['n']:3d}  {b['used_by']}")
    else:
        bad = verify(a.version, 1 if a.all else 10)
        if bad:
            print("MISMATCH: the code no longer reproduces the frozen test set:\n  " + "\n  ".join(bad))
            sys.exit(1)
        print(f"{a.version}: OK (every {'' if a.all else '10th '}sample reproduces its frozen hashes)")


if __name__ == "__main__":
    main()
