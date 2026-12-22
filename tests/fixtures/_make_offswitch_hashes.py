"""Compute off-switch hashes (run on the pre-WP7 code to make offswitch_hashes.json)."""
import hashlib, json, sys
import numpy as np
from sketch2cad.synthetic import GeneratorConfig, generate_pattern
from sketch2cad.render import make_render_info
from sketch2cad.sketchify import sketchify


def pattern_hash(p):
    d = p.to_dict()
    d.pop("schema_version", None)
    d.pop("annotations", None)
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()


def compute(kind, n=50):
    cfg = GeneratorConfig.varied() if kind == "varied" else None
    out = {}
    for s in range(n):
        seed = 9100 + s
        p = generate_pattern(np.random.default_rng([seed, 0]), cfg)
        rng = np.random.default_rng([seed, 1])
        info = make_render_info(p, 4.0, margin_mm=float(rng.uniform(15, 40)))
        img, _ = sketchify(p, info, rng)
        out[str(seed)] = [pattern_hash(p), hashlib.md5(img.tobytes()).hexdigest()]
    return out


if __name__ == "__main__":
    res = {"classic": compute("classic"), "varied": compute("varied")}
    json.dump(res, open(sys.argv[1], "w"), indent=0)
