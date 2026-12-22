"""Write outputs/wp9_check.png: a grid of held-out test crops, predicted / true label, errors in red.

    PYTHONPATH=src python tools/wp9_check.py [--n 120]
"""

import argparse

import cv2
import numpy as np

from sketch2cad.annotate.bench_chars import predict_all
from sketch2cad.annotate.dataset import load_cache
from sketch2cad.annotate.recognise import CHARSET, REJECT_INDEX, CharRecogniser

ASCII = {"\u00b0": "deg", "\u00d7": "mul", "\u00d8": "Dia", REJECT_INDEX: "rej"}


def name(i: int) -> str:
    return "rej" if i == REJECT_INDEX else ASCII.get(CHARSET[i], CHARSET[i])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="outputs/wp9_check.png")
    a = ap.parse_args()
    d = load_cache(f"{a.cache}/chars_test.npz")
    pred = predict_all(CharRecogniser.load(), d)
    y = d["labels"].astype(int)
    rng = np.random.default_rng(0)
    wrong = np.nonzero(pred != y)[0]
    right = np.nonzero(pred == y)[0]
    idx = np.concatenate([rng.choice(wrong, min(len(wrong), a.n // 2), replace=False),
                          rng.choice(right, a.n - min(len(wrong), a.n // 2), replace=False)])
    rng.shuffle(idx)
    S, cols = 96, 12
    tiles = []
    for i in idx:
        t = cv2.cvtColor(cv2.resize(255 - d["patches"][i], (S, S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        bad = pred[i] != y[i]
        col = (0, 0, 220) if bad else (0, 140, 0)
        cv2.rectangle(t, (0, 0), (S - 1, S - 1), col, 3 if bad else 1)
        cv2.putText(t, f"p:{name(pred[i])}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cv2.putText(t, f"t:{name(y[i])}", (3, S - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full((S, S, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)])
    cv2.imwrite(a.out, grid)
    print(f"wrote {a.out}: half errors (red) of {len(wrong)} total errors, rest correct")


if __name__ == "__main__":
    main()
