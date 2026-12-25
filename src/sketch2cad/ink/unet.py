"""WP13: a small U-Net that classifies ink pixels (part / dimension graphics / text).

ML alternative to the classical separator (``ink.separate``). Same contract: ``classify_ink_unet``
returns an ``InkClasses`` whose labels are non-zero only on ink pixels, using the classical label set
(``CUT`` = part ink, ``DIMENSION``, ``TEXT``). Bend lines are not told apart from cut lines here (the
classical separator does not either); ``OTHER`` is never produced.

Design (see ``docs/unet.md``)::

    ink mask (rectified page, any size)
      -> scale so the stroke width is ~4 px (the net sees one scale, whatever the photo resolution)
      -> fully convolutional U-Net (4 downsamplings, dilated bottleneck), run in 512 px tiles with overlap
      -> logits (3 classes) upsampled to full resolution, argmax, kept only on ink pixels

Training data are synthetic annotated drawings plus a share of unannotated ones ("everything is part").
Every number in the docs is synthetic.

Commands::

    python -m sketch2cad.ink.unet prepare  --workers 2        # render + cache the training samples
    python -m sketch2cad.ink.unet train    --steps 3000       # trains, writes models/ink_unet_v1.pt/.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .classes import CUT, DIMENSION, TEXT, InkClasses

_THREADS = min(int(os.environ.get("SKETCH2CAD_TORCH_THREADS", "3")), 3)  # at most 3: the machine is shared
torch.set_num_threads(_THREADS)

CLASS_IDS = (CUT, DIMENSION, TEXT)  # network output index -> InkClasses label
TARGET_WIDTH = 3.0  # stroke width (px) the network sees
MIN_SCALE, MAX_SCALE = 0.2, 1.5
TILE = 512
OVERLAP = 64
MODEL_DIR = Path(__file__).resolve().parents[3] / "models"
DEFAULT_MODEL = MODEL_DIR / "ink_unet_v1.pt"
CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache" / "unet"

# Training data: (seed, kind, first row, last row + 1). Development seeds (3100, 7000, 7100, 7300, 7400,
# 8000, 8100, 8200) and everything >= 900000 are never used. Validation = the last block.
TRAIN_BLOCKS = [(1000, "annotated", 0, 100), (2000, "annotated", 0, 250),
                (2600, "classic", 0, 40), (2601, "varied", 0, 40)]
VAL_BLOCKS = [(2000, "annotated", 500, 560), (2602, "classic", 0, 10), (2603, "varied", 0, 10)]


# --------------------------------------------------------------------------- model

def _block(cin: int, cout: int, dilation: int = 1, single: bool = False) -> nn.Sequential:
    if single:
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
                             nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class InkUNet(nn.Module):
    """U-Net with 4 poolings and a dilated bottleneck. ``widths`` are the channels per level."""

    def __init__(self, widths=(8, 16, 32, 48, 64), n_classes: int = 3, in_ch: int = 1):
        super().__init__()
        self.widths = tuple(widths)
        self.enc = nn.ModuleList()
        c = in_ch
        for k, w in enumerate(widths[:-1]):
            self.enc.append(_block(c, w, single=(k == 0)))
            c = w
        self.mid = nn.Sequential(_block(c, widths[-1]), _block(widths[-1], widths[-1], dilation=2),
                                 _block(widths[-1], widths[-1], dilation=4))
        self.dec = nn.ModuleList()
        c = widths[-1]
        for k, w in enumerate(reversed(widths[:-1])):
            self.dec.append(_block(c + w, w, single=(k == len(widths) - 2)))
            c = w
        self.head = nn.Conv2d(c, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for d, s in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = d(torch.cat([x, s], 1))
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- inference

_MODELS: dict[str, tuple[InkUNet, dict]] = {}


def load_model(model_path: str | Path | None = None) -> tuple[InkUNet, dict]:
    """(model in eval mode, config dict). Cached per path."""
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL
    key = str(path.resolve())
    if key not in _MODELS:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        m = InkUNet(tuple(cfg["widths"]), cfg["n_classes"])
        m.load_state_dict(ck["state"])
        m.eval()
        _MODELS[key] = (m, cfg)
    return _MODELS[key]


def _as_binary(img: np.ndarray) -> np.ndarray:
    """uint8 0/1 ink mask from a binary mask (0/1 or 0/255) or a grey / BGR page."""
    a = np.asarray(img)
    if a.ndim == 3:
        from ..preprocess import ink_mask
        return (ink_mask(a) > 0).astype(np.uint8)
    if a.dtype == bool:
        return a.astype(np.uint8)
    if a.max(initial=0) <= 1 or np.unique(a).size <= 2:
        return (a > 0).astype(np.uint8)
    from ..preprocess import ink_mask
    return (ink_mask(cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2BGR)) > 0).astype(np.uint8)


def scale_for(binary: np.ndarray, stroke_width: float | None = None) -> float:
    if stroke_width is None:
        from ..primitives import estimate_stroke_width
        stroke_width = estimate_stroke_width(binary)
    return float(np.clip(TARGET_WIDTH / max(stroke_width, 1.0), MIN_SCALE, MAX_SCALE))


def to_network_input(binary: np.ndarray, scale: float) -> np.ndarray:
    """float32 image in [0, 1] (area-averaged ink) at the network scale."""
    f = binary.astype(np.float32)
    if abs(scale - 1.0) < 1e-3:
        return f
    h, w = binary.shape
    size = (max(int(round(w * scale)), 16), max(int(round(h * scale)), 16))
    return cv2.resize(f, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


@torch.no_grad()
def predict_logits(model: InkUNet, img: np.ndarray, tile: int = TILE, overlap: int = OVERLAP) -> np.ndarray:
    """(C, H, W) float32 logits for a float image (H, W), run in overlapping tiles with a blend window."""
    h, w = img.shape
    if h <= tile and w <= tile:
        ph, pw = -h % 16, -w % 16
        x = torch.from_numpy(np.pad(img, ((0, ph), (0, pw)))).float()[None, None]
        return model(x)[0, :, :h, :w].numpy()
    n_cls = model.head.out_channels
    out = np.zeros((n_cls, h, w), np.float32)
    acc = np.zeros((h, w), np.float32)
    step = tile - overlap
    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    win_full = np.minimum(np.minimum.outer(ramp, ramp), overlap) / overlap
    ys = list(range(0, max(h - tile, 0) + 1, step))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            patch = img[y0:y1, x0:x1]
            ph, pw = -patch.shape[0] % 16, -patch.shape[1] % 16
            x = torch.from_numpy(np.pad(patch, ((0, ph), (0, pw)))).float()[None, None]
            lg = model(x)[0, :, :patch.shape[0], :patch.shape[1]].numpy()
            win = win_full[:y1 - y0, :x1 - x0] + 1e-3
            out[:, y0:y1, x0:x1] += lg * win
            acc[y0:y1, x0:x1] += win
    return out / acc


def classify_ink_unet(binary_or_gray: np.ndarray, model_path: str | Path | None = None,
                      stroke_width: float | None = None) -> InkClasses:
    """Classify every ink pixel as part (``CUT``), ``DIMENSION`` or ``TEXT``.

    ``binary_or_gray``: the rectified ink mask (0/1 or 0/255) or a grey / BGR page (the ink mask is then
    computed with ``preprocess.ink_mask``). Labels are 0 off ink. ``confidence`` is the softmax
    probability of the chosen class (0 off ink). ``text_boxes`` is empty: boxes come from the classical
    word finder (or a later step), this module only labels pixels.
    """
    torch.set_num_threads(_THREADS)
    binary = _as_binary(binary_or_gray)
    labels = np.zeros(binary.shape, np.uint8)
    conf = np.zeros(binary.shape, np.float32)
    if not binary.any():
        return InkClasses(labels, conf, [])
    model, _ = load_model(model_path)
    scale = scale_for(binary, stroke_width)
    logits = predict_logits(model, to_network_input(binary, scale))
    h, w = binary.shape
    if logits.shape[1:] != (h, w):
        logits = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in logits])
    e = np.exp(logits - logits.max(0, keepdims=True))
    prob = e / e.sum(0, keepdims=True)
    idx = prob.argmax(0)
    ink = binary > 0
    labels[ink] = np.array(CLASS_IDS, np.uint8)[idx[ink]]
    conf[ink] = prob.max(0)[ink]
    return InkClasses(labels, conf, [])


# --------------------------------------------------------------------------- training data

def _unannotated_sample(seed: int, i: int, kind: str):
    """(binary page ink, labels) of one unannotated drawing as ``bench_detect`` makes it: every ink pixel is part."""
    from ..bench_detect import config_for
    from ..camera import photograph
    from ..preprocess import PaperNotFound, preprocess
    from ..render import make_render_info
    from ..sketchify import sketchify
    from ..synthetic import generate_pattern

    rng = np.random.default_rng([seed, i])
    pattern = generate_pattern(rng, config_for(kind))
    info = make_render_info(pattern, 4.0, margin_mm=float(rng.uniform(15, 40)))
    sketch, _ = sketchify(pattern, info, rng)
    photo, _, _ = photograph(sketch, rng)
    try:
        pre = preprocess(photo)
    except PaperNotFound:
        return None
    return (pre.mask > 0).astype(np.uint8)


def make_training_sample(seed: int, i: int, kind: str):
    """``(binary, target)`` with target 0 = part, 1 = dimension, 2 = text, 255 = ignore (not ink / no label)."""
    from ..bench_ink import fill_halo, make_sample
    from ..primitives import estimate_stroke_width

    if kind == "annotated":
        s = make_sample(seed, i)
        if s is None:
            return None
        _, pre, gt, _, _ = s
        binary = (pre.mask > 0).astype(np.uint8)
        if not binary.any():
            return None
        gtf = fill_halo(gt, binary, estimate_stroke_width(binary))
        tgt = np.full(binary.shape, 255, np.uint8)
        ink = binary > 0
        tgt[ink & ((gtf == 1) | (gtf == 2))] = 0
        tgt[ink & (gtf == 3)] = 1
        tgt[ink & (gtf == 4)] = 2
        return binary, tgt
    binary = _unannotated_sample(seed, i, kind)
    if binary is None or not binary.any():
        return None
    return binary, np.where(binary > 0, 0, 255).astype(np.uint8)


def _prepare_one(args):
    seed, kind, i = args
    path = CACHE_DIR / f"{kind}_{seed}_{i:04d}.npz"
    if path.exists():
        return str(path)
    s = make_training_sample(seed, i, kind)
    if s is None:
        return None
    binary, tgt = s
    scale = scale_for(binary)
    h, w = binary.shape
    size = (max(int(round(w * scale)), 16), max(int(round(h * scale)), 16))
    img = to_network_input(binary, scale)
    t = cv2.resize(tgt, size, interpolation=cv2.INTER_NEAREST)
    t[img < 0.25] = 255  # loss only where the scaled image still has ink
    np.savez_compressed(path, img=(img * 255).astype(np.uint8), tgt=t, scale=np.float32(scale))
    return str(path)


def prepare(blocks, workers: int = 2) -> list[str]:
    """Render (or load from cache) the samples of ``blocks``; returns the cache file names."""
    from multiprocessing import Pool

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(s, k, i) for s, k, a, b in blocks for i in range(a, b)]
    t0 = time.time()
    with Pool(workers) as pool:
        out = []
        for n, r in enumerate(pool.imap(_prepare_one, jobs, chunksize=2)):
            out.append(r)
            if (n + 1) % 50 == 0:
                print(f"  prepared {n + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    return [r for r in out if r]


def split_cache() -> tuple[list[str], list[str]]:
    """Train / validation split of the cached samples (run ``prepare`` first; rendering is slow, so training
    uses whatever was cached). Validation = every 5th cached sample of the range seed 2000/2600/2601
    (held out; never trained on); everything else trains. Seeds 1000 samples always train."""
    files = sorted(CACHE_DIR.glob("*.npz"))
    val = [str(f) for k, f in enumerate([f for f in files if "_1000_" not in f.name]) if k % 5 == 0]
    train_ = [str(f) for f in files if str(f) not in set(val)]
    return train_, val


def load_cache(files: list[str]):
    data = []
    for f in files:
        z = np.load(f)
        data.append((z["img"], z["tgt"]))
    return data


# --------------------------------------------------------------------------- training

def _random_crop(img, tgt, rng: np.random.Generator, size: int):
    h, w = img.shape
    # scale jitter
    s = float(rng.uniform(0.8, 1.25))
    if abs(s - 1) > 0.03:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        tgt = cv2.resize(tgt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = img.shape
    ann = np.argwhere((tgt == 1) | (tgt == 2))
    if len(ann) and rng.random() < 0.7:
        cy, cx = ann[rng.integers(len(ann))]
        y0 = int(np.clip(cy - rng.integers(16, size - 16), 0, max(h - size, 0)))
        x0 = int(np.clip(cx - rng.integers(16, size - 16), 0, max(w - size, 0)))
    else:
        y0 = int(rng.integers(0, max(h - size, 0) + 1))
        x0 = int(rng.integers(0, max(w - size, 0) + 1))
    ci = img[y0:y0 + size, x0:x0 + size]
    ct = tgt[y0:y0 + size, x0:x0 + size]
    if ci.shape != (size, size):
        ci = np.pad(ci, ((0, size - ci.shape[0]), (0, size - ci.shape[1])))
        ct = np.pad(ct, ((0, size - ct.shape[0]), (0, size - ct.shape[1])), constant_values=255)
    k = int(rng.integers(4))
    ci, ct = np.rot90(ci, k), np.rot90(ct, k)
    if rng.random() < 0.5:
        ci, ct = ci[:, ::-1], ct[:, ::-1]
    return np.ascontiguousarray(ci), np.ascontiguousarray(ct)


def _loss(logits, tgt, weights):
    ce = F.cross_entropy(logits, tgt.long(), weight=weights, ignore_index=255)
    valid = (tgt != 255)
    p = logits.softmax(1)
    dice = 0.0
    for c in (1, 2):
        t = ((tgt == c) & valid).float()
        pc = p[:, c] * valid
        dice = dice + 1 - (2 * (pc * t).sum() + 1) / (pc.sum() + t.sum() + 1)
    return ce + 0.5 * dice / 2


def _confusion(model, data, device="cpu") -> np.ndarray:
    conf = np.zeros((3, 3), np.int64)
    model.eval()
    for img, tgt in data:
        lg = predict_logits(model, img.astype(np.float32) / 255)
        pred = lg.argmax(0)
        v = tgt != 255
        np.add.at(conf, (tgt[v].astype(int), pred[v]), 1)
    return conf


def miou_from_conf(conf: np.ndarray) -> tuple[float, list[float]]:
    ious = [conf[c, c] / max(conf[c, :].sum() + conf[:, c].sum() - conf[c, c], 1) for c in range(conf.shape[0])]
    return float(np.mean(ious)), [float(i) for i in ious]


def train(steps: int = 1500, batch: int = 8, crop: int = 192, lr: float = 3e-3, seed: int = 0,
          out: Path = DEFAULT_MODEL, widths=(8, 16, 32, 48, 64), eval_every: int = 250, workers: int = 2, resume: bool = False) -> None:
    torch.set_num_threads(_THREADS)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_files, val_files = split_cache()
    data = load_cache(train_files)
    val = load_cache(val_files)
    print(f"train samples {len(data)}, val samples {len(val)}", flush=True)
    model = InkUNet(widths)
    n_par = count_parameters(model)
    print(f"parameters {n_par}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    weights = torch.tensor([1.0, 2.0, 3.0])
    t0 = time.time()
    curve, best, best_state = [], -1.0, None
    run = 0.0
    start = 1
    ckpt_path = out.with_name(out.stem + "_ckpt.pt")
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        start, curve, best, best_state, run = ck["step"] + 1, ck["curve"], ck["best"], ck["best_state"], ck["run"]
        t0 -= curve[-1]["elapsed_s"] if curve else 0
        print(f"resumed from {ckpt_path} at step {ck['step']}", flush=True)
    for step in range(start, steps + 1):
        model.train()
        xs, ys = [], []
        for _ in range(batch):
            img, tgt = data[int(rng.integers(len(data)))]
            ci, ct = _random_crop(img, tgt, rng, crop)
            xs.append(ci.astype(np.float32) / 255)
            ys.append(ct)
        x = torch.from_numpy(np.stack(xs))[:, None]
        y = torch.from_numpy(np.stack(ys))
        loss = _loss(model(x), y, weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * float(loss.detach()) if step > 1 else float(loss.detach())
        if step % 25 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng": rng.bit_generator.state, "step": step, "curve": curve, "best": best,
                        "best_state": best_state, "run": run}, ckpt_path)
            print(f"  step {step} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
        if step % eval_every == 0 or step == steps:
            conf = _confusion(model, val)
            miou, ious = miou_from_conf(conf)
            text_p = conf[2, 2] / max(conf[:, 2].sum(), 1)
            text_r = conf[2, 2] / max(conf[2, :].sum(), 1)
            curve.append({"step": step, "train_loss": run, "val_miou": miou, "val_iou": ious,
                          "val_text_p": float(text_p), "val_text_r": float(text_r), "elapsed_s": time.time() - t0})
            print(f"step {step}  loss {run:.4f}  val mIoU {miou:.4f}  IoU part/dim/text {ious[0]:.3f}/{ious[1]:.3f}/{ious[2]:.3f}"
                  f"  text P/R {text_p:.3f}/{text_r:.3f}  {time.time() - t0:.0f}s", flush=True)
            if miou > best:
                best = miou
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"widths": list(widths), "n_classes": 3, "target_width": TARGET_WIDTH, "class_ids": list(CLASS_IDS)}
    torch.save({"state": best_state, "config": cfg}, out)
    info = {"config": cfg, "parameters": n_par, "file_bytes": out.stat().st_size,
            "train_files": [Path(f).name for f in train_files], "val_files": [Path(f).name for f in val_files], "train_samples": len(data), "val_samples": len(val),
            "steps": steps, "batch": batch, "crop": crop, "lr": lr, "seed": seed, "train_seconds": time.time() - t0,
            "best_val_miou": best, "curve": curve,
            "note": "all data synthetic; val is a held-out slice of the training seed range, no development seed used"}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size / 1e6:.2f} MB), best val mIoU {best:.4f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Ink U-Net (WP13).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--workers", type=int, default=2)
    t = sub.add_parser("train")
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--out", default=str(DEFAULT_MODEL))
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(TRAIN_BLOCKS + VAL_BLOCKS, args.workers)
    else:
        out = Path(args.out)
        if out.exists() and not args.resume:
            raise SystemExit(f"{out} exists; refusing to overwrite (use --out)")
        train(args.steps, args.batch, lr=args.lr, out=out, workers=args.workers, resume=args.resume)


if __name__ == "__main__":
    main()
