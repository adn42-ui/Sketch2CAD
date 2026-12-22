"""Train the character CNN on the cached dataset (CPU, a few minutes).

    python -m sketch2cad.annotate.train --cache data/cache --emnist-dir data/raw/emnist --out models/char_cnn.pt

Reads ``chars_train.npz`` / ``chars_val.npz`` (``sketch2cad.annotate.dataset``), writes the weights and
a JSON sidecar (charset, input size, version, validation metrics). The test split is never touched here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .dataset import load_cache
from .recognise import CHARSET, MODEL_VERSION, N_CLASSES, N_FEATS, PATCH, REJECT_INDEX, build_model


def _blur(x, sig):
    """Separable Gaussian blur with a per-sample sigma (B,). x: (B,1,H,W)."""
    import torch
    import torch.nn.functional as F

    B = x.shape[0]
    k = torch.arange(-3, 4).float()
    ker = torch.exp(-(k[None] ** 2) / (2 * (sig[:, None] + 1e-3) ** 2))
    ker = ker / ker.sum(1, keepdim=True)
    x = F.conv2d(F.pad(x.permute(1, 0, 2, 3), (3, 3, 0, 0), mode="replicate"), ker[:, None, None, :], groups=B)
    x = F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), ker[:, None, :, None], groups=B)
    return x.permute(1, 0, 2, 3)


def _warp(x, g, rot=8.0, scale=0.1, shear=0.12, shift=0.06, elastic=0.07):
    """Random affine plus smooth elastic displacement (a coarse 5x5 random field, bicubic-upsampled)."""
    import math

    import torch
    import torch.nn.functional as F

    B = x.shape[0]
    u = lambda lo, hi: torch.empty(B).uniform_(lo, hi, generator=g)  # noqa: E731
    th = u(-rot, rot) * math.pi / 180
    sc = torch.exp(u(-scale, scale))
    sh = u(-shear, shear)
    A = torch.zeros(B, 2, 3)
    A[:, 0, 0] = torch.cos(th) / sc
    A[:, 0, 1] = -torch.sin(th) / sc + sh
    A[:, 1, 0] = torch.sin(th) / sc
    A[:, 1, 1] = torch.cos(th) / sc
    A[:, :, 2] = torch.empty(B, 2).uniform_(-shift, shift, generator=g)
    grid = F.affine_grid(A, x.shape, align_corners=False)
    if elastic > 0:
        d = torch.randn(B, 2, 5, 5, generator=g) * elastic
        d = F.interpolate(d, size=x.shape[-2:], mode="bicubic", align_corners=False)
        grid = grid + d.permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _augment(x, f, syn, g):
    """Batch augmentation on (B,1,H,W) in [0,1]. ``syn`` (B,) is True for synthetic crops.

    Aimed at closing the synthetic -> real gap (real strokes are thicker and softer than ours):
    stroke thickness (dilate / erode; synthetic crops mostly get thickened), blur, affine + elastic
    distortion, ink intensity (gamma, contrast), noise, a pixel of shift. For synthetic crops the group
    features are replaced, with probability 0.3, by the one-box-group values implied by the box aspect
    (``h/H = 1``, baseline offset 0, ``w/H = w/h``), so that "single box" carries no class information
    (EMNIST digits are always single-box groups).
    """
    import torch
    import torch.nn.functional as F

    B = x.shape[0]
    r = torch.rand(B, generator=g)
    # morphology: synthetic: 55% dilate (1 or 2 px-ish), 8% erode; real: 10% dilate, 10% erode
    dil_p = torch.where(syn, torch.tensor(0.55), torch.tensor(0.10))
    ero_p = torch.where(syn, torch.tensor(0.08), torch.tensor(0.10))
    dil = (r < dil_p)[:, None, None, None]
    ero = ((r >= dil_p) & (r < dil_p + ero_p))[:, None, None, None]
    d1 = F.max_pool2d(x, 3, 1, 1)
    d2 = F.max_pool2d(d1, 3, 1, 1)
    e1 = -F.max_pool2d(-x, 3, 1, 1)
    two = (torch.rand(B, generator=g) < 0.35)[:, None, None, None]
    x = torch.where(dil, torch.where(two, d2, d1), torch.where(ero, e1, x))
    x = _warp(x, g)
    sig = torch.empty(B).uniform_(0.0, 1.2, generator=g)
    x = _blur(x, sig)
    gamma = torch.exp(torch.empty(B, 1, 1, 1).uniform_(-0.4, 0.4, generator=g))
    x = x.clamp(1e-4, 1) ** gamma
    x = x * torch.empty(B, 1, 1, 1).uniform_(0.5, 1.0, generator=g)
    x = x + torch.randn(x.shape, generator=g) * torch.empty(B, 1, 1, 1).uniform_(0, 0.06, generator=g)
    sx, sy = (int(v) for v in torch.randint(-1, 2, (2,), generator=g))
    x = torch.roll(x, (sy, sx), (2, 3))
    f = f.clone()
    one = syn & (torch.rand(B, generator=g) < 0.3)
    f[one, 1] = 1.0
    f[one, 2] = 0.0
    f[one, 3] = torch.exp2(f[one, 0])
    f = f + torch.randn(f.shape, generator=g) * 0.03
    return x.clamp(0, 1), f


def build_emnist_cache(root, out: Path, val_frac: float = 0.1, seed: int = 0, jitter: float = 0.15) -> dict:
    """Convert EMNIST digits *train* through ``crop_patch`` / ``group_features`` (see ``emnist_to_crops``)
    and cache. A fixed random ``val_frac`` slice is held out for model selection (never trained on); the
    train part has box jitter on a random half of the samples. The EMNIST *test* split is not read here."""
    from .bench_chars import emnist_to_crops, load_emnist_digits

    got = load_emnist_digits(root, "train")
    if got is None:
        raise FileNotFoundError(f"no EMNIST digits train idx files under {root}")
    x, y = got
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    nv = int(len(y) * val_frac)
    vi, ti = np.sort(perm[:nv]), np.sort(perm[nv:])
    pv, fv = emnist_to_crops(x[vi])
    pt0, ft0 = emnist_to_crops(x[ti])
    ptj, ftj = emnist_to_crops(x[ti], rng, jitter)
    jm = rng.random(len(ti)) < 0.5
    pt, ft = np.where(jm[:, None, None], ptj, pt0), np.where(jm[:, None], ftj, ft0)
    d = {"train_patches": pt, "train_feats": ft, "train_labels": y[ti].astype(np.int16),
         "val_patches": pv, "val_feats": fv, "val_labels": y[vi].astype(np.int16)}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **d)
    return d


def evaluate(model, x, f, y, batch: int = 2048) -> dict:
    import torch

    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            logits.append(model(x[i:i + batch], f[i:i + batch]))
    logits = torch.cat(logits)
    pred = logits.argmax(1)
    chars = y != REJECT_INDEX
    dg = y < 10
    rj_t, rj_p = y == REJECT_INDEX, pred == REJECT_INDEX
    tp = float((rj_t & rj_p).sum())
    prec, rec = tp / max(float(rj_p.sum()), 1), tp / max(float(rj_t.sum()), 1)
    return {"acc_all": float((pred == y).float().mean()),
            "acc_chars": float((pred[chars] == y[chars]).float().mean()) if chars.any() else None,
            "acc_digit_only": float((logits[dg][:, :10].argmax(1) == y[dg]).float().mean()) if dg.any() else None,
            "reject_f1": 2 * prec * rec / max(prec + rec, 1e-9) if rj_t.any() else None}


def main(argv: list[str] | None = None) -> None:
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="data/cache", help="synthetic chars_{train,val}.npz (and the EMNIST cache)")
    ap.add_argument("--emnist-dir", default=None, help="folder with the EMNIST digits train idx files")
    ap.add_argument("--emnist-per-epoch", type=int, default=60000, help="EMNIST train digits drawn afresh each epoch")
    ap.add_argument("--syn-per-epoch", type=int, default=0, help="synthetic crops drawn afresh each epoch (0 = all)")
    ap.add_argument("--out", default="models/char_cnn.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    cache = Path(args.cache)
    tr, va = load_cache(cache / "chars_train.npz"), load_cache(cache / "chars_val.npz")

    def tens(d):
        return (torch.from_numpy(d["patches"]).float().div(255).unsqueeze(1), torch.from_numpy(d["feats"]),
                torch.from_numpy(d["labels"].astype(np.int64)))

    xt, ft, yt = tens(tr)
    xv, fv, yv = tens(va)
    em = None
    if args.emnist_dir:
        ec = cache / "emnist_digits_train.npz"
        if not ec.exists():
            build_emnist_cache(args.emnist_dir, ec)
        z = np.load(ec)
        em = {k: z[k] for k in z.files}
        ex = torch.from_numpy(em["train_patches"]).float().div(255).unsqueeze(1)
        ef, ey = torch.from_numpy(em["train_feats"]), torch.from_numpy(em["train_labels"].astype(np.int64))
        exv = torch.from_numpy(em["val_patches"]).float().div(255).unsqueeze(1)
        efv, eyv = torch.from_numpy(em["val_feats"]), torch.from_numpy(em["val_labels"].astype(np.int64))
    n_em = min(args.emnist_per_epoch, len(ey)) if em else 0
    n_syn = min(args.syn_per_epoch, len(xt)) if args.syn_per_epoch else len(xt)
    model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    # inverse-sqrt class weights from the expected per-epoch class counts, so rare symbols are not drowned by digits
    counts = torch.bincount(yt, minlength=N_CLASSES).float() * (n_syn / len(yt))
    if n_em:
        counts[:10] += n_em / 10
    counts = counts.clamp(min=1)
    w = (counts.mean() / counts).sqrt()
    w = w / w.mean()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    per_epoch = (n_syn + n_em) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * per_epoch)
    t0 = time.time()
    print(f"{n_syn} synthetic + {n_em} EMNIST per epoch ({n_em / (n_syn + n_em):.1%} EMNIST), "
          f"{len(xv)} synthetic val + {len(eyv) if em else 0} EMNIST val, {n_params} parameters", flush=True)
    for ep in range(args.epochs):
        model.train()
        if n_em:
            sel = torch.randperm(len(ey), generator=g)[:n_em]
            ss = torch.randperm(len(yt), generator=g)[:n_syn]
            X, Fe, Y = torch.cat([xt[ss], ex[sel]]), torch.cat([ft[ss], ef[sel]]), torch.cat([yt[ss], ey[sel]])
            S = torch.cat([torch.ones(n_syn, dtype=torch.bool), torch.zeros(n_em, dtype=torch.bool)])
        else:
            ss = torch.randperm(len(yt), generator=g)[:n_syn]
            X, Fe, Y, S = xt[ss], ft[ss], yt[ss], torch.ones(n_syn, dtype=torch.bool)
        perm = torch.randperm(len(Y), generator=g)
        tot = 0.0
        for i in range(per_epoch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            x, f = _augment(X[idx], Fe[idx], S[idx], g)
            loss = F.cross_entropy(model(x, f), Y[idx], weight=w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
        m = evaluate(model, xv, fv, yv)
        msg = (f"epoch {ep + 1}/{args.epochs} loss {tot / per_epoch:.4f} syn val all {m['acc_all']:.4f} "
               f"digit-only {m['acc_digit_only']:.4f} rejF1 {m['reject_f1']:.4f}")
        if em:
            me = evaluate(model, exv, efv, eyv)
            msg += f" | emnist val all {me['acc_all']:.4f} digit-only {me['acc_digit_only']:.4f}"
        print(msg + f"  [{time.time() - t0:.0f}s]", flush=True)
    wall = time.time() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    meta = {"version": MODEL_VERSION, "charset": CHARSET, "reject_index": REJECT_INDEX, "input_size": PATCH,
            "n_feats": N_FEATS, "parameters": n_params, "epochs": args.epochs, "seed": args.seed,
            "train_samples": int(n_syn + n_em), "train_seconds": round(wall, 1),
            "data_mix": {"synthetic_per_epoch": int(n_syn), "emnist_digits_per_epoch": int(n_em),
                         "emnist_fraction": round(n_em / (n_syn + n_em), 3),
                         "emnist_train_pool": int(len(ey)) if em else 0,
                         "emnist_val_held_out": int(len(eyv)) if em else 0,
                         "emnist_test_used_for_training_or_selection": False,
                         "augmentation": "thickness dilate/erode, affine+elastic, blur, gamma/contrast, noise, "
                                         "30% single-box feature view for synthetic crops"},
            "val_synthetic": m, "val_emnist_train_slice": me if em else None,
            "train_stats": tr["stats"], "note": "patches: see sketch2cad.annotate.recognise (group_crops)"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size / 1e6:.2f} MB), wall time {wall:.0f}s")


if __name__ == "__main__":
    main()
