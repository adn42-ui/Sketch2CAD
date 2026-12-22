"""Train the character CNN on the cached dataset (CPU, a few minutes).

    python -m sketch2cad.annotate.train --cache data/cache --out models/char_cnn.pt --epochs 14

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


def _augment(x, f, g):
    """Batch augmentation on (B,1,H,W) in [0,1]: contrast, gamma, blur, noise, a pixel of shift."""
    import torch
    import torch.nn.functional as F

    B = x.shape[0]
    gamma = torch.exp(torch.empty(B, 1, 1, 1).uniform_(-0.35, 0.35, generator=g))
    x = x.clamp(1e-4, 1) ** gamma
    x = x * torch.empty(B, 1, 1, 1).uniform_(0.6, 1.0, generator=g)
    sig = torch.empty(B).uniform_(0.0, 1.1, generator=g)
    k = torch.arange(-2, 3).float()
    ker = torch.exp(-(k[None] ** 2) / (2 * (sig[:, None] + 1e-3) ** 2))
    ker = ker / ker.sum(1, keepdim=True)
    x = F.conv2d(F.pad(x.permute(1, 0, 2, 3), (2, 2, 0, 0), mode="replicate"), ker[:, None, None, :], groups=B)
    x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), ker[:, None, :, None], groups=B).permute(1, 0, 2, 3)
    x = x + torch.randn(x.shape, generator=g) * torch.empty(B, 1, 1, 1).uniform_(0, 0.06, generator=g)
    sx, sy = (int(v) for v in torch.randint(-1, 2, (2,), generator=g))
    x = torch.roll(x, (sy, sx), (2, 3))
    f = f + torch.randn(f.shape, generator=g) * 0.03
    return x.clamp(0, 1), f


def evaluate(model, x, f, y, batch: int = 2048) -> dict:
    import torch

    model.eval()
    pred = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            pred.append(model(x[i:i + batch], f[i:i + batch]).argmax(1))
    pred = torch.cat(pred)
    acc = float((pred == y).float().mean())
    chars = y != REJECT_INDEX
    return {"acc_all": acc, "acc_chars": float((pred[chars] == y[chars]).float().mean()) if chars.any() else None}


def main(argv: list[str] | None = None) -> None:
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="models/char_cnn.pt")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    tr, va = load_cache(Path(args.cache) / "chars_train.npz"), load_cache(Path(args.cache) / "chars_val.npz")

    def tens(d):
        return (torch.from_numpy(d["patches"]).float().div(255).unsqueeze(1), torch.from_numpy(d["feats"]),
                torch.from_numpy(d["labels"].astype(np.int64)))

    xt, ft, yt = tens(tr)
    xv, fv, yv = tens(va)
    model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    # inverse-sqrt class weights so rare symbols are not drowned by digits
    counts = torch.bincount(yt, minlength=N_CLASSES).float().clamp(min=1)
    w = (counts.mean() / counts).sqrt()
    w = w / w.mean()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(xt) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    t0 = time.time()
    print(f"{len(xt)} train / {len(xv)} val samples, {n_params} parameters", flush=True)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for i in range(len(xt) // args.batch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            x, f = _augment(xt[idx], ft[idx], g)
            loss = F.cross_entropy(model(x, f), yt[idx], weight=w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        m = evaluate(model, xv, fv, yv)
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / (len(xt) // args.batch):.4f} val acc {m['acc_all']:.4f} "
              f"chars {m['acc_chars']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    wall = time.time() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    meta = {"version": MODEL_VERSION, "charset": CHARSET, "reject_index": REJECT_INDEX, "input_size": PATCH,
            "n_feats": N_FEATS, "parameters": n_params, "epochs": args.epochs, "seed": args.seed,
            "train_samples": int(len(xt)), "train_seconds": round(wall, 1), "val": m,
            "train_stats": tr["stats"], "note": "patches: see sketch2cad.annotate.recognise (group_crops)"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size / 1e6:.2f} MB), wall time {wall:.0f}s")


if __name__ == "__main__":
    main()
