#!/usr/bin/env python
"""Train a small CNN on Trifeatures attribute classification.

The resulting checkpoint is used by ``scripts/run_preprocess.py`` to build
the SynfoNCE KNN tables.  This is the small-CNN analogue of
``InfMasking/synfonce/train_conditioner.py``.

Usage:

    python scripts/train_conditioner.py \\
        --root /tmpdir/$USER/data/trifeatures_3combi \\
        --output /tmpdir/$USER/cache/trifeatures_fast/conditioner.pt \\
        --image-size 64 --epochs 10 --batch-size 128 --lr 1e-3 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Allow running as a script: `python scripts/train_conditioner.py ...`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.conditioner import (
    ConditionerConfig,
    TrifeaturesSupervisedCNN,
)
from trifeatures_fast.data import (
    labels_from_filenames,
    list_images,
    load_image_cache,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.environ.get(
        "TRIFEAT_ROOT", "/tmpdir/{USER}/data/trifeatures_3combi".format(
            USER=os.environ.get("USER", "user"))))
    p.add_argument("--output", required=True)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def evaluate(model, images, labels, batch_size=512) -> Tuple[float, float, float]:
    model.eval()
    device = next(model.parameters()).device
    N = images.shape[0]
    acc_shape = acc_color = acc_texture = 0
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            x = images[s:e].to(device).float()
            y = labels[s:e].to(device)
            ls, lc, lt = model(x)
            acc_shape += (ls.argmax(1) == y[:, 0]).sum().item()
            acc_color += (lc.argmax(1) == y[:, 1]).sum().item()
            acc_texture += (lt.argmax(1) == y[:, 2]).sum().item()
    return acc_shape / N, acc_color / N, acc_texture / N


def main():
    args = parse_args()
    print(f"[train_conditioner] args = {json.dumps(vars(args), indent=2)}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[train_conditioner] loading data from {args.root}")
    images_train, names_train = load_image_cache(
        args.root, "train", image_size=args.image_size,
        device=args.device, dtype=torch.float32)
    images_test, names_test = load_image_cache(
        args.root, "test", image_size=args.image_size,
        device=args.device, dtype=torch.float32)
    labels_train_np = labels_from_filenames(names_train)  # (N, 3) shape, color, texture
    labels_test_np = labels_from_filenames(names_test)
    labels_train = torch.from_numpy(labels_train_np).to(args.device)
    labels_test = torch.from_numpy(labels_test_np).to(args.device)
    print(f"[train_conditioner]  train={len(names_train)} test={len(names_test)}")

    model = TrifeaturesSupervisedCNN(
        width=args.width, depth=args.depth,
        image_size=args.image_size, dropout=args.dropout,
    ).to(args.device)
    print(f"[train_conditioner] model params = "
          f"{sum(p.numel() for p in model.parameters())}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    N_train = images_train.shape[0]

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(N_train, device=args.device)
        total_loss = 0.0
        n_steps = 0
        for s in range(0, N_train, args.batch_size):
            idx = perm[s:s + args.batch_size]
            x = images_train.index_select(0, idx)
            y = labels_train.index_select(0, idx)
            ls, lc, lt = model(x)
            loss = (F.cross_entropy(ls, y[:, 0])
                    + F.cross_entropy(lc, y[:, 1])
                    + F.cross_entropy(lt, y[:, 2]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        a_s, a_c, a_t = evaluate(model, images_test, labels_test,
                                 batch_size=args.batch_size)
        avg = total_loss / max(n_steps, 1)
        elapsed = time.time() - t0
        msg = (f"ep={ep:02d}  loss={avg:.4f}  acc_shape={a_s:.3f}  "
               f"acc_color={a_c:.3f}  acc_texture={a_t:.3f}  "
               f"elapsed={elapsed:.1f}s")
        print(msg)
        history.append(dict(epoch=ep, loss=avg,
                            acc_shape=a_s, acc_color=a_c, acc_texture=a_t,
                            elapsed=elapsed))

    final = evaluate(model, images_test, labels_test, batch_size=args.batch_size)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "metadata": {
            "width": args.width,
            "depth": args.depth,
            "image_size": args.image_size,
            "seed": args.seed,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "test_acc_shape": final[0],
            "test_acc_color": final[1],
            "test_acc_texture": final[2],
            "trainable_params": sum(p.numel() for p in model.parameters()),
        },
        "history": history,
    }
    torch.save(payload, args.output)
    print(f"[train_conditioner] saved {args.output}")
    print(f"[train_conditioner] final test acc shape/color/texture = "
          f"{final[0]:.3f} / {final[1]:.3f} / {final[2]:.3f}")


if __name__ == "__main__":
    main()
