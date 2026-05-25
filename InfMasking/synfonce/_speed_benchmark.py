"""Quick wall-clock benchmark: cached vs bare PIL loading + collator.

Measures only data-loading/collation time (no GPU forward), on 2 batches
with B=16 anchors and k=64, matching production settings.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from torchvision import transforms
from utils import GaussianBlur
from synfonce.dataset import TrifeaturesSynfoNCE, SynfoNCECollator, load_synfonce_assets


def _augment():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.08, 1.)),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])


def _build(num_workers: int, preload: bool, k: int = 64):
    with open(os.path.join(REPO, "dataset", "catalog.json")) as f:
        root = json.load(f)["trifeatures"]["path"]
    common = dict(
        root=root, split="train", task="share",
        share_attr="shape", unique_attr="texture",
        synergy_attr=("texture", "color"), biased=True,
        max_size=10000, num_per_combination=3, seed=42,
        augment=_augment(),
    )
    ds = TrifeaturesSynfoNCE(preload_images=preload, **common)
    asset = f"/tmpdir/{os.environ.get('USER', 'bellingr')}/cache/synfonce/trifeatures_biased_seed42_k64_avgpool.pt"
    if os.path.isfile(asset):
        a = load_synfonce_assets(asset)
        knn1, knn2 = a["knn_mod1"], a["knn_mod2"]
    else:
        N = len(ds)
        g = torch.Generator().manual_seed(0)
        knn1 = torch.stack([torch.randperm(N - 1, generator=g)[:k] for _ in range(N)])
        knn2 = torch.stack([torch.randperm(N - 1, generator=g)[:k] for _ in range(N)])
        for i in range(N):
            knn1[i] = (knn1[i] + (knn1[i] >= i).long()) % N
            knn2[i] = (knn2[i] + (knn2[i] >= i).long()) % N
    collator = SynfoNCECollator(ds, knn1, knn2, k=k)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=16, shuffle=True, num_workers=num_workers,
        prefetch_factor=1, pin_memory=False, collate_fn=collator,
        persistent_workers=(num_workers > 0),
    )
    return loader


def _time_batches(loader, n_batches: int = 2, warmup: int = 1) -> float:
    it = iter(loader)
    for _ in range(warmup):
        next(it)
    t0 = time.perf_counter()
    for _ in range(n_batches):
        batch = next(it)
        _ = batch["pool_size"]
    return time.perf_counter() - t0


def main() -> None:
    configs = [
        ("bare, nw=2", _build(2, preload=False)),
        ("cached, nw=2", _build(2, preload=True)),
        ("cached, nw=4", _build(4, preload=True)),
    ]
    print("Benchmark: 2 batches after 1 warmup (B=16, k=64, CPU-only collation)")
    for name, loader in configs:
        sec = _time_batches(loader, n_batches=2, warmup=1)
        print(f"  {name:20s}  {sec:.1f}s total  ({sec/2:.1f}s/batch)")


if __name__ == "__main__":
    main()
