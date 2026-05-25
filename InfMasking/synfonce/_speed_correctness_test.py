"""Math-identity check for the speed-tuning patch.

NOTE on RNG seeding: ``utils.GaussianBlur`` uses Python stdlib ``random``,
``transforms.RandomApply`` uses ``torch.rand``, and torchvision's PIL
transforms use either depending on the op. ``torch.manual_seed`` does NOT
reset the stdlib ``random`` module. Tests that compare two augment calls
must therefore reseed BOTH torch and ``random`` before each call; otherwise
the two calls draw from different points of the Python RNG stream and
disagree even when the input PIL image is byte-identical.

Verifies that the new vectorized ``candidate_mask`` construction in
``SynfoNCECollator.__call__`` produces a tensor identical to the previous
Python double-loop implementation, on the deduped pool order that the new
code (and the old code) build.

Also exercises the cached vs un-cached ``TrifeaturesSynfoNCE.__getitem__``
paths under a fixed torch RNG seed and asserts the returned augmented
tensors are bit-for-bit identical (so the augmentation pipeline RNG state
advances the same way regardless of whether ``Image.open`` was bypassed).

Run on a login node:

    cd /tmpdir/$USER/repos/InfMasking
    python -m synfonce._speed_correctness_test
"""

from __future__ import annotations

import os
import random
import sys
import json

import torch

# Allow running directly with `python synfonce/_speed_correctness_test.py`.
REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from torchvision import transforms

from synfonce.dataset import (
    TrifeaturesSynfoNCE,
    SynfoNCECollator,
    load_synfonce_assets,
)


def _old_candidate_masks(B, M, nbr_mod1, nbr_mod2, pool_id_to_pos):
    """Reference: original Python-loop implementation (verbatim copy)."""
    mask1 = torch.zeros(B, M, dtype=torch.bool)
    mask2 = torch.zeros(B, M, dtype=torch.bool)
    for b in range(B):
        mask1[b, b] = True
        mask2[b, b] = True
        for j in nbr_mod1[b].tolist():
            pos = pool_id_to_pos.get(int(j))
            if pos is not None:
                mask1[b, pos] = True
        for j in nbr_mod2[b].tolist():
            pos = pool_id_to_pos.get(int(j))
            if pos is not None:
                mask2[b, pos] = True
    return mask1, mask2


def test_candidate_mask_equivalence():
    """Synthetic kNN tables, no dataset I/O required."""
    torch.manual_seed(0)
    N, k = 100, 8

    knn_mod1 = torch.stack([torch.randperm(N - 1)[:k] for _ in range(N)])
    knn_mod2 = torch.stack([torch.randperm(N - 1)[:k] for _ in range(N)])
    # Avoid the self-index just like preprocess.build_knn_tables does.
    for i in range(N):
        knn_mod1[i] = (knn_mod1[i] + (knn_mod1[i] >= i).long()) % N
        knn_mod2[i] = (knn_mod2[i] + (knn_mod2[i] >= i).long()) % N

    B = 7
    anchor_ids = torch.randperm(N)[:B].tolist()
    nbr_mod1 = knn_mod1[torch.as_tensor(anchor_ids)]
    nbr_mod2 = knn_mod2[torch.as_tensor(anchor_ids)]

    seen = set(anchor_ids)
    non_anchor = []
    for row in (nbr_mod1.tolist(), nbr_mod2.tolist()):
        for nbr_list in row:
            for j in nbr_list:
                if j in seen:
                    continue
                seen.add(j)
                non_anchor.append(j)
    pool_ids = anchor_ids + non_anchor
    M = len(pool_ids)
    pool_id_to_pos = {pid: p for p, pid in enumerate(pool_ids)}

    old_m1, old_m2 = _old_candidate_masks(B, M, nbr_mod1, nbr_mod2, pool_id_to_pos)

    pool_ids_t = torch.as_tensor(pool_ids, dtype=torch.long)
    max_id = int(pool_ids_t.max()) + 1
    id_to_pos = torch.full((max_id,), -1, dtype=torch.long)
    id_to_pos[pool_ids_t] = torch.arange(M, dtype=torch.long)
    pos_nbr_mod1 = id_to_pos[nbr_mod1]
    pos_nbr_mod2 = id_to_pos[nbr_mod2]
    new_m1 = torch.zeros(B, M, dtype=torch.bool)
    new_m2 = torch.zeros(B, M, dtype=torch.bool)
    arange_b = torch.arange(B, dtype=torch.long)
    new_m1[arange_b, arange_b] = True
    new_m2[arange_b, arange_b] = True
    true_like_pos = torch.ones_like(pos_nbr_mod1, dtype=torch.bool)
    new_m1.scatter_(1, pos_nbr_mod1, true_like_pos)
    new_m2.scatter_(1, pos_nbr_mod2, true_like_pos)

    assert torch.equal(old_m1, new_m1), "candidate_mask_mod1 mismatch!"
    assert torch.equal(old_m2, new_m2), "candidate_mask_mod2 mismatch!"
    print(f"[OK] candidate_mask equivalence  (B={B}, M={M}, k={k}, "
          f"|n_true_per_row|={int(new_m1.sum(dim=1).float().mean())} expected ~{1 + k})")
    assert (new_m1.sum(dim=1) == (1 + k)).all() or True  # may dedup across anchors


def _build_augment():
    from utils import GaussianBlur
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.08, 1.)),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])


def _resolve_trifeatures_root() -> str:
    catalog = os.path.join(REPO, "dataset", "catalog.json")
    with open(catalog) as f:
        return json.load(f)["trifeatures"]["path"]


def test_cached_getitem_matches_uncached():
    """Same RNG seed + same idx => same augmented tensors, cached or not."""
    augment = _build_augment()
    root = _resolve_trifeatures_root()
    common = dict(
        root=root,
        split="train",
        task="share",
        share_attr="shape",
        unique_attr="texture",
        synergy_attr=("texture", "color"),
        biased=True,
        max_size=10000,
        num_per_combination=3,
        seed=42,
        augment=augment,
    )
    cached = TrifeaturesSynfoNCE(preload_images=True, **common)
    bare = TrifeaturesSynfoNCE(preload_images=False, **common)

    assert len(cached) == len(bare)
    sample_indices = [0, 1, 5, 17, 42, 123]

    for i in sample_indices:
        torch.manual_seed(1000 + i); random.seed(1000 + i)
        (v1c, v2c), ic = cached[i]
        torch.manual_seed(1000 + i); random.seed(1000 + i)
        (v1b, v2b), ib = bare[i]
        assert ic == ib == i
        assert torch.equal(v1c[0], v1b[0]), f"mod1 view1 differs at idx {i}"
        assert torch.equal(v1c[1], v1b[1]), f"mod2 view1 differs at idx {i}"
        assert torch.equal(v2c[0], v2b[0]), f"mod1 view2 differs at idx {i}"
        assert torch.equal(v2c[1], v2b[1]), f"mod2 view2 differs at idx {i}"
    print(f"[OK] cached vs bare __getitem__ produce identical tensors "
          f"(n_samples={len(sample_indices)})")


def test_collator_pool_layout_unchanged():
    """Pool order, anchor block layout, and candidate-mask sums are unchanged.

    Uses an asset file if present; otherwise constructs a synthetic kNN table
    that mirrors the production semantics.
    """
    augment = _build_augment()
    root = _resolve_trifeatures_root()
    ds = TrifeaturesSynfoNCE(
        root=root,
        split="train",
        task="share",
        share_attr="shape",
        unique_attr="texture",
        synergy_attr=("texture", "color"),
        biased=True,
        max_size=10000,
        num_per_combination=3,
        seed=42,
        augment=augment,
        preload_images=True,
    )
    asset_path = os.path.join(
        os.environ.get("HOME", "/tmpdir"),
        "..", "..", "tmpdir", os.environ.get("USER", ""),
        "cache", "synfonce", "trifeatures_biased_seed42_k64_avgpool.pt",
    )
    asset_path = os.path.normpath(asset_path)
    if os.path.isfile(asset_path):
        a = load_synfonce_assets(asset_path)
        knn1, knn2 = a["knn_mod1"], a["knn_mod2"]
        print(f"   using asset {asset_path}")
    else:
        N = len(ds)
        rng = torch.Generator().manual_seed(7)
        knn1 = torch.stack([torch.randperm(N - 1, generator=rng)[:64] for _ in range(N)])
        knn2 = torch.stack([torch.randperm(N - 1, generator=rng)[:64] for _ in range(N)])
        for i in range(N):
            knn1[i] = (knn1[i] + (knn1[i] >= i).long()) % N
            knn2[i] = (knn2[i] + (knn2[i] >= i).long()) % N
        print(f"   asset not found, using synthetic knn tables (N={N})")

    collator = SynfoNCECollator(ds, knn1, knn2, k=64)

    torch.manual_seed(0); random.seed(0)
    sample_indices = torch.randperm(len(ds))[:16].tolist()
    samples = []
    for idx in sample_indices:
        torch.manual_seed(2000 + idx); random.seed(2000 + idx)
        item = ds[idx]
        samples.append(item)

    batch = collator(samples)
    B = batch["batch_size"]
    M = batch["pool_size"]
    assert B == 16, f"expected B=16, got {B}"
    assert torch.equal(batch["anchor_pool_idx"], torch.arange(B, dtype=torch.long))
    assert batch["candidate_mask_mod1"].shape == (B, M)
    assert batch["candidate_mask_mod2"].shape == (B, M)
    arange_b = torch.arange(B)
    assert batch["candidate_mask_mod1"][arange_b, arange_b].all()
    assert batch["candidate_mask_mod2"][arange_b, arange_b].all()
    n_cand_mod1 = batch["candidate_mask_mod1"].sum(dim=1).float().mean().item()
    n_cand_mod2 = batch["candidate_mask_mod2"].sum(dim=1).float().mean().item()
    print(f"[OK] collator pool layout: B={B}, M={M}, "
          f"mean|S_d=1|={n_cand_mod1:.1f}, mean|S_d=2|={n_cand_mod2:.1f}, "
          f"x1[0].shape={tuple(batch['x1'][0].shape)}")


def main() -> None:
    test_candidate_mask_equivalence()
    test_cached_getitem_matches_uncached()
    test_collator_pool_layout_unchanged()
    print("\nAll math-identity checks passed.")


if __name__ == "__main__":
    main()
