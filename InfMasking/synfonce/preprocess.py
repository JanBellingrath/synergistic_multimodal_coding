"""Offline preprocessing for SynfoNCE conditioner geometry.

This script builds the static, fixed conditional geometry required by
SynfoNCE on bimodal Trifeatures:

    u_{d, i} = norm( h_d( e_d(x_{d, i}) ) ),     d in {1, 2}, i in [0, N)
    N_k^{(d)}(i) = topk_{j != i}  <u_{d, i}, u_{d, j}>

where ``e_d`` is a frozen pretrained AlexNet (per modality), ``h_d`` is the
selected layer extractor (``avgpool`` / ``classifier3`` / ``classifier5``),
and ``norm`` is L2 normalization.

The resulting artifact is a single ``.pt`` file storing::

    {
        "U1": Tensor(N, D),  "U2": Tensor(N, D),
        "knn_mod1": LongTensor(N, k),  "knn_mod2": LongTensor(N, k),
        "dist_mod1": Tensor(N, k),     "dist_mod2": Tensor(N, k),
        "idx_pairs": LongTensor(N, 2), # used by the underlying dataset
        "metadata": dict[...],
    }

The path is also a stable fingerprint of all the choices that affect the
geometry (dataset split, ``biased``, ``synergy_attr``, ``max_size``, ``seed``,
the conditioner layer, ``k``, the conditioner transform, etc.).

Example
-------
    python -m synfonce.preprocess \
        --output /tmpdir/$USER/cache/synfonce/trifeatures_biased.pt \
        --split train --biased --k 32 \
        --share-attr shape --unique-attr texture \
        --synergy-attr texture color --max-size 10000 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from typing import Dict, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

# Local
from dataset.trifeatures import BimodalTrifeatures
from synfonce.conditioner import FrozenAlexNetConditioner, conditioner_transform


# ---------------------------------------------------------------------------
# Dataset wrapper used during preprocessing only.
# ---------------------------------------------------------------------------

class _BimodalImagesOnly(Dataset):
    """Returns the two raw modality images (already transformed) and the pair index.

    We instantiate the regular ``BimodalTrifeatures`` with the deterministic
    conditioner transform; the underlying dataset already returns
    ``([im1, im2], target)``. We just discard the target and add the index.
    """

    def __init__(self, base: BimodalTrifeatures) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        (im1, im2), _ = self.base[i]
        return im1, im2, i


# ---------------------------------------------------------------------------
# Core API.
# ---------------------------------------------------------------------------

def compute_unimodal_embeddings(
    dataset: Dataset,
    conditioner: FrozenAlexNetConditioner,
    batch_size: int = 256,
    num_workers: int = 4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode every (im1, im2) pair into (u1[i], u2[i]) with the frozen encoder."""
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device == "cuda"),
    )
    conditioner = conditioner.to(device).eval()
    N = len(dataset)
    D = conditioner.out_dim
    U1 = torch.empty(N, D, dtype=torch.float32)
    U2 = torch.empty(N, D, dtype=torch.float32)
    seen = 0
    for im1, im2, idx in loader:
        im1 = im1.to(device, non_blocking=True)
        im2 = im2.to(device, non_blocking=True)
        u1 = conditioner(im1).detach().cpu().float()
        u2 = conditioner(im2).detach().cpu().float()
        # Sanity check: idx is contiguous because shuffle=False
        idx_t = idx.long()
        U1[idx_t] = u1
        U2[idx_t] = u2
        seen += idx_t.numel()
    assert seen == N, f"expected {N} samples, got {seen}"
    return U1, U2


def build_knn_tables(
    U: torch.Tensor,
    k: int,
    block_size: int = 1024,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (indices, similarities) for top-k cosine neighbours (excluding self).

    Computed in blocks so that the full NxN similarity matrix never materializes.
    Assumes ``U`` is already L2-normalized (which is the conditioner's default).
    """
    N = U.shape[0]
    assert 1 <= k < N, f"k={k} must be in [1, N-1={N-1}]"
    Ud = U.to(device)
    knn_idx = torch.empty(N, k, dtype=torch.long)
    knn_sim = torch.empty(N, k, dtype=torch.float32)
    n_blocks = math.ceil(N / block_size)
    for b in range(n_blocks):
        start = b * block_size
        stop = min(start + block_size, N)
        block = Ud[start:stop]                       # (B, D)
        sims = block @ Ud.T                          # (B, N), cosine since L2-norm
        # Exclude self
        row_idx = torch.arange(start, stop, device=device)
        sims[torch.arange(stop - start, device=device), row_idx] = -float("inf")
        top_sim, top_idx = torch.topk(sims, k=k, dim=1)
        knn_idx[start:stop] = top_idx.cpu()
        knn_sim[start:stop] = top_sim.cpu()
    return knn_idx, knn_sim


def fingerprint(metadata: Dict) -> str:
    """Stable short hash of metadata dict (sorted keys, JSON dump)."""
    payload = json.dumps(metadata, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:12]


def build_synfonce_assets(
    base_dataset: BimodalTrifeatures,
    conditioner: FrozenAlexNetConditioner,
    k: int,
    output_path: str,
    batch_size: int = 256,
    num_workers: int = 4,
    extra_metadata: Dict | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict:
    """Compute and save (U1, U2, knn_mod1, knn_mod2) for ``base_dataset``.

    Returns the metadata dict (also stored under the ``metadata`` key of the
    saved artifact).
    """
    wrapped = _BimodalImagesOnly(base_dataset)
    print(f"[synfonce.preprocess] dataset size = {len(wrapped)}")

    U1, U2 = compute_unimodal_embeddings(
        wrapped, conditioner, batch_size=batch_size,
        num_workers=num_workers, device=device,
    )
    print(f"[synfonce.preprocess] embeddings: U1={tuple(U1.shape)}  U2={tuple(U2.shape)}")

    knn1, sim1 = build_knn_tables(U1, k=k, device=device)
    knn2, sim2 = build_knn_tables(U2, k=k, device=device)
    print(f"[synfonce.preprocess] knn: mod1={tuple(knn1.shape)}  mod2={tuple(knn2.shape)}")

    metadata = {
        "k": int(k),
        "split": base_dataset.split,
        "biased": bool(base_dataset.biased),
        "share_attr": base_dataset.share_attr,
        "unique_attr": base_dataset.unique_attr,
        "synergy_attr": list(base_dataset.synergy_attr),
        "max_size": int(base_dataset.max_size),
        "num_per_combination": int(base_dataset.num_per_combination),
        "seed": getattr(base_dataset, "_seed", None),
        "conditioner_layer": conditioner.feature_layer,
        "conditioner_normalize": bool(conditioner.normalize),
        "embedding_dim": int(U1.shape[1]),
        "num_samples": int(U1.shape[0]),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    artifact = {
        "U1": U1,
        "U2": U2,
        "knn_mod1": knn1.long(),
        "knn_mod2": knn2.long(),
        "dist_mod1": sim1,  # cosine *similarities*, not distances
        "dist_mod2": sim2,
        "idx_pairs": torch.as_tensor(base_dataset.idx_pairs, dtype=torch.long),
        "metadata": metadata,
        "fingerprint": fingerprint(metadata),
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save(artifact, output_path)
    print(f"[synfonce.preprocess] saved -> {output_path}  (fingerprint={artifact['fingerprint']})")
    return metadata


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def _resolve_root() -> str:
    """Read the trifeatures root from the repo catalog.json (same source as training)."""
    here = os.path.dirname(os.path.realpath(__file__))
    catalog = os.path.join(here, "..", "dataset", "catalog.json")
    with open(catalog) as f:
        cat = json.load(f)
    return cat["trifeatures"]["path"]


def _build_dataset(args: argparse.Namespace) -> BimodalTrifeatures:
    transform = conditioner_transform(image_size=224)
    ds = BimodalTrifeatures(
        root=args.root or _resolve_root(),
        split=args.split,
        task="share",  # task is irrelevant for embeddings; the idx_pairs only depend on biased + share + synergy
        share_attr=args.share_attr,
        unique_attr=args.unique_attr,
        synergy_attr=tuple(args.synergy_attr),
        biased=args.biased,
        max_size=args.max_size,
        num_per_combination=args.num_per_combination,
        transform=transform,
        seed=args.seed,
    )
    # Stash the seed for the metadata since the base class stores only the rng.
    setattr(ds, "_seed", args.seed)
    return ds


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build static SynfoNCE conditional assets.")
    p.add_argument("--output", required=True, help="Destination .pt artifact.")
    p.add_argument("--root", default=None, help="Trifeatures root dir (defaults to catalog.json).")
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--biased", action="store_true", help="Match `data.data_module.biased=true`.")
    p.add_argument("--share-attr", default="shape")
    p.add_argument("--unique-attr", default="texture")
    p.add_argument("--synergy-attr", nargs=2, default=["texture", "color"])
    p.add_argument("--max-size", type=int, default=10_000)
    p.add_argument("--num-per-combination", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=32, help="Number of conditional neighbours per modality.")
    p.add_argument("--conditioner-layer", default="avgpool",
                   choices=["avgpool", "classifier3", "classifier5"])
    p.add_argument("--conditioner-weights", default="IMAGENET1K_V1",
                   help="ImageNet weight enum to use when --conditioner-weights-path "
                        "is not set. Ignored when --conditioner-weights-path is set.")
    p.add_argument("--conditioner-weights-path", default=None,
                   help="Optional path to a torchvision-AlexNet state_dict trained on "
                        "Trifeatures by `python -m synfonce.train_conditioner ...`. "
                        "When set, overrides --conditioner-weights. The file may store "
                        "either the raw state_dict or a wrapping dict with key "
                        "'backbone_state_dict' (the format produced by our trainer).")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    print("[synfonce.preprocess] args =", json.dumps(vars(args), indent=2, default=str))

    dataset = _build_dataset(args)
    if args.conditioner_weights_path is not None:
        conditioner = FrozenAlexNetConditioner(
            feature_layer=args.conditioner_layer,
            weights=None,  # ignored when weights_path is set, but pass None for clarity
            normalize=True,
            weights_path=args.conditioner_weights_path,
        )
        cond_id = f"path:{os.path.abspath(args.conditioner_weights_path)}"
    else:
        conditioner = FrozenAlexNetConditioner(
            feature_layer=args.conditioner_layer,
            weights=args.conditioner_weights,
            normalize=True,
        )
        cond_id = f"weights:{args.conditioner_weights}"

    # Try to surface upstream training metadata when the conditioner came from
    # a checkpoint, so the asset file is self-describing.
    cond_train_meta = None
    if args.conditioner_weights_path is not None:
        try:
            obj = torch.load(args.conditioner_weights_path, map_location="cpu")
            if isinstance(obj, dict) and "metadata" in obj:
                cond_train_meta = obj["metadata"]
        except Exception as _e:  # pragma: no cover - best-effort metadata
            cond_train_meta = {"_error": repr(_e)}

    extra = {
        "conditioner_weights": args.conditioner_weights,
        "conditioner_weights_path": args.conditioner_weights_path,
        "conditioner_id": cond_id,
        "conditioner_training_metadata": cond_train_meta,
        "image_transform": "Resize(224)+CenterCrop(224)+ImageNetNorm",
    }
    build_synfonce_assets(
        base_dataset=dataset,
        conditioner=conditioner,
        k=args.k,
        output_path=args.output,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        extra_metadata=extra,
        device=args.device,
    )


if __name__ == "__main__":
    main()
