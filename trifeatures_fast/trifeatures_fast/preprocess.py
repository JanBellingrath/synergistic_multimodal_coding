"""Offline preprocessing for SynfoNCE conditional geometry.

For each bimodal pair index ``i = 0..N-1`` and modality ``d in {1, 2}``,
compute ``u_{d, i} = norm(h_d(e_d(x_{d, i})))`` then the top-K cosine
neighbours (excluding self).  Save the result as a single ``.pt`` artifact
that is consumed by ``train.py`` -> ``data.KNNCandidateBuilder``.

Structurally identical to ``InfMasking/synfonce/preprocess.py`` but operates
over the GPU image cache produced by ``data.load_image_cache`` and uses the
small-CNN ``FrozenSmallCNNConditioner`` instead of an AlexNet.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from trifeatures_fast.conditioner import FrozenSmallCNNConditioner
from trifeatures_fast.data import (
    build_idx_pairs,
    list_images,
    load_image_cache,
)


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------

def fingerprint(metadata: Dict) -> str:
    payload = json.dumps(metadata, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:12]


def _embed_pair_modalities(
    images: torch.Tensor,
    idx_pairs: torch.Tensor,
    conditioner: FrozenSmallCNNConditioner,
    batch_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode every (im1, im2) pair into (u1[i], u2[i]) via the frozen conditioner."""
    device = next(conditioner.parameters()).device
    images = images.to(device)
    N = idx_pairs.shape[0]
    D = conditioner.out_dim
    U1 = torch.empty(N, D, dtype=torch.float32, device=device)
    U2 = torch.empty(N, D, dtype=torch.float32, device=device)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        idx1 = idx_pairs[s:e, 0].to(device)
        idx2 = idx_pairs[s:e, 1].to(device)
        im1 = images.index_select(0, idx1).to(torch.float32)
        im2 = images.index_select(0, idx2).to(torch.float32)
        U1[s:e] = conditioner(im1).float()
        U2[s:e] = conditioner(im2).float()
    return U1.cpu(), U2.cpu()


def build_knn_tables(U: torch.Tensor, k: int, block_size: int = 1024,
                     device: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-K cosine neighbours (excluding self) computed blockwise."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    N = U.shape[0]
    assert 1 <= k < N, f"k={k} must be in [1, N-1={N - 1}]"
    Ud = U.to(device).float()
    knn_idx = torch.empty(N, k, dtype=torch.long)
    knn_sim = torch.empty(N, k, dtype=torch.float32)
    n_blocks = math.ceil(N / block_size)
    for b in range(n_blocks):
        s = b * block_size
        e = min(s + block_size, N)
        block = Ud[s:e]
        sims = block @ Ud.T
        row_idx = torch.arange(s, e, device=device)
        sims[torch.arange(e - s, device=device), row_idx] = -float("inf")
        top_sim, top_idx = torch.topk(sims, k=k, dim=1)
        knn_idx[s:e] = top_idx.cpu()
        knn_sim[s:e] = top_sim.cpu()
    return knn_idx, knn_sim


# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------

@dataclass
class PreprocessConfig:
    root: str
    output: str
    conditioner_weights: str
    split: str = "train"
    share_attr: str = "shape"
    unique_attr: str = "texture"
    synergy_attr: Tuple[str, str] = ("texture", "color")
    biased: bool = True
    max_size: int = 10000
    num_per_combination: int = 3
    seed: int = 42
    k: int = 64
    image_size: int = 64
    batch_size: int = 256
    device: str = "cuda"
    conditioner_width: int = 64
    conditioner_depth: int = 4


def build_synfonce_assets(cfg: PreprocessConfig) -> Dict:
    name_images = list_images(cfg.root, cfg.split)
    idx_pairs_np, correlated_pairs = build_idx_pairs(
        name_images,
        share_attr=cfg.share_attr,
        synergy_attr=tuple(cfg.synergy_attr),
        biased=cfg.biased,
        max_size=cfg.max_size,
        seed=cfg.seed,
    )
    idx_pairs = torch.as_tensor(idx_pairs_np, dtype=torch.long)
    N = idx_pairs.shape[0]
    print(f"[preprocess] split={cfg.split} N_pairs={N}  (correlated_pairs={correlated_pairs[:3]}...)")

    images, _ = load_image_cache(
        cfg.root, cfg.split, image_size=cfg.image_size,
        device=cfg.device, dtype=torch.float32,
    )

    conditioner = FrozenSmallCNNConditioner(
        weights_path=cfg.conditioner_weights,
        width=cfg.conditioner_width,
        depth=cfg.conditioner_depth,
        image_size=cfg.image_size,
    ).to(cfg.device)
    conditioner.eval()

    U1, U2 = _embed_pair_modalities(images, idx_pairs, conditioner,
                                    batch_size=cfg.batch_size)
    print(f"[preprocess] embeddings: U1={tuple(U1.shape)}  U2={tuple(U2.shape)}")

    knn1, sim1 = build_knn_tables(U1, k=cfg.k, device=cfg.device)
    knn2, sim2 = build_knn_tables(U2, k=cfg.k, device=cfg.device)
    print(f"[preprocess] knn: mod1={tuple(knn1.shape)}  mod2={tuple(knn2.shape)}")

    metadata = {
        "k": int(cfg.k),
        "split": cfg.split,
        "biased": bool(cfg.biased),
        "share_attr": cfg.share_attr,
        "unique_attr": cfg.unique_attr,
        "synergy_attr": list(cfg.synergy_attr),
        "max_size": int(cfg.max_size),
        "num_per_combination": int(cfg.num_per_combination),
        "seed": int(cfg.seed),
        "image_size": int(cfg.image_size),
        "conditioner_path": os.path.abspath(cfg.conditioner_weights),
        "conditioner_width": int(cfg.conditioner_width),
        "conditioner_depth": int(cfg.conditioner_depth),
        "embedding_dim": int(U1.shape[1]),
        "num_samples": int(U1.shape[0]),
    }

    artifact = {
        "U1": U1,
        "U2": U2,
        "knn_mod1": knn1.long(),
        "knn_mod2": knn2.long(),
        "dist_mod1": sim1,
        "dist_mod2": sim2,
        "idx_pairs": idx_pairs,
        "correlated_feature_pairs": correlated_pairs,
        "metadata": metadata,
        "fingerprint": fingerprint(metadata),
    }

    os.makedirs(os.path.dirname(cfg.output) or ".", exist_ok=True)
    torch.save(artifact, cfg.output)
    print(f"[preprocess] saved -> {cfg.output}  (fingerprint={artifact['fingerprint']})")
    return artifact


def load_synfonce_asset(path: str) -> Dict:
    obj = torch.load(path, map_location="cpu")
    expected = {"U1", "U2", "knn_mod1", "knn_mod2",
                "idx_pairs", "metadata"}
    missing = expected - set(obj.keys())
    if missing:
        raise ValueError(f"Asset file {path} is missing keys: {sorted(missing)}")
    return obj
