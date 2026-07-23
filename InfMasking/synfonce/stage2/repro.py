"""Stateless reproducible seeding for stage-two SynFoNCE.

Do not use Python's process-randomized built-in ``hash``.
Do not rely solely on a mutable ``torch.Generator`` inside a DataLoader worker.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Optional, Union

import numpy as np
import torch


def _to_bytes(value: Union[int, str, bytes]) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, int):
        return struct.pack(">q", int(value))
    return str(value).encode("utf-8")


def derive_seed(
    *parts: Union[int, str, bytes],
    salt: str = "synfonce.stage2",
) -> int:
    """Derive a stable 63-bit positive integer seed from typed parts."""
    h = hashlib.sha256()
    h.update(salt.encode("utf-8"))
    for part in parts:
        payload = _to_bytes(part)
        h.update(struct.pack(">I", len(payload)))
        h.update(payload)
    # 63-bit non-negative int (safe for numpy / torch generators)
    return int.from_bytes(h.digest()[:8], "big") & 0x7FFFFFFFFFFFFFFF


def candidate_sampling_seed(
    *,
    experiment_seed: int,
    epoch: int,
    anchor_sample_id: Union[int, str],
    conditioning_direction: int,
    draw_number: int = 0,
) -> int:
    return derive_seed(
        experiment_seed,
        epoch,
        anchor_sample_id,
        conditioning_direction,
        draw_number,
        salt="synfonce.stage2.sample",
    )


def augmentation_seed(
    *,
    experiment_seed: int,
    epoch: int,
    sample_id: Union[int, str],
    modality: int,
    view: int,
    candidate_slot: int = 0,
) -> int:
    return derive_seed(
        experiment_seed,
        epoch,
        sample_id,
        modality,
        view,
        candidate_slot,
        salt="synfonce.stage2.augment",
    )


def permutation_seed(
    *,
    experiment_seed: int,
    epoch: int,
    anchor_sample_id: Union[int, str],
    conditioning_direction: int,
) -> int:
    return derive_seed(
        experiment_seed,
        epoch,
        anchor_sample_id,
        conditioning_direction,
        salt="synfonce.stage2.permute",
    )


def torch_generator(seed: int, device: Optional[torch.device] = None) -> torch.Generator:
    g = torch.Generator(device=device or "cpu")
    g.manual_seed(int(seed) % (2**63 - 1))
    return g


def numpy_generator(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed) % (2**63 - 1))


def sample_without_replacement(
    probs: torch.Tensor,
    k: int,
    *,
    seed: int,
) -> torch.Tensor:
    """Sample ``k`` distinct indices from a 1-D probability vector.

    Uses Gumbel-top-k on log-probabilities for without-replacement sampling.
    """
    if probs.ndim != 1:
        raise ValueError(f"probs must be 1-D, got shape {tuple(probs.shape)}")
    n = int(probs.numel())
    if k > n:
        raise ValueError(f"Cannot sample k={k} without replacement from n={n}")
    if k == 0:
        return torch.empty(0, dtype=torch.long)
    if k == n:
        return torch.arange(n, dtype=torch.long)

    g = torch_generator(seed)
    # Gumbel-max / Gumbel-top-k
    u = torch.rand(n, generator=g).clamp_min(1e-12)
    gumbel = -torch.log(-torch.log(u))
    log_p = torch.log(probs.clamp_min(1e-12))
    scores = log_p + gumbel
    _, idx = torch.topk(scores, k=k, largest=True, sorted=False)
    return idx.long()
