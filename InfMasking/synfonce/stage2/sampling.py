"""Conditional negative sampling for stage-two SynFoNCE.

Samples K distinct negatives without replacement from the adaptive-kernel
distribution (or uniform controls). Same IDs are used for both views.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from synfonce.stage2.contracts import NeighborhoodTables, SamplerBackend
from synfonce.stage2.repro import (
    candidate_sampling_seed,
    sample_without_replacement,
    torch_generator,
)


def _valid_neighbor_slice(
    tables: NeighborhoodTables,
    anchor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = tables.neighbor_idx[anchor]
    probs = tables.kernel_probs[anchor]
    valid = idx >= 0
    return idx[valid], probs[valid]


def sample_negatives_for_anchor(
    tables: NeighborhoodTables,
    anchor: int,
    K: int,
    *,
    backend: SamplerBackend = SamplerBackend.ADAPTIVE_KERNEL,
    experiment_seed: int = 0,
    epoch: int = 0,
    anchor_sample_id: Union[int, str],
    conditioning_direction: int,
    eligible_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Return ``(K,)`` long tensor of negative dataset indices (no self).

    For ``uniform_eligible``, ``eligible_indices`` is **required** (the module
    must pass the adapter eligibility group). Silently sampling from the
    entire dataset is forbidden.
    """
    seed = candidate_sampling_seed(
        experiment_seed=experiment_seed,
        epoch=epoch,
        anchor_sample_id=anchor_sample_id,
        conditioning_direction=conditioning_direction,
        draw_number=0,
    )

    if backend == SamplerBackend.UNIFORM_ELIGIBLE:
        if eligible_indices is None:
            raise ValueError(
                "uniform_eligible requires eligible_indices from the adapter "
                "eligibility group; refusing to sample from the entire dataset"
            )
        eligible = [int(j) for j in eligible_indices if int(j) != anchor]
        if len(eligible) < K:
            raise ValueError(
                f"Not enough eligible samples for K={K}: got {len(eligible)} "
                f"(anchor={anchor})"
            )
        g = torch_generator(seed)
        perm = torch.randperm(len(eligible), generator=g)[:K]
        return torch.tensor([eligible[i] for i in perm.tolist()], dtype=torch.long)

    nbr_idx, nbr_probs = _valid_neighbor_slice(tables, anchor)
    if nbr_idx.numel() < K:
        raise ValueError(
            f"Neighborhood has only {nbr_idx.numel()} members but K={K} "
            f"(anchor={anchor})"
        )

    if backend == SamplerBackend.UNIFORM_TOPM:
        probs = torch.full((nbr_idx.numel(),), 1.0 / nbr_idx.numel(), dtype=torch.float32)
    elif backend == SamplerBackend.ADAPTIVE_KERNEL:
        probs = nbr_probs
        s = float(probs.sum().item())
        if s <= 0 or not torch.isfinite(torch.as_tensor(s)):
            probs = torch.full_like(probs, 1.0 / probs.numel())
        else:
            probs = probs / s
    else:
        raise ValueError(f"Unknown sampler backend: {backend}")

    local = sample_without_replacement(probs, K, seed=seed)
    return nbr_idx[local].long()


def sample_candidate_ids(
    tables: NeighborhoodTables,
    anchors: Sequence[int],
    K: int,
    *,
    backend: SamplerBackend = SamplerBackend.ADAPTIVE_KERNEL,
    experiment_seed: int = 0,
    epoch: int = 0,
    sample_ids: Optional[Sequence[Union[int, str]]] = None,
    conditioning_direction: int = 1,
    eligible_indices_per_anchor: Optional[Sequence[Optional[Sequence[int]]]] = None,
) -> torch.Tensor:
    """Sample candidate ID sets ``S_i = {i} ∪ J_i`` as tensor ``(B, K+1)``.

    Column 0 is the anchor (positive) before permutation.
    """
    B = len(anchors)
    out = torch.empty(B, K + 1, dtype=torch.long)
    for b, anchor in enumerate(anchors):
        sid = sample_ids[b] if sample_ids is not None else anchor
        elig = None
        if eligible_indices_per_anchor is not None:
            elig = eligible_indices_per_anchor[b]
        negs = sample_negatives_for_anchor(
            tables,
            int(anchor),
            K,
            backend=backend,
            experiment_seed=experiment_seed,
            epoch=epoch,
            anchor_sample_id=sid,
            conditioning_direction=conditioning_direction,
            eligible_indices=elig,
        )
        if (negs == int(anchor)).any():
            raise RuntimeError(f"Sampler returned self for anchor {anchor}")
        if negs.unique().numel() != negs.numel():
            raise RuntimeError(f"Sampler returned duplicates for anchor {anchor}")
        out[b, 0] = int(anchor)
        out[b, 1:] = negs
    return out
