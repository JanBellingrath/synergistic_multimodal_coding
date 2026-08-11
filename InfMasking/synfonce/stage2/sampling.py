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


def _sample_opposite_label_refill(
    tables: NeighborhoodTables,
    anchor: int,
    K: int,
    *,
    labels: Sequence[int],
    conditioner: Optional[torch.Tensor],
    seed: int,
    eligible_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Sample K opposite-label negatives near the anchor in conditioner space.

    Prefer opposite-label members of the top-M neighborhood (kernel-weighted);
    refill remaining slots from eligible opposite-label indices sorted by
    cosine distance to the anchor conditioner (or by index if no conditioner).
    """
    y_a = int(labels[anchor])
    nbr_idx, nbr_probs = _valid_neighbor_slice(tables, anchor)
    opp_nbr = []
    opp_prob = []
    for j, p in zip(nbr_idx.tolist(), nbr_probs.tolist()):
        if int(labels[int(j)]) != y_a:
            opp_nbr.append(int(j))
            opp_prob.append(float(p))

    g = torch_generator(seed)
    chosen: list[int] = []
    if opp_nbr:
        probs = torch.tensor(opp_prob, dtype=torch.float32)
        s = float(probs.sum().item())
        if s <= 0 or not torch.isfinite(torch.as_tensor(s)):
            probs = torch.full((len(opp_nbr),), 1.0 / len(opp_nbr))
        else:
            probs = probs / s
        take = min(K, len(opp_nbr))
        local = sample_without_replacement(probs, take, seed=seed)
        chosen.extend(opp_nbr[i] for i in local.tolist())

    if len(chosen) < K:
        if eligible_indices is not None:
            pool = [int(j) for j in eligible_indices if int(j) != anchor]
        else:
            pool = [j for j in range(len(labels)) if j != anchor]
        pool = [j for j in pool if int(labels[j]) != y_a and j not in chosen]
        if len(pool) < (K - len(chosen)):
            raise ValueError(
                f"Not enough opposite-label candidates for K={K} "
                f"(anchor={anchor}, have={len(chosen) + len(pool)})"
            )
        if conditioner is not None:
            c_a = conditioner[anchor]
            # Larger cosine sim => closer; sort ascending distance = descending sim.
            sims = torch.mv(conditioner[pool], c_a)
            order = torch.argsort(sims, descending=True)
            pool = [pool[int(i)] for i in order.tolist()]
        else:
            perm = torch.randperm(len(pool), generator=g)
            pool = [pool[int(i)] for i in perm.tolist()]
        need = K - len(chosen)
        chosen.extend(pool[:need])

    out = torch.tensor(chosen[:K], dtype=torch.long)
    if out.numel() != K or out.unique().numel() != K:
        raise RuntimeError(f"opposite_label_refill failed for anchor={anchor}")
    if (out == anchor).any():
        raise RuntimeError(f"opposite_label_refill returned self for anchor={anchor}")
    return out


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
    labels: Optional[Sequence[int]] = None,
    conditioner: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return ``(K,)`` long tensor of negative dataset indices (no self).

    For ``uniform_eligible``, ``eligible_indices`` is **required** (the module
    must pass the adapter eligibility group). Silently sampling from the
    entire dataset is forbidden.

    ``opposite_label_refill`` is an oracle diagnostic sampler and requires
    integer ``labels``.
    """
    seed = candidate_sampling_seed(
        experiment_seed=experiment_seed,
        epoch=epoch,
        anchor_sample_id=anchor_sample_id,
        conditioning_direction=conditioning_direction,
        draw_number=0,
    )

    if backend == SamplerBackend.OPPOSITE_LABEL_REFILL:
        if labels is None:
            raise ValueError("opposite_label_refill requires labels")
        return _sample_opposite_label_refill(
            tables,
            anchor,
            K,
            labels=labels,
            conditioner=conditioner,
            seed=seed,
            eligible_indices=eligible_indices,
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
    labels: Optional[Sequence[int]] = None,
    conditioner: Optional[torch.Tensor] = None,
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
            labels=labels,
            conditioner=conditioner,
        )
        if (negs == int(anchor)).any():
            raise RuntimeError(f"Sampler returned self for anchor {anchor}")
        if negs.unique().numel() != negs.numel():
            raise RuntimeError(f"Sampler returned duplicates for anchor {anchor}")
        out[b, 0] = int(anchor)
        out[b, 1:] = negs
    return out


def same_label_candidate_weights(
    candidate_ids: torch.Tensor,  # (B, C)
    positive_index: torch.Tensor,  # (B,)
    labels: Sequence[int],
    *,
    alpha: float,
) -> torch.Tensor:
    """Build ``(B, C)`` weights: positives 1, same-label negs ``α``, else 1."""
    B, C = candidate_ids.shape
    w = torch.ones(B, C, dtype=torch.float32)
    arange_b = torch.arange(B)
    for b in range(B):
        y_a = int(labels[int(candidate_ids[b, int(positive_index[b])].item())])
        for c in range(C):
            if c == int(positive_index[b].item()):
                continue
            y_j = int(labels[int(candidate_ids[b, c].item())])
            if y_j == y_a:
                w[b, c] = float(alpha)
    # Ensure positive column is exactly 1 even if mis-labeled above.
    w[arange_b, positive_index] = 1.0
    return w
