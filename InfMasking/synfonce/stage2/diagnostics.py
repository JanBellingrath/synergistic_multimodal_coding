"""Geometry and training diagnostics for stage-two SynFoNCE."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

from synfonce.stage2.contracts import NeighborhoodTables
from synfonce.stage2.repro import sample_without_replacement, torch_generator


def _gini(x: torch.Tensor) -> float:
    """Gini coefficient of a non-negative 1-D vector."""
    if x.numel() == 0:
        return float("nan")
    xs = x.flatten().float().clamp_min(0)
    if float(xs.sum()) <= 0:
        return 0.0
    xs, _ = torch.sort(xs)
    n = xs.numel()
    idx = torch.arange(1, n + 1, dtype=xs.dtype)
    return float(((2 * idx - n - 1) * xs).sum() / (n * xs.sum()))


def _skewness(x: torch.Tensor) -> float:
    if x.numel() < 3:
        return float("nan")
    xf = x.float()
    mu = xf.mean()
    std = xf.std(unbiased=False).clamp_min(1e-12)
    return float((((xf - mu) / std) ** 3).mean())


def geometry_report(
    tables: NeighborhoodTables,
    C: torch.Tensor,
    *,
    modality_name: str,
    seed: int = 0,
    n_random_pairs: int = 256,
) -> Dict[str, Any]:
    """Preprocess report for one conditioning modality."""
    N, M = tables.neighbor_idx.shape
    valid = tables.valid_anchor_mask
    n_valid = int(valid.sum().item())

    # Top-M cosine radius = distance of M-th neighbor (last valid col)
    radii = []
    for i in range(N):
        if not bool(valid[i]):
            continue
        cols = tables.neighbor_idx[i] >= 0
        if cols.any():
            radii.append(float(tables.neighbor_dist[i, cols][-1].item()))
    radii_t = torch.tensor(radii, dtype=torch.float32) if radii else torch.zeros(0)

    ess = tables.realized_ess[valid]
    # Kernel entropy: -sum q log q
    ents = []
    sampled_sims = []
    for i in range(N):
        if not bool(valid[i]):
            continue
        cols = tables.neighbor_idx[i] >= 0
        q = tables.kernel_probs[i, cols].clamp_min(1e-12)
        q = q / q.sum()
        ents.append(float((-(q * q.log()).sum()).item()))
        # Mean sampled-neighbor cosine similarity under q (expectation)
        sims = tables.neighbor_sim[i, cols]
        sampled_sims.append(float((q * sims).sum().item()))

    # Random-pair similarity baseline
    g = torch_generator(seed + 17)
    if N >= 2:
        i = torch.randint(0, N, (n_random_pairs,), generator=g)
        j = torch.randint(0, N, (n_random_pairs,), generator=g)
        # resample collisions
        same = i == j
        while bool(same.any()):
            j[same] = torch.randint(0, N, (int(same.sum()),), generator=g)
            same = i == j
        rand_sim = (C[i] * C[j]).sum(dim=-1)
    else:
        rand_sim = torch.zeros(0)

    # In-degree: how often each index appears as a neighbor
    indeg = torch.zeros(N, dtype=torch.long)
    for i in range(N):
        cols = tables.neighbor_idx[i]
        for j in cols.tolist():
            if j >= 0:
                indeg[j] += 1

    status_counts: Dict[str, int] = {}
    for s in tables.ess_status:
        status_counts[s] = status_counts.get(s, 0) + 1
    n_degenerate = status_counts.get("degenerate", 0) + status_counts.get(
        "unattainable_low", 0
    ) + status_counts.get("unattainable_high", 0) + status_counts.get("tied_uniform", 0)

    def _quantiles(t: torch.Tensor) -> Dict[str, float]:
        if t.numel() == 0:
            return {"mean": float("nan"), "q50": float("nan"), "q90": float("nan"), "q99": float("nan")}
        return {
            "mean": float(t.mean()),
            "q50": float(torch.quantile(t, 0.5)),
            "q90": float(torch.quantile(t, 0.9)),
            "q99": float(torch.quantile(t, 0.99)),
        }

    return {
        "modality": modality_name,
        "sample_count": N,
        "valid_anchor_coverage": n_valid / max(N, 1),
        "eligible_count": {
            "mean": float(tables.eligible_sizes.float().mean()),
            "min": int(tables.eligible_sizes.min()),
            "max": int(tables.eligible_sizes.max()),
        },
        "topM_cosine_radius": _quantiles(radii_t),
        "realized_ess": _quantiles(ess.float()) if ess.numel() else _quantiles(torch.zeros(0)),
        "kernel_entropy": {
            "mean": float(sum(ents) / len(ents)) if ents else float("nan"),
        },
        "mean_sampled_neighbor_cosine_sim": (
            float(sum(sampled_sims) / len(sampled_sims)) if sampled_sims else float("nan")
        ),
        "mean_random_pair_cosine_sim": (
            float(rand_sim.mean()) if rand_sim.numel() else float("nan")
        ),
        "neighbor_indegree": {
            "mean": float(indeg.float().mean()),
            "max": int(indeg.max()),
            "gini": _gini(indeg.float()),
            "skewness": _skewness(indeg.float()),
        },
        "ess_status_counts": status_counts,
        "n_degenerate_or_unattainable_ess": int(
            sum(1 for s in tables.ess_status if s != "ok")
        ),
        "M": M,
    }


def condition_only_retrieval(
    C: torch.Tensor,
    candidate_ids: torch.Tensor,
    positive_index: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Condition-only retrieval diagnostic for ``real_pair`` leakage.

    Uses frozen conditioner embeddings. Candidate columns are already permuted,
    so chance is 1/C.
    """
    # candidate_ids: (B, C), positive_index: (B,)
    B, Ccount = candidate_ids.shape
    # Anchor conditioner = positive candidate's conditioner (natural pair id)
    pos_ids = candidate_ids[torch.arange(B), positive_index]
    # For leakage: score candidates by cosine to the *positive's own* C
    # Actually for real_pair identity shortcut: retrieve using conditioned
    # modality embeddings of each candidate against the anchor's conditioner.
    # Anchor conditioner index = pos_ids (the true pair).
    # Wait: for real_pair, each candidate j has its own C_d,j. The identity
    # shortcut is that the positive's C_d matches the anchor's C_d exactly
    # (same index), while negatives differ. So retrieval of positive among
    # candidates by cosine(C_anchor, C_candidate) should be above chance.
    c_anchor = C[pos_ids]  # (B, D) — same as C[anchor]
    c_cand = C[candidate_ids]  # (B, C, D)
    logits = (c_cand * c_anchor.unsqueeze(1)).sum(dim=-1)  # (B, C)
    pred = logits.argmax(dim=-1)
    acc = (pred == positive_index).float().mean()
    # Rank of positive (1-based)
    order = logits.argsort(dim=-1, descending=True)
    ranks = (order == positive_index.unsqueeze(1)).float().argmax(dim=-1) + 1
    # Softmax loss
    log_prob = torch.log_softmax(logits, dim=-1)
    loss = -log_prob[torch.arange(B), positive_index].mean()
    return {
        "condition_only_loss": loss.detach(),
        "condition_only_acc": (acc * 100.0).detach(),
        "condition_only_mean_rank": ranks.float().mean().detach(),
        "condition_only_chance_acc": torch.tensor(100.0 / Ccount),
    }


def assert_copy_anchor_identity(
    conditioned_tokens: torch.Tensor,
    conditioned_masks: Optional[torch.Tensor],
    *,
    atol: float = 0.0,
) -> None:
    """Assert conditioned tokens/masks identical across candidates (and caller checks views).

    ``conditioned_tokens`` shape ``(B, C, ...)``.
    """
    if conditioned_tokens.ndim < 2:
        raise ValueError("Expected (B, C, ...) conditioned tensor")
    ref = conditioned_tokens[:, :1]
    if not torch.allclose(conditioned_tokens, ref.expand_as(conditioned_tokens), atol=atol, rtol=0.0):
        raise AssertionError("copy_anchor: conditioned tokens differ across candidates")
    if conditioned_masks is not None:
        refm = conditioned_masks[:, :1]
        if not torch.equal(conditioned_masks, refm.expand_as(conditioned_masks)):
            raise AssertionError("copy_anchor: conditioned masks differ across candidates")
