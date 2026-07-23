"""Pooling, cosine neighborhoods, and adaptive-kernel ESS bandwidth fitting.

Normative equations (plan §3.3–3.4):

    C_{d,i} = norm(P_d(H_{d,i}^0, M_{d,i}))
    δ_{ij}^{(d)} = 1 - C_{d,i}^T C_{d,j}
    N_M^{(d)}(i) = topM_{j in E_d(i)} [-δ_{ij}^{(d)}]
    w_{ij}(τ_i) = exp(-(δ_{ij} - min_ℓ δ_{iℓ}) / τ_i)
    q_i(j) = w_{ij} / sum_ℓ w_{iℓ}
    ESS_i = 1 / sum_j q_i(j)^2 ≈ ESS_target
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from synfonce.stage2.contracts import (
    EncodedModality,
    NeighborhoodTables,
    PoolingConfig,
    Stage2GeometryConfig,
)


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def pool_encoded(
    encoded: EncodedModality,
    pooling: PoolingConfig = PoolingConfig.MASKED_MEAN,
) -> torch.Tensor:
    """Deterministic pooling P_d → (B, D)."""
    x = encoded.tokens
    if x.ndim == 2:
        return x
    if x.ndim != 3:
        raise ValueError(f"Expected tokens rank 2 or 3, got shape {tuple(x.shape)}")

    if pooling == PoolingConfig.IDENTITY:
        if x.shape[1] != 1:
            raise ValueError(
                "IDENTITY pooling requires a single token/vector; "
                f"got sequence length {x.shape[1]}"
            )
        return x[:, 0]

    # masked_mean
    mask = encoded.key_padding_mask  # True = pad / ignore
    if mask is None:
        return x.mean(dim=1)
    valid = (~mask.bool()).unsqueeze(-1).to(dtype=x.dtype)  # (B, L, 1)
    denom = valid.sum(dim=1).clamp_min(1.0)
    return (x * valid).sum(dim=1) / denom


def pool_and_normalize(
    encoded: EncodedModality,
    pooling: PoolingConfig = PoolingConfig.MASKED_MEAN,
) -> torch.Tensor:
    return l2_normalize(pool_encoded(encoded, pooling=pooling), dim=-1)


def cosine_distance_from_sim(sim: torch.Tensor) -> torch.Tensor:
    return 1.0 - sim


def _ess_from_tau(delta: torch.Tensor, tau: float) -> Tuple[float, torch.Tensor]:
    """Compute ESS and q for a single anchor's distance vector (M,)."""
    if not math.isfinite(tau) or tau <= 0:
        return float("nan"), torch.full_like(delta, float("nan"))
    shifted = delta - float(delta.min())
    log_w = -shifted / tau
    log_w = log_w - log_w.max()
    w = torch.exp(log_w)
    z = w.sum()
    if z <= 0 or not torch.isfinite(z):
        return float("nan"), torch.full_like(delta, float("nan"))
    q = w / z
    ess = float(1.0 / (q * q).sum().clamp_min(1e-12).item())
    return ess, q


def fit_bandwidth_ess(
    delta: torch.Tensor,
    ess_target: float,
    *,
    tol: float = 0.05,
    max_iters: int = 64,
    log_lo: float = -8.0,
    log_hi: float = 8.0,
) -> Tuple[float, torch.Tensor, float, str]:
    """Fit τ so ESS ≈ target via log-scale bisection.

    Returns ``(tau, q, realized_ess, status)``.
    Status is one of: ``ok``, ``tied_uniform``, ``unattainable_low``,
    ``unattainable_high``, ``degenerate``.
    """
    if delta.numel() == 0:
        return float("nan"), delta.new_zeros(0), float("nan"), "degenerate"

    # All distances equal → uniform is the only distribution.
    if float(delta.max() - delta.min()) < 1e-12:
        q = torch.full_like(delta, 1.0 / delta.numel())
        ess = float(delta.numel())
        status = "tied_uniform"
        return 1.0, q, ess, status

    # ESS decreases as τ decreases (more peaked). Bounds:
    ess_lo, q_lo = _ess_from_tau(delta, math.exp(log_lo))  # small τ → small ESS
    ess_hi, q_hi = _ess_from_tau(delta, math.exp(log_hi))  # large τ → large ESS

    if not math.isfinite(ess_lo) or not math.isfinite(ess_hi):
        q = torch.full_like(delta, 1.0 / delta.numel())
        return 1.0, q, float(delta.numel()), "degenerate"

    # Target above max attainable (near-uniform)
    if ess_target >= ess_hi - tol:
        return math.exp(log_hi), q_hi, ess_hi, "unattainable_high"
    # Target below min attainable (very peaked)
    if ess_target <= ess_lo + tol:
        return math.exp(log_lo), q_lo, ess_lo, "unattainable_low"

    lo, hi = log_lo, log_hi
    best_tau, best_q, best_ess = math.exp(hi), q_hi, ess_hi
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        tau = math.exp(mid)
        ess, q = _ess_from_tau(delta, tau)
        if not math.isfinite(ess):
            return best_tau, best_q, best_ess, "degenerate"
        best_tau, best_q, best_ess = tau, q, ess
        if abs(ess - ess_target) <= tol:
            return tau, q, ess, "ok"
        # ESS increases with τ
        if ess < ess_target:
            lo = mid
        else:
            hi = mid
    status = "ok" if abs(best_ess - ess_target) <= 2 * tol else "unattainable_high"
    return best_tau, best_q, best_ess, status


def build_knn_blockwise(
    C: torch.Tensor,
    M: int,
    *,
    block_size: int = 1024,
    device: Optional[torch.device] = None,
    eligibility_groups: Optional[Sequence[Optional[object]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-M cosine neighbors excluding self, optional eligibility groups.

    Never materializes the full N×N matrix for large N.
    Returns ``(knn_idx, knn_sim)`` each of shape ``(N, M)``.
    """
    if C.ndim != 2:
        raise ValueError(f"C must be (N, D), got {tuple(C.shape)}")
    N = C.shape[0]
    if N < 2:
        raise ValueError("Need at least 2 samples for neighborhoods")
    M_eff = min(M, N - 1)
    if M_eff < 1:
        raise ValueError(f"M={M} invalid for N={N}")

    device = device or C.device
    Cd = F.normalize(C.to(device), dim=-1)
    knn_idx = torch.full((N, M_eff), -1, dtype=torch.long)
    knn_sim = torch.full((N, M_eff), -float("inf"), dtype=torch.float32)

    if eligibility_groups is None:
        groups: Dict[object, List[int]] = {"__all__": list(range(N))}
    else:
        groups = defaultdict(list)
        for i, key in enumerate(eligibility_groups):
            groups[key if key is not None else "__all__"].append(i)

    for _, members in groups.items():
        if len(members) < 2:
            continue
        idx = torch.tensor(members, dtype=torch.long, device=device)
        U = Cd[idx]  # (G, D)
        G = U.shape[0]
        local_M = min(M_eff, G - 1)
        n_blocks = math.ceil(G / block_size)
        for b in range(n_blocks):
            start = b * block_size
            stop = min(start + block_size, G)
            block = U[start:stop]
            sims = block @ U.T  # (B, G)
            row = torch.arange(start, stop, device=device)
            sims[torch.arange(stop - start, device=device), row] = -float("inf")
            top_sim, top_local = torch.topk(sims, k=local_M, dim=1)
            top_global = idx[top_local]
            global_rows = idx[start:stop].cpu()
            knn_idx[global_rows, :local_M] = top_global.cpu()
            knn_sim[global_rows, :local_M] = top_sim.cpu()
            if local_M < M_eff:
                # Leave remaining slots as -1 / -inf (invalid)
                pass

    return knn_idx, knn_sim


def build_neighborhood_tables(
    C: torch.Tensor,
    cfg: Stage2GeometryConfig,
    *,
    eligibility_groups: Optional[Sequence[Optional[object]]] = None,
    device: Optional[torch.device] = None,
) -> NeighborhoodTables:
    """Build top-M tables + adaptive-kernel probabilities for one modality."""
    knn_idx, knn_sim = build_knn_blockwise(
        C,
        cfg.M,
        block_size=cfg.block_size,
        device=device,
        eligibility_groups=eligibility_groups,
    )
    N, M_eff = knn_idx.shape
    knn_dist = cosine_distance_from_sim(knn_sim)

    kernel_probs = torch.zeros(N, M_eff, dtype=torch.float32)
    bandwidths = torch.full((N,), float("nan"), dtype=torch.float32)
    realized_ess = torch.full((N,), float("nan"), dtype=torch.float32)
    eligible_sizes = torch.zeros(N, dtype=torch.long)
    valid_anchor = torch.zeros(N, dtype=torch.bool)
    ess_status: List[str] = []

    # Eligible sizes
    if eligibility_groups is None:
        eligible_sizes[:] = N - 1
    else:
        counts: Dict[object, int] = defaultdict(int)
        for key in eligibility_groups:
            counts[key if key is not None else "__all__"] += 1
        for i, key in enumerate(eligibility_groups):
            eligible_sizes[i] = max(0, counts[key if key is not None else "__all__"] - 1)

    for i in range(N):
        valid_cols = knn_idx[i] >= 0
        n_valid = int(valid_cols.sum().item())
        if n_valid < 1 or eligible_sizes[i] < 1:
            ess_status.append("degenerate")
            continue
        delta = knn_dist[i, valid_cols]
        tau, q, ess, status = fit_bandwidth_ess(
            delta,
            cfg.ess_target,
            tol=cfg.ess_tol,
            max_iters=cfg.ess_max_iters,
            log_lo=cfg.tau_log_lo,
            log_hi=cfg.tau_log_hi,
        )
        kernel_probs[i, valid_cols] = q
        bandwidths[i] = tau
        realized_ess[i] = ess
        valid_anchor[i] = True
        ess_status.append(status)

    return NeighborhoodTables(
        neighbor_idx=knn_idx,
        neighbor_dist=knn_dist,
        neighbor_sim=knn_sim,
        kernel_probs=kernel_probs,
        bandwidths=bandwidths,
        realized_ess=realized_ess,
        eligible_sizes=eligible_sizes,
        valid_anchor_mask=valid_anchor,
        ess_status=ess_status,
    )
