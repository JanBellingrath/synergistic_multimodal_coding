"""SynfoNCE loss, single-GPU port of ``InfMasking/synfonce/loss.py``.

The math is preserved exactly.  Two directions are computed
(z_view1 anchor vs z_view2 pool, and z_view2 anchor vs z_view1 pool); each
denominator is restricted to the per-anchor conditional candidate set
``S_d(i) = {anchor i} U N_K^{(d)}(i)`` encoded by ``candidate_mask``.

See section 5 of the upstream specification:

    s_tau(a, b) = <a_hat, b_hat> / tau
    L_d^-> = -(1/B) sum_i  log( exp(s_tau(Z'_i, Z''_i)) /
                                sum_{j in S_d(i)} exp(s_tau(Z'_i, Z''_j)) )
    L_d^<- = symmetric reverse
    L_d           = 1/2 (L_d^-> + L_d^<-)
    L_SynfoNCE   = 1/2 L_1 + 1/2 L_2
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _neg_inf_for(dtype: torch.dtype) -> float:
    """Return a finite value that softmax/logsumexp treats as -inf for ``dtype``.

    Using a constant like ``-1e9`` overflows fp16 (range +/- 65504); use
    ``finfo(dtype).min`` to stay safe across fp16 / bf16 / fp32.
    """
    return float(torch.finfo(dtype).min)


def _masked_logsumexp(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    neg = _neg_inf_for(logits.dtype)
    masked = logits.masked_fill(~mask, neg)
    return torch.logsumexp(masked, dim=1)


def _directional(z_anchor: torch.Tensor, z_pool: torch.Tensor,
                 anchor_pool_idx: torch.Tensor, candidate_mask: torch.Tensor,
                 temperature: float) -> Dict[str, torch.Tensor]:
    """One forward direction: anchor -> contrasted pool with per-row mask."""
    B = candidate_mask.shape[0]
    device = z_anchor.device
    logits = (z_anchor @ z_pool.T) / temperature  # (B, M)
    arange_b = torch.arange(B, device=device)
    pos_logits = logits[arange_b, anchor_pool_idx]
    denom = _masked_logsumexp(logits, candidate_mask)
    log_ratio = pos_logits - denom
    loss = -log_ratio.mean()

    with torch.no_grad():
        neg_mask = candidate_mask.clone()
        neg_mask[arange_b, anchor_pool_idx] = False
        n_neg = neg_mask.sum(dim=1).clamp_min(1)
        sum_neg = (logits * neg_mask.float()).sum(dim=1)
        mean_neg = sum_neg / n_neg.float()
        score_gap = (pos_logits - mean_neg).mean()
        masked_logits = logits.masked_fill(~candidate_mask,
                                            _neg_inf_for(logits.dtype))
        pred = masked_logits.argmax(dim=1)
        acc = (pred == anchor_pool_idx).float().mean() * 100.0
        n_cand_mean = candidate_mask.sum(dim=1).float().mean()

    return {
        "loss": loss,
        "score_gap": score_gap,
        "acc": acc,
        "n_candidates": n_cand_mean,
    }


def _symmetric(z1: torch.Tensor, z2: torch.Tensor,
               anchor_pool_idx: torch.Tensor, candidate_mask: torch.Tensor,
               temperature: float, prefix: str) -> Dict[str, torch.Tensor]:
    z1_anchor = z1[anchor_pool_idx]
    z2_anchor = z2[anchor_pool_idx]
    fwd = _directional(z1_anchor, z2, anchor_pool_idx, candidate_mask, temperature)
    bwd = _directional(z2_anchor, z1, anchor_pool_idx, candidate_mask, temperature)
    sym_loss = 0.5 * (fwd["loss"] + bwd["loss"])
    return {
        f"{prefix}_forward": fwd["loss"],
        f"{prefix}_reverse": bwd["loss"],
        f"{prefix}": sym_loss,
        f"{prefix}_score_gap": 0.5 * (fwd["score_gap"] + bwd["score_gap"]),
        f"{prefix}_acc": 0.5 * (fwd["acc"] + bwd["acc"]),
        f"{prefix}_n_candidates": fwd["n_candidates"],
    }


class SynfoNCELoss(nn.Module):
    """Two-sided conditional contrastive loss."""

    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(
        self,
        z_view1: torch.Tensor,
        z_view2: torch.Tensor,
        anchor_pool_idx: torch.Tensor,
        candidate_mask_mod1: torch.Tensor,
        candidate_mask_mod2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        z1 = F.normalize(z_view1, p=2, dim=-1)
        z2 = F.normalize(z_view2, p=2, dim=-1)

        d1 = _symmetric(z1, z2, anchor_pool_idx, candidate_mask_mod1,
                        self.temperature, prefix="syn_L1")
        d2 = _symmetric(z1, z2, anchor_pool_idx, candidate_mask_mod2,
                        self.temperature, prefix="syn_L2")
        loss = 0.5 * (d1["syn_L1"] + d2["syn_L2"])
        out: Dict[str, torch.Tensor] = {"loss": loss}
        out.update(d1)
        out.update(d2)
        return out

    def __str__(self) -> str:
        return f"SynfoNCELoss(temp={self.temperature})"
