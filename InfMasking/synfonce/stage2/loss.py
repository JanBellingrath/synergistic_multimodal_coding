"""Structured stage-two SynFoNCE loss on (B, C, D) candidate tensors.

Normative equations (plan §3.6). Do not reuse the legacy global-pool API.
Default contrast space is pre-projection fused Z.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z, dim=-1)


def _neg_inf(dtype: torch.dtype) -> float:
    """True −∞ for the dtype (safe under FP16; avoids −1e9 overflow)."""
    return float(torch.finfo(dtype if dtype.is_floating_point else torch.float32).min)


def _directional_structured_loss(
    z_query: torch.Tensor,  # (B, D) positive query from view A
    z_keys: torch.Tensor,  # (B, C, D) all candidates from view B
    positive_index: torch.Tensor,  # (B,)
    temperature: float,
    candidate_mask: Optional[torch.Tensor] = None,  # (B, C) True=valid
    candidate_weights: Optional[torch.Tensor] = None,  # (B, C) >=0; None => 1
) -> Dict[str, torch.Tensor]:
    """Weighted structured InfoNCE.

    With optional non-negative ``candidate_weights`` ``w`` (positive column
    should be 1), probabilities are

        p_ij ∝ w_ij exp(s_ij / τ)

    implemented as ``logits + log(w)`` before softmax / logsumexp.
    """
    B, C, _D = z_keys.shape
    logits = (z_keys * z_query.unsqueeze(1)).sum(dim=-1) / temperature  # (B, C)
    neg = _neg_inf(logits.dtype)
    arange_b = torch.arange(B, device=z_query.device)

    if candidate_mask is not None:
        pos_valid = candidate_mask[arange_b, positive_index]
        if not bool(pos_valid.all()):
            bad = (~pos_valid).nonzero(as_tuple=False).view(-1).tolist()
            raise ValueError(
                f"Positive candidates are masked invalid for anchors {bad}"
            )
        logits = logits.masked_fill(~candidate_mask, neg)

    if candidate_weights is not None:
        if candidate_weights.shape != logits.shape:
            raise ValueError(
                f"candidate_weights shape {tuple(candidate_weights.shape)} != "
                f"logits {tuple(logits.shape)}"
            )
        w = candidate_weights.to(device=logits.device, dtype=logits.dtype)
        if bool((w < 0).any()):
            raise ValueError("candidate_weights must be non-negative")
        # Positives must keep unit weight so α-downweighting only hits negatives.
        w = w.clone()
        w[arange_b, positive_index] = 1.0
        logits = logits + torch.where(
            w > 0,
            w.clamp_min(torch.finfo(logits.dtype).tiny).log(),
            torch.full_like(logits, neg),
        )

    pos_logits = logits[arange_b, positive_index]
    denom = torch.logsumexp(logits, dim=1)
    loss = -(pos_logits - denom).mean()

    with torch.no_grad():
        neg_mask = torch.ones_like(logits, dtype=torch.bool)
        neg_mask[arange_b, positive_index] = False
        if candidate_mask is not None:
            neg_mask = neg_mask & candidate_mask
        if candidate_weights is not None:
            neg_mask = neg_mask & (candidate_weights.to(logits.device) > 0)
        n_neg = neg_mask.sum(dim=1).clamp_min(1)
        # Use finite logits only for mean-neg diagnostic
        finite_logits = logits.masked_fill(~neg_mask, 0.0)
        mean_neg = finite_logits.sum(dim=1) / n_neg.float()
        score_gap = (pos_logits - mean_neg).mean()
        pred = logits.argmax(dim=1)
        acc = (pred == positive_index).float().mean() * 100.0
        n_cand = (
            candidate_mask.sum(dim=1).float().mean()
            if candidate_mask is not None
            else torch.tensor(float(C), device=logits.device)
        )
        probs = torch.softmax(logits, dim=1)

    return {
        "loss": loss,
        "pos_logit": pos_logits.mean().detach(),
        "mean_neg_logit": mean_neg.mean().detach(),
        "score_gap": score_gap,
        "acc": acc,
        "n_candidates": n_cand,
        "probs": probs.detach(),
        "logits": logits.detach(),
    }


def structured_synfonce_direction(
    z_view1: torch.Tensor,  # (B, C, D)
    z_view2: torch.Tensor,  # (B, C, D)
    positive_index: torch.Tensor,  # (B,)
    temperature: float,
    candidate_mask: Optional[torch.Tensor] = None,
    candidate_weights: Optional[torch.Tensor] = None,
    prefix: str = "d",
) -> Dict[str, torch.Tensor]:
    """Symmetric structured loss for one conditioning direction."""
    if z_view1.shape[0] == 0:
        zero = z_view1.new_zeros(())
        return {
            "loss": zero,
            f"{prefix}_forward": zero.detach(),
            f"{prefix}_reverse": zero.detach(),
            f"{prefix}_acc": zero.detach(),
            f"{prefix}_score_gap": zero.detach(),
            f"{prefix}_pos_logit": zero.detach(),
            f"{prefix}_mean_neg_logit": zero.detach(),
            f"{prefix}_n_candidates": zero.detach(),
        }

    z1 = _normalize(z_view1)
    z2 = _normalize(z_view2)
    B = z1.shape[0]
    arange_b = torch.arange(B, device=z1.device)
    q1 = z1[arange_b, positive_index]
    q2 = z2[arange_b, positive_index]

    fwd = _directional_structured_loss(
        q1, z2, positive_index, temperature, candidate_mask, candidate_weights
    )
    rev = _directional_structured_loss(
        q2, z1, positive_index, temperature, candidate_mask, candidate_weights
    )
    loss = 0.5 * (fwd["loss"] + rev["loss"])
    return {
        "loss": loss,
        f"{prefix}_forward": fwd["loss"].detach(),
        f"{prefix}_reverse": rev["loss"].detach(),
        f"{prefix}_acc": 0.5 * (fwd["acc"] + rev["acc"]),
        f"{prefix}_score_gap": 0.5 * (fwd["score_gap"] + rev["score_gap"]),
        f"{prefix}_pos_logit": 0.5 * (fwd["pos_logit"] + rev["pos_logit"]),
        f"{prefix}_mean_neg_logit": 0.5 * (fwd["mean_neg_logit"] + rev["mean_neg_logit"]),
        f"{prefix}_n_candidates": fwd["n_candidates"],
        f"{prefix}_probs_forward": fwd["probs"],
        f"{prefix}_probs_reverse": rev["probs"],
    }


class StructuredSynFoNCELoss(nn.Module):
    """Multi-direction structured SynFoNCE."""

    def __init__(
        self,
        temperature: float = 0.1,
        temperatures: Optional[Tuple[Optional[float], Optional[float]]] = None,
        direction_weights: Optional[Tuple[float, float]] = None,
        enabled_directions: Sequence[int] = (1, 2),
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.temperatures = temperatures
        self.direction_weights = direction_weights
        self.enabled_directions = tuple(int(d) for d in enabled_directions)
        if any(d not in (1, 2) for d in self.enabled_directions):
            raise ValueError("enabled_directions must be subset of {1, 2}")

    def _alpha(self, present: Sequence[int]) -> Dict[int, float]:
        enabled = [d for d in self.enabled_directions if d in present]
        if not enabled:
            return {}
        if self.direction_weights is None:
            w = {d: 1.0 for d in enabled}
        else:
            raw = {1: float(self.direction_weights[0]), 2: float(self.direction_weights[1])}
            w = {d: raw[d] for d in enabled}
            if any(v < 0 for v in w.values()):
                raise ValueError("direction weights must be non-negative")
        s = sum(w.values())
        if s <= 0:
            raise ValueError("direction weights must sum to a positive value")
        return {d: v / s for d, v in w.items()}

    def _tau(self, direction: int) -> float:
        if self.temperatures is None:
            return self.temperature
        t = self.temperatures[direction - 1]
        return float(self.temperature if t is None else t)

    def forward(
        self,
        directions: Dict[int, Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Compute weighted multi-direction loss.

        Directions with ``B_d = 0`` (empty tensors) are skipped and weights
        renormalized over remaining directions.
        """
        present = []
        for d in self.enabled_directions:
            if d not in directions:
                continue
            z1 = directions[d]["z_view1"]
            if z1.shape[0] > 0:
                present.append(d)

        out: Dict[str, torch.Tensor] = {}
        if not present:
            # All directions empty — return zero loss on a safe device.
            device = torch.device("cpu")
            for d in self.enabled_directions:
                if d in directions:
                    device = directions[d]["z_view1"].device
                    break
            zero = torch.zeros((), device=device)
            out["loss"] = zero
            return out

        alphas = self._alpha(present)
        total = None
        for d in present:
            pack = directions[d]
            prefix = f"syn_L{d}"
            d_out = structured_synfonce_direction(
                z_view1=pack["z_view1"],
                z_view2=pack["z_view2"],
                positive_index=pack["positive_index"],
                temperature=self._tau(d),
                candidate_mask=pack.get("candidate_mask"),
                candidate_weights=pack.get("candidate_weights"),
                prefix=prefix,
            )
            term = alphas[d] * d_out["loss"]
            total = term if total is None else total + term
            out.update(d_out)
            out[f"{prefix}"] = d_out["loss"].detach()
            out[f"alpha_{d}"] = torch.as_tensor(alphas[d], device=d_out["loss"].device)

        assert total is not None
        out["loss"] = total
        return out
