"""Structured stage-two SynFoNCE loss on (B, C, D) candidate tensors.

Normative equations (plan §3.6). Do not reuse the legacy global-pool API.
Default contrast space is pre-projection fused Z.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_NEG_INF = -1.0e9


def _normalize(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z, dim=-1)


def _directional_structured_loss(
    z_query: torch.Tensor,  # (B, D) positive query from view A
    z_keys: torch.Tensor,  # (B, C, D) all candidates from view B
    positive_index: torch.Tensor,  # (B,)
    temperature: float,
    candidate_mask: Optional[torch.Tensor] = None,  # (B, C) True=valid
) -> Dict[str, torch.Tensor]:
    B, C, D = z_keys.shape
    # logits[b, k] = <q_b, key_{b,k}> / tau
    logits = (z_keys * z_query.unsqueeze(1)).sum(dim=-1) / temperature  # (B, C)
    if candidate_mask is not None:
        logits = logits.masked_fill(~candidate_mask, _NEG_INF)

    arange_b = torch.arange(B, device=z_query.device)
    pos_logits = logits[arange_b, positive_index]
    denom = torch.logsumexp(logits, dim=1)
    loss = -(pos_logits - denom).mean()

    with torch.no_grad():
        neg_mask = torch.ones_like(logits, dtype=torch.bool)
        neg_mask[arange_b, positive_index] = False
        if candidate_mask is not None:
            neg_mask = neg_mask & candidate_mask
        n_neg = neg_mask.sum(dim=1).clamp_min(1)
        mean_neg = (logits.masked_fill(~neg_mask, 0.0).sum(dim=1) / n_neg.float())
        score_gap = (pos_logits - mean_neg).mean()
        pred = logits.argmax(dim=1)
        acc = (pred == positive_index).float().mean() * 100.0
        n_cand = (
            candidate_mask.sum(dim=1).float().mean()
            if candidate_mask is not None
            else torch.tensor(float(C), device=logits.device)
        )

    return {
        "loss": loss,
        "pos_logit": pos_logits.mean().detach(),
        "mean_neg_logit": mean_neg.mean().detach(),
        "score_gap": score_gap,
        "acc": acc,
        "n_candidates": n_cand,
    }


def structured_synfonce_direction(
    z_view1: torch.Tensor,  # (B, C, D)
    z_view2: torch.Tensor,  # (B, C, D)
    positive_index: torch.Tensor,  # (B,)
    temperature: float,
    candidate_mask: Optional[torch.Tensor] = None,
    prefix: str = "d",
) -> Dict[str, torch.Tensor]:
    """Symmetric structured loss for one conditioning direction."""
    z1 = _normalize(z_view1)
    z2 = _normalize(z_view2)
    B = z1.shape[0]
    arange_b = torch.arange(B, device=z1.device)
    q1 = z1[arange_b, positive_index]  # (B, D)
    q2 = z2[arange_b, positive_index]

    fwd = _directional_structured_loss(q1, z2, positive_index, temperature, candidate_mask)
    rev = _directional_structured_loss(q2, z1, positive_index, temperature, candidate_mask)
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
    }


class StructuredSynFoNCELoss(nn.Module):
    """Multi-direction structured SynFoNCE.

    Args:
        temperature: shared default temperature.
        temperatures: optional per-direction temperatures ``(tau_1, tau_2)``.
        direction_weights: optional ``(α_1, α_2)``; renormalized over enabled dirs.
        enabled_directions: 1-indexed modality directions, e.g. ``(1, 2)``.
    """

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

    def _alpha(self) -> Dict[int, float]:
        enabled = list(self.enabled_directions)
        if not enabled:
            raise ValueError("At least one conditioning direction must be enabled")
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

        ``directions[d]`` must contain:
            ``z_view1``, ``z_view2``, ``positive_index``, optional ``candidate_mask``.
        """
        alphas = self._alpha()
        total = None
        out: Dict[str, torch.Tensor] = {}
        for d in self.enabled_directions:
            if d not in directions:
                raise KeyError(f"Missing direction {d} in loss inputs")
            pack = directions[d]
            prefix = f"syn_L{d}"
            d_out = structured_synfonce_direction(
                z_view1=pack["z_view1"],
                z_view2=pack["z_view2"],
                positive_index=pack["positive_index"],
                temperature=self._tau(d),
                candidate_mask=pack.get("candidate_mask"),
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
