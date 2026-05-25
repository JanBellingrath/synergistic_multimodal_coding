"""SynfoNCE loss module and a combined-loss wrapper.

This module implements equations of Section 5 in the spec:

    s_tau(a, b) = <a_hat, b_hat> / tau
    L_d^-> = -(1/B) sum_i  log( exp(s_tau(Z'_i, Z''_i)) /
                                sum_{j in S_d(i)} exp(s_tau(Z'_i, Z''_j)) )
    L_d^<- = -(1/B) sum_i  log( exp(s_tau(Z''_i, Z'_i)) /
                                sum_{j in S_d(i)} exp(s_tau(Z''_i, Z'_j)) )
    L_d           = 1/2 (L_d^-> + L_d^<-)
    L_SynfoNCE   = 1/2 L_1 + 1/2 L_2

The denominator's candidate set ``S_d(i)`` is encoded by ``candidate_mask_mod_d``
(shape ``(B, M)``), where ``M`` is the total number of distinct samples in the
pool produced by :class:`SynfoNCECollator`. The b-th row of the mask is True
exactly at the pool positions of ``{anchor_b} U N_k^{(d)}(anchor_b)``.

The forward also computes a rich set of diagnostics (Section 10 of the spec):
``L_1^->``, ``L_1^<-``, ``L_2^->``, ``L_2^<-``, the average positive-vs-negative
score gap, the KNN-similarity of conditioner neighbours, and the mean
``|S_d(i)|`` per batch.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# A finite-but-very-large penalty for masking out invalid candidates.
_NEG_INF: float = -1.0e9


def _masked_logsumexp(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Numerically stable logsumexp over the True entries of ``mask`` per row."""
    masked = logits.masked_fill(~mask, _NEG_INF)
    return torch.logsumexp(masked, dim=1)


def _conditional_directional_loss(
    z_anchor: torch.Tensor,   # (B, D), normalized
    z_pool: torch.Tensor,     # (M, D), normalized
    anchor_pool_idx: torch.Tensor,  # (B,), positions of anchors inside pool
    candidate_mask: torch.Tensor,   # (B, M) bool
    temperature: float,
) -> Dict[str, torch.Tensor]:
    """One forward direction (anchor -> contrasted pool) of the conditional InfoNCE.

    Returns a dict with the loss and a few diagnostics.
    """
    B, M = candidate_mask.shape
    # Logits: <z_anchor[b], z_pool[j]> / tau
    logits = (z_anchor @ z_pool.T) / temperature  # (B, M)

    # Positive logit per anchor: at column anchor_pool_idx[b]
    arange_b = torch.arange(B, device=z_anchor.device)
    pos_logits = logits[arange_b, anchor_pool_idx]  # (B,)

    # Conditional denominator: logsumexp restricted to S_d(b)
    denom = _masked_logsumexp(logits, candidate_mask)  # (B,)

    # Numerator log = pos_logits
    log_ratio = pos_logits - denom
    loss = -log_ratio.mean()

    # Diagnostics ----------------------------------------------------------
    with torch.no_grad():
        # Score gap: positive minus average negative inside S_d(b)
        # (where negatives = mask=True excluding the anchor itself)
        neg_mask = candidate_mask.clone()
        neg_mask[arange_b, anchor_pool_idx] = False
        n_neg = neg_mask.sum(dim=1).clamp_min(1)
        sum_neg = (logits * neg_mask.float()).sum(dim=1)
        mean_neg = sum_neg / n_neg.float()
        score_gap = (pos_logits - mean_neg).mean()

        # Retrieval accuracy inside the conditional candidate set.
        masked_logits = logits.masked_fill(~candidate_mask, _NEG_INF)
        pred = masked_logits.argmax(dim=1)
        acc = (pred == anchor_pool_idx).float().mean() * 100.0

        # Candidate-set size diagnostic
        n_cand_mean = candidate_mask.sum(dim=1).float().mean()

    return {
        "loss": loss,
        "score_gap": score_gap,
        "acc": acc,
        "n_candidates": n_cand_mean,
    }


def _symmetric_conditional_loss(
    z_view1: torch.Tensor,
    z_view2: torch.Tensor,
    anchor_pool_idx: torch.Tensor,
    candidate_mask: torch.Tensor,
    temperature: float,
    prefix: str,
) -> Dict[str, torch.Tensor]:
    """Average forward + reverse directional losses (Eq. ``L_d`` in the spec)."""
    # Anchors are the first B rows of the pool, so z_anchor is z_view{1,2}[anchor_pool_idx]
    arange_b = torch.arange(z_view1.shape[0], device=z_view1.device)  # not used
    z1_anchor = z_view1[anchor_pool_idx]  # (B, D)
    z2_anchor = z_view2[anchor_pool_idx]

    fwd = _conditional_directional_loss(
        z_anchor=z1_anchor, z_pool=z_view2,
        anchor_pool_idx=anchor_pool_idx, candidate_mask=candidate_mask,
        temperature=temperature,
    )
    bwd = _conditional_directional_loss(
        z_anchor=z2_anchor, z_pool=z_view1,
        anchor_pool_idx=anchor_pool_idx, candidate_mask=candidate_mask,
        temperature=temperature,
    )
    half = 0.5
    sym_loss = half * (fwd["loss"] + bwd["loss"])
    return {
        f"{prefix}_forward": fwd["loss"],
        f"{prefix}_reverse": bwd["loss"],
        f"{prefix}": sym_loss,
        f"{prefix}_score_gap": 0.5 * (fwd["score_gap"] + bwd["score_gap"]),
        f"{prefix}_acc": 0.5 * (fwd["acc"] + bwd["acc"]),
        f"{prefix}_n_candidates": fwd["n_candidates"],
    }


class SynfoNCELoss(nn.Module):
    r"""Two-sided conditional contrastive loss (Sections 4-5 of the spec).

    The loss expects:

        Z' = z_view1   shape (M, D)
        Z'' = z_view2   shape (M, D)
        anchor_pool_idx                       LongTensor (B,)
        candidate_mask_mod1, candidate_mask_mod2  BoolTensor (B, M)

    where ``M`` is the pool size (anchors + their conditional neighbours) and
    ``B`` is the number of anchors. Anchors are usually located at the first
    ``B`` rows of the pool but we accept arbitrary positions via
    ``anchor_pool_idx``.
    """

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
        # L2 normalize both views: the spec uses normalized cosine.
        z1 = F.normalize(z_view1, p=2, dim=-1)
        z2 = F.normalize(z_view2, p=2, dim=-1)

        d1 = _symmetric_conditional_loss(
            z1, z2, anchor_pool_idx, candidate_mask_mod1,
            self.temperature, prefix="syn_L1",
        )
        d2 = _symmetric_conditional_loss(
            z1, z2, anchor_pool_idx, candidate_mask_mod2,
            self.temperature, prefix="syn_L2",
        )
        loss = 0.5 * (d1["syn_L1"] + d2["syn_L2"])
        out: Dict[str, torch.Tensor] = {"loss": loss}
        out.update(d1)
        out.update(d2)
        return out

    def __str__(self) -> str:
        return f"SynfoNCELoss(temp={self.temperature})"


class CombinedLoss(nn.Module):
    r"""Combined base + SynfoNCE loss wrapper.

    The wrapper holds a reference to the original base loss (CoMM or
    InfMasking) and to the SynfoNCE term, and combines them as:

        L_total = L_base + effective_lambda_syn * L_SynfoNCE

    where ``effective_lambda_syn`` is normally equal to ``lambda_syn`` but can
    optionally ramp up linearly from ``lambda_syn_start`` to ``lambda_syn`` over
    the first ``lambda_syn_warmup_epochs`` of training. Warmup helps when the
    base objective needs early-epoch room to organise its representation
    before the conditional contrastive term starts pulling on it; this is
    particularly relevant for InfMasking, whose mask-based pretext task only
    starts producing strong gradients after a few warmup epochs (see
    ``InfMaskingLoss.get_mask_loss`` ``ratio`` schedule), and whose synergy
    representation typically does not emerge for ~15-20 epochs in the
    Trifeatures synergy regime.

    The wrapper does **not** rewrite either loss; it simply scales and adds.
    Setting ``lambda_syn = 0`` reproduces the baseline (modulo the extra
    forward passes over neighbour samples).
    """

    def __init__(
        self,
        base_loss: nn.Module,
        synfonce_loss: SynfoNCELoss,
        lambda_syn: float,
        lambda_syn_warmup_epochs: int = 0,
        lambda_syn_start: float = 0.0,
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.synfonce_loss = synfonce_loss
        self.lambda_syn = float(lambda_syn)
        self.lambda_syn_warmup_epochs = int(lambda_syn_warmup_epochs)
        self.lambda_syn_start = float(lambda_syn_start)
        # Updated by the pl_module via ``set_current_epoch`` each step so the
        # ramp can be evaluated without coupling the loss to PL internals.
        self._current_epoch: int = -1

    def set_current_epoch(self, epoch: int) -> None:
        self._current_epoch = int(epoch)

    def effective_lambda_syn(self) -> float:
        """Return ``lambda_syn`` after applying the (optional) linear warmup."""
        if self.lambda_syn_warmup_epochs <= 0 or self._current_epoch < 0:
            return self.lambda_syn
        # Linear ramp from lambda_syn_start to lambda_syn over warmup_epochs.
        frac = min(1.0, max(0.0, self._current_epoch / float(
            self.lambda_syn_warmup_epochs)))
        return self.lambda_syn_start + frac * (self.lambda_syn - self.lambda_syn_start)

    def forward(
        self,
        base_outputs: Dict,
        syn_outputs: Optional[Dict] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the combined loss.

        Args:
            base_outputs: Dict consumed by the base loss (CoMM/InfMasking) when
                restricted to the anchor portion of the batch.
            syn_outputs: Dict with keys ``z_view1``, ``z_view2``,
                ``anchor_pool_idx``, ``candidate_mask_mod1``,
                ``candidate_mask_mod2``. May be ``None`` when SynfoNCE is
                disabled (e.g. validation).
        """
        base_dict = self.base_loss(base_outputs)
        total = base_dict["loss"]
        result: Dict[str, torch.Tensor] = {f"base_{k}": v for k, v in base_dict.items()}
        result["base_loss"] = base_dict["loss"]

        eff_lambda = self.effective_lambda_syn()

        if syn_outputs is not None and eff_lambda != 0.0:
            syn_dict = self.synfonce_loss(
                z_view1=syn_outputs["z_view1"],
                z_view2=syn_outputs["z_view2"],
                anchor_pool_idx=syn_outputs["anchor_pool_idx"],
                candidate_mask_mod1=syn_outputs["candidate_mask_mod1"],
                candidate_mask_mod2=syn_outputs["candidate_mask_mod2"],
            )
            syn_loss = syn_dict["loss"]
            total = total + eff_lambda * syn_loss
            for k, v in syn_dict.items():
                result[k] = v
            result["syn_loss"] = syn_loss
        elif syn_outputs is not None and eff_lambda == 0.0:
            # Still report diagnostics so we can monitor what SynfoNCE *would*
            # contribute, even though it doesn't affect gradients (e.g. when
            # the warmup ramp has not started or lambda_syn=0).
            with torch.no_grad():
                syn_dict = self.synfonce_loss(
                    z_view1=syn_outputs["z_view1"],
                    z_view2=syn_outputs["z_view2"],
                    anchor_pool_idx=syn_outputs["anchor_pool_idx"],
                    candidate_mask_mod1=syn_outputs["candidate_mask_mod1"],
                    candidate_mask_mod2=syn_outputs["candidate_mask_mod2"],
                )
            for k, v in syn_dict.items():
                result[k] = v.detach()
            result["syn_loss"] = syn_dict["loss"].detach()

        result["loss"] = total
        result["lambda_syn"] = torch.as_tensor(self.lambda_syn, device=total.device)
        result["effective_lambda_syn"] = torch.as_tensor(eff_lambda, device=total.device)
        return result

    def __str__(self) -> str:
        return (f"CombinedLoss(base={type(self.base_loss).__name__}, "
                f"syn={self.synfonce_loss}, lambda_syn={self.lambda_syn})")
